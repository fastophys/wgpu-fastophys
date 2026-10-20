# How the WGSL masknmf pipeline runs

This document describes how the code in `project/` runs masknmf's motion correction, compression, initialization and
demixing on the GPU. For each step it gives the math, the WGSL kernels that compute it, and the Python classes that set
up and run those kernels. Section 1 describes the small framework that all classes use to run kernels: the parts I
started with, and the parts I added during the project. The diagrams are Mermaid and the math is LaTeX, which GitHub
renders.

```mermaid
flowchart LR
    raw["raw movie<br/>int16 frames"] --> mc["MotionCorrection<br/>apply_rigid_shifts, apply_pwrigid_shifts"]
    mc --> tiles["motion corrected movie<br/>int16 in tiles"]
    tiles --> comp["Compressor<br/>pixel_statistics, block_products, ..."]
    comp --> pmd["U, V<br/>masknmf PMDArray"]
    pmd --> cb["CompressionBuffers<br/>U in cell tiles, V"]
    cb --> init["Demixer.initialize_signals<br/>local correlation image, superpixels"]
    init --> sig["SignalBuffers<br/>A, C, b, ring term"]
    sig --> demix["Demixer.demix<br/>ring model, HALS, support updates"]
    demix --> sig
    demix --> results["Demixer.get_results<br/>masknmf DemixingResults"]
    cb --> view["DemixingFrames<br/>frames into textures"]
    sig --> view
```

1. [Running kernels](#1-running-kernels)
2. [Data on the GPU](#2-data-on-the-gpu)
3. [Motion correction](#3-motion-correction)
4. [Compression](#4-compression)
5. [Initialization](#5-initialization)
6. [Demixing](#6-demixing)
7. [Viewers and scripts](#7-viewers-and-scripts)
8. [Kernel index](#8-kernel-index)

## Notation

A movie has $T$ frames of $p$ pixels, and the pixels of a frame are numbered row by row. $t$ denotes a frame, $x$ a
pixel, $i$ and $j$ signals, and $l$ a column of $\mathbf{U}$, which is also a row of $\mathbf{V}$.

| Symbol | Meaning |
|---|---|
| $\mathbf{Y}$ | The motion corrected movie, $p \times T$. $y_x(t)$ is the value of pixel $x$ in frame $t$. |
| $\mathbf{U}$, $\mathbf{V}$, $r$ | The compression $\mathbf{U}\mathbf{V}$ of the normalized movie. $\mathbf{U}$ is $p \times r$ and sparse, $\mathbf{V}$ is $r \times T$, and $r$ is the rank. $u_x$ is the row of $\mathbf{U}$ for pixel $x$. |
| $\mathbf{A}$, $k$ | The spatial footprints of $k$ signals, $p \times k$. $a_i$ is the footprint of signal $i$, and $a_{xi}$ its value at pixel $x$. |
| $\mathbf{C}$ | The temporal traces, $k \times T$. $c_i$ is the trace of signal $i$, row $i$ of $\mathbf{C}$, and $c_i(t)$ its value in frame $t$. |
| $b$ | The static baseline, $b_x$ at pixel $x$. masknmf's demixing loop sets it to 0. |
| $q_0$, $q_1$, $r_q$ | masknmf's factorized ring term. The background movie is $\mathbf{U} q_0 q_1$, $q_0$ is $r \times r_q$, $q_1$ is $r_q \times T$, and $r_q$ is the background rank. |
| $\eta$ | masknmf's robust noise term, one value for all pixels. |
| $\mathbf{1}$ | A vector of ones. |

A bar over a trace denotes its mean over the frames, for example $\bar{c}_i$. Bold capital letters are the movie and the
matrices of the compression and the demixing. Other matrices are defined in the section that uses them. In the code,
rows over the frames are padded to `n_frames_padded`, a multiple of 4, so that kernels can read them as vec4s.

---

## 1. Running kernels

### 1.1 The starting point

The project started from the code of my previous report. `project/_spmv.py` contained `ComputeShader`, a class I adapted
from pygfx, the helper `create_storage_buffer`, the dataclass `MatrixCSR` and the viewer `SpMVImage`. The kernels were
`spmv_csr_scalar.wgsl`, `spmv_csr_vector.wgsl`, `matvec.wgsl` and `matvec_coalesced.wgsl`.

`ComputeShader` wraps one entry point of a WGSL module. `set_constant` sets an override constant, `set_resource` binds a
buffer or a texture, and `set_uniform` writes a small uniform buffer. `dispatch(nx, ny, nz)` creates the shader module,
the compute pipeline and the bind group if they do not exist yet, records one compute pass into a new command encoder,
and submits it. The pipeline is created again only when a constant changes, and the bind group only when a resource
changes. With `report_time=True`, `dispatch` waits for the GPU and returns the time in milliseconds.

```python
shader = ComputeShader(wgsl, entry_point="spmv_csr", report_time=True)
shader.set_constant("wg_size", 32)               # a new pipeline when the value changes
shader.set_resource(0, indptr)                   # a new bind group when the resource changes
shader.set_uniform(4, np.array([t], np.uint32))  # written with queue.write_buffer
ms = shader.dispatch(nx, ny)                     # waits for the GPU because of report_time
```

`SpMVImage` computes the frame $\mathbf{A}\mathbf{C}_{:,t}$ with one of the CSR kernels. It writes the frame into the
texture of a fastplotlib `TextureArray` created with `cpu_buffer=False` and `STORAGE_BINDING` usage, and an
`ImageGraphic` renders this texture, so the frame never leaves the GPU. All viewers of this project work this way
(Section 7).

### 1.2 What I added to `ComputeShader`

I added three things to `ComputeShader` during the project.

`encode(encoder, nx, ny, nz, uniform_entry=0)` records the dispatch as one compute pass into a command encoder that the
caller creates, and `dispatch` now calls `encode` and submits. With it, a whole HALS iteration, a stage of the
compression or a chunk of the motion correction is recorded into one command encoder and submitted once.

`set_uniform` also takes a 2D array, with one row of parameters per dispatch. HALS needs this because masknmf updates
the signals in groups. Signals whose footprints do not overlap can be updated at the same time, so masknmf colors the
graph of overlapping signals and updates the signals of one color at a time, each group from the values that the groups
before it wrote. masknmf calls these groups blocks; the code calls them groups, because blocks are the $32 \times 32$
pixel blocks of $\mathbf{U}$ (Section 2.3). `HALS.spatial_update` records one dispatch of `spatial_hals.wgsl` per group,
and each dispatch needs its own parameters: where the group starts in the list of signals, how many signals it has, and
whether they overlap. The local correlation image likewise records one dispatch per band of 16 rows of pixels, and each
needs the index of its band.

All these dispatches are recorded into one command encoder and run in one submission, so a uniform buffer cannot be
rewritten between them: `queue.write_buffer` takes effect before the submission starts, and every dispatch would read
the last value written. `set_uniform` therefore writes all rows into one buffer, each at an offset that is a multiple of
`min-uniform-buffer-offset-alignment` (32 bytes on the Radeon 780M), and creates one bind group per row.
`encode(encoder, nx, ny, nz, uniform_entry=g)` binds the bind group of row `g`, so dispatch `g` reads its own row.

Before it creates a pipeline, `ComputeShader` computes the workgroup memory of the module with
`get_workgroup_storage_size`, from its `var<workgroup>` declarations and the override constants, and raises an error if
it exceeds `max-compute-workgroup-storage-size`. wgpu-native does not check this limit, and a pipeline above it hung the
Radeon 780M.

```mermaid
flowchart LR
    src["WGSL file<br/>load_shader prepends reductions.wgsl, random.wgsl"] --> cs["ComputeShader"]
    cs -- "set_constant" --> pipe["pipeline<br/>after the workgroup memory check"]
    cs -- "set_resource, set_uniform" --> bg["bind groups<br/>one per uniform row"]
    pipe --> enc["encode(encoder, nx, ny, nz, uniform_entry)<br/>one compute pass"]
    bg --> enc
    enc --> sub["queue.submit<br/>GPUComputation._submit"]
```

### 1.3 Helper functions

`_hals.py` holds the helper functions that all classes use.

| Function | What it does |
|---|---|
| `create_empty_buffer(device, nbytes)` | Creates a zeroed storage buffer with `STORAGE`, `COPY_DST` and `COPY_SRC` usage. It is at least 16 bytes long, so that an empty array can still be bound. `create_buffer(device, data)` also writes `data` into it. |
| `check_buffer_size(buffer, nbytes)` | Returns the buffer if it holds `nbytes`. Otherwise it returns a new buffer of 1.5 times `nbytes`, so that a buffer whose size changes often is not created again every time. |
| `read_buffer(buffer, dtype, shape)` | Reads a buffer back into a numpy array. It waits for the GPU. |
| `load_shader(filename, entry_point, reductions, random)` | Creates a `ComputeShader` from a file in `project/`. With `reductions` or `random` it prepends `reductions.wgsl` or `random.wgsl`. |
| `set_constants_and_resources(shader, constants, resources)` | Sets constants and resources together. Only the values that changed recreate the pipeline or the bind group. |
| `dispatch_grid(n)` | Splits `n` workgroups into a 2D grid when `n` is above the limit of 65,535 per dimension. The kernel computes its workgroup index as `wid.y * nwg.x + wid.x`. |
| `round_up(n, m)`, `next_power_of_two(n)`, `concatenated_ranges(starts, lengths)` | Index arithmetic for the structures that are built on the CPU. |
| `get_subgroup_size()` | Runs a small probe kernel once and returns the subgroup size of compute shaders. It is 64 on the Radeon 780M, whose RADV driver runs compute shaders in wave64, 32 on the RTX A1000, and None without the subgroups feature. |

`select_adapter(adapter)` in `_compression.py` must be called before a fastplotlib `Figure` is created. It selects the
adapter for fastplotlib, and raises the device limits that pygfx requests to those of the adapter for buffer sizes,
storage buffers per shader stage and workgroup size, since `trace_statistics.wgsl` uses 1024 invocations. It also
enables the subgroups feature when the adapter has it, which wgpu-native calls `subgroup`.

### 1.4 `GPUComputation`

`GPUComputation` in `_hals.py` is the base class of every class that runs several kernels: `MotionCorrection`,
`Compressor`, `FluctuatingBaseline`, `CorrelationImages`, `SignalMerger`, `LocalCorrelationImage` and `Demixer`. It keeps
the shaders, GEMMs and scratch buffers of a computation by name, and creates each of them the first time it is used.

| Method | What it does |
|---|---|
| `_shader(name, key=None, reductions=False, random=False)` | Returns the `ComputeShader` of the kernel `name.wgsl` for `key`. Two uses of one kernel with different constants get different keys, so that each keeps its own pipeline. |
| `_gemm(name, target_workgroups=512, n_splits=None)` | Returns the `GEMM` of `name`. |
| `_buffer(name, nbytes)` | Returns the scratch buffer of `name`, made larger with `check_buffer_size` when needed. |
| `_encode_x_sub_y`, `_encode_transpose`, `_encode_row_sums` | Record the small kernels that several steps use: `x_sub_y.wgsl`, `transpose.wgsl` and `row_sums.wgsl`. |
| `_new_encoder()`, `_submit(encoder)` | Create a command encoder and submit it. `TimedFluctuatingBaseline` in `benchmark_background.py` overrides them to time each compute pass. |

Every computation is written in the same way. This is the start of the merge test:

```python
encoder = self._new_encoder()
shader = self._shader("standardize", reductions=True)
set_constants_and_resources(shader, {"n_frames": n_frames, "n4": n4}, {0: c, 1: c_tilde, 2: stats, 3: max_abs})
shader.encode(encoder, n_signals)                         # one workgroup per signal
g = self._gemm("w", n_splits=8)
g.set_arguments(v, c_tilde, w, m=rank, n=n4, k=n_frames_padded)
g.encode(encoder)                                         # gemm_nt, and gemm_nt_reduce for the splits
self._submit(encoder)
values = read_buffer(stats, np.float32, (n_signals, 4))   # waits for the GPU
```

### 1.5 GEMMs

Two classes in `_hals.py` compute dense matrix products of row-major buffers. `set_arguments(a, b, out, m, n, k)` writes
the shapes into a uniform buffer and binds the buffers, and `encode(encoder)` records the dispatches. `n` and `k` must be
multiples of 4.

`GEMM(label, target_workgroups=512, n_splits=None)` computes `out = a @ b.T` for `a` of shape [m, k] and `b` of shape
[n, k] with `gemm_nt.wgsl`. Each workgroup computes a tile of 128 × 128 values of `out`. When `out` has few tiles, the
sum over `k` is split into parts, so that about `target_workgroups` workgroups run. Each part writes its partial product
to a separate buffer, and the entry point `gemm_nt_reduce` adds the parts in a fixed order. `n_splits` sets the number of
parts directly, for products whose sums must be short to be accurate.

`GEMMNN(label)` computes `out = a @ b` for `a` of shape [m, k] and `b` of shape [k, n] with `gemm_nn.wgsl`. Each
subgroup of 64 invocations computes 8 rows of `out`, so the values of `a` that a step uses are the same for the whole
subgroup and are scalar operands of the FMAs. It is only used when the subgroup size is 64.

### 1.6 WGSL includes

`reductions.wgsl` contains `workgroup_sum` and `workgroup_max`. Each invocation passes one value, and a tree through
workgroup memory combines the values in a fixed order, so a sum is the same in every run. The kernel that includes it
declares `wg_size` and calls the functions from uniform control flow.

`random.wgsl` contains `standard_normal(seed, index)`. The PCG hash of the seed and of half the index gives two uniform
values, and the Box–Muller transform turns them into the normal values of two consecutive indices. A value depends only
on the seed and its index, not on the dispatch, so a kernel can generate the random values it needs where it uses them.

### 1.7 Timing

`time_compute_passes(record)` in `_roofline.py` calls `record` with a wrapper of a command encoder, `_TimestampEncoder`,
which writes a timestamp at the beginning and the end of each compute pass. It returns the milliseconds of the passes,
summed by label. `measure_bandwidth` measures the memory bandwidth with a copy kernel, and `measure_fma_throughput` the
FMA rate with chains of FMAs. `benchmark_hals.py`, `tune_hals.py` and `benchmark_segments.py` use them.

---

## 2. Data on the GPU

### 2.1 The motion corrected movie in int16 tiles

The motion corrected movie is stored in tiles. Each row of a frame is cut into tiles of `TILE_WIDTH = 16` pixels, and
the frames of a tile are stored one after the other. The pixel in row $x_1$ and column $x_2$ of frame $t$ is value

```math
\big((x_1 \lceil \mathrm{width}/16 \rceil + \lfloor x_2/16 \rfloor)\, T + t\big)\, 16 + (x_2 \bmod 16)
```

of the movie, and `get_tiled_width(width)` gives the width rounded up to whole tiles. WGSL has no 16-bit integer type, so
two int16 values share a 32-bit word. The first 16 bits of a word are one pixel and the second 16 bits are the pixel to
its right. A kernel takes the 16 bits of a pixel, shifts them to the top of the word and shifts them back with an
arithmetic shift, which restores the sign. A uint16 movie is stored minus 32768, and the kernels add this `offset` back.

```wgsl
let half = select(word & 0xffffu, word >> 16u, (index & 1u) == 1u);
let value = f32(i32(half << 16u) >> 16u) + offset;
```

```text
row x1 of a frame:   | tile 0: pixels 0-15 | tile 1: pixels 16-31 | ...
the movie:           [tile 0 of row x1: frame 0 | frame 1 | ... | frame T-1][tile 1 of row x1: frame 0 | ... ]
a tile of a frame:   8 words of 32 bits, 32 bytes, so four frames fill a 128 byte cache line
a word:              [ first 16 bits: pixel 2n | second 16 bits: pixel 2n+1 ]
```

`shift_rows` and `apply_pwrigid_shifts` write the movie in this layout (Section 3), and `tile_frames.wgsl` writes the same
layout in float32 for a movie that is not motion corrected on the GPU. `pixel_statistics.wgsl` and `block_products.wgsl`
read it (Section 4). `untile_movie(values, n_frames, width)` turns it back into frames on the CPU.

### 2.2 `CompressionBuffers`: $\mathbf{U}$ in cell tiles, and $\mathbf{V}$

`CompressionBuffers(compression)` in `_compression.py` uploads a compression. `compression` is the path of a masknmf
results file, which `load_compression` reads, or the dict that `get_compression(pmd_array)` makes from a masknmf
`PMDArray`.

Each column of $\mathbf{U}$ is nonzero on one block of $32 \times 32$ pixels, and the blocks overlap by half. I store
$\mathbf{U}$ in cell tiles. A cell is a square whose side is the greatest common divisor of the block starts, the block
sizes and the frame size, 16 pixels for these blocks. All pixels of a cell lie in the same blocks, so their rows $u_x$ are
nonzero on the same columns. `compute_cell_tiles` stores the list of these columns for each cell, and for each column the
values of the cell's 256 pixels next to each other:

```text
cell c:            its columns of U are cell_cols[cell_col_ptr[c] : cell_col_ptr[c + 1]], for example l0, l1, l2
tiles:             ... | U[pixels of c, l0]: 256 values | U[pixels of c, l1]: 256 values | ...
a tile column:     the pixels of the cell row by row; a vec4 holds 4 horizontally adjacent pixels
```

The kernels that multiply by $\mathbf{U}$ use one workgroup per cell. A workgroup loads the values that the cell needs
from the other operand into workgroup memory once, for example $\mathbf{V}_{l,t}$ for the cell's columns $l$, and each
invocation computes 4 adjacent pixels with one vec4 load per tile column.

| Buffer | Content |
|---|---|
| `spatial_compressed` | $\mathbf{U}$ in cell tiles: a `CellTiles` of `cell_col_ptr`, `cell_cols` and `tiles` |
| `spatial_compressed_local_projector` | masknmf's `u_local_projector` in the same cells, $\mathbf{U}_{\mathrm{proj}}$ below |
| `temporal_compressed` | $\mathbf{V}$, [rank, n_frames_padded] |
| `mean_image`, `noise_variance_image` | masknmf's `mean_img` and `var_img` |
| `block_col_ptr`, `col_block`, `block_rects` | the columns of $\mathbf{U}$ of each block, the block of each column and the rectangle of each block, from `compute_blocks` and `get_column_blocks` |

`get_cell_structure()` and `get_block_structure()` return copies of the cell and block structures on the CPU.

### 2.3 `SignalBuffers`: $\mathbf{A}$, $\mathbf{C}$, $b$ and the ring term

`SignalBuffers(compression, a, c, b, factorized_ring_term=None, mask_ab=None, frame_batch_size=None)` in `_hals.py`
uploads the signals of a masknmf demixing state, and `SignalBuffers.from_buffers(...)` creates them from buffers that
are already on the GPU.

| Buffer | Content |
|---|---|
| `a_values` | the values of $\mathbf{A}$ at its entries, sorted by signal and then by pixel |
| `temporal_demixed` | $\mathbf{C}$, [n_signals, n_frames_padded] |
| `b` | $b$, one value per pixel |
| `ring_left`, `ring_right`, `ring_right_t` | $q_0$, $q_1$ and $q_1^T$, with $r_q$ rounded up to a multiple of 4 (`ring_rank_padded`) |

`compute_signal_structures` builds index structures of $\mathbf{A}$ on the CPU, and they are uploaded as well:

| Structures | Content |
|---|---|
| `a_ptr`, `a_pixels` | the entries of each signal |
| `pixel_ptr`, `pixel_entries`, `pixel_signals` | the entries at each pixel |
| `neighbor_ptr`, `neighbors`, `neighbor_reverse`, `upper_ptr`, `upper_edges` | the overlap graph, which connects the signals whose supports share a pixel (`compute_overlap_graph`) |
| `pair_ptr`, `pair_blocks`, `pair_signals`, `pair_value_offsets` | the blocks of $\mathbf{U}$ that overlap the support of each signal |
| `group_ptr`, `group_signals`, `group_overlaps` | masknmf's groups of signals that are updated together, from `compute_hals_schedule` |

`compute_hals_schedule` computes the groups as masknmf does. It colors the overlap graph of `mask_ab` greedily, signals
of the largest degree first, as networkx's `greedy_color` does for masknmf, and splits each color into groups of at most
`frame_batch_size` signals.

The index structures of a `SignalBuffers` never change. When the supports change, after a merge, a deletion or a mask
expansion, a new `SignalBuffers` is created, which shares the buffers that did not change. `index_select(indices)` keeps
the given signals. It copies their entries and traces with `encode_copy` and builds new structures. `reset_mask()` sets
masknmf's `mask_ab` back to the support of $\mathbf{A}$. `set_factorized_ring_term` and `set_ring_term_buffers` set the
ring term, and `get_a`, `get_c`, `get_trace`, `get_b` and `get_factorized_ring_term` read the signals back.

---

## 3. Motion correction

masknmf stores a shift for each frame, or for each patch of each frame with piecewise rigid registration, and applies
the shifts when the movie is read (`RigidRegistrationArray`, `PiecewiseRigidRegistrationArray`). `MotionCorrection` in
`_motion_correction.py` applies them to whole frames on the GPU, as masknmf's `__getitem__` does.

### Math

**Rigid shifts.** masknmf shifts a frame by a fraction of a pixel by multiplying its 2D FFT with a phase ramp. It places
the frame in a window that is larger by `padding` pixels on each side, with the rows and columns beyond the frame copied
from its edge, and it rounds the sides of the window up to lengths whose only prime factors are 2, 3, 5 and 7, 560 for
512 pixels. With $f$ the frame in its window and $(s_1, s_2)$ its shift in rows and columns, the corrected frame $g$ is

```math
\hat{f} = \mathcal{F}(f), \qquad
\hat{g}(\nu_1, \nu_2) = \hat{f}(\nu_1, \nu_2)\, e^{-2\pi \mathrm{i}\, \nu_1 s_1}\, e^{-2\pi \mathrm{i}\, \nu_2 s_2}, \qquad
g = \operatorname{Re}\, \mathcal{F}^{-1}(\hat{g})
```

where $\nu_1$ and $\nu_2$ are the FFT frequencies along the columns and the rows of the window. The ramp is a product of a
term for the rows and a term for the columns, so the 2D shift is a 1D shift of every column followed by a 1D shift of
every row.

**Piecewise rigid shifts.** The shift $s(x)$ of pixel $x$ is interpolated bilinearly from the shifts of the patches, at
masknmf's normalized pixel centers. The corrected value of pixel $x$ is the bicubic interpolation of the raw frame $f$ at
$x - s(x)$, as PyTorch's `grid_sample` computes it:

```math
g(x) = \sum_{\alpha=-1}^{2} \sum_{\beta=-1}^{2} \kappa(\delta_1 - \alpha)\, \kappa(\delta_2 - \beta)\;
f\big(\lfloor x - s(x) \rfloor + (\alpha, \beta)\big)
```

where $(\delta_1, \delta_2)$ is the fractional part of $x - s(x)$ and $\kappa$ is the cubic convolution kernel of
`grid_sample`, whose parameter is $-0.75$. Pixels outside the frame are replaced by the nearest pixel of its edge.

The corrected values are rounded to int16 and stored in tiles, or kept in float32 for the viewer.

### Kernels

`apply_rigid_shifts.wgsl` has two entry points, one for each 1D shift. Their FFTs are Stockham FFTs in workgroup memory,
with stages of radix 4, 2, 3, 5 and 7.

- `shift_columns` shifts the columns. Each workgroup of 128 invocations handles two columns of a frame. It loads them as
  the real and imaginary parts of one complex column and computes the FFT of that column. It then separates the FFTs of
  the two columns, multiplies them by the ramp of $s_1$, and computes two inverse FFTs. It writes the rows of the result
  that belong to the frame into `window_rows`, a buffer of complex values with one frame of the chunk per
  height × width values.
- `shift_rows` shifts the rows. Each workgroup of 256 invocations handles two rows of `window_rows`. It computes their
  FFTs and multiplies them by the ramp of $s_2$. Only the real part of the inverse FFT is kept, and it is the inverse FFT
  of the Hermitian part of the spectrum. `shift_rows` therefore packs the Hermitian parts of the two rows into one
  spectrum, and one inverse FFT gives the first row in its real parts and the second row in its imaginary parts. It
  rounds the values to int16 and writes them in tiles. The columns of the window beyond the frame are copies of its edge
  columns, so `shift_rows` reads the results of the edge columns in their place.

`apply_pwrigid_shifts.wgsl` computes two horizontally adjacent pixels per invocation. It interpolates their shifts,
samples the 16 pixels around each of them, and writes the two int16 values as one 32-bit word.

### Python

```python
registration = masknmf.RigidRegistrationArray.from_hdf5(motion_correction_path, raw_movie)
correction = MotionCorrection(registration)          # supports_registration(registration) must be True
correction.correct([(movie, first_row, n_rows)])     # all frames, int16 values in tiles
```

`MotionCorrection(registration)` accepts a rigid or piecewise rigid registration array of an int16 or uint16 movie of
even width, which `supports_registration` checks. For rigid shifts it computes masknmf's window of a whole frame, the
phase ramps of all frames and the twiddle factors of the FFTs (`get_twiddles`). It computes the ramps in complex128, as
masknmf does, includes the normalization of each pair of transforms in them, and stores them in complex64. For
piecewise rigid shifts it uploads the shifts of the patches and masknmf's normalized pixel centers.

`correct(outputs, frames=None, chunk_frames=64, float_output=False)` reads 64 raw frames at a time from
`registration.input_movie` and uploads them with `queue.write_buffer`. For each chunk it records `shift_columns` once and
`shift_rows` once per output, or `apply_pwrigid_shifts` once per output, and submits without waiting for the GPU. The
next chunk is therefore read and uploaded while the GPU corrects this one. Each output is a buffer and a range of rows.
The `Compressor` passes one buffer per group of rows of blocks (Section 4), and `MotionCorrectedFrames` passes one frame
in float32 (Section 7).

```mermaid
flowchart LR
    raw["64 raw frames<br/>registration.input_movie"] -- "queue.write_buffer" --> rb["raw<br/>two int16 per u32"]
    rb --> sc["shift_columns<br/>FFT, ramp of s1, inverse FFT"]
    sc --> wr["window_rows<br/>complex values"]
    wr --> sr["shift_rows<br/>FFT, ramp of s2, inverse FFT,<br/>real part, int16"]
    sr --> out["outputs<br/>int16 tiles, one buffer per group of rows of blocks"]
```

---

## 4. Compression

`Compressor` in `_compressor.py` computes masknmf's compression (`CompressStrategy`, `pmd_decomposition`) with its default
parameters, without spatial or temporal averaging, pixel or frame weighting, denoisers or a detrender.

### Math

**Pixel statistics.** For each pixel $x$, masknmf computes the mean $\mu_x$, and an estimate $\sigma_x$ of the standard
deviation of the noise from the correlation of consecutive frames:

```math
\mu_x = \frac{1}{T}\sum_t y_x(t), \qquad
\sigma_x^2 = \frac{1}{T}\sum_t \big(y_x(t) - \mu_x\big)^2
- \frac{1}{T-1}\sum_{t \ge 1} \big(y_x(t) - \mu_x\big)\big(y_x(t-1) - \mu_x\big)
```

with guards for values close to 0. The normalized movie is $(y_x(t) - \mu_x)/\sigma_x$.

**Blocks.** The frame is covered by blocks of $32 \times 32$ pixels that overlap by 16 pixels, 961 blocks for
$512 \times 512$ pixels (`get_block_starts`). $X$ denotes one block of the normalized movie, $1024 \times T$. masknmf
decomposes each block into at most 20 components, with a randomized SVD of 25 random columns:

1. The sketch $S_1 = X\Omega$, where $\Omega$ is a $T \times 25$ matrix of standard normal values, and $Q$ from the QR
   decomposition of $S_1$.
2. The projection $P_1 = Q^T X$, $25 \times T$, and its SVD, computed from the Gram matrix $P_1 P_1^T$.
3. The temporal basis $D$. masknmf projects $P_1$ onto its left singular vectors of the 20 largest singular values,
   subtracts the mean of each row of the projection, and keeps the right singular vectors of the result.
4. The second sketch $S_2 = X D^T$, and $O$, its left singular vectors of nonzero singular values.
5. The final projection $P_2 = O^T X$, and its SVD, computed from the Gram matrix $P_2 P_2^T$. The spatial components of
   the block are $O$ times the left singular vectors of $P_2$, and its temporal components are the right singular vectors
   of $P_2$ times the singular values.
6. The selection. A component is kept if its spatial roughness and its temporal roughness are below two thresholds,
   until `max_consecutive_failures` components fail, and if its spatial and temporal standard deviations are above
   $10^{-6}$. The spatial roughness is the mean absolute difference of neighbouring pixels, counted as masknmf counts
   them, over the mean absolute value. The temporal roughness of a temporal component $z$ is

   ```math
   \mathrm{roughness}(z) = \frac{\frac{1}{T-2}\sum_t \lvert z(t-1) + z(t+1) - 2z(t) \rvert}{\frac{1}{T}\sum_t \lvert z(t) \rvert}
   ```

**Thresholds.** masknmf decomposes 250 blocks of standard normal noise into one component each, in the same way. The
thresholds are the 5th percentiles (`sim_conf`) of their spatial and temporal roughness.

**Assembly.** $\mathbf{U}$ has the kept spatial components of each block, weighted by masknmf's block weights, which are
largest at the center of a block, and divided by the sum of the weights at each pixel. `u_local_projector` has them
without weights. $\mathbf{V}$ has the temporal components of all blocks.

### Kernels

- `pixel_statistics.wgsl` computes $\mu_x$ and $\sigma_x$. Each invocation computes one pixel, and adjacent invocations
  read adjacent pixels of a tile. It sums over the frames in three levels, over 64 frames, over 16 of those sums and over
  all of them, which keeps the rounding error of float32 sums small.
- `normal.wgsl` writes $\Omega^T$ for all blocks of a batch with `random.wgsl`, one invocation per value. The rows of a
  block are rows of one larger matrix, so the values of a block do not depend on the batch.
- `block_products.wgsl` multiplies all blocks of a batch with small matrices, in one dispatch per product. It reads the
  movie in tiles and normalizes each value as it reads it.
  - `block_sketch` computes the sketches $S_1 = X\Omega$ and $S_2 = XD^T$. Each workgroup computes 256 pixels of a
    block, one per invocation, and loops over the frames in steps of 16. The values of $\Omega$ or $D$ in a step are the
    same for the whole workgroup, so they are read with scalar loads. For the noise blocks, the values of $X$ are
    generated with `random.wgsl`.
  - `block_projection` computes the projections $P_1 = Q^T X$ and $P_2 = O^T X$. Each workgroup computes 256 frames of a
    block, one per invocation. An invocation loops over the 32 rows of the block, and for each row it reads the 16 words
    of its frame that hold the row, two tiles.
  - `noise_projection` computes the projections of the noise blocks. Each invocation computes two frames, and generates
    the values of $X$ in registers.
- `cell_gram.wgsl` computes the Gram matrices $P_1 P_1^T$ and $P_2 P_2^T$ of all blocks of a batch. `_encode_block_gram`
  passes the rows of each block to it as if they were the columns of a cell. Each invocation computes a $4 \times 4$
  block of a Gram matrix.
- `row_sums.wgsl` computes the sums of the rows of $P_1$, from which the means of step 3 follow. Each workgroup sums one
  row.
- `rows_combination.wgsl` multiplies a sparse matrix in CSR format with dense rows. It computes $D$ from the rows of
  $P_1$, and the temporal components from the rows of $P_2$. Each invocation computes 4 consecutive values of a row.
- `row_roughness.wgsl` computes the sums of the temporal roughness and of the standard deviation of each temporal
  component, one workgroup per component.
- `tile_frames.wgsl` writes float32 frames in tiles, for a movie that is not motion corrected on the GPU. Each
  invocation writes one value.

The QR decomposition of $S_1$, the eigendecompositions of the Gram matrices, the SVD of $S_2$, the roughness statistics
and the selection run on the CPU in float64. They run in one numpy call for all blocks of the same shape.

### Python

```python
compressor = Compressor()                          # CompressStrategy's defaults: 32 x 32 blocks, 20 components
pmd = compressor.compress(registration, seed=0)    # a masknmf PMDArray
compression = CompressionBuffers(get_compression(pmd))
```

`Compressor.compress(dataset, seed)` runs these steps:

1. `_decompose_movie` splits the blocks into groups of consecutive rows of blocks. A group holds as many rows of blocks as
   fit in one storage buffer binding, up to 310 blocks for a movie of 11,796 frames of $512 \times 512$ pixels. If
   `dataset` is a registration array that `MotionCorrection` supports, `MotionCorrection.correct` writes the movie of
   all groups in int16. Otherwise `_write_tiled_movie` reads float32 frames and writes them in tiles. For each group,
   `pixel_statistics` runs first, then `_decompose_blocks`.
2. `_get_roughness_statistics` runs `_decompose_blocks` with one component on the 250 noise blocks. Their `BlockData`
   has `noise=True` and the seeds of `get_seeds`.
3. `_run_stages` runs the two as generators of GPU stages. In each round it records and submits the next stage of each
   generator, and then reads the results of both, so that the CPU work of one overlaps the GPU work of the other.
4. `_select_components` selects the components, and `compress` assembles $\mathbf{U}$, $\mathbf{V}$ and
   `u_local_projector` as masknmf does and returns a masknmf `PMDArray`.

`_decompose_blocks(key, data, rank, seed)` is a generator. Each `yield` returns the command encoder of a GPU stage and
the buffers to read after it, and receives their contents. `BlockData` holds the inputs of the block kernels for a
batch: the movie, the pixel statistics, the offsets of the blocks and the chunks of 256 pixels of `block_sketch`.
`get_sketch_chunks` orders these chunks by image row, so that workgroups that read the same rows run at the same time.
`BlockDecomposition` holds the result of a batch. `get_csr` builds the sparse matrices of `rows_combination`, and
`get_spatial_roughness` and `get_temporal_roughness` compute masknmf's roughness statistics.

```mermaid
flowchart TD
    s1["stage 1, GPU<br/>normal: Omega, block_sketch: S1 = X Omega"] --> c1["CPU: QR decomposition of S1"]
    c1 --> s2["stage 2, GPU<br/>block_projection: P1 = Q^T X, cell_gram: P1 P1^T, row_sums"]
    s2 --> c2["CPU: SVD of P1 from its Gram matrix, PCA of the projection"]
    c2 --> s3["stage 3, GPU<br/>rows_combination: D, block_sketch: S2 = X D^T"]
    s3 --> c3["CPU: SVD of S2 gives O"]
    c3 --> s4["stage 4, GPU<br/>block_projection: P2 = O^T X, cell_gram: P2 P2^T"]
    s4 --> c4["CPU: SVD of P2 from its Gram matrix, spatial components"]
    c4 --> s5["stage 5, GPU<br/>rows_combination: temporal components, row_roughness"]
    s5 --> c5["CPU: roughness statistics, selection"]
```

---

## 5. Initialization

`Demixer.initialize_signals` in `_demixer.py` is masknmf's superpixel initialization. It finds new signals in the
residual of the current signals, or in $\mathbf{U}\mathbf{V}$ before the first pass of the demixing.

### Math

**Robust noise term.** $\eta$ is the 0.1 quantile, over the pixels, of the standard deviation of $\mathbf{U}\mathbf{V}$
over up to 5000 randomly chosen frames. The correlation images use it too.

**Local correlation image.** The residual trace of pixel $x$ is

```math
e_x(t) = u_x^T \big(\mathbf{V} - q_0 q_1\big)_{:,t} - \sum_i a_{xi}\, c_i(t)
```

where the ring term is only subtracted with `carry_background`. masknmf keeps the frames in which the trace deviates
from its median by at least $\theta$ times its median absolute deviation, with $\theta$ = `mad_threshold`:

```math
\mathcal{K}_x = \big\lbrace t : \lvert e_x(t) - \operatorname{med}(e_x) \rvert \ge \theta \operatorname{MAD}(e_x) \big\rbrace
```

With the signs `positive` and `negative`, only the frames above or below the median are kept. Both medians are lower
medians. On the kept frames, the trace is normalized with the robust noise term, and on the other frames it is 0:

```math
\tilde{e}_x(t) = \frac{e_x(t) - \operatorname{mean}_{\mathcal{K}_x}(e_x)}
{\sqrt{\sum_{t' \in \mathcal{K}_x} \big(e_x(t') - \operatorname{mean}_{\mathcal{K}_x}(e_x)\big)^2 + T \eta^2}}
\quad \text{for } t \in \mathcal{K}_x
```

The local correlation image at pixel $x$ is the mean of $\sum_t \tilde{e}_x(t)\, \tilde{e}_{x'}(t)$ over the pixels
$x'$ next to $x$, 8 of them inside the frame.

**Superpixels.** The peaks of the image are the pixels whose value is the largest of the $7 \times 7$ window around them
(`min_peak_distance` 3) and above `mad_correlation_threshold` (0.9). Each peak becomes a signal of one pixel, with a
footprint of 1 at the peak and a trace of zeros. One temporal and one spatial HALS update without a ring term then fit
these signals (Sections 6.3 and 6.4).

**Pure superpixels.** In each patch of $100 \times 100$ pixels, masknmf selects superpixels by successive projection of
their traces, each normalized to an L1 norm of 1. It selects the trace with the largest norm after the projection out of
the traces already selected, relative to its norm before, as long as that ratio is above `residual_threshold` (0.3).
This only needs the Gram matrix of the traces of the patch.

### Kernels

- `subtract_ring.wgsl` computes $\mathbf{V} - q_0 q_1$ into a temporary buffer. Each invocation computes 4 frames of 8
  rows, so that each value of $q_1$ that it reads is used for 8 rows.
- `residual_traces.wgsl` computes $e_x$ for the pixels of one row of cells, a band of 16 rows of pixels. Each workgroup
  handles one cell and 32 frames. It loads the values of $\mathbf{V} - q_0 q_1$ for the cell's columns of $\mathbf{U}$
  into workgroup memory, and each invocation computes two pixels of the cell.
- `trace_statistics.wgsl` computes the median and the median absolute deviation of each trace, its mean over the kept
  frames and its normalizer. One workgroup of 1024 invocations handles one trace and holds it in registers, as 32-bit
  keys whose order is the order of the floats. It finds a median bit by bit from the highest bit, as in radix select,
  and counts the keys below each candidate with subgroup sums.
- `neighbor_correlations.wgsl` computes $\sum_t \tilde{e}_x(t)\, \tilde{e}_{x'}(t)$ for each pixel $x$ of a band and its
  neighbours $x'$ to the left, above, above left and above right, so that each pair of neighbours is computed once. Each
  workgroup handles one cell and a group of frames, and loads the normalized traces of the cell and its border into
  workgroup memory. The row above a band is the last row of the previous band, which is copied after each band.
- `neighbor_average.wgsl` computes the mean over the neighbours of each pixel, one invocation per pixel.
- `local_peaks.wgsl` marks the peaks, one invocation per pixel.
- `a_spmv.wgsl` computes masknmf's static baseline of the superpixels from the mean image and the means of the traces,
  one invocation per pixel.
- `trace_products.wgsl` computes the products of the traces of the superpixels of each patch, for their Gram matrix.
  Each workgroup handles one superpixel, and reads its trace once for up to 4 other traces.

The robust noise term uses the kernels of the correlation images (Section 6.5).

### Python

```python
demixer = Demixer(compression, compression_results)   # compression_results from load_compression
signals = demixer.initialize_signals()                # the old signals followed by the pure superpixels
image, superpixels, pure = demixer.get_superpixels()
```

`initialize_signals(mad_threshold=1, mad_correlation_threshold=0.9, min_peak_distance=3, residual_threshold=0.3,
patch_size=(100, 100), sign="unconstrained", carry_background=False)` runs these steps:

1. `CorrelationImages.set_robust_noise`, if there is no noise term yet.
2. `LocalCorrelationImage.compute(noise, mad_threshold, sign, signals)` in `_local_correlation.py`, if `mad_threshold`
   or `carry_background` changed since the last call. It runs `residual_traces`, `trace_statistics` and
   `neighbor_correlations` band by band, one row of cells at a time, and then `neighbor_average`.
3. `_get_superpixels` runs `local_peaks` and reads the peaks back.
4. `_update_superpixels` appends the one-pixel signals with `_extend_signals`, calls `HALS.set_signals`, computes
   masknmf's baseline with `row_sums` and `a_spmv`, and records `HALS.temporal_update` and `HALS.spatial_update`, all in
   one command encoder.
5. `_select_pure_superpixels` builds the patches and the pairs of superpixels of each patch on the CPU (`get_patches`,
   `get_patch_pairs`), computes the products of their traces with `trace_products`, and selects the pure superpixels with
   `select_pure_superpixels`, which runs `successive_projection` in float64 for each patch.
6. It appends the pure superpixels to the old signals with `_extend_signals`, and copies their footprints and traces
   with `encode_copy`. With `carry_background`, the new signals keep the ring term of the old ones.

```mermaid
flowchart TD
    subgraph band ["LocalCorrelationImage.compute, for each band of 16 rows"]
        rt["residual_traces"] --> ts["trace_statistics"] --> nc["neighbor_correlations"]
    end
    noise["set_robust_noise"] --> rt
    nc --> na["neighbor_average"] --> lp["local_peaks"]
    lp --> hu["one-pixel signals, a_spmv,<br/>HALS temporal_update, spatial_update"]
    hu --> tp["trace_products for each patch"] --> spa["successive_projection on the CPU"]
    spa --> out["old signals and pure superpixels"]
```

---

## 6. Demixing

### 6.1 A pass

`Demixer.demix(signals, maxiter=25, ...)` is a generator. Each `next()` runs one iteration, and after the last iteration
it computes the outputs of the pass.

```python
iterations = demixer.demix(signals)
for iteration in iterations:          # run_demixer.py calls next() once per rendered frame
    frames.set_signals(demixer.signals)
results = demixer.get_results()       # a masknmf DemixingResults
```

At the start of a pass, `demix` calls `CorrelationImages.set_robust_noise`, sets $b$ to 0, creates a new
`FluctuatingBaseline` if the downsampling factor or the ring radius changed, and calls `HALS.set_signals` and
`CorrelationImages.set_uv_norms`. masknmf multiplies its static baseline by 0 in its loop, which is why $b$ is 0. In each
iteration it calls `_update_ring_term` (from `ring_model_start_pt` on) and `_update_signals`, and every
`update_frequency` (4) iterations `_update_supports`. Each change of the supports gives new `SignalBuffers`, which
`_set_signals` passes to `HALS` and `FluctuatingBaseline`.

```mermaid
flowchart TD
    start["start of a pass<br/>robust noise, b = 0, set_signals, uv norms"] --> ring
    ring["ring model: FluctuatingBaseline.update<br/>q0, q1"] --> spatial["HALS spatial update, sums of A"]
    spatial --> temporal["HALS temporal update, sums of C"]
    temporal --> zeros["delete signals whose footprint or trace is 0"]
    zeros --> every{"every 4th iteration"}
    every -- "yes" --> supports["merge test, merge, residual images,<br/>deletion, mask expansion"]
    every -- "no" --> nxt["next iteration"]
    supports --> nxt
    nxt --> ring
    nxt --> last["after the last iteration<br/>residual images, background images,<br/>local correlation image, multiunit factorization"]
```

### 6.2 The ring model of the background

masknmf estimates the background in every iteration with `fluctuating_baseline_update`. `FluctuatingBaseline` in
`_background.py` computes it.

**Math.** $\mathrm{ds}$ denotes the mean over bins of $20 \times 20$ pixels, and
$M = \mathrm{ds}(\mathbf{U}\mathbf{V}) - \mathrm{ds}(\mathbf{A})\,\mathbf{C}$ is the downsampled residual,
$625 \times T$ for $512 \times 512$ pixels, since $b = 0$.

1. A randomized SVD of $M$ with $r_q + 5$ random columns $\Omega$: $Q$ from the QR decomposition of $M\Omega$, and $N$,
   the right singular vectors of $Q^T M$, computed from its Gram matrix.
2. The residual projected onto $N$,
   $(\mathbf{U}\mathbf{V} - \mathbf{A}\mathbf{C}) N^T = \mathbf{U}(\mathbf{V} N^T) - \mathbf{A}(\mathbf{C} N^T)$, and
   $W$, its right singular vectors, computed from its Gram matrix. With $W_1$ the first $r_q$ columns of $W$,
   $q_1 = W_1^T N$.
3. The spatial part of the background, projected onto the spatial basis of the compression:
   $H = \mathbf{U}\mathbf{U}_{\mathrm{proj}}^T (\mathbf{U}\mathbf{V} - \mathbf{A}\mathbf{C}) N^T W_1$, $p \times r_q$.
4. The ring model. $(\mathcal{R}H)_x$ is the sum of the rows of $H$ of the pixels at a distance of $10 \pm 0.5$ pixels
   from $x + (1, 1)$. The shift by one pixel comes from the way masknmf centers its ring kernel. Each pixel gets the
   weight $\gamma_x = \langle (\mathcal{R}H)_x, H_x \rangle / \lVert (\mathcal{R}H)_x \rVert^2$, and
   $q_0 = \mathbf{U}_{\mathrm{proj}}^T \operatorname{diag}(\gamma)\, \mathcal{R}H$.

The background movie is $\mathbf{U} q_0 q_1$. When $r_q$ is not known, at the start of a pass whose signals have no ring
term and after each support update with `min_brightness`, step 1 first runs with 305 columns, and $r_q$ is the number of
singular values of step 2 that hold 99% of the sum of their squares. $\mathbf{U}$ and $\mathbf{V}$ do not change during
the demixing, so `FluctuatingBaseline.__init__` computes $\mathrm{ds}(\mathbf{U})\mathbf{V}$ once, and step 1 only
multiplies this $625 \times T$ matrix.

**Kernels.**

- `rows_combination.wgsl` computes $\mathrm{ds}(\mathbf{U})\mathbf{V}$ once and $M$ in each update. `a_downsample.wgsl`
  computes $\mathrm{ds}(\mathbf{A})$, one value per bin and signal, and `transpose.wgsl` computes $M^T$.
- `normal.wgsl` writes $\Omega^T$.
- `gemm_nt.wgsl` computes the dense products: $M\Omega$, $Q^T M$, $N$, $\mathbf{V} N^T$, $\mathbf{C} N^T$, the Gram
  matrices, $q_1$ and $q_1^T$.
- `cell_spmm.wgsl` multiplies $\mathbf{U}$ in cell tiles by a dense matrix, subtracts $\mathbf{A}$ times a second dense
  matrix, and writes the result transposed. It computes the projected residual of step 2 and $H$. Each workgroup handles
  one cell and 8 columns of the result.
- `cell_spmm_t.wgsl` and `col_reduce.wgsl` multiply $\mathbf{U}_{\mathrm{proj}}^T$ by a matrix with one row per pixel.
  `cell_spmm_t` computes a partial sum for each column of each cell tile, with one workgroup per cell and 32 columns of
  the result, and `col_reduce` adds the partial sums of each column of $\mathbf{U}$.
- `ring.wgsl` computes $\mathcal{R}H$ and the weights $\gamma_x$. Each workgroup handles a tile of $16 \times 16$ pixels,
  which it loads with its border into workgroup memory.

The QR decomposition of $M\Omega$ and the eigendecompositions of the Gram matrices, of size $(r_q + 5) \times (r_q + 5)$,
run on the CPU in float64.

**Python.** `FluctuatingBaseline(compression, u, downsampling_factor=20, ring_radius=10, background_sketch=300)` takes
the compression and masknmf's $\mathbf{U}$ as a sparse tensor. `set_signals(signals)` builds the pairs of bins and signals of $\mathrm{ds}(\mathbf{A})$ with `downsample_bins`.
`update(background_rank, seed)` runs steps 1 to 4, writes $q_0$, $q_1$ and $q_1^T$ into the ring term buffers of the
signals with `set_ring_term_buffers`, and returns $r_q$. `_svd` runs steps 1 and 2, and `ring_taps(radius)` returns the
offsets of the pixels of the ring. `Demixer._update_ring_term` calls `update`, and calls `HALS.set_signals` when the
padded rank changed.

### 6.3 HALS spatial update

masknmf's `spatial_update_hals` updates each signal $i$ at each pixel $x$ of its support:

```math
a_{xi} \leftarrow \max\Big(0,\ a_{xi} + \big(\mathbf{U}\Delta_i\big)_x - \sum_j a_{xj} \frac{c_j \cdot c_i}{\lVert c_i \rVert^2}
- b_x \frac{c_i \cdot \mathbf{1}}{\lVert c_i \rVert^2}\Big),
\qquad
\Delta_i = \frac{\mathbf{V} c_i - q_0 (q_1 c_i)}{\lVert c_i \rVert^2}
```

The signals of a group are updated at the same time, each from the values of $\mathbf{A}$ before the group, and the
groups are updated one after another. $(\mathbf{U}\Delta_i)_x$ only needs the entries of $\Delta_i$ for the columns of
the blocks that overlap the support of $i$, so `spatial_hals_diff` computes only those entries, a sampled dense-dense
product (SDDMM).

- `temporal_gram.wgsl` computes $c_i \cdot \mathbf{1}$, $c_i \cdot c_i$, and $c_i \cdot c_j$ for the signals $j$ that
  overlap $i$. Each workgroup handles one signal.
- `gemm_nt.wgsl` computes $\mathbf{C} q_1^T$.
- `spatial_hals_diff.wgsl` computes $\Delta_i$. Each workgroup handles a superblock of $2 \times 2$ blocks and up to 32
  of the signals that overlap it. It loads chunks of frames of the rows of $\mathbf{V}$ of the superblock's columns and
  of the traces of its signals into workgroup memory, and each invocation computes a $4 \times 4$ tile of dot products
  of rows of $\mathbf{V}$ and traces.
- `spatial_hals.wgsl` updates the footprints of a group, one workgroup per signal. It computes $(\mathbf{U}\Delta_i)_x$
  from the cell tiles, and the sum over $j$ from the entries of $\mathbf{A}$ at the pixel.

### 6.4 HALS temporal update

masknmf's `temporal_update_hals` updates each signal $i$ in each frame $t$:

```math
c_i(t) \leftarrow \max\Big(0,\ c_i(t) + \frac{\big(a_i^T \mathbf{U}\mathbf{V}\big)_t - \big(a_i^T \mathbf{U} q_0 q_1\big)_t
- a_i \cdot b - \sum_j (a_i \cdot a_j)\, c_j(t)}{\lVert a_i \rVert^2}\Big)
```

where $j$ runs over $i$ and the signals that overlap it. $a_i^T \mathbf{U}$ is nonzero only for the columns of the
blocks that overlap the support of $i$. Its product with $\mathbf{V}$ is computed in parts, one row of partial sums per
signal and superblock of $4 \times 4$ blocks (`compute_block_superblocks`), and `temporal_hals` adds the parts.

- `temporal_hals_projection.wgsl` computes $a_i^T \mathbf{U}$ and writes it into the weights of
  `temporal_hals_partials`. It also computes $a_i^T \mathbf{U} q_0$, $a_i \cdot b$, $\lVert a_i \rVert^2$ and
  $a_i \cdot a_j$. Each workgroup handles one signal.
- `gemm_nn.wgsl` computes the ring term $(a_i^T \mathbf{U} q_0)\, q_1$ of all signals when the subgroup size is 64, and
  `gemm_nt.wgsl` otherwise.
- `temporal_hals_partials.wgsl` computes the rows of partial sums. Each workgroup handles a superblock, up to 16 of its
  signals and 512 frames, and each invocation computes 4 frames of the 16 rows. It reads the rows of $\mathbf{V}$ of the
  superblock's columns and the weights, which are 0 where a signal does not overlap a block, so that all invocations run
  the same loop.
- `temporal_hals.wgsl` updates the traces of a group. Each workgroup handles one signal and 256 frames. It adds the
  signal's rows of partial sums, subtracts the ring term and $a_i \cdot b$, and updates the trace. Its entry point
  `temporal_hals_copy` copies the new traces of a group whose signals overlap in $\mathbf{A}$ back into $\mathbf{C}$
  after the group, so that all signals of the group are updated from the traces before the group.

### HALS in Python

```python
hals = HALS(compression, signals)                 # pipelines, buffers and index structures
encoder = device.create_command_encoder()
hals.spatial_update(encoder)                      # records; without an encoder it submits itself
hals.temporal_update(c_nonneg=True, command_encoder=encoder)
device.queue.submit([encoder.finish()])
```

`HALS(compression, signals)` in `_hals.py` loads the HALS kernels. `HALS.set_signals(signals)` builds the structures of
the partial sums (`compute_superblock_structures`) and the work of `spatial_hals_diff` (`compute_diff_structures`),
binds all buffers, and writes the groups as a uniform with one row per group, which holds the group's first signal, its
number of signals and whether they overlap. A pipeline is created again only when a workgroup array has to grow past a
power of two. `HALS.default_tuning` holds the constants that I tuned for the Radeon 780M.

`Demixer._update_signals` records the spatial update with the sums of the footprints (`a_spmm_t` with a vector of ones)
and submits it. While the GPU runs the spatial update, it records the temporal update with the sums of the traces
(`row_sums`). It deletes the signals whose footprint or trace sums to 0 with `SignalBuffers.index_select`.

```mermaid
flowchart LR
    subgraph spatial_update ["HALS.spatial_update"]
        tg["temporal_gram"] --> rc["gemm_nt: C q1^T"] --> df["spatial_hals_diff"] --> sh["spatial_hals<br/>one dispatch per group"]
    end
    subgraph temporal_update ["HALS.temporal_update"]
        pr["temporal_hals_projection"] --> rt["gemm_nn: ring term"] --> pa["temporal_hals_partials"] --> th["temporal_hals<br/>one dispatch per group"]
    end
    sh --> pr
```

### 6.5 Support updates

Every 4 iterations, `Demixer._update_supports` runs masknmf's `merge_signals` and `support_update_routine` with
`CorrelationImages` (`_correlation.py`) and `SignalMerger` (`_merge.py`):

```python
pairs = correlation.get_merge_pairs(signals, merge_threshold, merge_overlap_threshold)
signals, preserved = merger.merge(signals, pairs)
correlation.update_residual(signals, preserved)
keep = correlation.get_signals_to_keep(deletion_threshold, min_brightness)
if keep.size < signals.n_signals:
    signals = signals.index_select(keep, frame_batch_size)
    correlation.update_residual(signals, keep)
signals = correlation.expand_masks(support_threshold, frame_batch_size)
```

**Standard correlation images.** The standard correlation image of signal $i$ is the correlation of the trace of each
pixel in $\mathbf{U}\mathbf{V}$ with the trace of the signal. With
$\tilde{c}_i = (c_i - \bar{c}_i)/\lVert c_i - \bar{c}_i \rVert$ the standardized trace:

```math
\rho_i(x) = \frac{u_x^T \mathbf{V} \tilde{c}_i - m_x\, (\tilde{c}_i \cdot \mathbf{1})}{n_x}, \qquad
m_x = \frac{u_x^T \mathbf{V} \mathbf{1}}{T}, \qquad
n_x = \sqrt{u_x^T \mathbf{V} \mathbf{V}^T u_x - 2 m_x\, u_x^T \mathbf{V} \mathbf{1} + T m_x^2 + T \eta^2}
```

$u_x$ is nonzero only on the columns of its cell, so $u_x^T \mathbf{V}\mathbf{V}^T u_x$ needs only the Gram matrix of the
rows of $\mathbf{V}$ for these columns. `CorrelationImages.__init__` computes these Gram matrices once per dataset, and
`set_robust_noise` computes $\eta$, $m_x$ and $n_x$. `set_uv_norms` computes the norms of the traces of the pixels in
$\mathbf{U}(\mathbf{V} - q_0 q_1)$, which the residual images need, from the same Gram matrices and the ring term.

**Merge test.** The candidates are the pairs of signals whose supports, dilated by an $11 \times 11$ box, overlap. With
$\mathcal{S}_i$ the pixels of the whole frame where $\rho_i(x) > 0.8$, signals $i$ and $j$ merge if
$\lvert \mathcal{S}_i \cap \mathcal{S}_j \rvert / \lvert \mathcal{S}_i \rvert > 0.4$ and
$\lvert \mathcal{S}_i \cap \mathcal{S}_j \rvert / \lvert \mathcal{S}_j \rvert > 0.4$. `standard_image_bitmasks` stores
$\mathcal{S}_i$ as one bit per pixel, and `bitmask_overlaps` counts $\lvert \mathcal{S}_i \cap \mathcal{S}_j \rvert$ as
the number of set bits of the AND of the two masks:

```text
bits of signal i:   cell 0: words 0-7 | cell 1: words 0-7 | ...
word n of a cell:   bit m is pixel 32 n + m of the cell, row by row, so a word holds two rows of 16 pixels
overlap of i, j:    the sum over the words of countOneBits(bits_i[n] & bits_j[n])
area of i:          the sum over the words of countOneBits(bits_i[n])
```

**Merge.** The signals of each connected component of the pairs are replaced by one signal, masknmf's rank-1 nonnegative
fit $a c^T$ of $\sum_j a_j c_j^T$ over the union of their pixels. The footprint $a$ starts as the mean of the $a_j$, and 5
alternating updates follow, on the pixels where the first $a$ is positive:

```math
c = \max\Big(0,\ \frac{\sum_j (a_j \cdot a)\, c_j}{\lVert a \rVert^2}\Big), \qquad
a = \max\Big(0,\ \frac{\sum_j a_j\, (c_j \cdot c)}{\lVert c \rVert^2}\Big)
```

**Residual correlation images.** Let $e_x$ be the residual trace of pixel $x$ of Section 5, with the ring term
subtracted. The residual correlation image of signal $i$ on its support is

```math
\rho^{\mathrm{res}}_i(x) = \frac{\big\langle e_x - \bar{e}_x + \sum_{j \in \mathcal{G}_{ix}} a_{xj}\,(c_j - \bar{c}_j),\
\tilde{c}_i \big\rangle}{\sqrt{\lVert e_x - \bar{e}_x + a_{xi}\,(c_i - \bar{c}_i) \rVert^2 + T \eta^2}}
```

where $\mathcal{G}_{ix}$ are the signals of $i$'s group that have an entry at $x$. masknmf adds the part of the group to
the numerator and only the part of $i$ to the denominator. Off the support of $i$, the sum and $a_{xi}$ are 0. The
kernels expand the numerator and the denominator in $\mathbf{U}$, $\mathbf{V} - q_0 q_1$ and the traces, so they need
$(\mathbf{V} - q_0 q_1)\tilde{\mathbf{C}}^T$, with $\tilde{\mathbf{C}}$ the matrix of the standardized traces, the norms
of `set_uv_norms`, and the products $c_j \cdot \tilde{c}_i$ of the signals that overlap. They reuse the columns of
$\mathbf{V}\tilde{\mathbf{C}}^T$ of the merge test for the signals that did not change.

**Deletion.** Signal $i$ is kept if the largest value of its residual correlation image on its support is above
`deletion_threshold` (0.2), and if its brightness, the largest value of its footprint times the largest value of its
trace, is at least `min_brightness`. `min_brightness` rises linearly from 0 to 1 over the pass.

**Mask expansion.** The new mask of signal $i$ is the set of pixels of its support, dilated by an $11 \times 11$ box,
where its residual correlation image is above `support_threshold` (0.9) times its largest value on the support. The
footprint keeps its values, and it is 0 at the new pixels.

**Kernels.**

- `cell_gram.wgsl` computes a small matrix for each cell from the rows of two matrices for the cell's columns of
  $\mathbf{U}$. It computes the Gram matrices of $\mathbf{V}$ once, those of the sampled frames for $\eta$, the
  corrections of the ring term for the norms, and the matrices of the background images. Each invocation computes a
  $4 \times 4$ block of a cell's matrix.
- `cell_quadratic_form.wgsl` computes $u_x^T G u_x$, with $G$ the cell's matrix, and the dot product of $u_x$ with a
  vector over the columns of $\mathbf{U}$, for each pixel $x$ of a cell. From them it computes $m_x$ and $n_x$, the noise
  standard deviation of each pixel, or the norms. Each workgroup handles one cell, and each invocation 4 pixels.
- `gather_columns.wgsl` gathers the columns of $\mathbf{V}$ of the sampled frames, one invocation per value.
- `standardize.wgsl` computes $\tilde{c}_i$, the mean, the norm and the sums of $c_i$, and the largest absolute value of
  $c_i$. Each workgroup handles one signal.
- `gemm_nt.wgsl` computes $\mathbf{V}\tilde{\mathbf{C}}^T$ with 8 splits of the frames, and the products with $q_0$ and
  $q_1$.
- `standard_image_bitmasks.wgsl` computes the bits of $\rho_i(x) > 0.8$. Each workgroup handles one cell and 64
  signals, and combines the bits of its invocations with `atomicOr` in workgroup memory.
- `bitmask_overlaps.wgsl` counts the overlap of a pair, or the area for a pair $(i, i)$, one workgroup per pair.
- `rank_1_nmf_fit.wgsl` computes the rank-1 fit of each component, one workgroup per component.
- `assemble_columns.wgsl` assembles $\mathbf{V}\tilde{\mathbf{C}}^T$ from the columns of the previous one for the
  preserved signals and from new columns for the other signals.
- `x_sub_y.wgsl` subtracts the ring term: it computes $(\mathbf{V} - q_0 q_1)\tilde{\mathbf{C}}^T$ and
  $(\mathbf{V} - q_0 q_1)\mathbf{1}$.
- `trace_products.wgsl` computes $c_j \cdot \tilde{c}_i$ for the signals $j$ that overlap $i$, or that overlap the
  dilated support of $i$ for the mask expansion. Each workgroup handles one signal.
- `residual_pixels.wgsl` computes the mean and the normalizer of the residual at each pixel, and
  $u_x^T (\mathbf{V} - q_0 q_1)\tilde{c}_i$ at each entry of $\mathbf{A}$. Each workgroup handles one cell, and each
  invocation one pixel.
- `residual_support_values.wgsl` computes the values of the residual correlation images on the supports, their largest
  value and the brightness of each signal, one workgroup per signal.
- `residual_image_values.wgsl` computes the residual correlation images at the pixels of the dilated supports, one
  workgroup per signal.
- `scatter.wgsl` writes the old values of the footprints into the expanded entries, one invocation per value.

**Python.** `CorrelationImages(compression)` has `set_robust_noise(frames, frame_batch_size)`, `set_uv_norms(signals)`,
`get_merge_pairs(signals, merge_threshold, overlap_threshold)`, `get_merge_candidates()`,
`update_residual(signals, preserved)`, `get_signals_to_keep(deletion_threshold, min_brightness)`,
`expand_masks(support_threshold, frame_batch_size)` and `set_background_images(signals)`, and getters for the images
and normalizers. `sample_noise_frames`, `dilate_supports`, `get_candidate_pairs` and `compute_dilated_overlap_graph`
run on the CPU. `SignalMerger(compression, frame_batch_size).merge(signals, pairs)` finds the components with networkx and
returns the new signals and the old indices of the preserved signals.

```mermaid
flowchart TD
    st["standardize"] --> w["gemm_nt: V C~^T"] --> bm["standard_image_bitmasks"]
    bm --> cand["CPU: candidate pairs from the dilated supports"] --> ov["bitmask_overlaps"] --> mp["CPU: the pairs to merge"]
    mp --> mg["SignalMerger.merge: rank_1_nmf_fit"]
    mg --> ur["update_residual: assemble_columns, x_sub_y,<br/>trace_products, residual_pixels, residual_support_values"]
    ur --> keep["get_signals_to_keep, index_select"]
    keep --> ex["expand_masks: trace_products, residual_image_values, scatter"]
    ex --> new["new SignalBuffers, HALS.set_signals"]
```

### 6.6 End of a pass

After the last iteration, `demix` computes masknmf's outputs of the pass:

- `CorrelationImages.update_residual(signals, [])` computes the residual correlation images with the final traces.
- `CorrelationImages.set_background_images(signals)` computes the mean and the normalizer of the background movie
  $\mathbf{U} q_0 q_1$ at each pixel, with `cell_gram` and `cell_quadratic_form`, from the matrices
  $q_0 (q_1 q_1^T) q_0^T$ of the cells.
- `LocalCorrelationImage.compute(noise, 1, sign, signals)` computes the global residual correlation image.
- `FluctuatingBaseline.get_multiunit_factorization(seed)` computes masknmf's multiunit factorization, a randomized SVD
  of the residual $\mathbf{U}\mathbf{V} - \mathbf{A}\mathbf{C} - \mathbf{U} q_0 q_1$ with 205 random columns, truncated
  to the singular values that hold 99% of the sum of the squares of the first 200. It uses the kernels of Section 6.2
  and `a_spmm_t.wgsl`, which multiplies $\mathbf{A}^T$ by a matrix with one row per pixel, one workgroup per signal.

`Demixer.get_results()` calls `get_demixing_results` in `_results.py`, which reads everything back and builds masknmf's
`DemixingResults`.

---

## 7. Viewers and scripts

Each viewer writes its frame into the texture of a fastplotlib `TextureArray` created with `cpu_buffer=False`, and shows
it with an `ImageGraphic`.

- `DemixingFrames(compression)` in `_viewer.py` computes frame $t$ of $\mathbf{U}\mathbf{V}$, of $\mathbf{A}\mathbf{C}$
  and of the residual into three textures. `ring_frame.wgsl` first computes the ring term of the frame,
  $q_0 (q_1)_{:,t}$, and `demixing_frames.wgsl` then computes the three frames with one workgroup per cell. `set_signals`
  sets the signals, and setting `t` computes a frame.
- `MotionCorrectedFrames(registration)` in `_viewer.py` corrects frame $t$ in float32 with `MotionCorrection.correct`,
  and `frame_texture.wgsl` copies it into a texture.
- `UVImage(compression)` in `_compression.py` computes frame $t$ of $\mathbf{U}\mathbf{V}$, rescaled with masknmf's
  `var_img` and `mean_img`, with `uv_frame.wgsl`.
- `SpMVImage` in `_spmv.py`, the starting point, computes $\mathbf{A}\mathbf{C}_{:,t}$ with $\mathbf{A}$ in CSR format.

`run_compression.py` shows the motion corrected movie (`MotionCorrectedFrames`), and after "compress" the compressed
movie (`Compressor`, `DemixingFrames`). `run_demixer.py` has the buttons "initialize signals"
(`Demixer.initialize_signals`) and "demix signals" (one iteration of `Demixer.demix` per rendered frame), shows the frames
of $\mathbf{U}\mathbf{V}$, $\mathbf{A}\mathbf{C}$ and the residual, and the trace of the selected signal. The
`sanity_check_*.py` scripts compare each step with masknmf's own functions on the same inputs, and the `benchmark_*.py`
scripts and `tune_hals.py` measure the kernels.

---

## 8. Kernel index

| Kernel | Entry points | Called from | Section |
|---|---|---|---|
| `a_downsample` | | `FluctuatingBaseline._encode_movie` | 6.2 |
| `a_spmm_t` | | `Demixer._encode_a_sums`, `FluctuatingBaseline.get_multiunit_factorization` | 6.4, 6.6 |
| `a_spmv` | | `Demixer._update_superpixels` | 5 |
| `apply_pwrigid_shifts` | | `MotionCorrection._encode_correction` | 3 |
| `apply_rigid_shifts` | `shift_columns`, `shift_rows` | `MotionCorrection._encode_correction` | 3 |
| `assemble_columns` | | `CorrelationImages.update_residual` | 6.5 |
| `bitmask_overlaps` | | `CorrelationImages.get_merge_pairs` | 6.5 |
| `block_products` | `block_sketch`, `block_projection`, `noise_projection` | `Compressor._encode_block_products` | 4 |
| `cell_gram` | | `Compressor._encode_block_gram`, `CorrelationImages._encode_cell_gram` | 4, 6.5 |
| `cell_quadratic_form` | | `CorrelationImages._encode_quadratic_form` | 6.5 |
| `cell_spmm` | | `FluctuatingBaseline._encode_cell_spmm` | 6.2 |
| `cell_spmm_t`, `col_reduce` | | `FluctuatingBaseline._encode_projection` | 6.2 |
| `demixing_frames`, `ring_frame` | | `DemixingFrames` | 7 |
| `frame_texture` | | `MotionCorrectedFrames` | 7 |
| `gather_columns` | | `CorrelationImages.set_robust_noise`, `set_background_images` | 6.5, 6.6 |
| `gemm_nn` | | `GEMMNN`, for the ring term of `HALS` | 1.5, 6.4 |
| `gemm_nt` | `gemm_nt`, `gemm_nt_reduce` | `GEMM` | 1.5 |
| `local_peaks` | | `Demixer._get_superpixels` | 5 |
| `neighbor_average`, `neighbor_correlations`, `residual_traces`, `subtract_ring`, `trace_statistics` | | `LocalCorrelationImage.compute` | 5, 6.6 |
| `normal` | | `Compressor._encode_normal`, `FluctuatingBaseline._encode_omega` | 4, 6.2 |
| `pixel_statistics` | | `Compressor._encode_pixel_statistics` | 4 |
| `rank_1_nmf_fit` | | `SignalMerger.merge` | 6.5 |
| `residual_image_values` | | `CorrelationImages.expand_masks` | 6.5 |
| `residual_pixels`, `residual_support_values` | | `CorrelationImages.update_residual` | 6.5 |
| `ring` | | `FluctuatingBaseline.update` | 6.2 |
| `row_roughness` | | `Compressor._encode_row_roughness` | 4 |
| `row_sums` | | `GPUComputation._encode_row_sums` | 4, 5, 6.4, 6.5 |
| `rows_combination` | | `Compressor._encode_rows_combination`, `FluctuatingBaseline` | 4, 6.2 |
| `scatter` | | `CorrelationImages.expand_masks` | 6.5 |
| `spatial_hals`, `spatial_hals_diff`, `temporal_gram` | | `HALS.spatial_update` | 6.3 |
| `standard_image_bitmasks` | | `CorrelationImages.get_merge_pairs` | 6.5 |
| `standardize` | | `CorrelationImages.get_merge_pairs`, `update_residual` | 6.5 |
| `temporal_hals` | `temporal_hals`, `temporal_hals_copy` | `HALS.temporal_update` | 6.4 |
| `temporal_hals_partials`, `temporal_hals_projection` | | `HALS.temporal_update` | 6.4 |
| `tile_frames` | | `Compressor._write_tiled_movie` | 4 |
| `trace_products` | | `CorrelationImages.update_residual`, `expand_masks`, `Demixer._select_pure_superpixels` | 5, 6.5 |
| `transpose` | | `GPUComputation._encode_transpose` | 6.2, 6.6 |
| `uv_frame` | | `UVImage` | 7 |
| `x_sub_y` | | `GPUComputation._encode_x_sub_y` | 6.5, 6.6 |
| `reductions`, `random` | included by other kernels | `load_shader(..., reductions=True)`, `random=True` | 1.6 |
| `spmv_csr_scalar`, `spmv_csr_vector` | `spmv_csr` | `SpMVImage`, the starting point | 1.1 |
| `matvec_coalesced` | `main` | `benchmark_matvec.py`, the starting point | 1.1 |
| `matvec` | `main` | no script loads it; the starting point | 1.1 |
| `signal_trace` | | not used: the viewer reads a trace with `SignalBuffers.get_trace` | |
| `temporal_hals_cumulator` | | not used: the rows of partial sums of superblocks replaced it | |
