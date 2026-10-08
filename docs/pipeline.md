# How the WGSL masknmf pipeline runs

This document follows the code in `project/` through masknmf's four steps: motion correction, compression,
initialization and demixing. For each step it gives the math, the WGSL kernels that compute it, and the Python classes
and methods that set up, record and submit those kernels. Section 1 describes the small framework that every class uses
to run kernels: what the project started with, and what was added to it. Diagrams are Mermaid and the math is LaTeX, as
GitHub renders them.

```mermaid
flowchart LR
    raw["raw movie<br/>int16 frames"] --> mc["MotionCorrection<br/>apply_rigid_shifts, apply_pwrigid_shifts"]
    mc --> tiles["corrected movie<br/>int16 in tiles"]
    tiles --> comp["Compressor<br/>pixel_statistics, block_products, ..."]
    comp --> pmd["U, V<br/>masknmf PMDArray"]
    pmd --> cb["CompressionBuffers<br/>U in cell tiles, V"]
    cb --> init["Demixer.initialize_signals<br/>local correlation image, superpixels"]
    init --> sig["SignalBuffers<br/>a, c, b, ring term"]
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

| Symbol | Meaning | Stored as |
|---|---|---|
| $T$, $d$ | number of frames, pixels of a frame (row-major) | `n_frames`; rows over the frames are padded to `n_frames_padded`, a multiple of 4, for vec4 loads |
| $U$, $V$ | the compression $UV$: $U$ is $d \times R$ and sparse, $V$ is $R \times T$ | `CompressionBuffers` |
| $u_p$ | row $p$ of $U$, nonzero on the columns of the blocks that contain pixel $p$ | a pixel of a cell tile |
| $a_i$, $A$ | spatial footprint of signal $i$, column $i$ of $A$ ($d \times k$) | `SignalBuffers`: `a_values` |
| $c_i$, $C$ | temporal trace of signal $i$, row $i$ of $C$ ($k \times T$) | `temporal_demixed`, [n_signals, n_frames_padded] |
| $b$ | static baseline, 0 in masknmf's demixing loop | `b` |
| $q_0$, $q_1$ | factorized ring term, $R \times r$ and $r \times T$: the background movie is $U q_0 q_1$ | `ring_left`, `ring_right`, `ring_right_t` |

---

## 1. Running kernels

### 1.1 The starting point

The project started from `project/_spmv.py` of the previous report: the class `ComputeShader`, adapted from pygfx,
`create_storage_buffer`, `MatrixCSR` and `SpMVImage`, and the kernels `spmv_csr_scalar.wgsl`, `spmv_csr_vector.wgsl`,
`matvec.wgsl` and `matvec_coalesced.wgsl`.

`ComputeShader` wraps one entry point of a WGSL module. It creates the shader module, the compute pipeline (with
`layout="auto"`) and the bind group when they are first needed, and creates them again only when something they depend
on changes:

```python
shader = ComputeShader(wgsl, entry_point="spmv_csr", report_time=True)
shader.set_constant("wg_size", 32)               # override constant: a new pipeline when the value changes
shader.set_resource(0, indptr)                   # buffer or texture at @binding(0): a new bind group
shader.set_uniform(4, np.array([t], np.uint32))  # small uniform buffer, written with queue.write_buffer
ms = shader.dispatch(nx, ny)                     # one compute pass in its own command encoder, submitted;
                                                 # with report_time it waits for the GPU and returns ms
```

`SpMVImage` computes a frame $A c_t$ with the CSR kernels into the texture of a fastplotlib `TextureArray` created with
`cpu_buffer=False` and `STORAGE_BINDING` usage. The kernel writes the texture that the `ImageGraphic` renders, so the
frame never leaves the GPU. Every viewer of this project works the same way (Section 7).

### 1.2 What was added to `ComputeShader`

| Addition | What it is for |
|---|---|
| `encode(encoder, nx, ny, nz, uniform_entry=0)` records the dispatch as one compute pass into a command encoder that the caller owns; `dispatch` is now `encode` and a submit | many dispatches in one submission: a HALS iteration, a stage of the compression or a chunk of the motion correction is one command buffer |
| `set_uniform(index, rows)` with a 2D array: one row per dispatch, at offsets aligned to `min-uniform-buffer-offset-alignment`, one bind group per row, chosen with `uniform_entry` | parameters that change from one dispatch to the next without a buffer write between them: the groups of signals of HALS, the bands of the local correlation image |
| `get_workgroup_storage_size(wgsl, constants)`: the `var<workgroup>` declarations sized with the override constants, checked against `max-compute-workgroup-storage-size` before the pipeline is created | wgpu-native does not check this limit, and a pipeline above it hung the Radeon 780M |

```mermaid
flowchart LR
    src["WGSL file<br/>load_shader prepends reductions.wgsl, random.wgsl"] --> cs["ComputeShader"]
    cs -- "set_constant" --> pipe["pipeline<br/>after the workgroup memory check"]
    cs -- "set_resource, set_uniform" --> bg["bind groups<br/>one per uniform row"]
    pipe --> enc["encode(encoder, nx, ny, nz, uniform_entry)<br/>one compute pass"]
    bg --> enc
    enc --> sub["queue.submit<br/>GPUComputation._submit"]
```

### 1.3 Helper functions (`_hals.py`)

| Function | Does |
|---|---|
| `create_empty_buffer(device, nbytes)`, `create_buffer(device, data)` | a storage buffer with `STORAGE`, `COPY_DST` and `COPY_SRC` usage, of at least 16 bytes so that empty arrays can be bound, zeroed or with data |
| `check_buffer_size(buffer, nbytes)` | the buffer if it is large enough, otherwise a new one of 1.5 times the size, for buffers whose size changes often |
| `read_buffer(buffer, dtype, shape)` | download into numpy, waits for the GPU |
| `load_shader(filename, entry_point, reductions, random)` | a `ComputeShader` from a file in `project/`, with `reductions.wgsl` or `random.wgsl` prepended |
| `set_constants_and_resources(shader, constants, resources)` | sets both; only changed values recreate the pipeline or the bind group |
| `dispatch_grid(n)` | a 2D grid for more than 65,535 workgroups; the kernel indexes them with `wid.y * nwg.x + wid.x` |
| `round_up`, `next_power_of_two`, `concatenated_ranges` | index arithmetic for the structures built on the host |
| `get_subgroup_size()` | the subgroup size from a probe kernel, cached: 64 on the Radeon 780M (RADV runs compute in wave64), 32 on the RTX A1000, None without the subgroups feature |

`select_adapter(adapter)` (`_compression.py`) must be called before a fastplotlib `Figure` is created. It selects the
adapter for fastplotlib, raises the limits that pygfx requests to the adapter's limits for buffer sizes, storage buffers
per stage and workgroup size (`trace_statistics.wgsl` uses 1024 invocations), and requests the subgroups feature
(wgpu-native's name is `subgroup`) when the adapter has it.

### 1.4 `GPUComputation` (`_hals.py`)

The base class of every class that runs several kernels: `MotionCorrection`, `Compressor`, `FluctuatingBaseline`,
`CorrelationImages`, `SignalMerger`, `LocalCorrelationImage` and `Demixer`.

| Method | Does |
|---|---|
| `_shader(name, key=None, reductions=False, random=False)` | one `ComputeShader` per (kernel, key), created when first used, so that sets of constants of one kernel that alternate keep their own pipelines |
| `_gemm(name, target_workgroups=512, n_splits=None)` | one `GEMM` per name |
| `_buffer(name, nbytes)` | one scratch buffer per name, grown with `check_buffer_size` |
| `_encode_axpy`, `_encode_transpose`, `_encode_row_sums` | the small kernels several steps share: `axpy.wgsl`, `transpose.wgsl`, `row_sums.wgsl` |
| `_new_encoder()`, `_submit(encoder)` | create and submit command encoders; `TimedFluctuatingBaseline` in `benchmark_background.py` overrides them to time each compute pass |

Every computation follows the same pattern, here the start of the merge test:

```python
encoder = self._new_encoder()
shader = self._shader("standardize", reductions=True)
set_constants_and_resources(shader, {"n_frames": n_frames, "n4": n4}, {0: c, 1: c_tilde, 2: stats, 3: max_abs})
shader.encode(encoder, n_signals)                     # one workgroup per signal
g = self._gemm("w", n_splits=8)
g.set_arguments(v, c_tilde, w, m=rank, n=n4, k=n_frames_padded)
g.encode(encoder)                                     # gemm_nt, then gemm_nt_reduce for the splits of K
self._submit(encoder)
values = read_buffer(stats, np.float32, (n_signals, 4))   # waits for the GPU
```

### 1.5 GEMMs (`_hals.py`)

| Class | Kernel | Computes |
|---|---|---|
| `GEMM(label, target_workgroups=512, n_splits=None)` | `gemm_nt.wgsl`, entry points `gemm_nt` and `gemm_nt_reduce` | $A B^{T}$ of row-major $A$ ($M \times K$) and $B$ ($N \times K$). A workgroup computes a $128 \times 128$ tile. When there are few tiles, $K$ is split into parts whose partial products `gemm_nt_reduce` sums in a fixed order; `n_splits` forces shorter sums, for accuracy |
| `GEMMNN(label)` | `gemm_nn.wgsl` | $A B$ of row-major $A$ ($M \times K$) and $B$ ($K \times N$). A subgroup of 64 computes 8 rows, so the values of $A$ are the same for the subgroup and are scalar operands of the FMAs. Only for subgroups of 64 |

`set_arguments(a, b, out, m, n, k)` writes the shape into a uniform and binds the buffers, `encode(encoder)` records the
dispatches. $N$ and $K$ must be multiples of 4.

### 1.6 WGSL includes

- `reductions.wgsl`: `workgroup_sum` and `workgroup_max`, tree reductions through workgroup memory in a fixed order, so
  sums are deterministic. The including kernel declares `wg_size` and calls them from uniform control flow.
- `random.wgsl`: `standard_normal(seed, index)`. The PCG hash of the seed and $\lfloor \mathrm{index}/2 \rfloor$ gives
  two uniforms, and the Box–Muller transform turns them into the normal values of the indices $2j$ and $2j+1$. A value
  depends only on the seed and its index, not on the dispatch, so a kernel can generate the values it needs where it
  uses them.

### 1.7 Timing (`_roofline.py`)

`time_compute_passes(record)` records the commands of `record(encoder)` through an encoder wrapper
(`_TimestampEncoder`) that writes a timestamp at the beginning and end of each compute pass, and returns milliseconds per
pass label. `measure_bandwidth` and `measure_fma_throughput` are a copy kernel and FMA chains. `benchmark_hals.py`,
`tune_hals.py` and `benchmark_segments.py` use them.

---

## 2. Data on the GPU

### 2.1 The corrected movie in int16 tiles

Each row of a frame is cut into tiles of `TILE_WIDTH = 16` pixels, and the frames of each tile are contiguous. Pixel
$(r, c)$ of frame $t$ is value

```math
\big((r\, n_{\mathrm{tiles}} + \lfloor c/16 \rfloor)\, T + t\big)\, 16 + (c \bmod 16)
```

with $n_{\mathrm{tiles}} = \lceil W/16 \rceil$ (`get_tiled_width`). WGSL has no 16-bit integer type, so two int16 values
share a 32-bit word: the first 16 bits are pixel $2i$ and the second 16 bits are pixel $2i+1$. A kernel moves a pixel's
16 bits to the top of a word and shifts them back with an arithmetic shift, which restores the sign, and adds `offset`
(a uint16 movie is stored minus 32768):

```wgsl
let half = select(word & 0xffffu, word >> 16u, (index & 1u) == 1u);
let value = f32(i32(half << 16u) >> 16u) + offset;
```

```text
row r of a frame:     | tile 0: pixels 0-15 | tile 1: pixels 16-31 | ...
the movie:            [tile 0 of row r: frame 0 | frame 1 | ... | frame T-1][tile 1 of row r: frame 0 | ... ]
a tile of a frame:    8 words of 32 bits, 32 bytes: four frames fill a 128 byte cache line
a word:               [ first 16 bits: pixel 2i | second 16 bits: pixel 2i+1 ]
```

`shift_rows` and `apply_pwrigid_shifts` write it (Section 3), and `tile_frames.wgsl` writes the same layout in float32
for a movie that is not corrected on the GPU. `pixel_statistics.wgsl` and `block_products.wgsl` read it (Section 4).
`untile_movie(values, n_frames, width)` turns it back into frames on the host.

### 2.2 `CompressionBuffers`: $U$ in cell tiles, and $V$

`CompressionBuffers(compression)` takes a masknmf results file (read with `load_compression`) or the dict of
`get_compression(pmd_array)`, and uploads:

| Buffer | Content |
|---|---|
| `spatial_compressed`, a `CellTiles` (`cell_col_ptr`, `cell_cols`, `tiles`) | $U$ in cell tiles, from `compute_cell_tiles` |
| `spatial_compressed_local_projector` | masknmf's `u_local_projector`, with the same cells |
| `temporal_compressed` | $V$, [rank, n_frames_padded] |
| `mean_image`, `noise_variance_image` | masknmf's `mean_img` and `var_img` |
| `block_col_ptr`, `col_block`, `block_rects` | the columns of $U$ of each block, the block of each column and the rectangle of each block (`compute_blocks`, `get_column_blocks`) |

`get_cell_structure()` and `get_block_structure()` return host copies of the cell and block structures.

Each column of $U$ is nonzero on one block of $32 \times 32$ pixels, and the blocks overlap by half. A cell is a square
whose side is the gcd of the block starts, the block sizes and the frame size, 16 pixels here, so all pixels of a cell
lie in the same blocks and their rows $u_p$ are nonzero on the same columns. `compute_cell_tiles` stores, for each cell,
its list of columns and, for each of them, the values of the cell's 256 pixels contiguously:

```text
cell c:          columns cell_cols[cell_col_ptr[c] : cell_col_ptr[c + 1]] = k0, k1, ..., k(n-1)
tiles:           ... | U[pixels of c, k0]: 256 values | U[pixels of c, k1]: 256 values | ...
one tile column: the pixels of the cell row-major, a vec4 is 4 horizontally adjacent pixels
```

The kernels that multiply by $U$ use one workgroup per cell: the values that the cell needs from the other operand are
loaded into workgroup memory once, and each invocation computes 4 adjacent pixels with one vec4 load per tile column.

### 2.3 `SignalBuffers`: $A$, $C$, $b$ and the ring term (`_hals.py`)

`SignalBuffers(compression, a, c, b, factorized_ring_term=None, mask_ab=None, frame_batch_size=None)` uploads the
signals of a masknmf state; `SignalBuffers.from_buffers(...)` takes buffers that are already on the GPU.

| Buffer | Content |
|---|---|
| `a_values` | the entries of $A$, sorted by (signal, pixel) |
| `temporal_demixed` | $C$, [n_signals, n_frames_padded] |
| `b` | $b$, [d] |
| `ring_left`, `ring_right`, `ring_right_t` | $q_0$ [rank, $r_4$], $q_1$ [$r_4$, n_frames_padded] and $q_1^{T}$, with $r_4$ the ring rank rounded up to a multiple of 4 |

`compute_signal_structures` builds the index structures that the kernels read, on the host, and they are uploaded too:

| Structure | Content |
|---|---|
| `a_ptr`, `a_pixels` | the entries of $A$, signal-major |
| `pixel_ptr`, `pixel_entries`, `pixel_signals` | the pixel-major view: the entries at each pixel |
| `neighbor_ptr`, `neighbors`, `neighbor_reverse`, `upper_ptr`, `upper_edges` | the overlap graph, signals whose supports share a pixel (`compute_overlap_graph`) |
| `pair_ptr`, `pair_blocks`, `pair_signals`, `pair_value_offsets` | the (signal, block) pairs: the blocks of $U$ that overlap each support |
| `group_ptr`, `group_signals`, `group_overlaps` | masknmf's groups of signals that are updated together (`compute_hals_schedule`): networkx's greedy coloring, largest first, of the overlap graph of `mask_ab`, each color split into groups of at most `frame_batch_size` signals |

The index structures of a `SignalBuffers` do not change. When the supports change (merge, deletion, mask expansion) a new
`SignalBuffers` is created, which shares the buffers that did not change. `index_select(indices)` keeps the given
signals: it copies their entries and traces (`encode_copy`) and builds new structures. `reset_mask()` returns to
masknmf's `mask_ab = a.bool()`, `set_factorized_ring_term` and `set_ring_term_buffers` set the ring term, and `get_a`,
`get_c`, `get_trace`, `get_b` and `get_factorized_ring_term` read the signals back.

---

## 3. Motion correction

masknmf stores the shift of each frame (rigid) or of each patch of each frame (piecewise rigid) and applies the shifts
when the movie is read (`RigidRegistrationArray`, `PiecewiseRigidRegistrationArray`). `MotionCorrection` applies them to
whole frames as masknmf's `__getitem__` does.

### Math

**Rigid.** The frame is placed in a window that is larger by `padding` pixels on each side, the rows and columns beyond
the frame copies of its edge rows and columns, each side rounded up to a length whose prime factors are 2, 3, 5 and 7
(560 for 512 pixels). For the shift $(s_r, s_c)$ of the frame:

```math
\hat{x} = \mathcal{F}(x), \qquad
\hat{y}_{kl} = \hat{x}_{kl}\, e^{-2\pi i f_k s_r}\, e^{-2\pi i f_l s_c}, \qquad
y = \operatorname{Re}\, \mathcal{F}^{-1}(\hat{y})
```

with $f$ the FFT frequencies. The phase ramp is a product of a row term and a column term, so the 2D shift is a 1D shift
of every column followed by a 1D shift of every row.

**Piecewise rigid.** The shift $s(p)$ of pixel $p$ is the bilinear interpolation of the patch shifts at masknmf's
normalized pixel centers, and the frame is sampled at $p - s(p)$ with PyTorch's bicubic `grid_sample`:

```math
y(p) = \sum_{m=-1}^{2} \sum_{n=-1}^{2} \kappa(\delta_r - m)\, \kappa(\delta_c - n)\; x\big(\lfloor p - s(p) \rfloor + (m, n)\big)
```

with $\delta$ the fractional part of $p - s(p)$, $\kappa$ the cubic convolution kernel with $a = -0.75$, and the taps
clamped to the frame.

Both outputs are rounded to int16 (minus `offset`) and stored in tiles, or kept in float32 for the viewer.

### Kernels

| Kernel | One ... per | Computes |
|---|---|---|
| `apply_rigid_shifts.wgsl`, `shift_columns` | workgroup of 128 invocations: two columns of a frame | the two real columns loaded as the real and imaginary parts of one complex column, a Stockham FFT in workgroup memory (radices 4, 2, 3, 5 and 7), the two spectra separated and multiplied by the ramp of $s_r$, two inverse FFTs; the frame's rows of the result into `window_rows`, complex, [frames of the chunk, H, W] |
| `apply_rigid_shifts.wgsl`, `shift_rows` | workgroup of 256: two rows of a frame | the FFT of each row of `window_rows` (the values of the edge columns stand in for the padding), times the ramp of $s_c$; the Hermitian parts of the two rows packed into one spectrum, so one inverse FFT gives the real parts of both; rounded to int16, written in tiles |
| `apply_pwrigid_shifts.wgsl` | invocation: two horizontally adjacent pixels | the bilinear shift and the 16-tap bicubic sample in registers, one 32-bit word of output |

### Python

```python
registration = masknmf.RigidRegistrationArray.from_hdf5(motion_correction_path, raw_movie)
correction = MotionCorrection(registration)          # needs supports_registration(registration)
correction.correct([(movie, first_row, n_rows)])     # all frames into a buffer, int16 in tiles
```

`MotionCorrection(registration)` takes a rigid or piecewise rigid registration array of an int16 or uint16 movie of even
width (`supports_registration`). For rigid shifts it computes masknmf's window of a whole frame, the phase ramps of all
frames (in complex128, with the $1/n$ of each pair of transforms, stored as complex64) and the twiddle factors
(`get_twiddles`); for piecewise rigid shifts it uploads the patch shifts and masknmf's normalized pixel centers.

`correct(outputs, frames=None, chunk_frames=64, float_output=False)` reads 64 raw frames from `registration.input_movie`,
uploads them as 32-bit words with `queue.write_buffer`, records `shift_columns` once and `shift_rows` once per output (or
`apply_pwrigid_shifts` once per output), and submits without waiting, so the next chunk is read and uploaded while the
GPU corrects this one. An output is a buffer and a range of rows: the `Compressor` passes one buffer per group of block
rows (Section 4), `MotionCorrectedFrames` one frame in float32 (Section 7).

```mermaid
flowchart LR
    raw["64 raw frames<br/>registration.input_movie"] -- "queue.write_buffer" --> rb["raw<br/>two int16 per u32"]
    rb --> sc["shift_columns<br/>FFT, ramp of s_r, inverse FFT"]
    sc --> wr["window_rows<br/>complex, chunk x H x W"]
    wr --> sr["shift_rows<br/>FFT, ramp of s_c, inverse FFT,<br/>real part, int16"]
    sr --> out["outputs<br/>int16 tiles, one buffer per group of block rows"]
```

---

## 4. Compression

masknmf's `CompressStrategy` (`pmd_decomposition`) without spatial or temporal averaging, pixel or frame weighting,
denoisers or a detrender.

### Math

**Pixel statistics.** For each pixel $p$, with $x_p(t)$ the corrected movie and $e_p = x_p - \mu_p$:

```math
\mu_p = \frac{1}{T}\sum_t x_p(t), \qquad
\sigma_p^2 = \frac{1}{T}\sum_t e_p(t)^2 - \frac{1}{T-1}\sum_{t \ge 1} e_p(t)\, e_p(t-1)
```

(with masknmf's guards for values close to 0), and the normalized movie is $y_p(t) = (x_p(t) - \mu_p)/\sigma_p$.

**Blocks.** The frame is covered by blocks of $32 \times 32$ pixels that overlap by 16 pixels, 961 for $512 \times 512$
(`get_block_starts`). $Y_b$ is block $b$ of the normalized movie, $1024 \times T$. Each block is decomposed with $k = 20$
components and $k + 5 = 25$ random columns:

1. Sketch: $Z = Y_b \Omega$ with $\Omega$ a $T \times 25$ standard normal matrix, and $Q$ the QR decomposition of $Z$.
2. Projection: $B = Q^{T} Y_b$ ($25 \times T$), and its left singular vectors $u_r$ ($25 \times 20$) from the Gram matrix
   $B B^{T}$.
3. Temporal basis: $P = u_r^{T} B$; masknmf's PCA of $P$ (rows of standard deviation 0 dropped, explained variance cutoff
   1.0) gives the temporal basis $t_b$, the right singular vectors of $P$ minus its row means.
4. Second sketch: $S = Y_b t_b^{T}$ ($1024 \times k_1$), and $U_o$ its left singular vectors of nonzero singular values.
5. Final projection: $P_2 = U_o^{T} Y_b$, and its SVD $P_2 = L \Sigma R^{T}$ from the Gram matrix $P_2 P_2^{T}$. The
   spatial components are $U_o L$ and the temporal components $L^{T} P_2 = \Sigma R^{T}$.
6. Selection: a component is kept if its spatial roughness (the mean absolute difference of neighbouring pixels, as
   masknmf counts them, over the mean absolute value) and its temporal roughness

   ```math
   \rho(v) = \frac{\frac{1}{T-2}\sum_{t} \lvert v(t-1) + v(t+1) - 2v(t) \rvert}{\frac{1}{T}\sum_t \lvert v(t) \rvert}
   ```

   are below the thresholds, up to `max_consecutive_failures` components that are not, and if its spatial and temporal
   standard deviations are above $10^{-6}$.

**Thresholds.** The same decomposition, with one component, of 250 blocks of standard normal noise. The thresholds are the
5th percentiles (`sim_conf`) of their roughness statistics.

**Assembly.** $U$ has, for each block, its kept spatial components weighted by masknmf's block weights (larger at the
center of the block) over the sum of the weights at each pixel; `u_local_projector` has them unweighted; $V$ stacks the
temporal components.

### Kernels

| Kernel | One ... per | Computes |
|---|---|---|
| `pixel_statistics.wgsl` | invocation: a pixel | $\mu_p$ and $\sigma_p$, with blocked sums over the frames |
| `normal.wgsl` | invocation: a value | $\Omega^{T}$ of all blocks of a batch (`random.wgsl`), rows of a larger matrix so that a block's $\Omega$ does not depend on the batch |
| `block_products.wgsl`, `block_sketch` | workgroup: 256 pixels of a block; invocation: a pixel | $Y_b W^{T}$ for all blocks of a batch, in steps of 16 frames; $W$ is the same for the whole workgroup and is read with scalar loads. With `noise` the values of $Y_b$ are generated by `random.wgsl` |
| `block_products.wgsl`, `block_projection` | workgroup: a block and 256 frames; invocation: a frame | $W^{T} Y_b$: the 32 rows of the block, two tiles per row, normalized as they are read |
| `block_products.wgsl`, `noise_projection` | invocation: two frames | $W^{T} Y_b$ of the noise blocks, the values generated in registers |
| `cell_gram.wgsl` | invocation: a $4 \times 4$ block of the output | the Gram matrices $B B^{T}$ and $P_2 P_2^{T}$ of the blocks (`_encode_block_gram` passes the rows of each block as one cell) |
| `row_sums.wgsl` | workgroup: a row | the row sums of $B$, for the means of $P$ |
| `rows_combination.wgsl` | invocation: a vec4 of a row | a sparse (CSR) matrix times rows: $t_b$ from the rows of $B$, and $L^{T} P_2$ |
| `row_roughness.wgsl` | workgroup: a row | the sums for $\rho$ and for the standard deviation of the temporal components |
| `tile_frames.wgsl` | invocation: a value | float32 frames into tiles, for a movie that is not corrected on the GPU |

The QR decomposition of $Z$, the eigendecompositions of the Gram matrices, the SVD of $S$, the roughness statistics and
the selection run on the CPU in float64, those of all blocks of the same shape in one numpy call.

### Python

```python
compressor = Compressor()                          # CompressStrategy's defaults: 32 x 32 blocks, 20 components
pmd = compressor.compress(registration, seed=0)    # a masknmf PMDArray
compression = CompressionBuffers(get_compression(pmd))
```

`Compressor.compress(dataset, seed)`:

1. `_decompose_movie` splits the blocks into groups of consecutive rows of blocks whose rows of all frames fit in one
   storage buffer binding, up to 310 blocks per group for the large movie. For a supported registration array,
   `MotionCorrection.correct` writes the groups in int16; otherwise `_write_tiled_movie` reads float32 frames and tiles
   them. For each group `pixel_statistics` runs, then `_decompose_blocks`.
2. `_get_roughness_statistics` runs `_decompose_blocks` with one component on the 250 noise blocks, `BlockData` with
   `noise=True` and the seeds of `get_seeds`.
3. `_run_stages` runs both as generators of GPU stages: each round records and submits the next stage of each, then
   reads the results of both, so that the CPU work of one overlaps the GPU work of the other.
4. `_select_components` applies the selection, and the components are assembled into $U$, $V$ and `u_local_projector`
   as masknmf assembles them.

`_decompose_blocks(key, data, rank, seed)` is a generator: each `yield` gives the command encoder of a GPU stage and the
buffers to read after it, and receives their contents. `BlockData` holds what the block kernels need for a batch (the
movie binding, the pixel statistics, the block offsets and the 256-pixel chunks of `block_sketch` from
`get_sketch_chunks`, ordered by image row so that workgroups that read the same rows run together), and
`BlockDecomposition` holds the result of a batch. `get_csr` builds the matrices of `rows_combination`, and
`get_spatial_roughness` and `get_temporal_roughness` compute masknmf's statistics.

```mermaid
flowchart TD
    s1["stage 1, GPU<br/>normal: Omega, block_sketch: Z = Y Omega"] --> c1["CPU: QR of Z"]
    c1 --> s2["stage 2, GPU<br/>block_projection: B = Q^T Y, cell_gram: B B^T, row_sums"]
    s2 --> c2["CPU: eigh of B B^T, PCA of P = u_r^T B from its Gram matrix"]
    c2 --> s3["stage 3, GPU<br/>rows_combination: t_b, block_sketch: S = Y t_b^T"]
    s3 --> c3["CPU: SVD of S gives U_o"]
    c3 --> s4["stage 4, GPU<br/>block_projection: P2 = U_o^T Y, cell_gram: P2 P2^T"]
    s4 --> c4["CPU: eigh of P2 P2^T, spatial components U_o L"]
    c4 --> s5["stage 5, GPU<br/>rows_combination: L^T P2, row_roughness"]
    s5 --> c5["CPU: roughness statistics, selection"]
```

---

## 5. Initialization

`Demixer.initialize_signals` is masknmf's superpixel initialization, on the residual of the current signals, or on $UV$
before the first pass.

### Math

**Robust noise term.** $\sigma$ is the 0.1 quantile over the pixels of the standard deviation of $UV$ over up to 5000
randomly chosen frames (the correlation images use it too).

**Local correlation image.** The residual trace of pixel $p$ is

```math
r_p(t) = u_p^{T} \big(V - q_0 q_1\big)_{:,t} - \sum_{s} a_{ps}\, c_s(t)
```

(without the ring term unless `carry_background`). With $m_p$ its lower median over the frames, $\mathrm{MAD}_p$ the lower
median of $\lvert r_p - m_p \rvert$ and $\theta$ = `mad_threshold`, the frames kept are those with
$\lvert r_p(t) - m_p \rvert \ge \theta\, \mathrm{MAD}_p$ (and $r_p(t) > m_p$ or $r_p(t) < m_p$ for the signs `positive`
and `negative`), $K_p$. On them the trace is normalized with the robust noise term:

```math
y_p(t) = \frac{r_p(t) - \bar r_p}{\sqrt{\sum_{t' \in K_p} (r_p(t') - \bar r_p)^2 + T \sigma^2}} \ \text{ for } t \in K_p,
\qquad y_p(t) = 0 \ \text{ otherwise}
```

with $\bar r_p$ the mean of $r_p$ over $K_p$. The image at pixel $p$ is the mean over its 8 neighbours $q$ of
$\sum_t y_p(t)\, y_q(t)$.

**Superpixels.** The peaks of the image are the pixels whose value is the maximum of the $7 \times 7$ window around them
(`min_peak_distance` 3) and above `mad_correlation_threshold` (0.9). Each peak becomes a signal of one pixel with
$a = 1$ and $c = 0$, which one temporal and one spatial HALS update (Sections 6.3 and 6.4) fit, without a ring term.

**Pure superpixels.** In each patch of $100 \times 100$ pixels, successive projection selects among the traces, each
normalized to an L1 norm of 1: the trace with the largest norm after the projection out of the traces already selected,
relative to its own norm, as long as that ratio is above `residual_threshold` (0.3). It needs only the Gram matrix of the
patch's traces.

### Kernels

| Kernel | One ... per | Computes |
|---|---|---|
| `subtract_ring.wgsl` | invocation: a vec4 of frames of 8 rows | $V' = V - q_0 q_1$, for the duration of the call |
| `residual_traces.wgsl` | workgroup: a cell and 32 frames; invocation: two pixels | $r_p$ for the pixels of one row of cells, a band |
| `trace_statistics.wgsl` | workgroup of 1024 invocations: a trace | $m_p$, $\mathrm{MAD}_p$, $\bar r_p$ and the normalizer, by radix select on keys held in registers |
| `neighbor_correlations.wgsl` | workgroup: a cell and a group of frames | $\sum_t y_p y_q$ with the neighbours to the left, above, above left and above right |
| `neighbor_average.wgsl` | invocation: a pixel | the mean over the 8 neighbours |
| `local_peaks.wgsl` | invocation: a pixel | the peaks |
| `a_spmv.wgsl` | invocation: a pixel | $x - A\bar{c}$, masknmf's baseline $b$ of the superpixels |
| `trace_products.wgsl` | workgroup: a signal | the products $c_s \cdot c_j$ of the superpixels of each patch |

and the HALS kernels of Sections 6.3 and 6.4, and those of the robust noise term (Section 6.5).

### Python

```python
demixer = Demixer(compression, compression_results)    # compression_results from load_compression
signals = demixer.initialize_signals()                 # the old signals followed by the pure superpixels
image, superpixels, pure = demixer.get_superpixels()
```

`initialize_signals(mad_threshold=1, mad_correlation_threshold=0.9, min_peak_distance=3, residual_threshold=0.3,
patch_size=(100, 100), sign="unconstrained", carry_background=False)`:

1. `CorrelationImages.set_robust_noise` when there is no noise term yet.
2. `LocalCorrelationImage.compute(noise, mad_threshold, sign, signals)`, when `mad_threshold` or `carry_background`
   changed since the last call: band by band, one row of cells at a time, `residual_traces`, `trace_statistics` and
   `neighbor_correlations` (the last row of a band is copied for the next band), then `neighbor_average`.
3. `_get_superpixels`: `local_peaks`, read back.
4. `_update_superpixels`: `_extend_signals` appends the one-pixel signals, `HALS.set_signals`, `row_sums` and `a_spmv`
   for masknmf's $b$, `HALS.temporal_update` and `HALS.spatial_update`, in one command buffer.
5. `_select_pure_superpixels`: `get_patches` and `get_patch_pairs` on the host, `trace_products` on the pairs, and
   `select_pure_superpixels`, which runs `successive_projection` in float64 for each patch.
6. The result: `_extend_signals` with the pure superpixels and `encode_copy` of their $a$ and $c$, with the ring term of
   the signals if `carry_background`.

```mermaid
flowchart TD
    subgraph band ["LocalCorrelationImage.compute, for each band of 16 rows"]
        rt["residual_traces"] --> ts["trace_statistics"] --> nc["neighbor_correlations"]
    end
    noise["set_robust_noise"] --> rt
    nc --> na["neighbor_average"] --> lp["local_peaks"]
    lp --> hu["one-pixel signals, a_spmv,<br/>HALS temporal_update, spatial_update"]
    hu --> tp["trace_products per patch"] --> spa["successive_projection, host"]
    spa --> out["signals and pure superpixels"]
```

---

## 6. Demixing

### 6.1 A pass

`Demixer.demix(signals, maxiter=25, ...)` is a generator: each `next()` runs one iteration, and after the last one it
computes the outputs of the pass.

```python
iterations = demixer.demix(signals)
for iteration in iterations:        # run_demixer.py calls next() once per rendered frame
    frames.set_signals(demixer.signals)
results = demixer.get_results()     # masknmf DemixingResults
```

At the start of a pass: `CorrelationImages.set_robust_noise`, $b = 0$ (masknmf multiplies its static baseline by 0 in
its loop), a `FluctuatingBaseline` for the downsampling factor and ring radius, `HALS.set_signals`, and
`CorrelationImages.set_uv_norms`. In each iteration: `_update_ring_term` (from `ring_model_start_pt` on),
`_update_signals`, and every `update_frequency` (4) iterations `_update_supports`. Each change of the supports gives new
`SignalBuffers`, which `_set_signals` passes to `HALS` and `FluctuatingBaseline`.

```mermaid
flowchart TD
    start["start of a pass<br/>robust noise, b = 0, set_signals, uv norms"] --> ring
    ring["ring model: FluctuatingBaseline.update<br/>q0, q1"] --> spatial["HALS spatial update, a sums"]
    spatial --> temporal["HALS temporal update, c sums"]
    temporal --> zeros["delete signals whose a or c is 0"]
    zeros --> every{"every 4th iteration"}
    every -- "yes" --> supports["merge test, merge, residual images,<br/>deletion, mask expansion"]
    every -- "no" --> nxt["next iteration"]
    supports --> nxt
    nxt --> ring
    nxt --> last["after the last iteration<br/>residual images, background images,<br/>local correlation image, multiunit factorization"]
```

### 6.2 Ring model of the background (`FluctuatingBaseline`, `_background.py`)

masknmf's `fluctuating_baseline_update`, in every iteration.

**Math.** With $\mathrm{ds}$ the average over bins of $20 \times 20$ pixels and $M = \mathrm{ds}(UV) - \mathrm{ds}(A)\, C$
($625 \times T$ for $512 \times 512$ pixels; $b = 0$):

1. Randomized SVD of $M$ with $r + 5$ columns: $Y = M \Omega$, $Q$ the QR decomposition of $Y$, and from the Gram matrix of
   $Q^{T} M$ its right singular vectors $v_{\mathrm{bkgd}}$, $(r+5) \times T$.
2. $L = (UV - AC)\, v_{\mathrm{bkgd}}^{T} = U (V v_{\mathrm{bkgd}}^{T}) - A (C v_{\mathrm{bkgd}}^{T})$, and from its
   Gram matrix its right singular vectors $W$. With $B$ the first $r$ columns of $W$, $q_1 = B^{T} v_{\mathrm{bkgd}}$.
3. $Z = U_{\mathrm{proj}}^{T} L B$, the projection onto the spatial basis with `u_local_projector`, and $X = U Z$.
4. Ring model: $(\mathcal{R}X)_p$ is the sum of $X$ over the pixels at distance $10 \pm 0.5$ from $p + (1, 1)$ (masknmf's
   kernel centering moves the ring by one pixel). With the weight of each pixel
   $w_p = \sum_j (\mathcal{R}X)_{pj} X_{pj} / \sum_j (\mathcal{R}X)_{pj}^2$, $q_0 = U_{\mathrm{proj}}^{T}\, \mathrm{diag}(w)\, \mathcal{R}X$.

The background movie is $U q_0 q_1$. When the rank is unknown (at the start of a pass whose signals have no ring term,
and after each support update with `min_brightness`), step 1 first runs with 305 columns, and $r$ is the number of singular values that explain 99% of the
energy. $U$ and $V$ do not change while demixing, so $\mathrm{ds}(U)V$ is computed once in
`FluctuatingBaseline.__init__`, and $Y$, $Q^{T}M$ and $v_{\mathrm{bkgd}}$ are products with this $625 \times T$ matrix.

| Kernel | Computes |
|---|---|
| `rows_combination.wgsl` | $\mathrm{ds}(U)V$ once, and $M = \mathrm{ds}(U)V - \mathrm{ds}(A)C$ in each update |
| `a_downsample.wgsl` | $\mathrm{ds}(A)$, one value per (bin, signal) pair |
| `transpose.wgsl` | $M^{T}$ |
| `normal.wgsl` | $\Omega^{T}$ |
| `gemm_nt.wgsl` | $Y$, $Q^{T}M$, $v_{\mathrm{bkgd}}$, $V v_{\mathrm{bkgd}}^{T}$, $C v_{\mathrm{bkgd}}^{T}$, the Gram matrices, $Z$, $q_1$ and $q_1^{T}$ |
| `cell_spmm.wgsl` | $(U\phi - A\psi)^{T}$ with $U$ in cell tiles (workgroup: a cell and 8 columns): $L^{T}$, and $X^{T}$ |
| `cell_spmm_t.wgsl`, `col_reduce.wgsl` | $U_{\mathrm{proj}}^{T} x$: partial sums per tile column (workgroup: a cell and 32 columns), added per column of $U$ |
| `ring.wgsl` | $\mathcal{R}X$ and the weights $w_p$ (workgroup: a $16 \times 16$ tile of pixels and its halo in workgroup memory) |

The QR decomposition of $Y$ and the eigendecompositions of the $(r+5) \times (r+5)$ Gram matrices run on the CPU in
float64.

**Python.** `FluctuatingBaseline(compression, u, downsampling_factor=20, ring_radius=10, background_sketch=300)`.
`set_signals(signals)` builds the (bin, signal) pairs of $\mathrm{ds}(A)$ (`downsample_bins`), `update(background_rank,
seed)` writes $q_0$, $q_1$ and $q_1^{T}$ into the ring term buffers of the signals (`set_ring_term_buffers`) and returns
the rank, and `_svd` is steps 1 and 2. `ring_taps(radius)` gives the offsets of the ring's pixels.
`Demixer._update_ring_term` calls `update`, and `HALS.set_signals` when the padded rank changed.

### 6.3 HALS spatial update

masknmf's `spatial_update_hals`. For each signal $i$, on the pixels $p$ of its support:

```math
a_{pi} \leftarrow \max\Big(0,\ a_{pi} + (U \mathrm{diff}_i)_p - \sum_j a_{pj} \frac{c_j \cdot c_i}{\lVert c_i \rVert^2}
- b_p \frac{\sum_t c_i(t)}{\lVert c_i \rVert^2}\Big),
\qquad \mathrm{diff}_i = \frac{V c_i - q_0 (q_1 c_i)}{\lVert c_i \rVert^2}
```

The signals of a group are updated together from the values of $A$ before the group, and the groups run in order.
$\mathrm{diff}_i$ is needed only on the columns of $U$ of the blocks that overlap the support of $i$, so
`spatial_hals_diff` computes only those dot products, a sampled dense-dense product (SDDMM).

| Kernel | One ... per | Computes |
|---|---|---|
| `temporal_gram.wgsl` | workgroup: a signal | $\sum_t c_i(t)$, $c_i \cdot c_i$, and $c_i \cdot c_j$ for the signals $j$ that overlap $i$ |
| `gemm_nt.wgsl` | | $C q_1^{T}$ |
| `spatial_hals_diff.wgsl` | workgroup: a superblock of $2 \times 2$ blocks and up to 32 of its signals | $\mathrm{diff}_i$ on the rows of $V$ of the blocks: chunks of frames of the rows of $V$ and $C$ in workgroup memory, a $4 \times 4$ register tile of dot products per invocation |
| `spatial_hals.wgsl` | workgroup: a signal of the group | the update of $a_i$ on its support: $(U \mathrm{diff}_i)_p$ from the cell tiles, the sum over $j$ from the pixel-major view |

### 6.4 HALS temporal update

masknmf's `temporal_update_hals`:

```math
c_i \leftarrow \max\Big(0,\ c_i + \frac{a_i^{T} U V - (a_i^{T} U q_0)\, q_1 - a_i^{T} b - \sum_j (a_i \cdot a_j)\, c_j}{\lVert a_i \rVert^2}\Big)
```

The sum is over $i$ and the signals that overlap it. $w_i = a_i^{T} U$ is nonzero only on the columns of the blocks that
overlap $a_i$, and $w_i V$ is computed as partial rows, one per signal and superblock of $4 \times 4$ blocks
(`compute_block_superblocks`), which `temporal_hals` adds.

| Kernel | One ... per | Computes |
|---|---|---|
| `temporal_hals_projection.wgsl` | workgroup: a signal | $w_i = a_i^{T}U$ into the weights of the work items, $w_i q_0$, $a_i \cdot b$, $\lVert a_i \rVert^2$ and $a_i \cdot a_j$ |
| `gemm_nn.wgsl` (subgroups of 64) or `gemm_nt.wgsl` | | the ring term $(w q_0)\, q_1$ |
| `temporal_hals_partials.wgsl` | workgroup: a work item (a superblock and up to 16 of its signals) and 128 vec4s of frames | the partial rows $\sum_k w_{ik} V_{kt}$ over the superblock's columns, with dense weights that are zero where a signal does not overlap a block |
| `temporal_hals.wgsl`, `temporal_hals` | workgroup: a signal of the group and 64 vec4s of frames | the sum of its partial rows, minus the ring term and $a_i \cdot b$, and the update of $c_i$ |
| `temporal_hals.wgsl`, `temporal_hals_copy` | | for a group whose signals overlap in $A$: the new rows copied from `c_group` into $C$ after the group |

### HALS in Python

```python
hals = HALS(compression, signals)                 # pipelines, buffers and index structures
encoder = device.create_command_encoder()
hals.spatial_update(encoder)                      # records; without an encoder it submits itself
hals.temporal_update(c_nonneg=True, command_encoder=encoder)
device.queue.submit([encoder.finish()])
```

`HALS.set_signals(signals)` builds the structures of the partial rows (`compute_superblock_structures`) and the work
items of `spatial_hals_diff` (`compute_diff_structures`), binds every buffer, and writes the groups as a uniform with one
row per group: its first signal, its number of signals, and whether they overlap. The pipelines are recreated only when a
workgroup array has to grow past a power of two. `HALS.default_tuning` holds the constants tuned for the Radeon 780M.

`Demixer._update_signals` records the spatial update with the sums of $A$ (`a_spmm_t` with a vector of ones) and submits
it, records the temporal update with the sums of $C$ (`row_sums`) while the GPU runs the spatial update, and deletes
signals whose $a$ or $c$ sums to 0 (`SignalBuffers.index_select`).

```mermaid
flowchart LR
    subgraph spatial_update ["HALS.spatial_update"]
        tg["temporal_gram"] --> rc["gemm_nt: C q1^T"] --> df["spatial_hals_diff"] --> sh["spatial_hals<br/>one dispatch per group"]
    end
    subgraph temporal_update ["HALS.temporal_update"]
        pr["temporal_hals_projection"] --> rt["gemm_nn: (w q0) q1"] --> pa["temporal_hals_partials"] --> th["temporal_hals<br/>one dispatch per group"]
    end
    sh --> pr
```

### 6.5 Support updates (`CorrelationImages`, `SignalMerger`)

Every 4 iterations `Demixer._update_supports` runs masknmf's `merge_signals` and `support_update_routine`:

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

**Standard correlation images.** The image of signal $i$ is the correlation of each pixel's trace in $UV$ with $c_i$:

```math
\rho_i(p) = \frac{u_p^{T} V \tilde{c}_i - m_p \sum_t \tilde{c}_i(t)}{n_p}, \qquad
\tilde{c}_i = \frac{c_i - \bar{c}_i}{\lVert c_i - \bar{c}_i \rVert}, \qquad
m_p = \frac{u_p^{T} V \mathbf{1}}{T}, \qquad
n_p = \sqrt{u_p^{T} V V^{T} u_p - 2 m_p\, u_p^{T} V \mathbf{1} + T m_p^2 + T \sigma^2}
```

$u_p$ is nonzero only on the columns of its cell, so $u_p^{T} V V^{T} u_p$ is a quadratic form with the Gram matrix of
the rows of $V$ of those columns. `cell_gram` computes these Gram matrices once per dataset (in
`CorrelationImages.__init__`), and `cell_quadratic_form` evaluates the forms for every pixel. `set_robust_noise` gives
$\sigma$, $m_p$ and $n_p$; `set_uv_norms` gives the norms of the rows of $U(V - q_0 q_1)$ for the residual images, from
the same Gram matrices with the ring corrections.

**Merge test.** The candidates are the pairs of signals whose supports, dilated by an $11 \times 11$ box, overlap. With
$S_i$ the pixels of the whole frame where $\rho_i(p) > 0.8$, signals $i$ and $j$ merge if
$\lvert S_i \cap S_j \rvert / \lvert S_i \rvert > 0.4$ and $\lvert S_i \cap S_j \rvert / \lvert S_j \rvert > 0.4$.
`standard_image_bitmasks` stores $S_i$ as one bit per pixel, and `bitmask_overlaps` counts $\lvert S_i \cap S_j \rvert$
with `countOneBits` of the AND of the two masks:

```text
bits of signal i:    cell 0: words 0-7 | cell 1: words 0-7 | ...
word w of a cell:    bit b is pixel 32 w + b of the cell, row-major: two rows of 16 pixels
overlap of i and j:  sum over the words of countOneBits(bits_i[w] & bits_j[w])
area of i:           sum over the words of countOneBits(bits_i[w])
```

**Merge.** The connected components of the pairs. Each component is replaced by masknmf's rank-1 nonnegative fit
$s t^{T}$ of $\sum_j a_j c_j^{T}$ over the union of its members' pixels, starting from $s$ the mean of the $a_j$, with 5
alternating updates on the pixels where the initial $s > 0$:

```math
t = \max\Big(0,\ \frac{\sum_j (a_j \cdot s)\, c_j}{\lVert s \rVert^2}\Big), \qquad
s = \max\Big(0,\ \frac{\sum_j a_j\, (c_j \cdot t)}{\lVert t \rVert^2}\Big)
```

**Residual correlation images.** With $V' = V - q_0 q_1$, $R_p$ the trace of pixel $p$ in the residual $UV' - AC$ and
$\bar R_p$ its mean, the image of signal $i$ on its support is

```math
\rho^{\mathrm{res}}_i(p) = \frac{\big\langle R_p - \bar R_p + \sum_{j \in G_{ip}} a_{pj}(c_j - \bar c_j),\ \tilde{c}_i \big\rangle}
{\sqrt{\lVert R_p - \bar R_p + a_{pi}(c_i - \bar c_i) \rVert^2 + T\sigma^2}}
```

with $G_{ip}$ the signals of $i$'s group that have an entry at $p$ (masknmf adds the group's part to the numerator and only
$i$'s to the denominator). Off the support the sum and $a_{pi}$ are 0. The kernels expand both norms over $U$, $V'$ and
the traces: they need $W' = V'\tilde{C}^{T}$, the norms of the rows of $UV'$ (`set_uv_norms`) and the products
$c_s \cdot \tilde{c}_i$ of overlapping signals. $W = V\tilde{C}^{T}$ of the merge test is reused for the signals that did
not change.

**Deletion.** Signal $i$ is kept if the maximum of its residual image on its support is above `deletion_threshold` (0.2)
and its brightness $\max \lvert a_i \rvert \max \lvert c_i \rvert$ is at least `min_brightness`, which rises linearly
from 0 to 1 over the pass.

**Mask expansion.** The new mask of signal $i$ is the pixels of its support, dilated by an $11 \times 11$ box, where its
residual image is above `support_threshold` (0.9) times its maximum on the support. $A$ keeps its values and gets zeros
at the new pixels.

| Kernel | One ... per | Computes |
|---|---|---|
| `cell_gram.wgsl` | invocation: a $4 \times 4$ block of a cell's matrix | per cell $P_c Q_c^{T}$: the Gram matrices of $V$ once, those of the sampled frames, the ring corrections of the norms, the background images |
| `cell_quadratic_form.wgsl` | workgroup: a cell; invocation: 4 pixels | $u_p^{T} M_c u_p$ and $u_p^{T} s$, then $m_p$ and $n_p$, the noise std of each pixel, or the norms |
| `gather_columns.wgsl` | invocation: a value | the columns of $V$ of the sampled frames |
| `standardize.wgsl` | workgroup: a signal | $\tilde{c}_i$, and the mean, norm and sums of $c_i$ and $\max \lvert c_i \rvert$ |
| `gemm_nt.wgsl` | | $W = V\tilde{C}^{T}$ (with 8 splits of the frames), $V q_1^{T}$, $q_1 q_1^{T}$, $q_0 (q_1 \tilde{C}^{T})$ |
| `standard_image_bitmasks.wgsl` | workgroup: a cell and 64 signals | the bits of $\rho_i(p) > 0.8$, combined with `atomicOr` in workgroup memory |
| `bitmask_overlaps.wgsl` | workgroup: a pair | the overlap of a pair, or the area for a pair $(i, i)$ |
| `rank_1_nmf_fit.wgsl` | workgroup: a component | the rank-1 fit of the merged signals |
| `assemble_columns.wgsl` | invocation: a value | $W$ from the columns of the previous $W$ of the preserved signals and those of the new signals |
| `axpy.wgsl` | invocation: a value | $W' = W - q_0 q_1 \tilde{C}^{T}$ and $V'\mathbf{1}$ |
| `trace_products.wgsl` | workgroup: a signal | $c_s \cdot \tilde{c}_i$ on the overlap graph, or on the dilated graph for the mask expansion |
| `residual_pixels.wgsl` | workgroup: a cell; invocation: a pixel | $\bar R_p$, the normalizer, and $u_p^{T} W'_i$ for each entry of $A$ |
| `residual_support_values.wgsl` | workgroup: a signal | the values on the support, their maximum and the brightness |
| `residual_image_values.wgsl` | workgroup: a signal | the values at the pixels of the dilated support |
| `scatter.wgsl` | invocation: a value | the old values of $A$ into the expanded entries |

**Python.** `CorrelationImages(compression)`: `set_robust_noise(frames, frame_batch_size)`, `set_uv_norms(signals)`,
`get_merge_pairs(signals, merge_threshold, overlap_threshold)`, `get_merge_candidates()`, `update_residual(signals,
preserved)`, `get_signals_to_keep(deletion_threshold, min_brightness)`, `expand_masks(support_threshold,
frame_batch_size)`, `set_background_images(signals)`, and the getters of the images and normalizers. The host side:
`sample_noise_frames`, `dilate_supports`, `get_candidate_pairs` and `compute_dilated_overlap_graph`.
`SignalMerger(compression, frame_batch_size).merge(signals, pairs)` returns the new signals and the old indices of the
preserved ones; the components come from networkx.

```mermaid
flowchart TD
    st["standardize: c~"] --> w["gemm_nt: W = V c~^T"] --> bm["standard_image_bitmasks"]
    bm --> cand["host: candidate pairs from the dilated supports"] --> ov["bitmask_overlaps"] --> mp["host: the pairs to merge"]
    mp --> mg["SignalMerger.merge: rank_1_nmf_fit"]
    mg --> ur["update_residual: assemble_columns, W' = W - q0 q1 c~^T,<br/>trace_products, residual_pixels, residual_support_values"]
    ur --> keep["get_signals_to_keep, index_select"]
    keep --> ex["expand_masks: trace_products, residual_image_values, scatter"]
    ex --> new["new SignalBuffers, HALS.set_signals"]
```

### 6.6 End of a pass

After the last iteration `demix` computes masknmf's outputs:

| Call | Computes |
|---|---|
| `CorrelationImages.update_residual(signals, [])` | the residual correlation images, with $W$ of the final traces |
| `CorrelationImages.set_background_images(signals)` | the mean and normalizer of the background movie $U q_0 q_1$ at each pixel: per cell $q_0 (q_0 H)^{T}$ with $H = q_1 q_1^{T}$ (`cell_gram`, `cell_quadratic_form`) |
| `LocalCorrelationImage.compute(noise, 1, sign, signals)` | the global residual correlation image |
| `FluctuatingBaseline.get_multiunit_factorization(seed)` | masknmf's multiunit factorization: a randomized SVD of the residual $UV - AC - Uq_0q_1$ with 205 columns, truncated to the singular values that explain 99% of the energy of the first 200; the kernels of Section 6.2 and `a_spmm_t.wgsl` |

`Demixer.get_results()` calls `get_demixing_results` (`_results.py`), which reads everything back and builds masknmf's
`DemixingResults`.

---

## 7. Viewers and scripts

| Class | Kernels | Shows |
|---|---|---|
| `DemixingFrames(compression)` (`_viewer.py`) | `ring_frame.wgsl`: $x = q_0 q_1[:, t]$; `demixing_frames.wgsl`: one workgroup per cell | three textures: $UV[:, t]$, $Ac[:, t]$ and the residual $UV[:, t] - Ux - Ac[:, t] - b$; `set_signals(signals)` and the frame index `t` |
| `MotionCorrectedFrames(registration)` (`_viewer.py`) | `MotionCorrection.correct` of one frame in float32, `frame_texture.wgsl` | the motion corrected frame `t` |
| `UVImage(compression)` (`_compression.py`) | `uv_frame.wgsl` | $UV[:, t]$ rescaled with `var_img` and `mean_img` |
| `SpMVImage` (`_spmv.py`) | `spmv_csr_scalar.wgsl`, `spmv_csr_vector.wgsl` | the starting point: $Ac[:, t]$ with $A$ in CSR |

Each writes its frame into the texture of a fastplotlib `TextureArray` created with `cpu_buffer=False` and shows it with
an `ImageGraphic`.

| Script | Does |
|---|---|
| `run_compression.py` | the motion corrected movie (`MotionCorrectedFrames`) and, after "compress", the compressed movie (`Compressor`, `DemixingFrames`) |
| `run_demixer.py` | "initialize signals" (`Demixer.initialize_signals`), "demix signals" (one iteration of `Demixer.demix` per rendered frame), the PMD, AC and residual frames and the trace of the selected signal |
| `sanity_check_*.py` | each step against masknmf's own functions on the same inputs |
| `benchmark_*.py`, `tune_hals.py` | timings |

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
| `axpy` | | `GPUComputation._encode_axpy` | 6.5, 6.6 |
| `bitmask_overlaps` | | `CorrelationImages.get_merge_pairs` | 6.5 |
| `block_products` | `block_sketch`, `block_projection`, `noise_projection` | `Compressor._encode_block_products` | 4 |
| `cell_gram` | | `Compressor._encode_block_gram`, `CorrelationImages._encode_cell_gram` | 4, 6.5 |
| `cell_quadratic_form` | | `CorrelationImages._encode_quadratic_form` | 6.5 |
| `cell_spmm` | | `FluctuatingBaseline._encode_cell_spmm` | 6.2 |
| `cell_spmm_t`, `col_reduce` | | `FluctuatingBaseline._encode_projection` | 6.2 |
| `demixing_frames`, `ring_frame` | | `DemixingFrames` | 7 |
| `frame_texture` | | `MotionCorrectedFrames` | 7 |
| `gather_columns` | | `CorrelationImages.set_robust_noise`, `set_background_images` | 6.5, 6.6 |
| `gemm_nn` | | `GEMMNN`, the ring term of `HALS` | 1.5, 6.4 |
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
| `reductions`, `random` | included by other kernels | `load_shader(..., reductions=True)`, `random=True` | 1.6 |
| `spmv_csr_scalar`, `spmv_csr_vector` | `spmv_csr` | `SpMVImage`, the starting point | 1.1 |
| `matvec_coalesced` | `main` | `benchmark_matvec.py`, the starting point | 1.1 |
| `matvec` | `main` | not loaded by any script, the starting point | 1.1 |
| `signal_trace` | | not used: the trace of a signal is read with `SignalBuffers.get_trace` | |
| `temporal_hals_cumulator` | | not used: replaced by the partial rows of superblocks | |
