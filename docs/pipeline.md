# How the WGSL masknmf pipeline runs

This document describes how the code in `project/` runs masknmf's motion correction, compression, initialization and
demixing on the GPU, and masknmf's one-photon pipeline, which combines them (Section 7). For each step it gives the
math, the WGSL kernels that compute it, and the Python classes that set up and run those kernels. Section 1 describes
the small framework that all classes use to run kernels: the parts I started with, and the parts I added during the
project. The diagrams are Mermaid and the math is LaTeX, which GitHub renders. This diagram shows the steps, the
buffers that connect them, and the sections that describe them:

```mermaid
flowchart TD
    raw[("raw movie: int16 frames")] --> mc["MotionCorrection (3)"]
    mc --> tiles[("motion corrected movie in tiles of 16 pixels (2.1)")]
    tiles --> comp["Compressor (4)"]
    comp --> pmd("U, V: masknmf CompressionArray on the CPU")
    pmd --> cb[("CompressionBuffers (2.2)<br/>U per 16 x 16 cell, V: r x T")]
    cb --> filt["CompressionFilters (4)"]
    filt --> cbf[("filtered CompressionBuffers<br/>the same U, a new V")]
    cb --> init["Demixer.initialize_signals (5)"]
    cbf --> init
    init --> sig[("SignalBuffers (2.3)<br/>A, C: k x T, b<br/>ring term q0: r x r_q, q1: r_q x T")]
    sig --> demix["Demixer.demix (6)<br/>ring model, HALS, support updates"]
    demix --> sig
    demix --> res("Demixer.get_results: masknmf DemixingResults")
    cb --> view["DemixingFrames (8): frames into textures"]
    sig --> view
```

1. [Running kernels](#1-running-kernels)
2. [Data on the GPU](#2-data-on-the-gpu)
3. [Motion correction](#3-motion-correction)
4. [Compression](#4-compression)
5. [Initialization](#5-initialization)
6. [Demixing](#6-demixing)
7. [The 1p pipeline](#7-the-1p-pipeline)
8. [Viewers and scripts](#8-viewers-and-scripts)
9. [Kernel index](#9-kernel-index)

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
matrices of the compression and the demixing. Every other symbol is defined where it is used and holds only in that
section. The same letter can mean different things in different sections, such as $X$ in Sections 2.4, 4 and 6.2, and
each section defines it again. In the code, rows over the frames are padded to `n_frames_padded`, a multiple of 4, so
that kernels can read them as vec4s.

## Reading the diagrams

A kernel runs as a dispatch, a grid of workgroups. A workgroup is a group of invocations that run at the same time and
share workgroup memory, a small memory that is much faster than the memory of the GPU. An invocation is one thread of
the kernel. The Radeon 780M runs the invocations of a workgroup in subgroups of 64, and the invocations of a subgroup
execute the same instruction together. In CUDA terms, an invocation is a thread, a subgroup is a warp, a workgroup is a
block, and workgroup memory is shared memory. Memory without an adjective is the memory of the GPU: it holds the
buffers, and every invocation can read and write it.

The invocations of a workgroup are numbered from 0, and invocation `lid` is the invocation with number `lid`
(`local_invocation_index` in WGSL). The workgroups of a dispatch are numbered along the x, y and z axes of its grid. The
text names a workgroup by its numbers, with letters that say what they count: workgroup (x, c) of `cell_spmm` in Section
2.4 is number x along the x axis and number c along the y axis, where c is a cell. The text of each kernel defines its
letters, and they hold only for that kernel.

The flowcharts show the order of the kernels and the buffers that connect them. A rectangle is a kernel or a method that
records kernels, a cylinder is a buffer, and a rounded box is work on the CPU:

```mermaid
flowchart LR
    v[("a buffer")] --> k["a kernel"] --> o[("a buffer that the kernel writes")] --> c("work on the CPU")
```

The block diagrams show where data is. A box is a part of a buffer or of workgroup memory, and its label says what the
part holds. The boxes of a row follow each other in memory, and the last box of a row is followed by the first box of
the next row, unless the diagram says otherwise. In the diagrams of a kernel, the colors say who reads or writes a box:

```mermaid
block-beta
  columns 4
  m["in memory"] wg["one workgroup"] inv["one invocation of that workgroup"] wm["in workgroup memory"]
  classDef wgc fill:#4c78a8,color:#fff
  classDef invc fill:#f58518,color:#fff
  classDef wmc fill:#54a24b,color:#fff
  class wg wgc
  class inv invc
  class wm wmc
```

The orange boxes of an invocation are part of the boxes of its workgroup, which are blue where no single invocation is
shown. A diagram shows one workgroup and one of its invocations, and the other workgroups and invocations do the same on
the other boxes.

---

## 1. Running kernels

### 1.1 The starting point

The project started from the code of my previous report. `project/_spmv.py` contained `ComputeShader`, a class I adapted
from pygfx, the helper `create_storage_buffer`, the dataclass `MatrixCSR` and the viewer `SpMVImage`. The kernels were
`spmv_csr_scalar.wgsl`, `spmv_csr_vector.wgsl`, `matvec.wgsl` and `matvec_coalesced.wgsl`.

`ComputeShader` wraps one entry point of a WGSL module. `set_constant` sets an override constant, `set_resource` binds a
buffer or a texture, and `set_uniform` writes a small uniform buffer. `dispatch(nx, ny, nz)` creates the shader module,
the compute pipeline and the bind group if they do not exist yet, records one compute pass into a new command encoder,
and submits it. A compute pass is WebGPU's unit of recorded compute work: `begin_compute_pass` opens it on a command
encoder, the pipeline, the bind group and the dispatch are set in it, and `end` closes it. The pipeline is created again
only when a constant changes, and the bind group only when a resource changes. With `report_time=True`, `dispatch` waits
for the GPU and returns the time in milliseconds.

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
(Section 8).

### 1.2 What I added to `ComputeShader`

I added three things to `ComputeShader` during the project.

`encode(encoder, nx, ny, nz, uniform_entry=0)` records the dispatch as one compute pass into a command encoder that the
caller creates, and `dispatch` now calls `encode` and submits. With it, a whole HALS iteration, a stage of the
compression or the correction of 64 frames of the movie (Section 3) is recorded into one command encoder and submitted
once.

`set_uniform` also takes a 2D array, with one row of parameters per dispatch. HALS needs this because masknmf updates
the signals in groups. Signals whose footprints do not overlap can be updated at the same time, so masknmf colors the
graph of overlapping signals and updates the signals of one color at a time, each group from the values that the groups
before it wrote. masknmf calls these groups blocks; the code calls them groups, because blocks are the $32 \times 32$
pixel blocks of $\mathbf{U}$ (Section 2.2). `HALS.temporal_update` records one dispatch of `temporal_hals.wgsl` per
group, and each dispatch needs its own parameters: where the group starts in the list of signals and how many signals it
has. The local correlation image likewise records one dispatch per band of 16 rows of pixels, and each needs the index
of its band.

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
storage buffers per shader stage and workgroup size, since `trace_statistics.wgsl` uses up to 1024 invocations. It also
enables the subgroups feature when the adapter has it, which wgpu-native calls `subgroup`.

### 1.4 `GPUComputation`

`GPUComputation` in `_hals.py` is the base class of every class that runs several kernels: `MotionCorrection`,
`Compressor`, `CompressionFilters`, `SplineDetrender`, `FluctuatingBaseline`, `CorrelationImages`, `SignalMerger`,
`LocalCorrelationImage` and `Demixer`. It keeps the shaders, GEMMs and scratch buffers of a computation by name, and
creates each of them the first time it is used.

| Method | What it does |
|---|---|
| `_shader(name, key=None, reductions=False, random=False)` | Returns the `ComputeShader` of the kernel `name.wgsl` for `key`. Two uses of one kernel with different constants get different keys, so that each keeps its own pipeline. |
| `_gemm(name, target_workgroups=512, n_splits=None, accumulate_splits=False)` | Returns the `GEMM` of `name`. |
| `_gram(name, n_rows)` | Returns the `Gram` of `name` for `n_rows` rows, one per number of rows, because the rows are override constants of its kernel. |
| `_buffer(name, nbytes)` | Returns the scratch buffer of `name`, made larger with `check_buffer_size` when needed. |
| `_encode_x_sub_y`, `_encode_transpose`, `_encode_row_sums` | Record the small kernels that several steps use: `x_sub_y.wgsl`, `transpose.wgsl` and `row_sums.wgsl`. |
| `_new_encoder()`, `_submit(encoder)` | Create a command encoder and submit it. `TimedFluctuatingBaseline` in `benchmark_background.py` overrides them to time each compute pass. |

Every computation is written in the same way. This is the merge test, shortened from
`CorrelationImages._encode_standardize` and `CorrelationImages.get_merge_pairs`:

```python
encoder = self._new_encoder()
shader = self._shader("standardize", reductions=True)
set_constants_and_resources(
    shader,
    {"n_frames": comp.n_frames, "n4": comp.n_frames_padded // 4},  # a new pipeline only when they change
    {0: signals.buffers["temporal_demixed"], 1: c_tilde, 2: stats, 3: max_abs},
)
shader.encode(encoder, n)                                         # one workgroup per signal
g = self._gemm("w", n_splits=8, accumulate_splits=True)
g.set_arguments(comp.temporal_compressed, c_tilde, w, comp.rank, n4, comp.n_frames_padded)
g.encode(encoder)                                                 # gemm_nt, one dispatch per split (1.5)
...                                                               # standard_image_bitmasks
self._submit(encoder)                                             # the GPU starts, the CPU goes on
...                                                               # bitmask_overlaps in a second encoder
counts = read_buffer(overlap_counts, np.uint32, (n_pairs,))       # waits for the GPU
```

### 1.5 GEMMs

Three classes in `_hals.py` compute dense matrix products of row-major buffers. `set_arguments` binds the buffers and
sets the shapes, and `encode(encoder)` records the dispatches.

**`GEMM`** computes `out = a @ b.T` for `a` of shape [m, k] and `b` of shape [n, k] with `gemm_nt.wgsl`. In this
section m, n and k are the sizes of a product, the arguments of `set_arguments`: k is the length of its sums, not the
number of signals. `GEMM(label, target_workgroups=512, n_splits=None, accumulate_splits=False)` creates it, and
`set_arguments(a, b, out, m, n, k)` writes the shapes into a uniform buffer, `n` and `k` multiples of 4. A workgroup has
256 invocations and computes a submatrix of 128 × 128 values of `out` from 128 rows of `a` and 128 rows of `b`. In this
diagram, the workgroup of the blue submatrix reads the blue rows:

```mermaid
block-beta
  columns 3
  block:ga
    columns 1
    ah["a, m x k"]
    a0["rows 0 to 127"]
    a1["rows 128 to 255"]
    a2["..."]
  end
  block:gb
    columns 1
    bh["b, n x k"]
    b0["rows 0 to 127"]
    b1["rows 128 to 255"]
    b2["..."]
  end
  block:gout
    columns 3
    oh["out, m x n"]:3
    o00["rows 0 to 127, cols 0 to 127"] o01["rows 0 to 127, cols 128 to 255"] o02["..."]
    o10["rows 128 to 255, cols 0 to 127"] o11["rows 128 to 255, cols 128 to 255"] o12["..."]
    o20["..."] o21["..."] o22["..."]
  end
  classDef wgc fill:#4c78a8,color:#fff
  class a1,b0,o10 wgc
```

The workgroup reads its rows of `a` and `b` in chunks of 32 columns, which it stores transposed in workgroup memory. A
row of `a_tile` holds one column of the chunk for the workgroup's 128 rows of `a`, 4 rows per vec4, and one vec4 of
padding against bank conflicts when the invocations store the chunk. `b_tile` holds the rows of `b` in the same way:

```mermaid
block-beta
  columns 7
  k0a["column 0: rows 0 to 3"] k0b["rows 4 to 7"] k0c["..."] k0d["rows 64 to 67"] k0e["..."] k0f["rows 124 to 127"] k0g["padding"]
  k1a["column 1: rows 0 to 3"] k1b["rows 4 to 7"] k1c["..."] k1d["rows 64 to 67"] k1e["..."] k1f["rows 124 to 127"] k1g["padding"]
  kna["..."] knb["..."] knc["..."] knd["..."] kne["..."] knf["..."] kng["..."]
  k31a["column 31: rows 0 to 3"] k31b["rows 4 to 7"] k31c["..."] k31d["rows 64 to 67"] k31e["..."] k31f["rows 124 to 127"] k31g["padding"]
  classDef wmc fill:#54a24b,color:#fff
  classDef invc fill:#f58518,color:#fff
  class k0b,k0c,k0e,k0f,k0g,k1b,k1c,k1e,k1f,k1g,kna,knb,knc,knd,kne,knf,kng,k31b,k31c,k31e,k31f,k31g wmc
  class k0a,k0d,k1a,k1d,k31a,k31d invc
```

Each invocation computes 8 rows and 8 columns of the submatrix, 64 values that stay in registers. Invocation number
`lid` has `tx = lid % 16` and `ty = lid / 16`, and computes these values of the submatrix, its rows counted from 0:

```mermaid
block-beta
  columns 3
  space c0["cols 4 tx to 4 tx + 3"] c1["cols 64 + 4 tx to 64 + 4 tx + 3"]
  r0["rows 4 ty to 4 ty + 3"] e00["4 x 4 values"] e01["4 x 4 values"]
  r1["rows 64 + 4 ty to 64 + 4 ty + 3"] e10["4 x 4 values"] e11["4 x 4 values"]
  classDef invc fill:#f58518,color:#fff
  class e00,e01,e10,e11 invc
```

For each column of the chunk, the invocation reads the vec4s `ty` and `ty + 16` of `a_tile`, orange above for
`ty = 0`, and the vec4s `tx` and `tx + 16` of `b_tile`, and adds their outer product to its 64 values: 64 FMAs for 4
reads of workgroup memory. Adjacent invocations read adjacent vec4s of `b_tile`, and the 16 invocations of one `ty` read
the same vec4 of `a_tile`. While the workgroup multiplies one chunk, each invocation loads 4 rows and 4 columns of the
next chunk of `a` and of `b` into registers, so that the loads from memory overlap the FMAs.

The grid of workgroups covers the submatrices of `out`. The workgroup number along the x axis indexes the submatrices
along the side of the smaller operand, so that consecutive workgroups read the same rows of the larger one. When `out`
has few submatrices, the sum over `k` is split into parts, the splits, so that about `target_workgroups` workgroups run
(`compute_split_k`), and the workgroups with number z along the z axis compute their submatrices over split z. Each
split writes its partial product to a separate buffer, and the entry point `gemm_nt_reduce` adds the splits in a fixed
order. `n_splits` sets the number of splits directly, for products whose sums must be short to be accurate. With
`accumulate_splits`, the splits run in one dispatch each, one after another, and each adds its partial product into
`out`: the same additions in the same order, without the buffer of partial products, which for the merge test would be 8
times the size of `out`.

**`GEMMNN`** computes `out = a @ b` for `a` of shape [m, k] and `b` of shape [k, n] with `gemm_nn.wgsl`, with m, n and
k the sizes of the product as for `GEMM`. `GEMMNN(label)` creates it, and `set_arguments(a, b, out, m, n, k)` writes the
shapes into a uniform buffer, `n` and `k` multiples of 4. It is only used when the subgroup size is 64. A workgroup has
4 subgroups and computes 32 rows and 512 columns of `out`. Each subgroup computes 8 rows, so the values of `a` that a
step uses are the same for all its invocations: they are read with scalar loads and are the scalar operands of the FMAs.
Each invocation computes 8 columns of these rows, the vec4s `lane` and `lane + 64` of the workgroup's 128 vec4s, where
`lane` is the number of the invocation in its subgroup, 0 to 63:

```mermaid
block-beta
  columns 4
  space h0["cols 0 to 3 and 256 to 259"] h1["..."] h2["cols 252 to 255 and 508 to 511"]
  s0["rows 0 to 7, subgroup 0"] e00["invocation 0"] e01["..."] e02["invocation 63"]
  s1["rows 8 to 15, subgroup 1"] e10["invocation 0"] e11["..."] e12["invocation 63"]
  s2["rows 16 to 23, subgroup 2"] e20["invocation 0"] e21["..."] e22["invocation 63"]
  s3["rows 24 to 31, subgroup 3"] e30["invocation 0"] e31["..."] e32["invocation 63"]
  classDef wgc fill:#4c78a8,color:#fff
  classDef invc fill:#f58518,color:#fff
  class e01,e02,e10,e11,e12,e20,e21,e22,e30,e31,e32 wgc
  class e00 invc
```

The workgroup stages `b` in chunks of 8 rows of its 512 columns in workgroup memory, and each subgroup reads its 8 rows
of `a` for the chunk's 8 columns with scalar loads before it uses the chunk. `HALS` uses `GEMMNN` for its ring term.

**`Gram`** computes `out = x @ x.T` for `x` of shape [n_rows, n_cols] with `gram.wgsl`. `Gram(label)` creates it, and
`set_arguments(x, out, n_rows, n_cols)` sets the shapes as override constants, `n_rows` a multiple of 8 and `n_cols` a
multiple of 4. The columns are split as `GEMM` splits `k`, one workgroup per part, and `gemm_nt_reduce` adds the parts.
`out` is symmetric, so an invocation computes one submatrix of 8 × 8 values of the upper triangle and writes it also
transposed, about half the FMAs of `GEMM`. For 40 rows, 15 invocations of a workgroup compute these submatrices, orange
the one of invocation 7 and its transposed copy:

```mermaid
block-beta
  columns 6
  space c0["cols 0 to 7"] c1["cols 8 to 15"] c2["cols 16 to 23"] c3["cols 24 to 31"] c4["cols 32 to 39"]
  r0["rows 0 to 7"] t00["invocation 0"] t01["invocation 1"] t02["invocation 2"] t03["invocation 3"] t04["invocation 4"]
  r1["rows 8 to 15"] m10["copy of 1"] t11["invocation 5"] t12["invocation 6"] t13["invocation 7"] t14["invocation 8"]
  r2["rows 16 to 23"] m20["copy of 2"] m21["copy of 6"] t22["invocation 9"] t23["invocation 10"] t24["invocation 11"]
  r3["rows 24 to 31"] m30["copy of 3"] m31["copy of 7"] m32["copy of 10"] t33["invocation 12"] t34["invocation 13"]
  r4["rows 32 to 39"] m40["copy of 4"] m41["copy of 8"] m42["copy of 11"] m43["copy of 13"] t44["invocation 14"]
  classDef wgc fill:#4c78a8,color:#fff
  classDef invc fill:#f58518,color:#fff
  class t00,t01,t02,t03,t04,m10,t11,t12,t14,m20,t22,t23,t24,m30,m32,t33,t34,m40,m41,m42,m43,t44 wgc
  class t13,m31 invc
```

Each value is the same sequence of FMAs as in `gemm_nt`, and its transposed copy the same sequence with the two factors
of each product swapped, so `out` is bitwise equal to the result of `GEMM` with `a = b = x`. The workgroup stores
chunks of 32 columns of all rows in workgroup memory, in slots of 4 rows. With `n_tiles = n_rows / 8`, for each s from
0 to `n_tiles` - 1, rows 8s to 8s + 3 are in slot s and rows 8s + 4 to 8s + 7 in slot `n_tiles` + s, so that the
invocations of adjacent submatrices of a row read adjacent slots. A slot holds the chunk's 32 columns and one vec4 of
padding. For 40 rows, invocation 7 reads the orange slots, rows 8 to 15 and 24 to 31, one column at a time:

```mermaid
block-beta
  columns 5
  s0a["slot 0: rows 0 to 3, column 0"] s0b["column 1"] s0c["..."] s0d["column 31"] s0e["padding"]
  s1a["slot 1: rows 8 to 11, column 0"] s1b["column 1"] s1c["..."] s1d["column 31"] s1e["padding"]
  s2a["slot 2: rows 16 to 19, column 0"] s2b["column 1"] s2c["..."] s2d["column 31"] s2e["padding"]
  s3a["slot 3: rows 24 to 27, column 0"] s3b["column 1"] s3c["..."] s3d["column 31"] s3e["padding"]
  s4a["slot 4: rows 32 to 35, column 0"] s4b["column 1"] s4c["..."] s4d["column 31"] s4e["padding"]
  s5a["slot 5: rows 4 to 7, column 0"] s5b["column 1"] s5c["..."] s5d["column 31"] s5e["padding"]
  s6a["slot 6: rows 12 to 15, column 0"] s6b["column 1"] s6c["..."] s6d["column 31"] s6e["padding"]
  s7a["slot 7: rows 20 to 23, column 0"] s7b["column 1"] s7c["..."] s7d["column 31"] s7e["padding"]
  s8a["slot 8: rows 28 to 31, column 0"] s8b["column 1"] s8c["..."] s8d["column 31"] s8e["padding"]
  s9a["slot 9: rows 36 to 39, column 0"] s9b["column 1"] s9c["..."] s9d["column 31"] s9e["padding"]
  classDef wmc fill:#54a24b,color:#fff
  classDef invc fill:#f58518,color:#fff
  class s0a,s0b,s0c,s0d,s0e,s2a,s2b,s2c,s2d,s2e,s4a,s4b,s4c,s4d,s4e,s5a,s5b,s5c,s5d,s5e,s7a,s7b,s7c,s7d,s7e,s9a,s9b,s9c,s9d,s9e wmc
  class s1a,s1b,s1c,s1d,s1e,s3a,s3b,s3c,s3d,s3e,s6a,s6b,s6c,s6d,s6e,s8a,s8b,s8c,s8d,s8e invc
```

The column of a read is a constant in each step of the unrolled loop, so the reads are at fixed offsets from 4
addresses. A workgroup has one invocation per submatrix, at least `n_rows`, and holds the chunk of all rows, so
`Gram.supports(n_rows)` tells whether `n_rows` fits the device: up to 352 rows on the Radeon 780M, where a workgroup has
at most 1024 invocations. `FluctuatingBaseline._gram_eig` uses `GEMM` above that.

### 1.6 WGSL includes

`reductions.wgsl` contains `workgroup_sum` and `workgroup_max`. Each invocation gives one value, and a tree through
workgroup memory combines the values in a fixed order, so a sum is the same in every run. In the first step, invocation
`lid` adds the value of invocation `lid + wg_size / 2` to its own, for each `lid` below `wg_size / 2`, and each step
halves the number of invocations that add. For 8 invocations, with v0 to v7 the values of invocations 0 to 7:

```mermaid
flowchart LR
    x0["invocation 0"] --> a0["v0 + v4"]
    x4["invocation 4"] --> a0
    x1["invocation 1"] --> a1["v1 + v5"]
    x5["invocation 5"] --> a1
    x2["invocation 2"] --> a2["v2 + v6"]
    x6["invocation 6"] --> a2
    x3["invocation 3"] --> a3["v3 + v7"]
    x7["invocation 7"] --> a3
    a0 --> b0["(v0 + v4) + (v2 + v6)"]
    a2 --> b0
    a1 --> b1["(v1 + v5) + (v3 + v7)"]
    a3 --> b1
    b0 --> c0["the sum, read by all invocations"]
    b1 --> c0
```

The kernel that includes it declares `wg_size`, a power of two, and calls the functions from uniform control flow.

`random.wgsl` contains `standard_normal(seed, index)`. The PCG hash of the seed and of half the index gives two uniform
values, and the Box–Muller transform turns them into the normal values of two consecutive indices. A value depends only
on the seed and its index, not on the dispatch, so a kernel can generate the random values it needs where it uses them.

### 1.7 Timing

`time_compute_passes(record)` in `_roofline.py` calls `record` with a wrapper of a command encoder, `_TimestampEncoder`,
which writes a timestamp at the beginning and the end of each compute pass. It returns the milliseconds of the passes,
summed by label. `measure_bandwidth` measures the memory bandwidth with a copy kernel, and `measure_fma_throughput` the
FMA rate with chains of FMAs. `benchmark_hals.py`, `tune_hals.py` and `benchmark_segments.py` use them, and
`benchmark_background.py` uses `_TimestampEncoder` to time each compute pass of the ring model.

---

## 2. Data on the GPU

### 2.1 The motion corrected movie: tiles of 16 pixels

The compression reads the motion corrected movie as the values of a few adjacent pixels over all frames (Section 4), so
I store those next to each other instead of storing the movie frame after frame. A tile is 16 horizontally adjacent
pixels of one row of a frame (`TILE_WIDTH = 16`). A row of 512 pixels has 32 tiles, and `get_tiled_width(width)` rounds
the width up to whole tiles. These are the tiles of a frame, three of them in color. In the diagrams of this section, a
color only marks the boxes that belong to one tile or one cell:

```mermaid
block-beta
  columns 4
  r0t0["row 0, pixels 0 to 15"] r0t1["row 0, pixels 16 to 31"] r0t2["row 0, pixels 32 to 47"] r0tn["row 0, ..."]
  r1t0["row 1, pixels 0 to 15"] r1t1["row 1, pixels 16 to 31"] r1t2["row 1, pixels 32 to 47"] r1tn["row 1, ..."]
  rnt0["..."] rnt1["..."] rnt2["..."] rntn["..."]
  style r0t0 fill:#b279a2,color:#fff
  style r0t1 fill:#72b7b2,color:#fff
  style r1t0 fill:#9d755d,color:#fff
```

The buffer holds one tile after the other, row by row, and each tile holds its 16 pixels in frame 0, then its 16 pixels
in frame 1, and so on to the last frame. In the diagram below, a line is one tile in all $T$ frames, a box is the 16
values of the tile in one frame, and the buffer continues from the end of a line to the start of the next one:

```mermaid
block-beta
  columns 4
  a0["row 0, pixels 0 to 15, frame 0"] a1["frame 1"] a2["..."] a3["frame T - 1"]
  b0["row 0, pixels 16 to 31, frame 0"] b1["frame 1"] b2["..."] b3["frame T - 1"]
  c0["..."] c1["..."] c2["..."] c3["..."]
  d0["row 1, pixels 0 to 15, frame 0"] d1["frame 1"] d2["..."] d3["frame T - 1"]
  style a0 fill:#b279a2,color:#fff
  style a1 fill:#b279a2,color:#fff
  style a2 fill:#b279a2,color:#fff
  style a3 fill:#b279a2,color:#fff
  style b0 fill:#72b7b2,color:#fff
  style b1 fill:#72b7b2,color:#fff
  style b2 fill:#72b7b2,color:#fff
  style b3 fill:#72b7b2,color:#fff
  style d0 fill:#9d755d,color:#fff
  style d1 fill:#9d755d,color:#fff
  style d2 fill:#9d755d,color:#fff
  style d3 fill:#9d755d,color:#fff
```

With width the number of pixels in a row of the frame and $n = \lceil \mathrm{width}/16 \rceil$ the number of tiles in a
row, the value of the pixel in row $x_1$ and column $x_2$ in frame $t$ is therefore at index

```math
\big((x_1 n + \lfloor x_2/16 \rfloor)\, T + t\big)\, 16 + (x_2 \bmod 16)
```

The values are int16, and WGSL has no 16-bit integer type, so two values share a 32-bit word: the first 16 bits of a
word are a pixel of even column and the second 16 bits are the pixel to its right. A tile in one frame, one box above,
is 8 words or 32 bytes, so four consecutive frames of a tile fill a cache line of 128 bytes:

```mermaid
block-beta
  columns 8
  w0["pixels 0, 1"] w1["pixels 2, 3"] w2["pixels 4, 5"] w3["pixels 6, 7"] w4["pixels 8, 9"] w5["pixels 10, 11"] w6["pixels 12, 13"] w7["pixels 14, 15"]
```

A kernel takes the 16 bits of a pixel, shifts them to the top of the word and shifts them back with an arithmetic shift,
which restores the sign. A uint16 movie is stored minus 32768, and the kernels add this `offset` back.

```wgsl
let half = select(word & 0xffffu, word >> 16u, (index & 1u) == 1u);
let value = f32(i32(half << 16u) >> 16u) + offset;
```

The compression kernels read the movie in two ways, and both read memory in order. `pixel_statistics` and
`block_sketch` have one invocation per pixel that loops over the frames: the 16 invocations of a tile read the 32
bytes of one box at a time, box after box along a line. `block_projection` has one invocation per frame: adjacent
invocations read adjacent boxes of a line.

`shift_rows` and `apply_pwrigid_shifts` write the movie in this layout (Section 3), and `tile_frames.wgsl` writes it in
float32, one value per 32-bit word, for a movie that is not motion corrected on the GPU. `untile_movie(values, n_frames,
width)` turns it back into frames on the CPU.

### 2.2 `CompressionBuffers`: $\mathbf{U}$ stored per cell, and $\mathbf{V}$

`CompressionBuffers(compression)` in `_compression.py` uploads a compression: the dict that
`get_compression(compression_array)` makes from a masknmf `CompressionArray`, or the path of a masknmf `DemixingResults`
file, which `load_compression` reads.

masknmf compresses the movie in blocks of $32 \times 32$ pixels that start every 16 pixels, so neighbouring blocks
overlap by half (Section 4). Each column of $\mathbf{U}$ belongs to one block and is zero outside it, and a block has up
to 20 columns. `compute_blocks` lists the columns of each block (`block_col_ptr`), the block of each column
(`col_block`) and the rectangle of each block (`block_rects`).

I store $\mathbf{U}$ per cell. A cell is a square of $16 \times 16$ pixels, the greatest common divisor of the block
starts, the block sizes and the frame size, and cell $(m_1, m_2)$ is the cell in row $m_1$ and column $m_2$ of cells. A
block is $2 \times 2$ cells, and a cell lies either entirely inside a block or entirely outside it, so all 256 pixels of
a cell are nonzero on the same columns of $\mathbf{U}$: the columns of the blocks that contain the cell. A cell away
from the edges of the frame lies in four blocks, cell (1, 1) for example in the blocks that start at cells (0, 0),
(0, 1), (1, 0) and (1, 1):

```mermaid
block-beta
  columns 4
  block:b00
    columns 2
    h00["block at cell (0, 0)"]:2
    b00c00["cell (0, 0)"] b00c01["cell (0, 1)"]
    b00c10["cell (1, 0)"] b00c11["cell (1, 1)"]
  end
  block:b01
    columns 2
    h01["block at cell (0, 1)"]:2
    b01c01["cell (0, 1)"] b01c02["cell (0, 2)"]
    b01c11["cell (1, 1)"] b01c12["cell (1, 2)"]
  end
  block:b10
    columns 2
    h10["block at cell (1, 0)"]:2
    b10c10["cell (1, 0)"] b10c11["cell (1, 1)"]
    b10c20["cell (2, 0)"] b10c21["cell (2, 1)"]
  end
  block:b11
    columns 2
    h11["block at cell (1, 1)"]:2
    b11c11["cell (1, 1)"] b11c12["cell (1, 2)"]
    b11c21["cell (2, 1)"] b11c22["cell (2, 2)"]
  end
  style b00c11 fill:#e45756,color:#fff
  style b01c11 fill:#e45756,color:#fff
  style b10c11 fill:#e45756,color:#fff
  style b11c11 fill:#e45756,color:#fff
```

So the 256 pixels of cell (1, 1) are nonzero on the columns of these four blocks, 80 columns when each block has 20.
`compute_cell_tiles` stores, for each cell, the dense matrix of these values, 256 rows by 80 columns here, column by
column. This matrix is the cell's tile, and one of its columns, the 256 values of one column of $\mathbf{U}$ at the
pixels of the cell, is a tile column. The cells are numbered row by row, and cell c is the cell with number c.
`cell_cols[cell_col_ptr[c] : cell_col_ptr[c + 1]]` lists the columns of $\mathbf{U}$ of cell c in increasing order, so
the columns of one block are next to each other, and `tiles` holds the tile columns of all cells in the order of
`cell_cols`. This is the tile of cell (1, 1) in `tiles`, where a line is the
20 tile columns of one block and the buffer continues from the end of a line to the start of the next one:

```mermaid
block-beta
  columns 4
  a0["block at cell (0, 0), its column 1"] a1["column 2"] a2["..."] a3["column 20"]
  b0["block at cell (0, 1), its column 1"] b1["column 2"] b2["..."] b3["column 20"]
  c0["block at cell (1, 0), its column 1"] c1["column 2"] c2["..."] c3["column 20"]
  d0["block at cell (1, 1), its column 1"] d1["column 2"] d2["..."] d3["column 20"]
```

and one tile column, one box above, the cell's pixels row by row:

```mermaid
block-beta
  columns 4
  p0["pixel row 0 of the cell, 16 values"] p1["pixel row 1, 16 values"] p2["..."] p3["pixel row 15, 16 values"]
```

A vec4 of a tile column holds 4 horizontally adjacent pixels. The kernels that multiply by $\mathbf{U}$ use one
workgroup per cell. A workgroup loads the values that the cell needs from the other operand into workgroup memory once,
for example $\mathbf{V}_{l,t}$ for the cell's columns $l$, and each invocation computes 4 adjacent pixels with one vec4
load per tile column (Section 2.4).

`CompressionBuffers` checks that every column of a block is a column of each cell of the block, so that the columns of
a block are consecutive in the columns of each of its cells. `spatial_hals` walks the columns of a cell one block at a
time, and `temporal_hals_w` reads the columns of a block from the position of its first one (Section 6).

| Buffer | Content |
|---|---|
| `spatial_compressed` | $\mathbf{U}$ per cell: a `CellTiles` of `cell_col_ptr`, `cell_cols` and `tiles` |
| `spatial_compressed_local_projector` | masknmf's `spatial_compressed_local_projector` in the same cells, $\mathbf{U}_{\mathrm{proj}}$ below |
| `temporal_compressed` | $\mathbf{V}$, [rank, n_frames_padded] |
| `mean_image`, `noise_variance_image` | masknmf's `mean_image` and `noise_variance_image` |
| `block_col_ptr`, `col_block`, `block_rects` | the columns of $\mathbf{U}$ of each block, the block of each column and the rectangle of each block, from `compute_blocks` and `get_column_blocks` |

`get_cell_structure()` and `get_block_structure()` return copies of the cell and block structures on the CPU.
`max_cell_cols`, `max_block_cols` and `max_block_cells` are the largest number of columns of a cell, of columns of a
block and of cells of a block.

### 2.3 `SignalBuffers`: $\mathbf{A}$, $\mathbf{C}$, $b$ and the ring term

`SignalBuffers(compression, a, c, b, factorized_ring_term=None, frame_batch_size=None)` in `_hals.py` uploads the
signals of a masknmf demixing state, and `SignalBuffers.from_buffers(...)` creates them from buffers that are already on
the GPU.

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
| `group_ptr`, `group_signals` | masknmf's groups of signals that are updated together, from `compute_hals_schedule` |

For example, take three signals in a frame of 512 pixels per row: signal 0 at pixels 5, 6 and 9, signal 1 at pixels 6
and 7, and signal 2 at pixels 20 to 23. `a_values` and `a_pixels` hold the entries signal after signal, the pixels of
a signal in increasing order, and `a_ptr` gives the first entry of each signal. The lower row shows the signal of the
entries above it:

```mermaid
block-beta
  columns 9
  e0["entry 0: pixel 5"] e1["entry 1: pixel 6"] e2["entry 2: pixel 9"] e3["entry 3: pixel 6"] e4["entry 4: pixel 7"] e5["entry 5: pixel 20"] e6["entry 6: pixel 21"] e7["entry 7: pixel 22"] e8["entry 8: pixel 23"]
  g0["signal 0, from a_ptr[0] = 0"]:3 g1["signal 1, from a_ptr[1] = 3"]:2 g2["signal 2, from a_ptr[2] = 5"]:4
  classDef s0 fill:#b279a2,color:#fff
  classDef s1 fill:#72b7b2,color:#fff
  classDef s2 fill:#9d755d,color:#fff
  class e0,e1,e2,g0 s0
  class e3,e4,g1 s1
  class e5,e6,e7,e8,g2 s2
```

`pixel_entries` holds the same entries pixel after pixel, `pixel_ptr` gives the first of each pixel, and
`pixel_signals` their signals, so that a kernel that computes a pixel finds the entries of all signals at the pixel:

```mermaid
block-beta
  columns 9
  q0["pixel 5: entry 0"] q1["pixel 6: entry 1"] q2["pixel 6: entry 3"] q3["pixel 7: entry 4"] q4["pixel 9: entry 2"] q5["pixel 20: entry 5"] q6["pixel 21: entry 6"] q7["pixel 22: entry 7"] q8["pixel 23: entry 8"]
  classDef s0 fill:#b279a2,color:#fff
  classDef s1 fill:#72b7b2,color:#fff
  classDef s2 fill:#9d755d,color:#fff
  class q0,q1,q4 s0
  class q2,q3 s1
  class q5,q6,q7,q8 s2
```

Signals 0 and 1 share pixel 6, so they are neighbours in the overlap graph, and signal 2 has no neighbours. Signals 0
and 1 cannot be updated at the same time, so the groups are signals 0 and 2, then signal 1: `group_signals` is 0, 2, 1
and `group_ptr` is 0, 2, 3.

The pixels 5 to 9 lie in cell (0, 0), which only the block at cell (0, 0) contains, and the pixels 20 to 23 in cell
(0, 1), which the blocks at cells (0, 0) and (0, 1) contain (Section 2.2). The pairs list these blocks signal after
signal. Buffers that hold one value for each pair and each column of $\mathbf{U}$ of its block, such as the entries of
$\Delta_i = (\mathbf{V} c_i - q_0 (q_1 c_i)) / \lVert c_i \rVert^2$ of the spatial update (Section 6.3), have the values
of a pair from its `pair_value_offsets`. The lower row
shows where the values of the pair above it are, for blocks of 20 columns:

```mermaid
block-beta
  columns 4
  p0["pair 0: signal 0, block at cell (0, 0)"] p1["pair 1: signal 1, block at cell (0, 0)"] p2["pair 2: signal 2, block at cell (0, 0)"] p3["pair 3: signal 2, block at cell (0, 1)"]
  v0["values 0 to 19"] v1["values 20 to 39"] v2["values 40 to 59"] v3["values 60 to 79"]
  classDef s0 fill:#b279a2,color:#fff
  classDef s1 fill:#72b7b2,color:#fff
  classDef s2 fill:#9d755d,color:#fff
  class p0,v0 s0
  class p1,v1 s1
  class p2,p3,v2,v3 s2
```

`compute_hals_schedule` computes the groups as masknmf does. It colors the overlap graph of the entries of $\mathbf{A}$,
explicit zeros included, greedily, signals of the largest degree first, as networkx's `greedy_color` does for masknmf,
and splits each color into groups of at most `frame_batch_size` signals. No two signals of a group overlap.

The index structures of a `SignalBuffers` never change. When the supports change, after a merge, a deletion or a mask
expansion, a new `SignalBuffers` is created, which shares the buffers that did not change. `index_select(indices)` keeps
the given signals. It copies their entries and traces with `encode_copy` and builds new structures.
`set_factorized_ring_term` and `set_ring_term_buffers` set the ring term, and `get_a`, `get_c`, `get_trace`, `get_b` and
`get_factorized_ring_term` read the signals back.

### 2.4 Kernels on the cells of $\mathbf{U}$

Four kernels work cell by cell on the storage of Section 2.2, and the compression, the initialization and the
demixing use them. The products with $\mathbf{U}$ and with $\mathbf{U}_{\mathrm{proj}}$ are the same kernels on the
tiles of the other matrix. All four have one workgroup per cell, or per cell and set of columns of the other operand.
In `cell_spmm` and `cell_quadratic_form`, a workgroup has 64 invocations for the 256 pixels of a cell, and invocation
`lid` computes the 4 horizontally adjacent pixels of vec4 `lid` of a tile column, the pixels of the cell numbered row
by row:

```mermaid
block-beta
  columns 4
  i0["invocation 0: row 0, cols 0 to 3"] i1["invocation 1: row 0, cols 4 to 7"] i2["invocation 2: row 0, cols 8 to 11"] i3["invocation 3: row 0, cols 12 to 15"]
  i4["invocation 4: row 1, cols 0 to 3"] i5["invocation 5: row 1, cols 4 to 7"] i6["invocation 6: row 1, cols 8 to 11"] i7["invocation 7: row 1, cols 12 to 15"]
  in0["..."] in1["..."] in2["..."] in3["..."]
  i60["invocation 60: row 15, cols 0 to 3"] i61["invocation 61: row 15, cols 4 to 7"] i62["invocation 62: row 15, cols 8 to 11"] i63["invocation 63: row 15, cols 12 to 15"]
  classDef wgc fill:#4c78a8,color:#fff
  classDef invc fill:#f58518,color:#fff
  class i0,i1,i2,i3,i4,i6,i7,in0,in1,in2,in3,i60,i61,i62,i63 wgc
  class i5 invc
```

**`cell_spmm`** computes $\mathbf{U}\Phi - \mathbf{A}\Psi$ for dense matrices $\Phi$, [rank, n_j], and $\Psi$,
[n_signals, n_j], whose n_j columns are numbered j: in this section j is a column of these matrices, not a signal. It
writes the result transposed, one row of `out` per column j, [n_j, p]. The term of $\mathbf{A}$ is optional
(`with_signals`). Workgroup (x, c) computes the columns 8x to 8x + 7 for the pixels of cell c, and consecutive
workgroups compute the other columns of the same cell, so they read the same tiles. The workgroup first copies the 8
values of $\Phi$ of each column of $\mathbf{U}$ of the cell into workgroup memory, two vec4s per column, `phi_tile`:

```mermaid
block-beta
  columns 3
  k0["column 0 of the cell: row cell_cols[0] of phi"] k0a["cols 8x to 8x + 3"] k0b["cols 8x + 4 to 8x + 7"]
  k1["column 1 of the cell: row cell_cols[1] of phi"] k1a["cols 8x to 8x + 3"] k1b["cols 8x + 4 to 8x + 7"]
  kn["..."] kna["..."] knb["..."]
  classDef wmc fill:#54a24b,color:#fff
  class k0,k1,kn,k0a,k0b,k1a,k1b,kna,knb wmc
```

Each invocation then walks the tile columns of the cell, reads its vec4 of 4 pixels of each, and adds the outer
product of the 4 pixels and the 8 values of the column in `phi_tile`, 32 FMAs per tile column. In this diagram of the
cell's tile (Section 2.2), a row is one tile column, the workgroup reads the whole tile, and invocation 5 reads the
orange vec4s:

```mermaid
block-beta
  columns 6
  t0a["tile column 0: vec4 0"] t0b["..."] t0c["vec4 5"] t0d["..."] t0e["vec4 63"] t0f["column cell_cols[0] of U"]
  t1a["tile column 1: vec4 0"] t1b["..."] t1c["vec4 5"] t1d["..."] t1e["vec4 63"] t1f["column cell_cols[1] of U"]
  tna["..."] tnb["..."] tnc["..."] tnd["..."] tne["..."] tnf["..."]
  classDef wgc fill:#4c78a8,color:#fff
  classDef invc fill:#f58518,color:#fff
  class t0a,t0b,t0d,t0e,t1a,t1b,t1d,t1e,tna,tnb,tnd,tne wgc
  class t0c,t1c,tnc invc
```

With the term of $\mathbf{A}$, each invocation then subtracts, for each of its 4 pixels, the entries of $\mathbf{A}$ at
the pixel (`pixel_ptr`, Section 2.3) times the rows of $\Psi$ of their signals. It writes its 4 pixels in the 8 rows of
`out`, one vec4 per row.

**`cell_spmm_t` and `col_reduce`** compute $\mathbf{U}^T X$ for a matrix $X$ with one value per pixel and column j,
stored transposed as [n_j, p] like the output of `cell_spmm`, each pixel scaled by `scale`. A column of $\mathbf{U}$
lies in several cells, so `cell_spmm_t` computes one partial sum per tile column, the dot product of the tile column
with the cell's pixels of $X$, and `col_reduce` adds the partial sums of the tile columns of each column of
$\mathbf{U}$. `cell_spmm_t` is a small GEMM per cell, the transpose of the cell's tile, n_cols × 256, times the cell's
256 rows of $X$. Workgroup (x, c) has 256 invocations and computes the columns j from 64x to 64x + 63 for the tile
columns of cell c. It takes the tile columns 80 at a time: a pass is one set of 80 tile columns, which the workgroup
stages and multiplies before it goes on to the next 80. Invocation `lid` computes 5 tile columns of a pass and 4 columns
j, 20 sums:

```mermaid
block-beta
  columns 5
  space j0["j = jg"] j1["j = jg + 16"] j2["j = jg + 32"] j3["j = jg + 48"]
  c0["tile column cg"] s00["sum"] s01["sum"] s02["sum"] s03["sum"]
  c1["tile column cg + 16"] s10["sum"] s11["sum"] s12["sum"] s13["sum"]
  c2["tile column cg + 32"] s20["sum"] s21["sum"] s22["sum"] s23["sum"]
  c3["tile column cg + 48"] s30["sum"] s31["sum"] s32["sum"] s33["sum"]
  c4["tile column cg + 64"] s40["sum"] s41["sum"] s42["sum"] s43["sum"]
  classDef invc fill:#f58518,color:#fff
  class s00,s01,s02,s03,s10,s11,s12,s13,s20,s21,s22,s23,s30,s31,s32,s33,s40,s41,s42,s43 invc
```

with `jg = lid % 16`, `cg = lid / 16`, both counted in the workgroup's 64 columns j and its pass of 80 tile columns.
The workgroup stages the cell's pixels 16 at a time, a chunk of 4 vec4s, in workgroup memory: `staged_x` holds the 16
pixels of the workgroup's 64 columns j, each with one vec4 of padding, so that the 16 invocations of one `cg` read
different banks, and `staged_tiles` holds the 16 pixels of the 80 tile columns of the pass times `scale`:

```mermaid
block-beta
  columns 6
  x0["staged_x, column 64x: chunk pixels 0 to 3"] x0b["pixels 4 to 7"] x0c["pixels 8 to 11"] x0d["pixels 12 to 15"] x0e["padding"] space
  x1["column 64x + 1: chunk pixels 0 to 3"] x1b["pixels 4 to 7"] x1c["pixels 8 to 11"] x1d["pixels 12 to 15"] x1e["padding"] space
  xn["... to column 64x + 63"] xnb["..."] xnc["..."] xnd["..."] xne["..."] space
  u0["staged_tiles, tile column 0 of the pass: chunk pixels 0 to 3"] u0b["pixels 4 to 7"] u0c["pixels 8 to 11"] u0d["pixels 12 to 15"] space space
  un["... to tile column 79 of the pass"] unb["..."] unc["..."] und["..."] space space
  classDef wmc fill:#54a24b,color:#fff
  class x0,x0b,x0c,x0d,x0e,x1,x1b,x1c,x1d,x1e,xn,xnb,xnc,xnd,xne,u0,u0b,u0c,u0d,un,unb,unc,und wmc
```

For each vec4 of the 16 pixels, an invocation reads its 5 vec4s of `staged_tiles` and its 4 vec4s of `staged_x` and adds
20 dot products, so each sum adds the products of the pixels in their order. `cell_spmm_t` writes the partial sums of
the cell's tile columns, [tile columns, n_j], and `col_reduce` has one invocation per value of the result, which adds
the partial sums of the column's tile columns.

**`cell_gram`** computes a small matrix for each cell from two matrices $P$ and $Q$ with one row per column of
$\mathbf{U}$: $P_c Q_c^T$, with $P_c$ and $Q_c$ the rows of $P$ and $Q$ for the columns of $\mathbf{U}$ of cell c. With
`symmetric`, $Q = P$, and it computes the Gram matrix $P_c P_c^T$. Each invocation computes one submatrix of 4 × 4
values of a cell's matrix, only the submatrices on and above the diagonal with `symmetric`, and writes them also
transposed. The submatrices of a cell are numbered row by row, and the workgroups of cell c take them 256 at a time:
invocation `lid` of workgroup (c, n), number n along the y axis, computes submatrix `256 n + lid` of cell c. For a cell
of 12 columns, three vec4s of rows, invocation 1 computes the orange submatrix:

```mermaid
block-beta
  columns 4
  space c0["cols 0 to 3"] c1["cols 4 to 7"] c2["cols 8 to 11"]
  r0["rows 0 to 3"] b00["submatrix 0"] b01["submatrix 1"] b02["submatrix 2"]
  r1["rows 4 to 7"] m10["copy of 1"] b11["submatrix 3"] b12["submatrix 4"]
  r2["rows 8 to 11"] m20["copy of 2"] m21["copy of 4"] b22["submatrix 5"]
  classDef wgc fill:#4c78a8,color:#fff
  classDef invc fill:#f58518,color:#fff
  class b00,b02,m20,b11,b12,m21,b22 wgc
  class b01,m10 invc
```

The workgroup stages the rows of $P_c$ and $Q_c$ in chunks of 32 of their columns, in workgroup memory column by column,
so that one vec4 read gives 4 rows at one column. For each column of the chunk, an invocation reads the vec4 of $P_c$
for the 4 rows of its submatrix and the vec4 of $Q_c$ for its 4 columns, and adds their outer product, 16 FMAs. When a
cell has fewer submatrices than invocations, as the 6 submatrices above, the invocations split the 32 columns of each
chunk in groups of as many invocations as submatrices, at most 32 groups: here 32 groups of 6, and invocation `lid`
computes submatrix `lid % 6` over column `lid / 6` of each chunk. At the end the groups add their partial submatrices
through workgroup memory. The compression gives the rows of $P_1$, the projection of a block of the movie in Section 4,
to `cell_gram` as if they were the columns of a cell, one cell per block.

**`cell_quadratic_form`** computes $u_x^T M_c u_x$ and $u_x^T s$ for each pixel $x$ of cell c, with $M_c$ the cell's
matrix from `cell_gram` and $s$ a vector with one value per column of $\mathbf{U}$. From them it computes, depending on
the constant `epilogue`, the mean and the normalizer of the standard correlation images, the standard deviation of each
pixel of $\mathbf{U}\mathbf{V}$, or a norm (Section 6.5). One workgroup per cell computes the 256 pixels of the cell, 4
per invocation. It copies the entries of $s$ of the cell's columns into workgroup memory, and the columns of $M_c$ in
panels of 16 columns of all its rows. For a panel, each invocation walks the tile columns and adds its 4 pixels' values
of each tile column times the panel's row of that column, which gives $M_c u_x$ at the panel's 16 columns, and then adds
the products of these values with the pixels' values of the 16 tile columns to $u_x^T M_c u_x$. Workgroup memory thus
grows with the number of columns of the largest cell, not with its square.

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

where $\mathcal{F}$ is the 2D FFT, $\mathrm{i}$ the imaginary unit, $\hat{f}$ and $\hat{g}$ the FFTs of $f$ and $g$,
and $\nu_1$ and $\nu_2$ the FFT frequencies along the columns and the rows of the window. The ramp is a product of a
term for the rows and a term for the columns, so the 2D shift is a 1D shift of every column followed by a 1D shift of
every row.

**Piecewise rigid shifts.** The shift $s(x)$ of pixel $x$ is interpolated bilinearly from the shifts of the patches, at
masknmf's normalized pixel centers. The corrected value of pixel $x$ is the bicubic interpolation of the raw frame $f$
at $x - s(x)$, as PyTorch's `grid_sample` computes it:

```math
g(x) = \sum_{\alpha=-1}^{2} \sum_{\beta=-1}^{2} \kappa(\delta_1 - \alpha)\, \kappa(\delta_2 - \beta)\;
f\big(\lfloor x - s(x) \rfloor + (\alpha, \beta)\big)
```

where $(\delta_1, \delta_2)$ is the fractional part of $x - s(x)$ and $\kappa$ is the cubic convolution kernel of
`grid_sample`, whose parameter is $-0.75$. Pixels outside the frame are replaced by the nearest pixel of its edge.

The corrected values are rounded to int16 and written in the layout of 16-pixel tiles of Section 2.1. For the viewer
they stay float32 and are written one frame at a time, and the layout of a single frame is the frame itself, its rows
padded to whole tiles.

### Kernels

`apply_rigid_shifts.wgsl` has two entry points, one for each 1D shift. Their FFTs are Stockham FFTs in workgroup memory,
with stages of radix 4, 2, 3, 5 and 7. A workgroup holds two lines of complex values in its workgroup memory, `line`.
Each line has twice `max_length` values, the longer side of the window. A stage of an FFT reads the values of a line
from one half and writes them into the other half, so the FFT of a line alternates between its two halves:

```mermaid
block-beta
  columns 2
  l0a["line 0, values 0 to max_length - 1"] l0b["line 0, values max_length to 2 max_length - 1"]
  l1a["line 1, values 0 to max_length - 1"] l1b["line 1, values max_length to 2 max_length - 1"]
  classDef wmc fill:#54a24b,color:#fff
  class l0a,l0b,l1a,l1b wmc
```

- `shift_columns` shifts the columns. The chunk is the 64 frames that `correct` uploads at a time (Python, below).
  Workgroup (x, t) has 128 invocations and shifts columns 2x and 2x + 1 of frame t of the chunk. In this diagram the
  boxes are the pixels of a frame, by row and column:

  ```mermaid
  block-beta
    columns 6
    r0c0["row 0, col 0"] r0c1["col 1"] r0c2["col 2x"] r0c3["col 2x + 1"] r0c4["..."] r0c5["col width - 1"]
    r1c0["row 1, col 0"] r1c1["col 1"] r1c2["col 2x"] r1c3["col 2x + 1"] r1c4["..."] r1c5["col width - 1"]
    rnc0["..."] rnc1["..."] rnc2["..."] rnc3["..."] rnc4["..."] rnc5["..."]
    classDef wgc fill:#4c78a8,color:#fff
    class r0c2,r0c3,r1c2,r1c3,rnc2,rnc3 wgc
  ```

  The workgroup loads the two columns of the window, with the rows beyond the frame copied from its edge, as the real
  and imaginary parts of one complex column, and computes the FFT of that column. It then separates the FFTs of the two
  columns, multiplies them by the ramp of $s_1$, and computes two inverse FFTs. It writes the rows of the result that
  belong to the frame into `window_rows`, a buffer of complex values with one frame of the chunk per
  height × width values:

  ```mermaid
  flowchart LR
      raw[("raw frame t")] --> a["columns 2x and 2x + 1 as one complex column, in line 0"]
      a --> b["FFT of line 0, 128 invocations"]
      b --> c["the FFTs of the two columns times the ramp of s1, in lines 0 and 1"]
      c --> d["inverse FFTs, 64 invocations per line"]
      d --> w[("window_rows: columns 2x and 2x + 1 of frame t")]
  ```

- `shift_rows` shifts the rows. Workgroup (y, t) has 256 invocations and shifts rows 2y and 2y + 1 of frame t of
  `window_rows`. It computes their FFTs and multiplies them by the ramp of $s_2$. Only the real part of the inverse FFT
  is kept, and it is the inverse FFT of the Hermitian part of the spectrum. `shift_rows` therefore packs the Hermitian
  parts of the two rows into one spectrum, and one inverse FFT gives the first row in its real parts and the second row
  in its imaginary parts. It rounds the values to int16 and writes them in the tile layout of Section 2.1. The columns
  of the window beyond the frame are copies of its edge columns, so `shift_rows` reads the results of the edge columns
  in their place:

  ```mermaid
  flowchart LR
      w[("window_rows: rows 2y and 2y + 1 of frame t")] --> a["the two rows of the window, in lines 0 and 1"]
      a --> b["FFTs, 128 invocations per line"]
      b --> c["times the ramp of s2, the Hermitian parts of row 2y plus the imaginary unit times those of row 2y + 1, in line 0"]
      c --> d["inverse FFT of line 0, 256 invocations"]
      d --> o[("out: row 2y from the real parts, row 2y + 1 from the imaginary parts, int16 in tiles")]
  ```

`apply_pwrigid_shifts.wgsl` computes two horizontally adjacent pixels per invocation, one 32-bit word of the output
(Section 2.1), and uses no workgroup memory. It interpolates the shifts of the two pixels from the shifts of the
patches, samples the 16 pixels of the raw frame around the shifted position of each of them, and writes the two int16
values as one word.

### Python

```python
registration = masknmf.RigidRegistrationArray.from_hdf5(motion_correction_path, raw_movie)
correction = MotionCorrection(registration)          # supports_registration(registration) must be True
correction.correct([(movie, first_row, n_rows)])     # all frames, int16 in the tile layout of Section 2.1
```

`MotionCorrection(registration)` accepts a rigid or piecewise rigid registration array of an int16 or uint16 movie of
even width, which `supports_registration` checks. For rigid shifts it computes masknmf's window of a whole frame, the
phase ramps of all frames and the twiddle factors of the FFTs (`get_twiddles`). It computes the ramps in complex128, as
masknmf does, includes the normalization of each pair of transforms in them, and stores them in complex64. For
piecewise rigid shifts it uploads the shifts of the patches and masknmf's normalized pixel centers.

`correct(outputs, frames=None, chunk_frames=64, float_output=False)` reads 64 raw frames at a time from
`registration.input_movie` and uploads them with `queue.write_buffer`. For each chunk it records `shift_columns` once
and `shift_rows` once per output, or `apply_pwrigid_shifts` once per output, and submits without waiting for the GPU.
The next chunk is therefore read and uploaded while the GPU corrects this one. Each output is a buffer and a range of
rows. The `Compressor` gives one buffer per group of consecutive rows of blocks of the movie (Section 4), and
`MotionCorrectedFrames` gives one frame in float32 (Section 8).

```mermaid
flowchart LR
    raw["64 raw frames<br/>registration.input_movie"] -- "queue.write_buffer" --> rb["raw<br/>two int16 per u32"]
    rb --> sc["shift_columns<br/>FFT, ramp of s1, inverse FFT"]
    sc --> wr["window_rows<br/>complex values"]
    wr --> sr["shift_rows<br/>FFT, ramp of s2, inverse FFT,<br/>real part, int16"]
    sr --> out["outputs<br/>int16 in 16-pixel tiles, one buffer per group of rows of blocks"]
```

---

## 4. Compression

`Compressor` in `_compressor.py` computes masknmf's compression (`CompressStrategy`, `pmd_decomposition`) with its
default parameters, without spatial or temporal averaging, pixel or frame weighting or denoisers. With a
`SplineDetrender` (`Compressor(detrender=...)`), the trace of each pixel is detrended before the blocks are decomposed,
as masknmf does; this needs a float32 movie, not the int16 values of the GPU motion correction.

### Math

**Detrending.** With a `SplineDetrender`, masknmf's `MaximinSplineDetrend`, the trace of each pixel is replaced by the
trace minus its trend. The trend is the least squares fit, by a B-spline basis $B$ over the frames, of the lower
envelope of the trace: the trace smoothed by a Gaussian, then its rolling minimum and then the rolling maximum of that,
over `window` frames.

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

1. The sketch $S_1 = X\Omega$, where $\Omega$ is a $T \times 25$ matrix of standard normal values, 20 columns and 5 more
   (`N_OVERSAMPLES`), and $Q$ from the QR decomposition of $S_1$.
2. The projection $P_1 = Q^T X$, $25 \times T$, and its SVD, computed from the Gram matrix $P_1 P_1^T$.
3. The temporal basis $D$. masknmf projects $P_1$ onto its left singular vectors of the 20 largest singular values,
   drops the rows of the projection whose standard deviation is 0, subtracts the mean of each row, and keeps the right
   singular vectors of the result until the sum of their squared singular values, computed in float32, reaches the total
   (its PCA with `explained_var_cutoff` 1). The rows of $D$ are orthonormal.
4. The sketch $S_2 = X D^T$, and $O$, its left singular vectors of nonzero singular values.
5. The projection of the block onto $D$, $O O^T X D^T D = O M D$ with $M = O^T S_2$. With the SVD
   $M = U_M \Sigma_M V_M^T$, whose factors $U_M$, $\Sigma_M$ and $V_M$ belong to this step and are not $\mathbf{U}$ or
   $\mathbf{V}$, the spatial components of the block are $O U_M$ and its temporal components are $\Sigma_M V_M^T D$, for
   the nonzero singular values. $M$ is small, $O^T S_2$ needs no other product with the block.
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
largest at the center of a block, and divided by the sum of the weights at each pixel. The local projector
$\mathbf{U}_{\mathrm{proj}}$ (`spatial_compressed_local_projector`) has them without weights. $\mathbf{V}$ has the
temporal components of all blocks. With a detrender, the trend coefficients of the pixels and the trend basis, centered
over the frames, are `spatial_trend_basis` and `temporal_trend_basis`, and the mean of the trend is added to the mean
image.

### Kernels

**Detrending.** `SplineDetrender.encode` in `_detrend.py` detrends traces in place: `maximin.wgsl` computes the
envelopes, a GEMM of the envelopes with the solve matrix $(B^T B)^{-1} B^T$, computed in float64, gives the coefficients
of the trends, and `subtract_trend.wgsl` subtracts the trends, one invocation per value. `maximin` cuts each trace into
segments of equal length, at most 1536 frames, and workgroup (s, n) computes segment s of the envelope of trace n. The
Gaussian has 2 `radius` + 1 taps, with `radius` three times its standard deviation, rounded down and at least 1, and
the rolling windows have 2 `half_window` + 1 frames, with `half_window` half of `window`, rounded down. The rolling
minimum and maximum of a segment need the trace from 2 `half_window` + `radius` frames before the segment to as many
frames after it, the halos of the segment, so the workgroup reads its segment and these halos, blue here for segment 1.
The lower row is the envelope that it writes:

```mermaid
block-beta
  columns 6
  t0["trace: segment 0"] t1["end of segment 0, halo"] t2["segment 1"] t3["start of segment 2, halo"] t4["rest of segment 2"] t5["..."]
  e0["envelope: segment 0"] e1["end of segment 0"] e2["segment 1"] e3["start of segment 2"] e4["rest of segment 2"] e5["..."]
  classDef wgc fill:#4c78a8,color:#fff
  class t1,t2,t3,e2 wgc
```

The workgroup computes each stage in workgroup memory, in two arrays `a` and `b` of at most 8,000 floats, between which
it moves the values:

```mermaid
flowchart LR
    t[("trace: segment and halos")] --> a1["a: the values"]
    a1 --> b1["b: smoothed by the Gaussian"]
    b1 --> a2["a: padded with reflection at the ends of the trace"]
    a2 --> mn["rolling minimum, doublings between a and b"]
    mn --> mx["rolling maximum, doublings between a and b"]
    mx --> e[("envelope: the segment")]
```

After doubling d, counted from 0, position q of the array holds the minimum of the $2^{d+1}$ values from q, and the
minimum over a window is the minimum of two such runs of values that cover it. The doublings run in passes: a pass reads
the values from one of the two arrays and writes its results into the other, and a barrier separates it from the next
pass. With at least three doublings, the first pass runs doublings 0 to 2 in registers: each invocation reads 15
consecutive values and writes the minimums of the 8 runs of 8 values that start at the first 8 of them. Each later pass
runs two doublings: it takes the minimum of 4 runs that follow each other, which gives a run 4 times as long. When one
doubling is left, the last pass runs it. The rolling maximum runs in the same way.

**Pixel statistics.** `pixel_statistics.wgsl` computes $\mu_x$ and $\sigma_x$. Each invocation computes one pixel, so
the 16 invocations of a tile (Section 2.1) read its 16 pixels in one frame, then in the next frame. It sums over the
frames in three levels, over 64 frames, over 16 of those sums and over all of them, which keeps the rounding error of
float32 sums small.

**Random matrices.** A batch is the set of blocks that one call of `_decompose_blocks` decomposes: the blocks of one
group of consecutive rows of blocks, or the 250 noise blocks (Python, below). `normal.wgsl` writes $\Omega^T$ for all
blocks of a batch with `random.wgsl`, one invocation per value. The rows of a block are rows of one larger matrix, so
the values of a block do not depend on the batch.

**Products with the blocks.** `block_products.wgsl` multiplies all blocks of a batch with small matrices, in one
dispatch per product. It reads the movie in its tile layout (Section 2.1) and normalizes each value as it reads it.

`block_sketch` computes the sketches $S_1 = X\Omega$ and $S_2 = XD^T$, one row per pixel of a block. Each workgroup
computes 256 pixels of a block, one per invocation, so a block of 32 × 32 pixels takes 4 workgroups. In this diagram the
boxes are the pixels of a block:

```mermaid
block-beta
  columns 1
  c0["block rows 0 to 7, pixels 0 to 255: workgroup 0 of the block"]
  c1["block rows 8 to 15, pixels 256 to 511: workgroup 1 of the block"]
  c2["block rows 16 to 23, pixels 512 to 767: workgroup 2 of the block"]
  c3["block rows 24 to 31, pixels 768 to 1023: workgroup 3 of the block"]
  classDef wgc fill:#4c78a8,color:#fff
  class c1 wgc
```

An invocation loops over the frames in steps of 16. It loads its pixel in the next 16 frames, 16 boxes of Section 2.1,
while it multiplies the current 16 by the values of $\Omega$ or $D$. These values depend only on the block and the step,
so they are the same for the whole workgroup and are read with scalar loads. `get_sketch_chunks` orders the workgroups
by the rows of the frame that their pixels lie in, so that workgroups that read the same rows of the movie run at the
same time. For the noise blocks, the values of $X$ are generated with `random.wgsl`.

`block_projection` computes the projection $P_1 = Q^T X$, one row per column of $Q$ and one column per frame.
Workgroup (b, f) computes frames 256f to 256f + 255 of block b of the batch, one per invocation, and an invocation loops
over the 32 rows of the block. A row of a block is two tiles, and the invocation reads the words of both tiles in its
frame, so adjacent invocations read adjacent boxes of the same tiles. In this diagram, a row is one tile in its frames
(Section 2.1), and the rows are far apart in memory. The workgroup of frames 0 to 255 reads the blue boxes, and its
invocation 1 the orange ones:

```mermaid
block-beta
  columns 5
  a0["block row 0, left tile: frame 0"] a1["frame 1"] a2["..."] a3["frame 255"] a4["frames 256 to T - 1"]
  b0["block row 0, right tile: frame 0"] b1["frame 1"] b2["..."] b3["frame 255"] b4["frames 256 to T - 1"]
  c0["..."] c1["..."] c2["..."] c3["..."] c4["..."]
  d0["block row 31, right tile: frame 0"] d1["frame 1"] d2["..."] d3["frame 255"] d4["frames 256 to T - 1"]
  classDef wgc fill:#4c78a8,color:#fff
  classDef invc fill:#f58518,color:#fff
  class a0,a2,a3,b0,b2,b3,c0,c2,c3,d0,d2,d3 wgc
  class a1,b1,c1,d1 invc
```

The values of $Q$ that a pixel multiplies are the same for the whole workgroup. While an invocation multiplies a row of
the block, it loads the next one. `noise_projection` computes the projections of the noise blocks. Each invocation
computes two frames, and generates the values of $X$ in registers.

**Gram matrices and rows.**

- `cell_gram.wgsl` computes the Gram matrices $P_1 P_1^T$ of all blocks of a batch (Section 2.4). `_encode_block_gram`
  gives the rows of $P_1$ of each block to it as if they were the columns of a cell. The 25 rows, padded to 28, have
  28 submatrices of 4 × 4 values on and above the diagonal, so one workgroup computes the Gram matrix of one block of
  the movie in 9 groups of 28 invocations, which split the columns of each chunk as in Section 2.4.
- `row_sums.wgsl` computes the sums of the rows of $P_1$, from which the means of step 3 follow. Each workgroup sums one
  row, 4 values per invocation and then with `workgroup_sum` (Section 1.6).
- `rows_combination.wgsl` multiplies a sparse matrix in CSR format with dense rows. It computes $D$ from the rows of
  $P_1$ and a row of ones, which subtracts the means, and the temporal components $\Sigma_M V_M^T D$ from the rows of
  $D$. Each invocation computes 4 consecutive values of a row, and the entries of the sparse matrix that it reads are
  the same for the whole workgroup.
- `row_roughness.wgsl` computes the sums of the temporal roughness and of the standard deviation of each temporal
  component, one workgroup per component.
- `tile_frames.wgsl` writes float32 frames in the tile layout of Section 2.1, for a movie that is not motion corrected
  on the GPU. Each invocation writes one value.

The QR decomposition of $S_1$, the eigendecompositions of the Gram matrices, the SVDs of $S_2$ and $M$, the roughness
statistics and the selection run on the CPU in float64. They run in one numpy call for all blocks of the same shape.

### Python

```python
compressor = Compressor()                                      # CompressStrategy's defaults: 32 x 32 blocks, 20 components
compression_array = compressor.compress(registration, seed=0)  # a masknmf CompressionArray
compression = CompressionBuffers(get_compression(compression_array))
```

`Compressor.compress(dataset, seed)` runs these steps:

1. `_decompose_movie` splits the blocks into groups of consecutive rows of blocks. A group holds as many rows of blocks
   as fit in one storage buffer binding, up to 310 blocks for a movie of 11,796 frames of $512 \times 512$ pixels. If
   `dataset` is a registration array that `MotionCorrection` supports, `MotionCorrection.correct` writes the movie of
   all groups in int16. Otherwise `_write_tiled_movie` reads float32 frames and writes them with `tile_frames`. Both
   write the tile layout of Section 2.1. For each group, the detrender, if there is one, detrends the rows of the group
   in place (`SplineDetrender.encode`) and keeps the trend coefficients of their pixels, then `pixel_statistics` runs,
   then `_decompose_blocks`.
2. `_get_roughness_statistics` runs `_decompose_blocks` with one component on the 250 noise blocks. Their `BlockData`
   has `noise=True` and the seeds of `get_seeds`.
3. `_run_stages` runs the two as generators of GPU stages. In each round it records and submits the next stage of each
   generator, and then reads the results of both, so that the CPU work of one overlaps the GPU work of the other.
4. `_select_components` selects the components, and `compress` assembles $\mathbf{U}$, $\mathbf{V}$ and
   $\mathbf{U}_{\mathrm{proj}}$ as masknmf does and returns a masknmf `CompressionArray`, with the trend when there is
   a detrender.

`_decompose_blocks(key, data, rank, seed, first_block=0)` is a generator. Each `yield` returns the command encoder of a
GPU stage and the buffers to read after it, and receives their contents. `BlockData` holds the inputs of the block
kernels for a batch: the movie, the pixel statistics, the offsets of the blocks and the chunks of 256 pixels of
`block_sketch`.
`get_sketch_chunks` orders these chunks by image row, so that workgroups that read the same rows run at the same time.
`BlockDecomposition` holds the result of a batch. `get_csr` builds the sparse matrices of `rows_combination`, and
`get_spatial_roughness` and `get_temporal_roughness` compute masknmf's roughness statistics.

```mermaid
flowchart TD
    s1["stage 1, GPU<br/>normal: Omega, block_sketch: S1 = X Omega"] --> c1("CPU: QR decomposition of S1")
    c1 --> s2["stage 2, GPU<br/>block_projection: P1 = Q^T X, cell_gram: P1 P1^T, row_sums"]
    s2 --> c2("CPU: SVD of P1 from its Gram matrix, PCA of the projection")
    c2 --> s3["stage 3, GPU<br/>rows_combination: D, block_sketch: S2 = X D^T"]
    s3 --> c3("CPU: SVD of S2 gives O, SVD of M = O^T S2,<br/>spatial components O U_M")
    c3 --> s4["stage 4, GPU<br/>rows_combination: temporal components, row_roughness"]
    s4 --> c4("CPU: roughness statistics, selection")
```

### Filtered compression

masknmf's 1p pipeline first demixes a filtered copy of the compression (Section 7). `CompressionFilters` in
`_filters.py` computes masknmf's two filters of a compression (`masknmf.demixing.filters`). Both change $\mathbf{V}$,
the mean image and the noise image, and keep $\mathbf{U}$ and $\mathbf{U}_{\mathrm{proj}}$.

**Global signal filter.** masknmf's `filter_global_signal_compression_array` removes the $r_g$ largest components of the
movie, $r_g$ = `rank`. A randomized SVD of $\mathbf{U}\mathbf{V}$ with $r_g + 5$ random columns $\Omega$ finds them: $Q$
from the QR decomposition of $\mathbf{U}\mathbf{V}\Omega$, the SVD $L\,\operatorname{diag}(s)\,R$ of
$B = Q^T\mathbf{U}\mathbf{V}$, and $G = QL$, of which the first $r_g$ columns of $G$ and rows of $R$ are kept. The
filter subtracts their projection onto the spatial basis from $\mathbf{V}$ and centers the result over the frames:

```math
\mathbf{V}' = \mathbf{V} - \mathbf{U}_{\mathrm{proj}}^T \big(G\,\operatorname{diag}(s)\big) R, \qquad
\mathbf{V}'' = \mathbf{V}' - \bar{v}'\,\mathbf{1}^T
```

where $\bar{v}'$ holds the means of the rows of $\mathbf{V}'$. The new mean image is $\mathbf{U}\bar{v}'$, and the noise
image does not change.

**Spatial highpass filter.** masknmf's `spatial_filter_compressed_array` filters each frame. Frame $t$ is first rescaled
with the noise image $\sigma$ and the mean image $\mu$ of the compression, as masknmf's `CompressionArray` rescales its
frames: the rescaled frame is $x_t = \sigma \odot \mathbf{U}\mathbf{V}_{:,t} + \mu$, with $\odot$ the product pixel by
pixel. It is filtered with the kernel $I - K$, where $I$ keeps each pixel and $K$ is a normalized Gaussian of standard
deviation `filter_sigma` that reaches `int(3 * filter_sigma)` pixels from its center, with the frame's edges reflected,
and clipped at 0. The new $\mathbf{V}$ is the projection of the filtered frames $f_t$ onto the spatial basis, centered
over the frames, with $K * x_t$ the convolution of $x_t$ with $K$:

```math
f_t = \max\big(0,\ x_t - K * x_t\big), \qquad
\mathbf{V}'_{:,t} = \mathbf{U}_{\mathrm{proj}}^T f_t, \qquad
\mathbf{V}'' = \mathbf{V}' - \bar{v}'\,\mathbf{1}^T
```

where $\bar{v}'$ holds the means of the rows of $\mathbf{V}'$. The new mean image is $\mathbf{U}\bar{v}'$, and the noise
image is 1 at every pixel.

**Kernels.** The global signal filter runs these kernels, with the factorizations on the CPU between them:

```mermaid
flowchart TD
    v[("V")] --> g1["gemm_nt: V Omega"]
    g1 --> s1["cell_spmm: the transpose of U V Omega"]
    s1 --> qr("QR decomposition: Q")
    qr --> t1["cell_spmm_t and col_reduce: U^T Q"]
    t1 --> tr["transpose: the transposes of U^T Q and of V"]
    tr --> g2["gemm_nt: B, in splits of 256 columns of U"]
    g2 --> svd("SVD of B: G, s and R")
    svd --> t2["cell_spmm_t and col_reduce: U_proj^T G diag(s)"]
    t2 --> rc["row_sums and rows_combination: V''"]
    v --> rc
    rc --> nv[("filtered V")]
```

- `normal.wgsl` writes $\Omega^T$, `gemm_nt.wgsl` computes $\mathbf{V}\Omega$, and `cell_spmm.wgsl` (Section 2.4)
  multiplies it by $\mathbf{U}$, which gives $(\mathbf{U}\mathbf{V}\Omega)^T$ for the QR decomposition on the CPU.
- `cell_spmm_t.wgsl` and `col_reduce.wgsl` (Section 2.4) compute $\mathbf{U}^T Q$. `transpose.wgsl` writes the
  transposes of $\mathbf{U}^T Q$ and of $\mathbf{V}$, so that `gemm_nt.wgsl` computes
  $B = (\mathbf{U}^T Q)^T \mathbf{V}$ with the sum over the columns of $\mathbf{U}$ along rows, in splits of 256 columns
  of $\mathbf{U}$, each added into $B$ (`accumulate_splits`), for accuracy over the large rank of $\mathbf{U}$.
  `transpose` moves the values through a square of 16 × 16 values in workgroup memory, one value per invocation, so that
  both its reads and its writes are consecutive in memory. The SVD of $B$ runs on the CPU in float64.
- `cell_spmm_t` and `col_reduce` then compute $\mathbf{U}_{\mathrm{proj}}^T (G\,\operatorname{diag}(s))$,
  `row_sums.wgsl` the sums of the rows of $\mathbf{V}$, from which $\bar{v}'$ follows, and `rows_combination.wgsl`
  computes $\mathbf{V}''$ from $\mathbf{V}$, the rows of $R$ and a row of ones.

The spatial highpass filter runs in batches of frames, a multiple of 8 frames that fits in 256 MiB:

```mermaid
flowchart TD
    v[("V")] --> ga["gather_columns: the batch's columns of V"]
    ga --> cs["cell_spmm: the frames U V"]
    cs --> br["blur_rows: rescale the frames and blur their rows"]
    br --> hp["highpass: blur the columns, f"]
    hp --> ct["cell_spmm_t and col_reduce: U_proj^T f"]
    ct --> tr["transpose: rows of the transpose of V'"]
    tr -- "next batch" --> ga
    tr -- "after the last batch" --> fin["transpose, row_sums and rows_combination: V''"]
    fin --> nv[("filtered V")]
```

- For a batch, `gather_columns.wgsl` takes the batch's columns of $\mathbf{V}$, `cell_spmm.wgsl` computes the frames
  $\mathbf{U}\mathbf{V}_{:,t}$, and `highpass.wgsl` filters them, one invocation per pixel. $K$ is the outer product of
  a 1D Gaussian with itself: the entry point `blur_rows` rescales the frames and blurs their rows with the 1D Gaussian,
  and `highpass` blurs the columns of the result and writes $f_t$ over the frames. `cell_spmm_t` and `col_reduce`
  project the filtered frames, and `transpose.wgsl` writes the projections into the rows of $\mathbf{V}'^T$. After the
  last batch, `transpose` gives $\mathbf{V}'$, and `row_sums` and `rows_combination` center it.
- For both filters, `cell_spmm` computes the new mean image $\mathbf{U}\bar{v}'$.

**Python.**

```python
filters = CompressionFilters()
compression, results = filters.filter_global_signal(compression, results, rank=20, num_oversamples=5)
compression, results = filters.filter_spatial_highpass(compression, results, filter_sigma=5)
```

`filter_global_signal(compression, compression_results, rank=3, num_oversamples=5, seed=0, omega=None)` and
`filter_spatial_highpass(compression, compression_results, filter_sigma=3)` take a compression as its
`CompressionBuffers` and its results, and return the filtered compression in the same two forms. The new
`CompressionBuffers` shares $\mathbf{U}$, $\mathbf{U}_{\mathrm{proj}}$ and their structures with the old one
(`CompressionBuffers.with_temporal`), and the new results have no trend, as masknmf's filtered `CompressionArray`s. The
global signal filter draws $\Omega$ on the GPU from `seed`, or takes it as `omega`.

---

## 5. Initialization

`Demixer.initialize_signals` in `_demixer.py` is masknmf's superpixel initialization. It finds new signals in the
residual of the current signals, or in $\mathbf{U}\mathbf{V}$ before the first pass of the demixing. masknmf demixes in
passes, and a pass is an initialization of signals, such as this one, followed by one run of `Demixer.demix`
(Section 6.1).

### Math

**Robust noise term.** $\eta$ is the 0.1 quantile, over the pixels, of the standard deviation of $\mathbf{U}\mathbf{V}$
over all frames. The correlation images use it too.

**Local correlation image.** The residual trace of pixel $x$ is

```math
e_x(t) = u_x^T \big(\mathbf{V} - q_0 q_1\big)_{:,t} - \sum_i a_{xi}\, c_i(t)
```

where the ring term is only subtracted with `carry_background`. With a `SplineDetrender`, each residual trace is
detrended first. masknmf keeps the frames in which the trace deviates from its median by at least $\theta$ times its
median absolute deviation, with $\theta$ = `mad_threshold`:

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

The local correlation image is computed one band at a time. A band is one row of cells, 16 rows of pixels, and only
the residual traces of its pixels are in memory at a time, one row of frames per pixel, the pixels row by row.

- `subtract_ring.wgsl` computes $\mathbf{V} - q_0 q_1$ into a temporary buffer. Each invocation computes 4 frames of 8
  rows, so that each value of $q_1$ that it reads is used for 8 rows.
- `residual_traces.wgsl` computes $e_x$ for the pixels of a band. Workgroup (f, c) has 128 invocations and computes the
  frames 32f to 32f + 31 for the pixels of cell c of the band. Each invocation computes two pixels of the cell, half a
  cell apart, orange here for invocation 1:

  ```mermaid
  block-beta
    columns 4
    p0["row 0, col 0: invocation 0"] p1["row 0, col 1: invocation 1"] p2["..."] p3["row 0, col 15: invocation 15"]
    pn0["..."] pn1["..."] pn2["..."] pn3["..."]
    q0["row 7, col 0: invocation 112"] q1["row 7, col 1: invocation 113"] q2["..."] q3["row 7, col 15: invocation 127"]
    r0["row 8, col 0: invocation 0"] r1["row 8, col 1: invocation 1"] r2["..."] r3["row 8, col 15: invocation 15"]
    rn0["..."] rn1["..."] rn2["..."] rn3["..."]
    s0["row 15, col 0: invocation 112"] s1["row 15, col 1: invocation 113"] s2["..."] s3["row 15, col 15: invocation 127"]
    classDef wgc fill:#4c78a8,color:#fff
    classDef invc fill:#f58518,color:#fff
    class p0,p2,p3,pn0,pn1,pn2,pn3,q0,q1,q2,q3,r0,r2,r3,rn0,rn1,rn2,rn3,s0,s1,s2,s3 wgc
    class p1,r1 invc
  ```

  The workgroup copies the 32 frames of $\mathbf{V} - q_0 q_1$ of the cell's columns of $\mathbf{U}$ into workgroup
  memory, 8 vec4s per column:

  ```mermaid
  block-beta
    columns 4
    k0["row cell_cols[0] of V - q0 q1: frames 32f to 32f + 3"] k0b["frames 32f + 4 to 32f + 7"] k0c["..."] k0d["frames 32f + 28 to 32f + 31"]
    k1["row cell_cols[1]: frames 32f to 32f + 3"] k1b["frames 32f + 4 to 32f + 7"] k1c["..."] k1d["frames 32f + 28 to 32f + 31"]
    kn["..."] knb["..."] knc["..."] knd["..."]
    classDef wmc fill:#54a24b,color:#fff
    class k0,k0b,k0c,k0d,k1,k1b,k1c,k1d,kn,knb,knc,knd wmc
  ```

  Each invocation walks the tile columns of the cell, and multiplies the values of its two pixels by the 8 vec4s of the
  column, so that each value in workgroup memory is read once for both pixels. It then subtracts $a_{xi}\, c_i$ for the
  entries of $\mathbf{A}$ at each of its pixels (`pixel_ptr`, Section 2.3).
- With a detrender, `SplineDetrender.encode` detrends the residual traces of the band in place (Section 4).
- `trace_statistics.wgsl` computes the median and the median absolute deviation of each trace, its mean over the kept
  frames and its normalizer. One workgroup handles one trace and holds it in registers, as 32-bit keys whose order is
  the order of the floats, at most 32 frames per invocation. The workgroup has `wg_size` invocations, the smallest power
  of two of at least 64 that holds the trace: 256 invocations for 4,187 frames, 1024 for 32,768 frames. Invocation
  `lid` holds the vec4s `lid`, `lid + wg_size` and so on of the frames, orange for invocation 0:

  ```mermaid
  block-beta
    columns 4
    a0["frames 0 to 3: invocation 0"] a1["frames 4 to 7: invocation 1"] a2["..."] a3["invocation wg_size - 1"]
    b0["frames 4 wg_size to 4 wg_size + 3: invocation 0"] b1["invocation 1"] b2["..."] b3["invocation wg_size - 1"]
    c0["..."] c1["..."] c2["..."] c3["..."]
    classDef wgc fill:#4c78a8,color:#fff
    classDef invc fill:#f58518,color:#fff
    class a1,a2,a3,b1,b2,b3,c1,c2,c3 wgc
    class a0,b0,c0 invc
  ```

  It finds a median bit by bit from the highest bit, as in radix select: for each bit, every invocation counts its keys
  below the prefix with the bit set, and subgroup sums add the counts of the workgroup. After 12 bits, when at most as
  many keys as invocations still share the prefix, it moves them into workgroup memory, one per invocation, so that each
  later count is one comparison per invocation:

  ```mermaid
  flowchart LR
      k[("the trace, as keys in registers")] --> h["bits 31 to 20: count all keys"]
      h --> c["the keys that share the prefix into workgroup memory"]
      c --> l["bits 19 to 0: one key per invocation"]
      l --> m["the median, then the MAD from the keys of the absolute deviations"]
      m --> s[("median, threshold, mean and normalizer")]
  ```

- `neighbor_correlations.wgsl` computes $\sum_t \tilde{e}_x(t)\, \tilde{e}_{x'}(t)$ for each pixel $x$ of a band and its
  neighbours $x'$ to the left, above, above left and above right, so that each pair of neighbours is computed once.
  The frames are split into 8 ranges of consecutive frames (`n_frame_groups`), and `neighbor_average` adds the sums of
  the 8 ranges. Workgroup (g, c) has one invocation per pixel of cell c of the band and sums over range g. It normalizes
  the traces of the cell, of the row above the cell and of the columns to its left and right, 17 × 18 pixels, as it
  copies them into workgroup memory, 32 frames at a time. In this diagram the boxes are these pixels, and the
  invocation of the pixel in row 1 and column 0 of the cell reads the orange ones:

  ```mermaid
  block-beta
    columns 5
    a0["row above, col -1"] a1["row above, col 0"] a2["row above, col 1"] a3["..."] a4["row above, col 16"]
    b0["row 0, col -1"] b1["row 0, col 0"] b2["row 0, col 1"] b3["..."] b4["row 0, col 16"]
    c0["row 1, col -1"] c1["row 1, col 0"] c2["row 1, col 1"] c3["..."] c4["row 1, col 16"]
    d0["..."] d1["..."] d2["..."] d3["..."] d4["..."]
    e0["row 15, col -1"] e1["row 15, col 0"] e2["row 15, col 1"] e3["..."] e4["row 15, col 16"]
    classDef wmc fill:#54a24b,color:#fff
    classDef invc fill:#f58518,color:#fff
    class a0,a1,a2,a3,a4,b3,b4,c2,c3,c4,d0,d1,d2,d3,d4,e0,e1,e2,e3,e4 wmc
    class b0,b1,b2,c0,c1 invc
  ```

  The row above a band is the last row of the previous band, which is copied after each band.
- `neighbor_average.wgsl` computes the mean over the neighbours of each pixel, one invocation per pixel.
- `local_peaks.wgsl` marks the peaks, one invocation per pixel.
- `a_spmv.wgsl` computes masknmf's static baseline of the superpixels from the mean image and the means of the traces,
  one invocation per pixel.
- `trace_products.wgsl` computes the products of the traces of the superpixels of each patch, for their Gram matrix.
  Each workgroup handles one superpixel, and reads its trace once for up to 4 other traces: each invocation adds the
  products of every 256th vec4 of frames, and `workgroup_sum` adds those of the workgroup (Section 1.6).

The robust noise term uses the kernels of the correlation images (Section 6.5).

### Python

```python
demixer = Demixer(compression, compression_results)   # compression_results from load_compression
signals = demixer.initialize_signals()                # the old signals followed by the pure superpixels
image, superpixels, pure = demixer.get_superpixels()
```

`initialize_signals(mad_threshold=1, mad_correlation_threshold=0.9, min_peak_distance=3, residual_threshold=0.3,
patch_size=(100, 100), detrender=None, sign="unconstrained", carry_background=False)` runs these steps:

1. Without `carry_background`, it takes the signals of the last pass without their ring term. The robust noise term is
   `CorrelationImages.robust_noise`, computed once when the `Demixer` is created.
2. `LocalCorrelationImage.compute(noise, mad_threshold, sign, signals, detrender)` in `_local_correlation.py`, after a
   pass and when `mad_threshold` or `carry_background` changed since the last call; masknmf ignores a change of `sign`
   or `detrender`. It runs `residual_traces`, the detrender, `trace_statistics` and `neighbor_correlations` band by
   band, one row of cells at a time, and then `neighbor_average`.
3. `_get_superpixels` runs `local_peaks` and reads the peaks back.
4. `_update_superpixels` appends the one-pixel signals with `_extend_signals`, calls `HALS.set_signals`, computes
   masknmf's baseline with `row_sums` and `a_spmv`, and records `HALS.temporal_update` and `HALS.spatial_update`, all in
   one command encoder.
5. `_select_pure_superpixels` builds the patches and the pairs of superpixels of each patch on the CPU (`get_patches`,
   `get_patch_pairs`), computes the products of their traces with `trace_products`, and selects the pure superpixels
   with `select_pure_superpixels`, which runs `successive_projection` in float64 for each patch.
6. It appends the pure superpixels to the old signals with `_extend_signals`, and copies their footprints and traces
   with `encode_copy`. With `carry_background`, the new signals keep the ring term of the old ones.

```mermaid
flowchart TD
    subgraph band ["LocalCorrelationImage.compute, for each band of 16 rows"]
        rt["residual_traces"] --> dt["SplineDetrender.encode<br/>with a detrender"] --> ts["trace_statistics"] --> nc["neighbor_correlations"]
    end
    noise["robust noise term<br/>CorrelationImages.robust_noise"] --> ts
    nc --> na["neighbor_average"] --> lp["local_peaks"]
    lp --> hu["one-pixel signals, a_spmv,<br/>HALS temporal_update, spatial_update"]
    hu --> tp["trace_products for each patch"] --> spa["successive_projection on the CPU"]
    spa --> out["old signals and pure superpixels"]
```

### Custom initialization

`Demixer.initialize_signals_custom(spatial_footprints, temporal_footprints, c_nonneg=True)` is masknmf's custom
initialization (`_initialize_signals_custom`, `process_custom_signals`): the new signals are given footprints and traces
instead of superpixels. The 1p pipeline uses it to start the demixing of the compression from the signals that it found
on the filtered compression (Section 7).

**Math.** The entries of the footprints, explicit zeros included, are the supports of the new signals. The traces come
from another movie, so masknmf first scales them to this one. It fits a scale $m_i$ for each trace and a baseline $b$
that minimize

```math
\big\lVert \mathbf{U}\mathbf{V} - \mathbf{A}\,\operatorname{diag}(m)\,\mathbf{C} - b\,\mathbf{1}^T \big\rVert^2
```

(`alternating_least_squares_affine_fit`). It starts from $m = \mathbf{1}$ and $b = \mathbf{1}$ and repeats 25 times: a
step of coordinate descent on the scales, group by group, each clipped at 0 with `c_nonneg`,

```math
m_i \leftarrow m_i + \frac{(a_i^T \mathbf{U}\mathbf{V}) \cdot c_i - (a_i \cdot b)(c_i \cdot \mathbf{1})
- \sum_j (a_i \cdot a_j)(c_i \cdot c_j)\, m_j}{\lVert a_i \rVert^2\, \lVert c_i \rVert^2}
```

and then the baseline of these scales, the mean over the frames of the rest of the movie:

```math
b = \frac{1}{T}\big(\mathbf{U}\mathbf{V} - \mathbf{A}\,\operatorname{diag}(m)\,\mathbf{C}\big)\mathbf{1}
```

The groups are masknmf's colors of the overlap graph of $\mathbf{A}$ in groups of at most 1500 signals (Section 2.3),
and the signals of a group take their steps together. The traces become $m_i c_i$, and the signals whose scaled trace
is 0 are dropped.

**Python.** One GEMM on the GPU computes $W = \mathbf{V}\mathbf{C}^T$ over the frames, in 8 splits added into $W$
(`accumulate_splits`), so that $(a_i^T \mathbf{U}\mathbf{V}) \cdot c_i = (a_i^T \mathbf{U})\, W_{:,i}$, with
$a_i^T \mathbf{U}$ from the rows of $\mathbf{U}$ at the pixels of the supports. Everything else runs on the CPU in
float64 (`_fit_affine_scales`), with $a_i \cdot b$ from the mean of $\mathbf{U}\mathbf{V}$ over the frames, which
`CorrelationImages` has. The new signals follow the signals of the last pass, without their ring term, as masknmf's
`append_signals` places them, and $b$ is 0. masknmf's initialization without traces is not ported.

---

## 6. Demixing

### 6.1 A pass

masknmf demixes in passes. A pass is an initialization of signals (Section 5) followed by one run of `Demixer.demix`,
which runs `maxiter` iterations and then computes the outputs of the pass. `Demixer.demix(signals, maxiter=25, ...)` is
a generator: each `next()` runs one iteration, and after the last iteration it computes the outputs of the pass.

```python
iterations = demixer.demix(signals)
for iteration in iterations:          # run_demixer.py calls next() once per rendered frame
    frames.set_signals(demixer.signals)
results = demixer.get_results()       # a masknmf DemixingResults
```

At the start of a pass, `demix` drops the ring term of the signals unless `carry_background`, as masknmf's
`SignalDemixer.demix` does, sets $b$ to 0, creates a new `FluctuatingBaseline` if the downsampling factor or the ring
radius changed, and calls `_set_signals`. masknmf multiplies its static baseline by 0 in its loop, which is why
$b$ is 0. In each iteration it calls `_update_ring_term` (from `ring_model_start_pt` on) and `_update_signals`, and
every `update_frequency` (4) iterations `_update_supports`. With `reassign_background`, the last iteration first moves
the part of the background that a Laplacian of the footprints attributes to the signals into their traces
(`FluctuatingBaseline.reassign_background_to_signal`), when the ring model runs and the signals have a ring term, and
its support update does not merge. Each change of the supports gives new `SignalBuffers`, which `_set_signals` gives to
`HALS` and `FluctuatingBaseline`.

```mermaid
flowchart TD
    start["start of a pass<br/>ring term dropped, b = 0, set_signals"] --> ring
    ring["ring model: FluctuatingBaseline.update<br/>q0, q1"] --> spatial["HALS spatial update, sums of A"]
    spatial --> temporal["HALS temporal update, sums of C"]
    temporal --> zeros["delete signals whose footprint or trace is 0"]
    zeros --> every{"every 4th iteration"}
    every -- "yes" --> supports["merge test, merge, residual images,<br/>deletion, mask expansion"]
    every -- "no" --> nxt["next iteration"]
    supports --> nxt
    nxt --> ring
    nxt --> last["after the last iteration<br/>residual images, background images,<br/>global residual correlation image"]
```

### 6.2 The ring model of the background

masknmf estimates the background in every iteration with `fluctuating_baseline_update`. `FluctuatingBaseline` in
`_background.py` computes it.

**Math.** $\mathrm{ds}$ denotes the mean over square bins of pixels, whose side is `background_downsampling_factor` of
`demix`: 20 pixels by default, and 50 in the 1p pipeline. The downsampled residual is
$M = \mathrm{ds}(\mathbf{U}\mathbf{V}) - \mathrm{ds}(\mathbf{A})\,\mathbf{C}$, since $b = 0$: $625 \times T$ for
$512 \times 512$ pixels and bins of $20 \times 20$ pixels.

1. A randomized SVD of $M$ with $r_q + 5$ random columns $\Omega$: $Q$ from the QR decomposition of $M\Omega$, and $N$,
   the right singular vectors of $Q^T M$, computed from its Gram matrix.
2. The residual projected onto $N$,
   $(\mathbf{U}\mathbf{V} - \mathbf{A}\mathbf{C}) N^T = \mathbf{U}(\mathbf{V} N^T) - \mathbf{A}(\mathbf{C} N^T)$, and
   $W$, its right singular vectors, computed from its Gram matrix. With $W_1$ the first $r_q$ columns of $W$,
   $q_1 = W_1^T N$.
3. The spatial part of the background, projected onto the spatial basis of the compression:
   $H = \mathbf{U}\mathbf{U}_{\mathrm{proj}}^T (\mathbf{U}\mathbf{V} - \mathbf{A}\mathbf{C}) N^T W_1$, $p \times r_q$.
4. The ring model. With $H_x$ the row of $H$ of pixel $x$, $(\mathcal{R}H)_x$ is the sum of the rows of $H$ of the
   pixels whose distance from $x$ is within 0.5 pixels of `ring_radius`, 10 pixels by default and 50 in the 1p pipeline.
   Each pixel gets the weight $\gamma_x = \langle (\mathcal{R}H)_x, H_x \rangle / \lVert (\mathcal{R}H)_x \rVert^2$, and
   $q_0 = \mathbf{U}_{\mathrm{proj}}^T \operatorname{diag}(\gamma)\, \mathcal{R}H$.

The background movie is $\mathbf{U} q_0 q_1$. When $r_q$ is not known, at the start of a pass whose signals have no ring
term and after each support update with `min_brightness`, step 1 first runs with 305 columns, and $r_q$ is the number of
singular values of step 2 that hold 99% of the sum of their squares. $\mathbf{U}$ and $\mathbf{V}$ do not change during
the demixing, so `FluctuatingBaseline.__init__` computes $\mathrm{ds}(\mathbf{U})\mathbf{V}$ once, and step 1 only
multiplies this $625 \times T$ matrix.

**Kernels.** One update runs these kernels, with the factorizations on the CPU between them. `_svd` runs steps 1 and 2,
and with $Z = \mathbf{U}_{\mathrm{proj}}^T (\mathbf{U}\mathbf{V} - \mathbf{A}\mathbf{C}) N^T W_1$ step 3 is
$H = \mathbf{U} Z$:

```mermaid
flowchart TD
    m["a_downsample, rows_combination and transpose: M and its transpose"] --> y["normal and gemm_nt: M Omega"]
    y --> qr("QR decomposition: Q")
    qr --> r["gemm_nt: Q^T M, gram: its Gram matrix"]
    r --> e1("eigendecomposition: N")
    e1 --> v["gemm_nt: N, V N^T and C N^T"]
    v --> l["cell_spmm: the projected residual, gram: its Gram matrix"]
    l --> e2("eigendecomposition: W")
    e2 --> z["cell_spmm_t, col_reduce and gemm_nt: Z"]
    z --> h["cell_spmm: H"]
    h --> ring["ring and ring_weights: R H and the weights"]
    ring --> q0["cell_spmm_t and col_reduce: q0"]
    e2 --> q1["gemm_nt: q1 and its transpose"]
```

- `rows_combination.wgsl` computes $\mathrm{ds}(\mathbf{U})\mathbf{V}$ once and $M$ in each update. `a_downsample.wgsl`
  computes $\mathrm{ds}(\mathbf{A})$, one value per bin and signal, and `transpose.wgsl` computes $M^T$.
- `normal.wgsl` writes $\Omega^T$.
- `gemm_nt.wgsl` computes the dense products: $M\Omega$, $Q^T M$, $N$, $\mathbf{V} N^T$, $\mathbf{C} N^T$, the product
  of step 3 with $W_1$, $q_1$ and $q_1^T$.
- `gram.wgsl` computes the Gram matrices (Section 1.5), or `gemm_nt.wgsl` when they have more rows than it takes.
- `cell_spmm.wgsl` (Section 2.4) computes the transpose of the projected residual of step 2,
  $\mathbf{U}(\mathbf{V} N^T) - \mathbf{A}(\mathbf{C} N^T)$, and $H$.
- `cell_spmm_t.wgsl` and `col_reduce.wgsl` (Section 2.4) multiply $\mathbf{U}_{\mathrm{proj}}^T$ by the projected
  residual for $Z$, and by $\mathcal{R}H$ with the weights $\gamma_x$ as `scale` for $q_0$.
- The `ring` kernel computes $\mathcal{R}H$. `ring_wgsl(radius)` generates it with the taps of the ring at constant
  offsets, since in a loop over the taps most of the instructions load the taps and run the loop. The kernel splits
  each column j of $H$, one of its $r_q$ columns, as an image into rectangles of 16 rows and 64 columns of pixels.
  Workgroup (x, y, j) is one subgroup of 64 invocations and computes the rectangle in column x and row y of the
  rectangles of column j, one column of pixels of the rectangle per invocation. The rings of the rectangle's pixels
  reach `radius` rows above and below the rectangle and `radius` columns to its left and right, so the workgroup reads
  these pixels of the image, 0 outside the frame:

  ```mermaid
  block-beta
    columns 3
    a["radius rows above, radius columns left"] b["radius rows above the rectangle"] c["radius rows above, radius columns right"]
    d["radius columns left of the rectangle"] e["the rectangle: 16 rows, 64 columns"] f["radius columns right of the rectangle"]
    g["radius rows below, radius columns left"] h["radius rows below the rectangle"] i["radius rows below, radius columns right"]
    classDef wgc fill:#4c78a8,color:#fff
    class a,b,c,d,e,f,g,h,i wgc
  ```

  It copies these rows into workgroup memory one at a time, alternating between two arrays of one row, and each pixel
  whose ring crosses the row adds its taps in that row. `ring_weights.wgsl` then computes the weights $\gamma_x$, one
  invocation per pixel.

The QR decomposition of $M\Omega$ and the eigendecompositions of the Gram matrices, of size
$(r_q + 5) \times (r_q + 5)$, run on the CPU in float64.

**Python.** `FluctuatingBaseline(compression, u, downsampling_factor=20, ring_radius=10, background_sketch=300)` takes
the compression and masknmf's $\mathbf{U}$ as a sparse tensor. `set_signals(signals)` builds the pairs of bins and
signals of $\mathrm{ds}(\mathbf{A})$ with `downsample_bins`. `update(background_rank, seed)` runs steps 1 to 4, writes
$q_0$, $q_1$ and $q_1^T$ into the ring term buffers of the signals with `set_ring_term_buffers`, and returns $r_q$.
`_svd` runs steps 1 and 2, `ring_taps(radius)` returns the offsets of the pixels of the ring, and `ring_wgsl(radius)`
the ring kernel for them. `Demixer._update_ring_term` calls `update`, and calls `HALS.set_signals` when the padded rank
changed.

`reassign_background_to_signal(laplacian_offset, c_nonneg)` is masknmf's `reassign_background_to_signal`. With $L$ the
Laplacian of `apply_laplacian`, it adds $X q_1$ to $\mathbf{C}$, with
$X = (\mathbf{A}^T L \mathbf{A})^{-1} \mathbf{A}^T L \mathbf{U} q_0$, clipped at 0 with `c_nonneg`. $\mathbf{A}^T L$,
$\mathbf{A}^T L \mathbf{A}$ and $X$ are computed in float64 on the CPU, $(\mathbf{U} q_0)^T$ and
$\mathbf{A}^T L \mathbf{U} q_0$ on the GPU with `gather_columns`, `cell_spmm` and `a_spmm_t`. A GEMM computes $X q_1$,
and `x_add_y.wgsl` adds it to $\mathbf{C}$.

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
product (SDDMM). `HALS.spatial_update` records these kernels, `gemm_nt` only when the signals have a ring term:

```mermaid
flowchart TD
    c[("C, k x T")] --> tg["temporal_gram"]
    tg --> sums[("c_sum, c_sq: c_i . 1 and c_i . c_i<br/>gram: c_i . c_j for each edge (i, j)")]
    c --> rc["gemm_nt"]
    q1[("q1, r_q x T")] --> rc
    rc --> ringc[("ring_c: C q1^T, k x r_q")]
    v[("V, r x T")] --> df["spatial_hals_diff"]
    c --> df
    q0[("q0, r x r_q")] --> df
    ringc --> df
    sums --> df
    df --> diff[("diff: the entries of each Delta_i,<br/>one value per pair and column of its block")]
    diff --> sh["spatial_hals<br/>one dispatch per group"]
    u[("U, the tiles of the cells")] --> sh
    sums --> sh
    b[("b")] --> sh
    a[("A, a_values")] <--> sh
```

**`temporal_gram.wgsl`** computes $c_i \cdot \mathbf{1}$, $c_i \cdot c_i$ and $c_i \cdot c_j$ for the edges
$(i, j)$ of the overlap graph (Section 2.3). One workgroup of 256 invocations handles signal $i$. Invocation `lid` adds
the products of the vec4s `lid`, `lid + 256` and so on of the frames, and `workgroup_sum` adds those of the workgroup
(Section 1.6). The workgroup reads $c_i$ once for the sums, and once for every 4 neighbours $j > i$ (`upper_ptr`,
`upper_edges`). It writes each product into both edges $(i, j)$ and $(j, i)$ (`neighbor_reverse`). For the neighbours
$j_1$ to $j_4$, the rows are far apart in memory, and invocation 0 reads the orange vec4s:

```mermaid
block-beta
  columns 5
  a0["c_i: frames 0 to 3"] a1["frames 4 to 1023"] a2["frames 1024 to 1027"] a3["frames 1028 to 2047"] a4["..."]
  b0["c_j1: frames 0 to 3"] b1["frames 4 to 1023"] b2["frames 1024 to 1027"] b3["frames 1028 to 2047"] b4["..."]
  c0["..."] c1["..."] c2["..."] c3["..."] c4["..."]
  d0["c_j4: frames 0 to 3"] d1["frames 4 to 1023"] d2["frames 1024 to 1027"] d3["frames 1028 to 2047"] d4["..."]
  classDef wgc fill:#4c78a8,color:#fff
  classDef invc fill:#f58518,color:#fff
  class a1,a3,a4,b1,b3,b4,c1,c3,c4,d1,d3,d4 wgc
  class a0,a2,b0,b2,c0,c2,d0,d2 invc
```

**`gemm_nt.wgsl`** computes $\mathbf{C} q_1^T$ (Section 1.5).

**`spatial_hals_diff.wgsl`** computes the entries of $\Delta_i$. Entry $l$ is the dot product of row $l$ of
$\mathbf{V}$ with $c_i$, minus the dot product of row $l$ of $q_0$ with row $i$ of $\mathbf{C} q_1^T$, divided by
$c_i \cdot c_i$. `compute_diff_structures` builds its work items from superblocks. A superblock is a square of
$2 \times 2$ blocks. The blocks start at every cell (Section 2.2), so the superblocks partition the grid of the cells
where the blocks start. In this diagram the boxes are the blocks, by the cell where they start, and each color is one
superblock:

```mermaid
block-beta
  columns 4
  b00["block at cell (0, 0), superblock (0, 0)"] b01["block at cell (0, 1), superblock (0, 0)"] b02["block at cell (0, 2), superblock (0, 1)"] b03["block at cell (0, 3), superblock (0, 1)"]
  b10["block at cell (1, 0), superblock (0, 0)"] b11["block at cell (1, 1), superblock (0, 0)"] b12["block at cell (1, 2), superblock (0, 1)"] b13["block at cell (1, 3), superblock (0, 1)"]
  b20["block at cell (2, 0), superblock (1, 0)"] b21["block at cell (2, 1), superblock (1, 0)"] b22["block at cell (2, 2), superblock (1, 1)"] b23["block at cell (2, 3), superblock (1, 1)"]
  b30["block at cell (3, 0), superblock (1, 0)"] b31["block at cell (3, 1), superblock (1, 0)"] b32["block at cell (3, 2), superblock (1, 1)"] b33["block at cell (3, 3), superblock (1, 1)"]
  classDef s0 fill:#b279a2,color:#fff
  classDef s1 fill:#72b7b2,color:#fff
  classDef s2 fill:#9d755d,color:#fff
  classDef s3 fill:#e45756,color:#fff
  class b00,b01,b10,b11 s0
  class b02,b03,b12,b13 s1
  class b20,b21,b30,b31 s2
  class b22,b23,b32,b33 s3
```

A work item is a superblock and up to 32 of the signals that overlap its blocks, and a superblock with more signals has
several work items. The rows of $\mathbf{V}$ of a work item are the columns of $\mathbf{U}$ of the blocks that overlap
one of its signals, block after block, at most 80 rows for blocks of 20 columns. One workgroup of 256 invocations
computes one work item, the dot products of each of its rows of $\mathbf{V}$ with each of its traces. It goes through
the frames in chunks of 32 frames, 8 vec4s (`chunk4`, set by `diff_chunk4` of `HALS.default_tuning`), which it stages
in workgroup memory, so it reads each of these rows and traces once.

The dot products of a work item form a matrix with one row per row of $\mathbf{V}$ of the work item and one column per
signal. Each invocation computes a submatrix of 4 × 4 of them, 4 rows of $\mathbf{V}$ with 4 traces, as 16 sums of
vec4s in registers (`RegisterTile` in the code). Each step of a submatrix reads 8 vec4s from workgroup memory and does
64 FMAs. With `n_tiles` the number of submatrices of the work item, invocation `lid` computes submatrix
`lid % n_tiles`. When the work item has few submatrices, several invocations share a submatrix and split the vec4s of
each chunk: invocation `lid` is lane `lid / n_tiles` of its submatrix, and a submatrix has
`n_lanes = min(256 / n_tiles, chunk4)` lanes. The invocations of higher lanes only stage data. For a work item of two
blocks of 20 columns and 8 signals, 20 submatrices of 8 lanes, invocation 1 computes the orange submatrix, and the
invocations 21, 41, ..., 141 are its other lanes:

```mermaid
block-beta
  columns 3
  space s0["signals 0 to 3"] s1["signals 4 to 7"]
  r0["rows 0 to 3, first block"] t0["submatrix 0"] t10["submatrix 10"]
  r1["rows 4 to 7, first block"] t1["submatrix 1: invocation 1"] t11["submatrix 11"]
  r2["..."] t2["..."] t12["..."]
  r4["rows 16 to 19, first block"] t4["submatrix 4"] t14["submatrix 14"]
  r5["rows 20 to 23, second block"] t5["submatrix 5"] t15["submatrix 15"]
  r6["..."] t6["..."] t16["..."]
  r9["rows 36 to 39, second block"] t9["submatrix 9"] t19["submatrix 19"]
  classDef wgc fill:#4c78a8,color:#fff
  classDef invc fill:#f58518,color:#fff
  class t0,t10,t11,t2,t12,t4,t14,t5,t15,t6,t16,t9,t19 wgc
  class t1 invc
```

A work item of four blocks of 20 columns and 32 signals has 160 submatrices of one lane.

The workgroup stages a chunk into `v_tile` and `c_tile`. Each invocation loads vec4 `lid % 8` of the chunk in up to 8
rows: for blocks of 20 columns, in 3 rows of $\mathbf{V}$ and 1 trace, and `v_tile` has the 96 rows, `v_rows`, that
these loads cover. A row in workgroup memory is the chunk's 8 vec4s and one vec4 of padding against bank conflicts. The
rows are in the order of `quad_major`: first the rows 0, 4, 8 and so on, then the rows 1, 5, 9 and so on, then the rows
2, 6, 10 and so on, and last the rows 3, 7, 11 and so on, `v_rows / 4` rows each. So the 4 rows of a submatrix are
`v_rows / 4` positions apart, and the invocations of adjacent submatrices read adjacent positions. In the example, lane
0 of submatrix 1 reads the orange vec4s of `v_tile`, vec4 0 of the rows 4 to 7:

```mermaid
block-beta
  columns 5
  a0["position 0, row 0: vec4 0"] a1["vec4 1"] a2["..."] a3["vec4 7"] a4["padding"]
  b0["position 1, row 4: vec4 0"] b1["vec4 1"] b2["..."] b3["vec4 7"] b4["padding"]
  c0["..."] c1["..."] c2["..."] c3["..."] c4["..."]
  d0["position 24, row 1: vec4 0"] d1["vec4 1"] d2["..."] d3["vec4 7"] d4["padding"]
  e0["position 25, row 5: vec4 0"] e1["vec4 1"] e2["..."] e3["vec4 7"] e4["padding"]
  f0["..."] f1["..."] f2["..."] f3["..."] f4["..."]
  g0["position 48, row 2: vec4 0"] g1["vec4 1"] g2["..."] g3["vec4 7"] g4["padding"]
  h0["position 49, row 6: vec4 0"] h1["vec4 1"] h2["..."] h3["vec4 7"] h4["padding"]
  i0["..."] i1["..."] i2["..."] i3["..."] i4["..."]
  j0["position 72, row 3: vec4 0"] j1["vec4 1"] j2["..."] j3["vec4 7"] j4["padding"]
  k0["position 73, row 7: vec4 0"] k1["vec4 1"] k2["..."] k3["vec4 7"] k4["padding"]
  l0["..."] l1["..."] l2["..."] l3["..."] l4["..."]
  classDef wmc fill:#54a24b,color:#fff
  classDef invc fill:#f58518,color:#fff
  class a0,a1,a2,a3,a4,b1,b2,b3,b4,c0,c1,c2,c3,c4,d0,d1,d2,d3,d4,e1,e2,e3,e4,f0,f1,f2,f3,f4 wmc
  class g0,g1,g2,g3,g4,h1,h2,h3,h4,i0,i1,i2,i3,i4,j0,j1,j2,j3,j4,k1,k2,k3,k4,l0,l1,l2,l3,l4 wmc
  class b0,e0,h0,k0 invc
```

`c_tile` holds the 32 traces in the same way, and submatrix 1, signals 0 to 3, reads its positions 0, 8, 16 and 24.
While the workgroup computes one chunk, each invocation loads its vec4s of the next chunk into registers, so that the
loads from memory are in flight during the FMAs:

```mermaid
flowchart TD
    l0["load the vec4s of chunk 0 into registers"] --> s["store the chunk into v_tile and c_tile, 0 beyond the last frame"]
    s --> b1["workgroupBarrier"]
    b1 --> l1["load the vec4s of the next chunk into registers"]
    l1 --> f["each lane adds the products of its vec4s of the chunk to its submatrix"]
    f --> b2["workgroupBarrier"]
    b2 -- "next chunk" --> s
    b2 -- "after the last chunk" --> ring["subtract the products of the rows of q0 and of C q1^T, over r_q"]
    ring --> lanes["add the lanes of each submatrix through v_tile"]
    lanes --> w[("diff: lane 0 writes the 16 values divided by c_i . c_i")]
```

A lane sums the products of a chunk per component of the vec4s, adds the 4 components to `sums` after each chunk, and
adds `sums` to `totals` after every 16 chunks. These three levels of sums keep the float32 rounding error of sums over
thousands of frames small. The lanes compute the ring term in the same submatrices, over the $r_q$ columns of $q_0$ and
of $\mathbf{C} q_1^T$, which they read from memory. Lane 0 writes a value only where its signal overlaps the block of
its row, at the offset of the pair in `diff` (`item_pair_offsets`, Section 2.3).

**`spatial_hals.wgsl`** updates the footprints of a group, one dispatch per group. A workgroup of 64 invocations
handles up to 64 entries of one signal (`compute_spatial_items`), one per invocation, so the entries of a large
footprint are spread over many workgroups: a footprint of 5,000 pixels runs in 79 workgroups. For example, a group with
a footprint of 151 pixels and one of 41 pixels runs in these 4 workgroups, one of them blue:

```mermaid
block-beta
  columns 4
  i0["signal 3, footprint pixels 0 to 63"] i1["signal 3, footprint pixels 64 to 127"] i2["signal 3, footprint pixels 128 to 150"] i3["signal 8, footprint pixels 0 to 40"]
  classDef wgc fill:#4c78a8,color:#fff
  class i1 wgc
```

The workgroup copies four arrays into workgroup memory, one row of this diagram each: the blocks of the pairs of its
signal $i$ and the starts of their values in `diff`, and the neighbours $j$ of $i$ with their weights
$c_j \cdot c_i / \lVert c_i \rVert^2$:

```mermaid
block-beta
  columns 4
  b0["signal_blocks: block of pair 0 of i"] b1["block of pair 1"] b2["..."] b3["block of the last pair"]
  o0["signal_block_offsets: start of the values of pair 0 in diff"] o1["of pair 1"] o2["..."] o3["of the last pair"]
  n0["neighbor_ids: neighbour 0 of i"] n1["neighbour 1"] n2["..."] n3["the last neighbour"]
  w0["neighbor_ctc: the weight of neighbour 0"] w1["of neighbour 1"] w2["..."] w3["of the last neighbour"]
  classDef wmc fill:#54a24b,color:#fff
  class b0,b1,b2,b3,o0,o1,o2,o3,n0,n1,n2,n3,w0,w1,w2,w3 wmc
```

Their size is a power of two, at least the largest number of pairs or of neighbours of a signal (`HALS.set_signals`).
Invocation `lid` updates entry `lid` of the work item, at pixel $x$. It computes $(\mathbf{U}\Delta_i)_x$ from the tile
of the pixel's cell (Section 2.2). The cell's columns are the columns of its blocks, block after block, and the values
of a pair in `diff` follow the columns of its block. So for each block the invocation finds the pair with a binary
search in `signal_blocks`, and multiplies the pixel's values in the block's tile columns by the pair's values, in order.
For a pixel of cell (1, 1), the upper row is the pixel's values in the cell's tile columns, and the lower row the values
of `diff` that they multiply, far apart in memory:

```mermaid
block-beta
  columns 4
  t0["tile columns of the block at cell (0, 0), at x"] t1["of the block at cell (0, 1)"] t2["of the block at cell (1, 0)"] t3["of the block at cell (1, 1)"]
  d0["values of the pair of i and the block at cell (0, 0)"] d1["of the block at cell (0, 1)"] d2["of the block at cell (1, 0)"] d3["of the block at cell (1, 1)"]
  classDef invc fill:#f58518,color:#fff
  class t0,t1,t2,t3,d0,d1,d2,d3 invc
```

It then computes the sum over $j$ from the entries of $\mathbf{A}$ at $x$ (`pixel_ptr`, Section 2.3), with the weight
1 for $i$ and the weight in `neighbor_ctc` for the other signals, and writes the new $a_{xi}$. The signals of a group do
not overlap, so the entries of the other signals at $x$ do not change during the group.

### 6.4 HALS temporal update

masknmf's `temporal_update_hals` updates each signal $i$ in each frame $t$:

```math
c_i(t) \leftarrow \max\Big(0,\ c_i(t) + \frac{\big(a_i^T \mathbf{U}\mathbf{V}\big)_t - \big(a_i^T \mathbf{U} q_0 q_1\big)_t
- a_i \cdot b - \sum_j (a_i \cdot a_j)\, c_j(t)}{\lVert a_i \rVert^2}\Big)
```

where $j$ runs over $i$ and the signals that overlap it. `temporal_hals` clips at 0 only with `c_nonneg`, the default
of `Demixer.demix`. $a_i^T \mathbf{U}$ is nonzero only for the columns of the blocks that overlap the support of $i$.
Its product with $\mathbf{V}$ is computed in parts, one row of partial sums per signal and superblock of $4 \times 4$
blocks, and `temporal_hals` adds the parts. `HALS.temporal_update` records these kernels, `gemm_nn` only when the
signals have a ring term:

```mermaid
flowchart TD
    a[("A: a_ptr, a_pixels, a_values")] --> tw["temporal_hals_w"]
    u[("U, the tiles of the cells")] --> tw
    tw --> w[("w: a_i^T U, one value per pair and column of its block")]
    w --> pr["temporal_hals_projection"]
    a --> pr
    q0[("q0, r x r_q")] --> pr
    b[("b")] --> pr
    pr --> rw[("ring_w: a_i^T U q0, k x r_q")]
    pr --> ab[("atb, a_sq: a_i . b and a_i . a_i<br/>ata: a_i . a_j for each edge (i, j)")]
    rw --> gn["gemm_nn"]
    q1[("q1, r_q x T")] --> gn
    gn --> rt[("ring_term: a_i^T U q0 q1, k x T")]
    w --> pa["temporal_hals_partials"]
    v[("V, r x T")] --> pa
    pa --> part[("partial: one row per signal and superblock")]
    part --> th["temporal_hals<br/>one dispatch per group"]
    rt --> th
    ab --> th
    c[("C, k x T")] <--> th
```

**`temporal_hals_w.wgsl`** computes $a_i^T \mathbf{U}$ at the columns of the blocks that overlap the support of $i$, and
writes it into the weights `w` of `temporal_hals_partials`. Its value at a column of a block only involves the pixels of
$a_i$ in that block, so one workgroup of 64 invocations handles one pair of a signal and a block (`pair_signals`,
`pair_blocks`), and invocation `lid` computes column `lid` of the block. A footprint in cells (1, 1) and (1, 2), for
example, overlaps the six blocks at cells (0, 0), (0, 1), (0, 2), (1, 0), (1, 1) and (1, 2), so six workgroups compute
its values.

The workgroup first finds where the block's columns start among the columns of each of its 4 cells, with a binary
search in `cell_cols`, and keeps these positions in workgroup memory, `cell_starts`. The entries of $a_i$ are sorted by
pixel, so its pixels in the block are among the entries from the first pixel of the block to its last one, which two
binary searches find. In this diagram the boxes are the pixels of the frame in the rows of the block, and the workgroup
walks the entries of $a_i$ at the blue pixels:

```mermaid
block-beta
  columns 3
  a0["first row of the block: left of the block"] a1["the block's columns"] a2["right of the block"]
  b0["the rows between: left of the block"] b1["the block's columns"] b2["right of the block"]
  c0["last row of the block: left of the block"] c1["the block's columns"] c2["right of the block"]
  classDef wgc fill:#4c78a8,color:#fff
  class a1,a2,b0,b1,b2,c0,c1 wgc
```

Each invocation adds $a_{xi}$ times the value of its column at $x$ for the entries in the block's columns, in pixel
order, and skips the others. It reads four entries per step, so that their loads are in flight together, and finds the
value of its column in the tile of the pixel's cell, at `cell_starts` of the cell plus its column.

The weights of a work item of `temporal_hals_partials` are one slab per 16 of its signals. A slab holds 16 values per
column of the work item, one per signal, its columns block after block (`compute_superblock_structures`). Invocation
`lid` writes its value at `w_offsets[pair] + 16 * lid`, and a weight stays 0 where its signal does not overlap the
block of its column. For signal 5 of a work item, the workgroup of its pair with the second block writes one value of
each blue vec4, and invocation 1 the one of the orange vec4:

```mermaid
block-beta
  columns 4
  a0["slab of signals 0 to 15, column 0 of the work item: signals 0 to 3"] a1["signals 4 to 7"] a2["signals 8 to 11"] a3["signals 12 to 15"]
  b0["..."] b1["..."] b2["..."] b3["..."]
  c0["column 0 of the second block: signals 0 to 3"] c1["signals 4 to 7"] c2["signals 8 to 11"] c3["signals 12 to 15"]
  d0["column 1 of the second block: signals 0 to 3"] d1["signals 4 to 7"] d2["signals 8 to 11"] d3["signals 12 to 15"]
  e0["..."] e1["..."] e2["..."] e3["..."]
  f0["the last column of the second block: signals 0 to 3"] f1["signals 4 to 7"] f2["signals 8 to 11"] f3["signals 12 to 15"]
  g0["..."] g1["..."] g2["..."] g3["..."]
  h0["slab of signals 16 to 31, column 0 of the work item: signals 16 to 19"] h1["signals 20 to 23"] h2["signals 24 to 27"] h3["signals 28 to 31"]
  i0["..."] i1["..."] i2["..."] i3["..."]
  classDef wgc fill:#4c78a8,color:#fff
  classDef invc fill:#f58518,color:#fff
  class c1,e1,f1 wgc
  class d1 invc
```

**`temporal_hals_projection.wgsl`** computes the terms that depend only on $\mathbf{A}$, one workgroup of 64
invocations per signal $i$:

- $a_i^T \mathbf{U} q_0$ from the weights. Invocation `lid` computes the columns `lid`, `lid + 64`, `lid + 128` and so
  on of the row of $i$, two at a time. For each column $l$ of the blocks of the pairs of $i$, all invocations read the
  same weight and their own values of row $l$ of $q_0$, four columns $l$ per step.
- $a_i \cdot b$ and $\lVert a_i \rVert^2$. Each invocation adds the products of every 64th entry of $a_i$, and
  `workgroup_sum` adds those of the workgroup.
- $a_i \cdot a_j$ for each neighbour $j$. Invocation `lid` computes the edges `lid`, `lid + 64` and so on of $i$. It
  walks the entries of $a_i$ from the first pixel of $a_j$ to its last one, and finds the entry of $j$ at each pixel
  among the entries of the pixel (`pixel_ptr`, Section 2.3).

**`gemm_nn.wgsl`** computes the ring term $(a_i^T \mathbf{U} q_0)\, q_1$ of all signals with `GEMMNN` when the subgroup
size is 64, and `gemm_nt.wgsl` with $q_1^T$ otherwise (Section 1.5).

**`temporal_hals_partials.wgsl`** computes the rows of partial sums, `partial`. Its superblocks are squares of
$4 \times 4$ blocks, which partition the grid of blocks as in Section 6.3. There is one partial row for each signal and
each superblock with a block that overlaps the support of the signal. A work item is up to 32 of the signals of a
superblock, one partial row each, and its columns are those of the blocks that its signals overlap, block after block,
so that it reads only the rows of $\mathbf{V}$ that it uses. Workgroup (x, n) has 256 invocations and computes the
frames 512x to 512x + 511 of work item n. Invocation `lid` computes 2 frames, 512x + 2 `lid` and 512x + 2 `lid` + 1, of
all partial rows of the work item, 32 vec2s in registers. For each column $l$ of the work item, an invocation loads its
2 frames of row $l$ of $\mathbf{V}$ and the 16 weights of the column in each slab, which are the same for all
invocations, and does 16 vec2 FMAs per slab. Each value of $\mathbf{V}$ is thus read once per work item, and with the
zero weights all partial rows go through all columns of the work item. In this diagram the rows are far apart in
memory, workgroup (1, n) reads and writes the blue boxes, and its invocation 0 the orange ones:

```mermaid
block-beta
  columns 4
  a0["V, row of column 0 of the work item: frames 0 to 511"] a1["frames 512 and 513"] a2["frames 514 to 1023"] a3["frames 1024 to T - 1"]
  b0["V, row of column 1 of the work item: frames 0 to 511"] b1["frames 512 and 513"] b2["frames 514 to 1023"] b3["frames 1024 to T - 1"]
  c0["..."] c1["..."] c2["..."] c3["..."]
  d0["partial row 0 of the work item: frames 0 to 511"] d1["frames 512 and 513"] d2["frames 514 to 1023"] d3["frames 1024 to T - 1"]
  e0["..."] e1["..."] e2["..."] e3["..."]
  f0["partial row 31 of the work item: frames 0 to 511"] f1["frames 512 and 513"] f2["frames 514 to 1023"] f3["frames 1024 to T - 1"]
  classDef wgc fill:#4c78a8,color:#fff
  classDef invc fill:#f58518,color:#fff
  class a2,b2,c2,d2,e2,f2 wgc
  class a1,b1,c1,d1,e1,f1 invc
```

The number x indexes the frames, so that the workgroups of a work item, which read the same rows of $\mathbf{V}$, run
one after another.

**`temporal_hals.wgsl`** updates the traces of a group, one dispatch per group. Workgroup (x, y) has 64 invocations and
updates the frames 256x to 256x + 255 of signal y of the group, 4 frames per invocation. An invocation reads its vec4 of
$c_i$, of the traces of the neighbours of $i$, of the partial rows of $i$ (`signal_partial_ptr`, `signal_partials`) and
of the ring term. It writes the new vec4 of $c_i$ in place, 0 at the padding frames. In this diagram the rows are far
apart in memory, workgroup (1, y) reads the blue boxes and writes those of $c_i$, and its invocation 0 the orange ones:

```mermaid
block-beta
  columns 4
  a0["C, row i: frames 0 to 255"] a1["frames 256 to 259"] a2["frames 260 to 511"] a3["frames 512 to T - 1"]
  b0["C, row of a neighbour j: frames 0 to 255"] b1["frames 256 to 259"] b2["frames 260 to 511"] b3["frames 512 to T - 1"]
  c0["..."] c1["..."] c2["..."] c3["..."]
  d0["partial row of i and a superblock: frames 0 to 255"] d1["frames 256 to 259"] d2["frames 260 to 511"] d3["frames 512 to T - 1"]
  e0["..."] e1["..."] e2["..."] e3["..."]
  f0["ring_term, row i: frames 0 to 255"] f1["frames 256 to 259"] f2["frames 260 to 511"] f3["frames 512 to T - 1"]
  classDef wgc fill:#4c78a8,color:#fff
  classDef invc fill:#f58518,color:#fff
  class a2,b2,c2,d2,e2,f2 wgc
  class a1,b1,c1,d1,e1,f1 invc
```

The signals of a group do not overlap in $\mathbf{A}$, so the traces of the neighbours do not change during the group.

### HALS in Python

```python
hals = HALS(compression, signals)                 # pipelines, buffers and index structures
encoder = device.create_command_encoder()
hals.spatial_update(encoder)                      # records; without an encoder it submits itself
hals.temporal_update(c_nonneg=True, command_encoder=encoder)
device.queue.submit([encoder.finish()])
```

`HALS(compression, signals)` in `_hals.py` loads the HALS kernels. `HALS.set_signals(signals)` builds the structures of
the partial sums (`compute_superblock_structures`), the work of `spatial_hals_diff` (`compute_diff_structures`) and the
work items of `spatial_hals` (`compute_spatial_items`), and binds all buffers. It writes the groups as uniforms with one
row per group: for `temporal_hals` the group's first signal and its number of signals, for `spatial_hals` its first work
item and its number of work items. A pipeline is created again only when a workgroup array has to grow past a power of
two. `HALS.default_tuning` holds the constants that I tuned for the Radeon 780M.

`Demixer._update_signals` records the spatial update with the sums of the footprints and submits it. `a_spmm_t.wgsl`
computes the sums: it multiplies $\mathbf{A}^T$ by a matrix with one row per pixel, here a vector of ones, one workgroup
per signal. While the GPU runs the spatial update, it records the temporal update with the sums of the traces
(`row_sums`). It then deletes the signals whose footprint sums to 0 with `SignalBuffers.index_select`, and if it deleted
any, records the temporal update again for the remaining signals. It submits the temporal update and deletes the
signals whose trace sums to 0.

```mermaid
flowchart TD
    subgraph spatial_update ["HALS.spatial_update"]
        direction LR
        tg["temporal_gram"] --> rc["gemm_nt: C q1^T"] --> df["spatial_hals_diff"] --> sh["spatial_hals<br/>one dispatch per group"]
    end
    spatial_update --> asum["a_spmm_t: the sums of A"] --> d1["index_select: without the signals whose footprint is 0"]
    d1 --> temporal_update
    subgraph temporal_update ["HALS.temporal_update"]
        direction LR
        tw["temporal_hals_w"] --> pr["temporal_hals_projection"] --> rt["gemm_nn: ring term"] --> pa["temporal_hals_partials"] --> th["temporal_hals<br/>one dispatch per group"]
    end
    temporal_update --> csum["row_sums: the sums of C"] --> d2["index_select: without the signals whose trace is 0"]
```

### 6.5 Support updates

Every 4 iterations, `Demixer._update_supports` runs masknmf's `merge_signals` and `support_update_routine` with
`CorrelationImages` (`_correlation.py`) and `SignalMerger` (`_merge.py`):

```python
correlation.set_uv_norms(signals)                     # with the ring term of this iteration
pairs = correlation.get_merge_pairs(signals, merge_threshold, merge_overlap_threshold)
signals, preserved = merger.merge(signals, pairs)     # skipped after reassign_background, preserved is then empty
correlation.update_residual(signals, preserved)
keep = correlation.get_signals_to_keep(deletion_threshold, min_brightness)
if keep.size < signals.n_signals:
    signals = signals.index_select(keep, frame_batch_size)
    correlation.update_residual(signals, keep)
signals = correlation.expand_masks(support_threshold, frame_batch_size)
```

With `min_brightness`, the next ring update estimates the background rank again, as masknmf does after this deletion
test.

**Standard correlation images.** The standard correlation image of signal $i$ is the correlation of the trace of each
pixel in $\mathbf{U}\mathbf{V}$ with the trace of the signal. With
$\tilde{c}_i = (c_i - \bar{c}_i)/\lVert c_i - \bar{c}_i \rVert$ the standardized trace:

```math
\rho_i(x) = \frac{u_x^T \mathbf{V} \tilde{c}_i - m_x\, (\tilde{c}_i \cdot \mathbf{1})}{n_x}, \qquad
m_x = \frac{u_x^T \mathbf{V} \mathbf{1}}{T}, \qquad
n_x = \sqrt{u_x^T \mathbf{V} \mathbf{V}^T u_x - 2 m_x\, u_x^T \mathbf{V} \mathbf{1} + T m_x^2 + T \eta^2}
```

$u_x$ is nonzero only on the columns of its cell, so $u_x^T \mathbf{V}\mathbf{V}^T u_x$ needs only the Gram matrix of
the rows of $\mathbf{V}$ for these columns. `CorrelationImages.__init__` computes these Gram matrices once per dataset,
and from them $\eta$, $m_x$ and $n_x$. `set_uv_norms` computes the norms of the traces of the pixels in
$\mathbf{U}(\mathbf{V} - q_0 q_1)$, which the residual images need, from the same Gram matrices and the ring term.

**Merge test.** The candidates are the pairs of signals whose supports overlap after a dilation: a pixel is in the
dilated support of a signal if the square of $11 \times 11$ pixels centered on it contains a pixel of the support. With
$\mathcal{S}_i$ the pixels of the whole frame where $\rho_i(x)$ is above `merge_threshold`, signals $i$ and $j$ merge if
$\lvert \mathcal{S}_i \cap \mathcal{S}_j \rvert / \lvert \mathcal{S}_i \rvert$ and
$\lvert \mathcal{S}_i \cap \mathcal{S}_j \rvert / \lvert \mathcal{S}_j \rvert$ are both above `merge_overlap_threshold`.
The defaults of `demix` are 0.8 and 0.4, and the 1p pipeline uses 0.6 and 0.6. `standard_image_bitmasks` stores
$\mathcal{S}_i$ as one bit per pixel, cell by cell (Section 2.2). A cell of 256 pixels takes 8 words of 32 bits, and the
bits of a signal are the words of all cells, one cell after the other:

```mermaid
block-beta
  columns 5
  c0["cell 0, words 0 to 7"] c1["cell 1, words 0 to 7"] c2["cell 2, words 0 to 7"] c3["..."] c4["last cell, words 0 to 7"]
```

The pixels of a cell are numbered row by row. Word 0 of a cell holds the bits of its pixels 0 to 31, the lowest bit for
pixel 0, word 1 those of its pixels 32 to 63, and so on, so a word holds two rows of the cell:

```mermaid
block-beta
  columns 4
  w0["word 0: rows 0 and 1 of the cell"] w1["word 1: rows 2 and 3"] w2["..."] w7["word 7: rows 14 and 15"]
```

`bitmask_overlaps` counts $\lvert \mathcal{S}_i \cap \mathcal{S}_j \rvert$ as the number of bits set in both masks, the
sum over the words of `countOneBits` of the AND of the two words, and the area $\lvert \mathcal{S}_i \rvert$ as the
number of bits set in the mask of $i$.

**Merge.** The signals of each connected component of the pairs are replaced by one signal, masknmf's rank-1 nonnegative
fit $a c^T$ of $\sum_j a_j c_j^T$ over the union of their pixels. The footprint $a$ starts as the mean of the $a_j$,
and 5 alternating updates follow, on the pixels where the first $a$ is positive:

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
`deletion_threshold` (0.2), and if its brightness, the largest absolute value of its footprint times the largest
absolute value of its trace, is at least `min_brightness`. `min_brightness` rises linearly from 0 to its value (1) over
the pass.

**Mask expansion.** With $\theta_i$ = `support_threshold` times the largest value of the residual correlation image of
signal $i$ on its support, the new mask is the set of pixels of the dilated support of the merge test where the image is
at or above $\theta_i$, and the pixels of the support where it is largest. The footprint keeps its values, and
it is 0 at the new pixels. `support_threshold` is 0.9 by default. A pair of values gives a linear schedule over the
iterations: the 1p pipeline uses 0.95 to 0.7, and 0.95 to 0.6 in its last pass.

**Kernels.** `cell_gram` and `cell_quadratic_form` (Section 2.4) compute the parts of the images that depend on
$\mathbf{U}\mathbf{V}$ and the ring term. `CorrelationImages.__init__` computes the Gram matrix of the rows of
$\mathbf{V}$ for the columns of each cell with `cell_gram`, and the sums of the rows of $\mathbf{V}$ with `row_sums`.
`cell_quadratic_form` computes from them the standard deviation of each pixel of $\mathbf{U}\mathbf{V}$, $\eta$ is their
0.1 quantile over the pixels, computed on the CPU, and `cell_quadratic_form` then computes $m_x$ and $n_x$.
`set_uv_norms` adds the ring term to a copy of the Gram matrices,

```math
(\mathbf{V} - q_0 q_1)(\mathbf{V} - q_0 q_1)^T = \mathbf{V}\mathbf{V}^T + q_0 (q_1 q_1^T) q_0^T
- 2 q_0 (\mathbf{V} q_1^T)^T
```

`gemm_nt` computes $\mathbf{V} q_1^T$, $q_1 q_1^T$ and $q_0 (q_1 q_1^T)$, two `cell_gram` dispatches add the last two
terms on the rows of each cell, and `cell_quadratic_form` computes the norms. The expansion has
$-(\mathbf{V} q_1^T) q_0^T - q_0 (\mathbf{V} q_1^T)^T$ where this formula has twice the second term, which gives the
same quadratic forms.

The merge test runs these kernels:

```mermaid
flowchart TD
    c[("C")] --> st["standardize"] --> ct[("C~, and the mean, norm and sums of each trace")]
    v[("V")] --> g["gemm_nt, 8 splits"]
    ct --> g
    g --> w[("w: V C~^T, r x k")]
    w --> bm["standard_image_bitmasks"]
    ct --> bm
    mn[("m_x and n_x")] --> bm
    bm --> bits[("bits: one bit per pixel and signal")]
    bits --> ov["bitmask_overlaps"]
    cand("the candidate pairs") --> ov
    ov --> counts[("the overlap of each pair and the area of each signal")]
    counts --> mp("the pairs to merge")
```

**`standardize.wgsl`** computes $\tilde{c}_i$, the mean, the norm of $c_i - \bar{c}_i$, the sums of $c_i$ and of
$\tilde{c}_i$, and the largest absolute value of $c_i$. One workgroup of 256 invocations handles signal $i$, in chunks
of 1024 frames, one vec4 of each chunk per invocation. It goes through the trace three times: for the sum and the
largest absolute value, for the norm, and for $\tilde{c}_i$ and its sum. For each chunk `workgroup_sum` adds the vec4s
of the invocations, and invocation 0 keeps the chunk's sum in `chunk_sums` in workgroup memory, which a last
`workgroup_sum` adds. Invocation 0 reads the orange vec4s:

```mermaid
block-beta
  columns 4
  a0["c_i, chunk 0: frames 0 to 3"] a1["frames 4 to 7"] a2["..."] a3["frames 1020 to 1023"]
  b0["chunk 1: frames 1024 to 1027"] b1["frames 1028 to 1031"] b2["..."] b3["frames 2044 to 2047"]
  c0["..."] c1["..."] c2["..."] c3["..."]
  s0["chunk_sums: chunk 0"] s1["chunk 1"] s2["..."] s3["the last chunk"]
  classDef wgc fill:#4c78a8,color:#fff
  classDef invc fill:#f58518,color:#fff
  classDef wmc fill:#54a24b,color:#fff
  class a1,a2,a3,b1,b2,b3,c1,c2,c3 wgc
  class a0,b0,c0 invc
  class s0,s1,s2,s3 wmc
```

**`gemm_nt.wgsl`** computes $\mathbf{V}\tilde{\mathbf{C}}^T$, $r \times k$, into `w`, with 8 splits of the frames, one
dispatch per split that adds its part into `w` (`accumulate_splits`, Section 1.5).

**`standard_image_bitmasks.wgsl`** computes the bits of $\mathcal{S}_i$. Workgroup (x, c) computes the signals 64x
to 64x + 63 at the pixels of cell c, a small product of the cell's tile with the rows of
$\mathbf{V}\tilde{\mathbf{C}}^T$ for the cell's columns. Invocation `lid` computes the 4 horizontally adjacent pixels of
vec4 `lid % 64` of the tile columns, as in Section 2.4, for 16 of the workgroup's signals, 64 values in registers.
Invocation 65 computes the orange values:

```mermaid
block-beta
  columns 5
  space q0["pixels 0 to 3 of the cell"] q1["pixels 4 to 7"] q2["..."] q3["pixels 252 to 255"]
  g0["signals 64x to 64x + 15"] i0["invocation 0"] i1["invocation 1"] i2["..."] i3["invocation 63"]
  g1["signals 64x + 16 to 64x + 31"] i64["invocation 64"] i65["invocation 65"] i66["..."] i127["invocation 127"]
  g2["signals 64x + 32 to 64x + 47"] i128["invocation 128"] i129["invocation 129"] i130["..."] i191["invocation 191"]
  g3["signals 64x + 48 to 64x + 63"] i192["invocation 192"] i193["invocation 193"] i194["..."] i255["invocation 255"]
  classDef wgc fill:#4c78a8,color:#fff
  classDef invc fill:#f58518,color:#fff
  class i0,i1,i2,i3,i64,i66,i127,i128,i129,i130,i191,i192,i193,i194,i255 wgc
  class i65 invc
```

The workgroup first copies the rows of `w` for the cell's columns and its 64 signals into `w_tile` in workgroup memory,
16 vec4s per column, and invocation 65 reads the orange vec4s, those of its 16 signals:

```mermaid
block-beta
  columns 4
  a0["w_tile, column cell_cols[0] of U: signals 64x to 64x + 15"] a1["signals 64x + 16 to 64x + 31"] a2["signals 64x + 32 to 64x + 47"] a3["signals 64x + 48 to 64x + 63"]
  b0["column cell_cols[1]: signals 64x to 64x + 15"] b1["signals 64x + 16 to 64x + 31"] b2["signals 64x + 32 to 64x + 47"] b3["signals 64x + 48 to 64x + 63"]
  c0["..."] c1["..."] c2["..."] c3["..."]
  classDef wmc fill:#54a24b,color:#fff
  classDef invc fill:#f58518,color:#fff
  class a0,a2,a3,b0,b2,b3,c0,c2,c3 wmc
  class a1,b1,c1 invc
```

From its 64 values, $m_x$, $n_x$ and the sums of the $\tilde{c}_i$, an invocation computes the values of the images and
sets the bits of those above the threshold with `atomicOr` in `word_tile`, 8 words per signal in workgroup memory.
After a barrier, the workgroup writes the words of its 64 signals into `bits`. The number x indexes the signals, so that
consecutive workgroups read the tile of the same cell.

**`bitmask_overlaps.wgsl`** counts the overlap of a pair $(i, j)$, or the area of $i$ for a pair $(i, i)$. One workgroup
of 256 invocations handles one pair. Invocation `lid` adds the bits set in both masks in the vec4s of words `lid`,
`lid + 256` and so on, with `countOneBits` of the AND of the words, and `workgroup_sum` adds the counts, which are
exact as integers below $2^{24}$.

**`rank_1_nmf_fit.wgsl`** computes the merged signal of each connected component of the pairs, one workgroup of 256
invocations per component. `SignalMerger.merge` lists on the CPU the union of the pixels of the component's members,
and for each union pixel and member the index of the member's entry in `a_values`, or none. For a component of 3
members:

```mermaid
block-beta
  columns 4
  space m0["member 0"] m1["member 1"] m2["member 2"]
  u0["union pixel 0"] e00["its entry of member 0"] e01["none"] e02["its entry of member 2"]
  u1["union pixel 1"] e10["its entry of member 0"] e11["its entry of member 1"] e12["none"]
  un["..."] en0["..."] en1["..."] en2["..."]
```

The workgroup keeps the dot products of the members, $a_j \cdot a$ and $c_j \cdot c$, in `spatial_dots` and
`temporal_dots` in workgroup memory. $a$, its mask and $c$ are in memory, and invocation `lid` computes the union pixels
`lid`, `lid + 256` and so on of $a$ and the vec4s `lid`, `lid + 256` and so on of the frames of $c$, so that it reads
back only the values that it wrote. `workgroup_sum` adds the dot products:

```mermaid
flowchart TD
    a0["a: the mean of the members at each union pixel, and the mask a > 0"] --> d1
    d1["a_j . a of each member into spatial_dots, and the norm of a"] --> t["c from the members' traces and spatial_dots"]
    t --> d2["c_j . c of each member into temporal_dots, and the norm of c"]
    d2 --> s["a from the members' entries and temporal_dots, times the mask"]
    s -- "5 times" --> d1
    s --> out[("a at the union pixels, c")]
```

`SignalMerger.merge` reads $a$ back. Its nonzero values are the footprint of the merged signal, and $c$ is its trace.

The residual correlation images, the deletion and the mask expansion run these kernels, `gemm_nt` and `x_sub_y` only
with a ring term:

```mermaid
flowchart TD
    c[("C")] --> st["standardize"] --> ct[("C~ and its statistics")]
    wold[("w of the previous signals")] --> asm["assemble_columns"]
    ct --> g["gemm_nt: the columns of the other signals"] --> asm
    asm --> w[("w: V C~^T")]
    w --> sub["gemm_nt, x_sub_y"]
    q[("q0, q1")] --> sub
    sub --> wp[("w_prime: (V - q0 q1) C~^T<br/>v_prime: (V - q0 q1) 1")]
    ct --> tp["trace_products"]
    tp --> prod[("c_s . c~_i of the neighbours")]
    wp --> rp["residual_pixels"]
    prod --> rp
    uvn[("the norms of set_uv_norms")] --> rp
    rp --> px[("the mean of U (V - q0 q1), the normalizer and norm2 of each pixel<br/>u_x^T (V - q0 q1) c~_i of each entry")]
    px --> rs["residual_support_values"]
    prod --> rs
    rs --> sv[("the values on the supports, their largest value, the brightness")]
    ct --> tp2["trace_products, dilated graph"]
    sv --> ri["residual_image_values"]
    wp --> ri
    px --> ri
    tp2 --> ri
    ri --> dv[("the values on the dilated supports")]
    dv --> ns("the new supports") --> sc["scatter"] --> a[("a_values of the new signals")]
```

**`assemble_columns.wgsl`** builds $\mathbf{V}\tilde{\mathbf{C}}^T$ of the new signals in `w`. Its columns for the
preserved signals are columns of the previous one, and `gemm_nt` computes the columns of the other signals: the merged
signals after a merge, all signals when none is preserved. After a deletion the preserved signals are the kept ones, and
`gemm_nt` computes no column. One invocation computes one value. The two buffers of `w` alternate, so that the previous
one is read while the next one is written. A row of `w`:

```mermaid
block-beta
  columns 3
  a["row l of w: the preserved signals, from the previous w"] b["the other signals, from gemm_nt"] c["0 up to a multiple of 4 signals"]
```

**`gemm_nt.wgsl` and `x_sub_y.wgsl`** subtract the ring term. `gemm_nt` computes $\tilde{\mathbf{C}} q_1^T$ and
$q_0 q_1 \tilde{\mathbf{C}}^T$, and `x_sub_y` subtracts the latter from `w`, which gives
$(\mathbf{V} - q_0 q_1)\tilde{\mathbf{C}}^T$ in `w_prime`. Likewise `row_sums` computes $q_1 \mathbf{1}$, `gemm_nt`
$q_0 q_1 \mathbf{1}$, and `x_sub_y` subtracts it from the sums of the rows of $\mathbf{V}$, which gives
$(\mathbf{V} - q_0 q_1)\mathbf{1}$ in `v_prime`. `x_sub_y` computes one value per invocation.

**`trace_products.wgsl`** computes $c_s \cdot \tilde{c}_i$ for the neighbours $s$ of $i$ in a graph, and
$c_i \cdot \tilde{c}_i$. For the residual images the graph is the overlap graph (Section 2.3). For the mask expansion
it is the dilated overlap graph of `compute_dilated_overlap_graph`, in which the neighbours of $i$ are the signals with
an entry at a pixel of the dilated support of $i$. One workgroup per signal reads $\tilde{c}_i$ once for every 4
neighbours, as `temporal_gram` reads $c_i$ (Section 6.3).

**`residual_pixels.wgsl`** computes the parts of the residual correlation images at each pixel $x$: the mean of the
pixel's trace in $\mathbf{U}(\mathbf{V} - q_0 q_1)$, which is masknmf's `residual_correlation_image_mean`, the squared
norm of $e_x - \bar{e}_x$ (`norm2`), the normalizer $\sqrt{\lVert e_x - \bar{e}_x \rVert^2 + T \eta^2}$ of the images
off the supports, and $u_x^T (\mathbf{V} - q_0 q_1)\tilde{c}_i$ for each entry $(x, i)$ of $\mathbf{A}$ at the pixel
(`x_entries`). One workgroup per cell has one invocation per pixel, and invocation `lid` reads value `lid` of each tile
column of the cell. Adjacent invocations read adjacent values, and invocation 1 reads the orange ones:

```mermaid
block-beta
  columns 6
  t0a["tile column 0: pixel 0"] t0b["pixel 1"] t0c["pixel 2"] t0d["..."] t0e["pixel 255"] t0f["column cell_cols[0] of U"]
  t1a["tile column 1: pixel 0"] t1b["pixel 1"] t1c["pixel 2"] t1d["..."] t1e["pixel 255"] t1f["column cell_cols[1] of U"]
  tna["..."] tnb["..."] tnc["..."] tnd["..."] tne["..."] tnf["..."]
  classDef wgc fill:#4c78a8,color:#fff
  classDef invc fill:#f58518,color:#fff
  class t0a,t0c,t0d,t0e,t1a,t1c,t1d,t1e,tna,tnc,tnd,tne wgc
  class t0b,t1b,tnb invc
```

For each tile column, all invocations read the same value of `v_prime`. For each entry at its pixel, an invocation
reads the column of `w_prime` of the entry's signal at the cell's columns, and the products of the signals of the other
entries at the pixel.

**`residual_support_values.wgsl`** computes $\rho^{\mathrm{res}}_i$ at the entries of $a_i$ from `x_entries`, `norm2`
and the products, one workgroup of 256 invocations per signal. Invocation `lid` computes the entries `lid`, `lid + 256`
and so on. `workgroup_max` gives the largest value and the largest $\lvert a_{xi} \rvert$, and the brightness is the
latter times the largest $\lvert c_i \rvert$ of `standardize`.

**`residual_image_values.wgsl`** computes $\rho^{\mathrm{res}}_i$ at the pixels of the dilated support of $i$, which
`dilate_supports` lists on the CPU, one workgroup of 256 invocations per signal and the pixels `lid`, `lid + 256` and so
on per invocation. At a pixel of the support it copies the value of `residual_support_values`. At another pixel $x$ it
computes $u_x^T (\mathbf{V} - q_0 q_1)\tilde{c}_i$ from the tile of the pixel's cell and `w_prime`, subtracts
$a_{xs}\, c_s \cdot \tilde{c}_i$ for the signals $s$ with an entry at $x$, and divides by the normalizer of $x$.

**`scatter.wgsl`** builds the values of the expanded footprints. The new supports are computed on the CPU from the
values on the dilated supports, and `scatter` writes the value of each kept entry at its place among the new entries,
one invocation per old entry. The new entries keep the 0 of the new buffer.

**Python.** `CorrelationImages(compression)` computes the Gram matrices of $\mathbf{V}$, $\eta$ (`robust_noise`) and the
standard correlation images' $m_x$ and $n_x$ when it is created. It has `set_uv_norms(signals)`,
`get_merge_pairs(signals, merge_threshold, overlap_threshold)`, `get_merge_candidates()`,
`update_residual(signals, preserved=None)`, `get_signals_to_keep(deletion_threshold, min_brightness)`,
`expand_masks(support_threshold, frame_batch_size)` and `set_background_images(signals)`, and getters for the images
and normalizers. `dilate_supports`, `get_candidate_pairs` and `compute_dilated_overlap_graph` run on the CPU.
`SignalMerger(compression, frame_batch_size).merge(signals, pairs)` finds the components with networkx and returns the
new signals and the old indices of the preserved signals.

```mermaid
flowchart TD
    uv["set_uv_norms: gemm_nt, cell_gram, cell_quadratic_form"] --> mt
    mt["get_merge_pairs: standardize, gemm_nt, standard_image_bitmasks"] --> cand("the candidate pairs from the dilated supports")
    cand --> ov["get_merge_pairs: bitmask_overlaps"] --> mp("the pairs to merge")
    mp --> mg["SignalMerger.merge: rank_1_nmf_fit"]
    mg --> ur["update_residual: standardize, gemm_nt, assemble_columns, x_sub_y,<br/>trace_products, residual_pixels, residual_support_values"]
    ur --> keep("get_signals_to_keep")
    keep -- "signals are deleted" --> del["index_select, update_residual"]
    keep -- "no signal is deleted" --> ex
    del --> ex["expand_masks: trace_products, residual_image_values, scatter"]
    ex --> new["Demixer._set_signals: HALS, FluctuatingBaseline"]
```

### 6.6 End of a pass

After the last iteration, `demix` computes masknmf's outputs of the pass:

- The residual correlation images with the final traces and ring term. When the last iteration updated the supports,
  `CorrelationImages.update_residual(signals)` reuses $\mathbf{V}\tilde{\mathbf{C}}^T$, with $\tilde{\mathbf{C}}$ the
  standardized traces (Section 6.5), and the norms of that update: its merges, deletions and mask expansion leave them
  those of the final signals. Otherwise `set_uv_norms(signals)` and `update_residual(signals, [])` compute them again.
- `CorrelationImages.set_background_images(signals)` computes the mean and the normalizer of the background movie
  $\mathbf{U} q_0 q_1$ at each pixel, 0 without a ring term. `gemm_nt` computes $q_1 q_1^T$ and $q_0 (q_1 q_1^T)$, and
  `cell_gram` the matrices $q_0 (q_1 q_1^T) q_0^T$ of the cells. `row_sums` computes $q_1 \mathbf{1}$, `gemm_nt`
  $q_0 q_1 \mathbf{1}$ in the first column of a matrix of 4 columns, and `gather_columns` copies this column, one
  invocation per value. `cell_quadratic_form` then computes the mean and the normalizer as for the standard correlation
  images, without the noise term.
- `LocalCorrelationImage.compute(noise, 1, sign, signals, detrender)` computes the global residual correlation image
  with the kernels of Section 5.

```mermaid
flowchart TD
    sig[("the final signals and ring term")] --> ur["CorrelationImages.update_residual"]
    ur --> res[("the residual correlation images:<br/>mean, normalizer, values on the supports")]
    sig --> bg["CorrelationImages.set_background_images"]
    bg --> bgi[("the mean and the normalizer of U q0 q1")]
    sig --> lc["LocalCorrelationImage.compute"]
    lc --> gl[("the global residual correlation image")]
    res --> dr("get_demixing_results: masknmf's DemixingResults")
    bgi --> dr
    gl --> dr
```

`Demixer.get_results()` calls `get_demixing_results` in `_results.py`, which reads everything back and builds masknmf's
`DemixingResults`.

---

## 7. The 1p pipeline

`OnePhotonPipeline(movie, frame_rate, frame_batch_size=300)` in `_pipeline.py` runs masknmf's one-photon pipeline
(`OnePhotonCalciumPipeline`) with its `default_configs()` on a motion corrected movie. The frame rate converts the
windows of the detrenders from seconds to frames, and `frame_batch_size` is masknmf's largest number of signals in a
group (Section 2.3). The pipeline demixes in passes: a pass is an initialization of signals followed by one run of
`Demixer.demix` (Section 6.1).

```python
pipeline = OnePhotonPipeline(movie, frame_rate=11.0)   # movie [n_frames, height, width], motion corrected
pipeline.compress()
for p, iteration in pipeline.demix_filtered():         # (pass, iteration) after each iteration
    ...
for p, iteration in pipeline.demix_unfiltered():
    ...
pipeline.export(path)                                  # masknmf's DemixingResults of the last pass
```

```mermaid
flowchart TD
    movie["motion corrected movie"] --> comp["compress: Compressor<br/>with the compression detrender"]
    comp --> glob["filter_global_signal, rank 20"] --> hp["filter_spatial_highpass, filter_sigma 5"]
    hp --> f0["demix_filtered, pass 0<br/>superpixels, demix without the ring model"]
    f0 --> f1["demix_filtered, pass 1<br/>superpixels on the residual, demix"]
    f1 --> u0["demix_unfiltered, pass 0<br/>custom initialization from the signals of pass 1,<br/>demix with the ring model"]
    comp --> u0
    u0 --> u1["demix_unfiltered, pass 1<br/>superpixels on the residual with the ring term, demix"]
    u1 --> exp["export: DemixingResults"]
```

1. `compress(seed=0)` runs the `Compressor` with masknmf's `compress_config` (blocks of $32 \times 32$ pixels, 20
   components, `sim_conf` 5) and the compression detrender, then `filter_global_signal` with `rank` 20 and 5
   oversamples and `filter_spatial_highpass` with `filter_sigma` 5 on its result (Section 4). It keeps both
   compressions.
2. `demix_filtered()` creates a `Demixer` of the filtered compression and runs the two passes of
   `filtered_demixing_config`. Each pass is a superpixel initialization (Section 5) followed by `demix` (Section 6),
   without the ring model (`ring_model_start_pt` None).
3. `demix_unfiltered()` creates a `Demixer` of the compression and runs the two passes of `unfiltered_demixing_config`,
   with the ring model from the first iteration, a ring of radius 50 pixels and bins of $50 \times 50$ pixels. The
   first pass starts from the signals of the filtered passes with the custom initialization (Section 5): their
   footprints without explicit zeros, which masknmf's dense export drops, and their traces. The second pass starts from
   a superpixel initialization on the residual of the first, ring term included (`carry_background`). At the end,
   `Demixer.get_results` builds the `DemixingResults` of the last pass.
4. `export(path)` writes them to an hdf5 file.

`_run_passes` is masknmf's `run_multipass`: each pass initializes signals and then demixes, and a pass whose
initialization finds no signals ends the passes, or raises an error if it is the first. All passes demix with `sign`
positive, 40 iterations, `update_frequency` 4 and `reassign_background`, which acts only with the ring model.
`OnePhotonPipeline` gives every initialization and every pass the demixing detrender. The detrenders are those of
masknmf's run, set in seconds by `get_spline_detrender`: for the compression a window of 40 s and a knot every 25 s,
for the demixing a window of 20 s and a knot every 20 s, both with a smoothing of 0.3 s.

Not ported: the motion correction, the denoised compression (the `Compressor` compresses as `CompressStrategy` does),
the raw traces (`estimate_temporal_demixed_raw`) and the infill of bad frames.

---

## 8. Viewers and scripts

Each viewer writes its frame into the texture of a fastplotlib `TextureArray` created with `cpu_buffer=False`, and shows
it with an `ImageGraphic`.

- `DemixingFrames(compression)` in `_viewer.py` computes frame $t$ of $\mathbf{U}\mathbf{V}$, of $\mathbf{A}\mathbf{C}$
  and of the residual $\mathbf{U}\mathbf{V} - \mathbf{U} q_0 q_1 - \mathbf{A}\mathbf{C} - b$ into three textures.
  `set_signals` sets the signals, and setting `t` computes a frame:

  ```mermaid
  flowchart LR
      q[("q0, q1^T")] --> rf["ring_frame"] --> x[("x: the ring term of frame t,<br/>one value per column of U")]
      v[("V")] --> df["demixing_frames"]
      x --> df
      u[("U, the tiles of the cells")] --> df
      sig[("A, C, b")] --> df
      df --> t1[("texture of U V")]
      df --> t2[("texture of A C")]
      df --> t3[("texture of the residual")]
  ```

  `ring_frame.wgsl` computes $q_0 (q_1)_{:,t}$, one invocation per row of $q_0$. `demixing_frames.wgsl` has one
  workgroup per cell, which copies the values of frame $t$ of $\mathbf{V}$ and of the ring term at the cell's columns
  into workgroup memory:

  ```mermaid
  block-beta
    columns 4
    v0["v_t: V at column cell_cols[0] of U and frame t"] v1["at column cell_cols[1]"] v2["..."] v3["at the last column of the cell"]
    x0["x_t: the ring term at column cell_cols[0]"] x1["at column cell_cols[1]"] x2["..."] x3["at the last column of the cell"]
    classDef wmc fill:#54a24b,color:#fff
    class v0,v1,v2,v3,x0,x1,x2,x3 wmc
  ```

  Invocation `lid` computes the 4 pixels of vec4 `lid` of the cell's tile columns, as `cell_spmm` does (Section 2.4),
  and adds $a_{xi}\, c_i(t)$ over the entries of $\mathbf{A}$ at each of its pixels (`pixel_ptr`, Section 2.3).
- `MotionCorrectedFrames(registration)` in `_viewer.py` corrects frame $t$ in float32 with `MotionCorrection.correct`,
  and `frame_texture.wgsl` copies it into a texture, one invocation per pixel.
- `UVImage(compression)` in `_compression.py` computes frame $t$ of $\mathbf{U}\mathbf{V}$, rescaled with masknmf's
  `noise_variance_image` and `mean_image`, with `uv_frame.wgsl`. Like `demixing_frames`, it has one workgroup per cell
  with the values of $\mathbf{V}$ at the cell's columns in workgroup memory, and 4 pixels per invocation.
- `SpMVImage` in `_spmv.py`, the starting point, computes $\mathbf{A}\mathbf{C}_{:,t}$ with $\mathbf{A}$ in CSR format.

`run_compression.py` shows the motion corrected movie (`MotionCorrectedFrames`), and after "compress" the compressed
movie (`Compressor`, `DemixingFrames`). `run_demixer.py` loads the compression of a masknmf `DemixingResults` file and
has the buttons "initialize signals" (`Demixer.initialize_signals`) and "demix signals" (one iteration of
`Demixer.demix` per rendered frame), and shows the frames of $\mathbf{U}\mathbf{V}$, $\mathbf{A}\mathbf{C}$ and the
residual, and the trace of the selected signal. `run_pipeline.py` does both on a motion corrected movie: "compress",
then "initialize signals" and "demix signals". `run_1p_pipeline.py` runs the 1p pipeline of Section 7 with one button
per step, "compress", "demix filtered", "demix unfiltered" and "export", and shows each pass while it runs. The three
scripts that demix set `OPENBLAS_NUM_THREADS=1` before they import numpy: with numpy's default OpenBLAS threads, the
small factorizations of the ring model on the CPU run about 10 times slower inside the demixing (3.7 s against 0.6 s on
msCam). The `sanity_check_*.py` scripts compare each step with masknmf's own functions on the same inputs, and the
`benchmark_*.py` scripts and `tune_hals.py` measure the kernels.

---

## 9. Kernel index

| Kernel | Entry points | Called from | Section |
|---|---|---|---|
| `a_downsample` | | `FluctuatingBaseline._encode_movie` | 6.2 |
| `a_spmm_t` | | `Demixer._encode_a_sums`, `FluctuatingBaseline.reassign_background_to_signal` | 6.2, 6.4 |
| `a_spmv` | | `Demixer._update_superpixels` | 5 |
| `apply_pwrigid_shifts` | | `MotionCorrection._encode_correction` | 3 |
| `apply_rigid_shifts` | `shift_columns`, `shift_rows` | `MotionCorrection._encode_correction` | 3 |
| `assemble_columns` | | `CorrelationImages.update_residual` | 6.5 |
| `bitmask_overlaps` | | `CorrelationImages.get_merge_pairs` | 6.5 |
| `block_products` | `block_sketch`, `block_projection`, `noise_projection` | `Compressor._encode_block_products` | 4 |
| `cell_gram` | | `Compressor._encode_block_gram`, `CorrelationImages._encode_cell_gram` | 2.4, 4, 6.5, 6.6 |
| `cell_quadratic_form` | | `CorrelationImages._encode_quadratic_form` | 2.4, 6.5, 6.6 |
| `cell_spmm` | | `FluctuatingBaseline._encode_cell_spmm`, `CompressionFilters._encode_cell_spmm` | 2.4, 4, 6.2 |
| `cell_spmm_t`, `col_reduce` | | `FluctuatingBaseline._encode_projection`, `CompressionFilters._encode_projection` | 2.4, 4, 6.2 |
| `demixing_frames`, `ring_frame` | | `DemixingFrames` | 8 |
| `frame_texture` | | `MotionCorrectedFrames` | 8 |
| `gather_columns` | | `CorrelationImages.set_background_images`, `FluctuatingBaseline.reassign_background_to_signal`, `CompressionFilters.filter_spatial_highpass` | 4, 6.2, 6.6 |
| `gemm_nn` | | `GEMMNN`, for the ring term of `HALS` | 1.5, 6.4 |
| `gemm_nt` | `gemm_nt`, `gemm_nt_reduce` | `GEMM`, and `Gram` for `gemm_nt_reduce` | 1.5 |
| `gram` | | `Gram`, for the Gram matrices of `FluctuatingBaseline` | 1.5, 6.2 |
| `highpass` | `blur_rows`, `highpass` | `CompressionFilters.filter_spatial_highpass` | 4 |
| `local_peaks` | | `Demixer._get_superpixels` | 5 |
| `maximin`, `subtract_trend` | | `SplineDetrender.encode` | 4, 5 |
| `neighbor_average`, `neighbor_correlations`, `residual_traces`, `subtract_ring`, `trace_statistics` | | `LocalCorrelationImage.compute` | 5, 6.6 |
| `normal` | | `Compressor._encode_normal`, `FluctuatingBaseline._encode_omega`, `CompressionFilters._encode_omega` | 4, 6.2 |
| `pixel_statistics` | | `Compressor._encode_pixel_statistics` | 4 |
| `rank_1_nmf_fit` | | `SignalMerger.merge` | 6.5 |
| `residual_image_values` | | `CorrelationImages.expand_masks` | 6.5 |
| `residual_pixels`, `residual_support_values` | | `CorrelationImages.update_residual` | 6.5 |
| `ring` | generated by `ring_wgsl` | `FluctuatingBaseline.update` | 6.2 |
| `ring_weights` | | `FluctuatingBaseline.update` | 6.2 |
| `row_roughness` | | `Compressor._encode_row_roughness` | 4 |
| `row_sums` | | `GPUComputation._encode_row_sums` | 4, 5, 6.4, 6.5, 6.6 |
| `rows_combination` | | `Compressor._encode_rows_combination`, `FluctuatingBaseline`, `CompressionFilters._encode_rows_subtraction` | 4, 6.2 |
| `scatter` | | `CorrelationImages.expand_masks` | 6.5 |
| `spatial_hals`, `spatial_hals_diff`, `temporal_gram` | | `HALS.spatial_update` | 6.3 |
| `standard_image_bitmasks` | | `CorrelationImages.get_merge_pairs` | 6.5 |
| `standardize` | | `CorrelationImages.get_merge_pairs`, `update_residual` | 6.5 |
| `temporal_hals` | | `HALS.temporal_update` | 6.4 |
| `temporal_hals_partials`, `temporal_hals_projection`, `temporal_hals_w` | | `HALS.temporal_update` | 6.4 |
| `tile_frames` | | `Compressor._write_tiled_movie` | 4 |
| `trace_products` | | `CorrelationImages.update_residual`, `expand_masks`, `Demixer._select_pure_superpixels` | 5, 6.5 |
| `transpose` | | `GPUComputation._encode_transpose` | 4, 6.2 |
| `uv_frame` | | `UVImage` | 8 |
| `x_add_y` | | `FluctuatingBaseline.reassign_background_to_signal` | 6.2 |
| `x_sub_y` | | `GPUComputation._encode_x_sub_y` | 6.5 |
| `reductions`, `random` | included by other kernels | `load_shader(..., reductions=True)`, `random=True` | 1.6 |
| `spmv_csr_scalar`, `spmv_csr_vector` | `spmv_csr` | `SpMVImage`, the starting point | 1.1 |
| `matvec_coalesced` | `main` | `benchmark_matvec.py`, the starting point | 1.1 |
| `matvec` | `main` | no script loads it; the starting point | 1.1 |
| `signal_trace` | | not used: the viewer reads a trace with `SignalBuffers.get_trace` | |
| `temporal_hals_cumulator` | | not used: the rows of partial sums of superblocks replaced it | |
