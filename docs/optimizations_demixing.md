# Optimizations of the Demixing

This document compares the demixing of the WGSL pipeline, `Demixer` in `python/w_fastophys/demix/_demixer.py` and the
classes that it runs, with masknmf's PyTorch demixing, `DemixingState.demix` in `masknmf/demixing/signal_demixer.py`,
and explains where the kernels save time. Section 1 presents the largest gains. Sections 2, 3 and 4 explain how the
kernels use registers and local memory, how they use workgroup memory, and how they fuse steps that masknmf runs as
separate operations. Section 5 lists what is left. `docs/pipeline.md` describes every kernel of the demixing.

The numbers in this document come from three sources:

- the times of the kernels were measured on the Radeon 780M, and those of masknmf on the 8-core Ryzen 7 PRO 7840HS
- the operations of masknmf, their FLOPs and the bytes they write are counted from its code at commit 5371dfe (October
  21, 2026), with the default parameters of `DemixingState.demix` and the `frame_batch_size` of 5,000 that
  `SignalDemixer` passes to it. The paths of masknmf's files are in `masknmf/demixing/`.
- the registers and the workgroup memory of each kernel are those that the RADV driver reports
  (`RADV_DEBUG=shaderstats`) when it compiles the compute pipelines on the Radeon 780M with the overridden variables of
  the demixing dataset

The demixing dataset has 512-by-512 pixels and 19,498 frames, and its compression has rank 10,923. The counts and the
times of the HALS kernels are for 1,500 signals and a background of rank 168, the setting in which the HALS kernels
were measured.

There's no measurement of masknmf's demixing of this dataset on a GPU. On the CPU, one of its iterations took about 6
minutes. On the Radeon 780M, the median iteration of the kernels takes 0.33–0.49 s, a pass of 25 iterations 11.5–16 s,
and the end of a pass 3.0 s.

1. [The Largest Gains](#1-the-largest-gains)
2. [Registers and Local Memory](#2-registers-and-local-memory)
3. [Workgroup Memory](#3-workgroup-memory)
4. [Kernel Fusion](#4-kernel-fusion)
5. [What Is Left](#5-what-is-left)

## The Demixing of a Pass

masknmf demixes in passes. A pass runs 25 iterations, and each iteration updates the background, the footprints and the
traces of the signals. Every 4 iterations, it also updates the supports of the signals, and after the last iteration
it computes the outputs of the pass. Figure 1 shows these steps.

![The steps of a pass of the demixing](figures/demixing_pass.svg)

**Figure 1** The steps of a pass of the demixing.

The following list presents the symbols of this document:

- $p$—the number of pixels, 262,144
- $T$—the number of frames, 19,498
- $r$—the rank of the compression, 10,923
- $k$—the number of signals, 1,500 in the counts
- $\mathbf{U}$, $\mathbf{V}$—the compression $\mathbf{U}\mathbf{V}$. $\mathbf{U}$ is a sparse $p$-by-$r$ matrix with
  11.2 million nonzeros, and $\mathbf{V}$ is an $r$-by-$T$ matrix of 852 MB.
- $\mathbf{A}$, $\mathbf{C}$—the footprints of the signals, a sparse $p$-by-$k$ matrix, and their traces, a $k$-by-$T$
  matrix. $c_i$ is the trace of signal $i$.
- $q_0$, $q_1$, $r_q$—the background $\mathbf{U} q_0 q_1$, where $q_0$ is an $r$-by-$r_q$ matrix, $q_1$ is an
  $r_q$-by-$T$ matrix and $r_q$ is the rank of the background, 168 in the counts. masknmf's code calls $q_0$ and $q_1$
  `F1` and `F2`.
- $\tilde{\mathbf{C}}$—the standardized traces of the correlation images

The HALS updates update the footprints and the traces in groups of signals whose supports don't overlap, and $g$
denotes the number of these groups.

---

## 1. The Largest Gains

This section presents the six largest gains of the kernels over masknmf's demixing: fewer products with $\mathbf{V}$ in
the spatial update, in the updates of the supports and in the background, fewer and smaller arrays at the start and the
end of a pass, the updates of all groups without waits for the GPU, and $\mathbf{U}$ in cell tiles. Table 1 lists the
products with $\mathbf{V}$ that the first three save.

**Table 1** The products with $\mathbf{V}$, in GFLOP, for 1,500 signals and a background of rank 168

| Step | masknmf | Kernels |
|---|---|---|
| Each iteration: the spatial update | 639: $\mathbf{V}$ times the traces of each group | 8.0: the entries that are used |
| Each iteration: the background | 293: four products | 77: one product |
| Each update of the supports: the merge test | 639 | 639: $\mathbf{V}\tilde{\mathbf{C}}^\mathsf{T}$ |
| Each update of the supports: the residual correlation images | 639, and 639 more after deletions | 0: the columns of $\mathbf{V}\tilde{\mathbf{C}}^\mathsf{T}$ |
| Each update of the supports: the mask expansion | 639 | 0 |
| Each pass: the residual correlation images at its start and its end | 1,278 | 639, at its end |

As shown, a product of $\mathbf{V}$ with the traces of all signals is 639 GFLOP. Over a pass of 25 iterations and 6
updates of the supports, with the 7 iterations that estimate the rank of the background again, masknmf's products with
$\mathbf{V}$ are 39–43 TFLOP, and those of the kernels 7.5 TFLOP.

### 1.1 The Spatial Update: Only the Products That Are Used

The spatial update of a footprint needs $\Delta_i = (\mathbf{V} c_i - q_0 (q_1 c_i)) / \lVert c_i \rVert^2$ only on the
columns of $\mathbf{U}$ of the blocks that overlap the support of signal $i$. For each group of signals, masknmf
multiplies all rows of $\mathbf{V}$ by the traces of the group, `diff_sub = v @ c_sub` (`regression_update.py:72`).
Over the groups, this is 639 GFLOP in each iteration, and it reads the 852 MB of $\mathbf{V}$ once for each group.
`c.T @ c_sub` (`regression_update.py:76`) adds 88 GFLOP for the products of the traces of all pairs of signals.

`spatial_hals_diff` computes only the entries of the $\Delta_i$ that the update uses: 8.0 GFLOP, 80 times fewer. It
reads the rows of $\mathbf{V}$ of a superblock of 2-by-2 blocks once for each work item of up to 32 signals, and
`temporal_gram` computes $c_i \cdot c_j$ only for the pairs of signals that overlap. Figure 2 shows the entries that
each update computes.

![The entries of V C^T that masknmf and spatial_hals_diff compute](figures/spatial_sampled_products.svg)

**Figure 2** The entries of $\mathbf{V}\mathbf{C}^\mathsf{T}$ that masknmf and `spatial_hals_diff` compute.

`spatial_hals_diff` takes 14.6 ms per iteration, which is about 84 GB/s, about the read rate of the memory of the
Radeon 780M.

### 1.2 The Updates of the Supports: One Product With V

Every 4 iterations, the updates of the supports merge signals, delete signals and expand the supports of the remaining
ones. They need the correlations of the traces of the pixels with each standardized trace $\tilde{c}_i$, and with them
the products of $\mathbf{V}$ with the traces. masknmf computes a product of $\mathbf{V}$ with the traces of all signals
three or four times in each update:

1. The merge test computes the standard correlation images with `temporal_compressed @ c_crop`
   (`demixing_arrays/standard_correlation_images.py:164`).
2. The residual correlation images compute `temporal_compressed @ c_local` for each group (`signal_demixer.py:405`), and
   again when signals were deleted (`signal_demixer.py:3656`).
3. The mask expansion computes `temporal_compressed @ c_sub` (`signal_demixer.py:2361`).

masknmf also computes the residual correlation images at the start and the end of a pass. `gemm_nt` computes
$\mathbf{V}\tilde{\mathbf{C}}^\mathsf{T}$ once in each update, which takes 231 ms of the 277 ms of the merge test. The
residual correlation images and the mask expansion use its columns, and after a merge `gemm_nt` computes only the
columns of the new signals. The background enters the residual correlation images as
$q_0 (q_1 \tilde{\mathbf{C}}^\mathsf{T})$, so it needs no second product with $\mathbf{V}$, and `trace_products`
computes $c_s \cdot \tilde{c}_i$ only for the signals that overlap.

The merge test thresholds the standard correlation image of every signal. masknmf writes the images of all signals as a
dense array of 1.57 GB, then a reshaped copy of 1.57 GB and a boolean array of 393 MB
(`standard_correlation_images.py:194`, `signal_demixer.py:865`). `standard_image_bitmasks` keeps one bit for each
pixel, 49 MB for all signals, and `bitmask_overlaps` counts the overlap of two images with `countOneBits` of the AND of
their words.

### 1.3 The Background: One Product With V Instead of Four

masknmf estimates the background in every iteration, with a randomized SVD of the residual movie downsampled over bins
of 20-by-20 pixels, $M$: $\Omega$ is its matrix of random columns, $Q$ comes from the QR decomposition of $M\Omega$,
and $N$ holds the right singular vectors of $Q^\mathsf{T} M$. With $W_1$ the first $r_q$ right singular vectors of the
residual projected onto $N$, $q_1 = W_1^\mathsf{T} N$. masknmf's update computes four products with $\mathbf{V}$:
$\mathbf{V}\Omega$, $(\mathbf{U}_{\mathrm{ds}}^\mathsf{T} Q)^\mathsf{T}\mathbf{V}$, $\mathbf{V} N^\mathsf{T}$ and
$\mathbf{V} q_1^\mathsf{T}$ (`signal_demixer.py:3255`, `3266`, `2441` and `3362`), 293 GFLOP in total, where
$\mathbf{U}_{\mathrm{ds}}$ is the downsampled $\mathbf{U}$. In addition, it performs three more steps in each
iteration:

- It downsamples $\mathbf{U}$ again in every call (`signal_demixer.py:3244`), which sorts 11.2 million int64 keys.
- It computes an SVD of a 173-by-$T$ matrix and an eigendecomposition on the GPU.
- It computes the ring model as an FFT convolution of 168 images padded to 532-by-532 pixels
  (`background_estimation.py:113–159`), twice. Each convolution writes 7 arrays of 176–191 MB.

The kernels compute the downsampled movie $\mathrm{ds}(\mathbf{U})\mathbf{V}$, 625 rows, once per dataset, so that
$M\Omega$ and $Q^\mathsf{T} M$ take 4.2 GFLOP each. Their only product with $\mathbf{V}$ is
$\mathbf{V} N^\mathsf{T}$, 77 GFLOP, since $\mathbf{V} q_1^\mathsf{T} = (\mathbf{V} N^\mathsf{T}) W_1$. The QR
decomposition and two eigendecompositions run on the CPU in float64, and `ring` computes the ring model as sums of the
pixels of each ring (Section 3.2).

### 1.4 The Start and the End of a Pass

At the start of a pass, masknmf computes the norms of the traces of the pixels in $\mathbf{U}\mathbf{V}$. It
reconstructs $\mathbf{U}\mathbf{V}$ in batches of 67,223 pixels, each a dense array of 5.24 GB, and a second array of
5.24 GB for its squares (`signal_demixer.py:3095–3099`), 437 GFLOP. At the end of a pass, it does the same for the
background image with $q_0 q_1$, an array of 852 MB. Together, the two arrays of a batch need 10.5 GB, more than the
6 GB of the RTX A1000. `cell_gram` computes the Gram matrix of the rows of $\mathbf{V}$ of each cell's columns once
per dataset, 47 GFLOP, and `cell_quadratic_form` computes the norms from them.

The local correlation image at the end of a pass needs the residual movie
$\mathbf{U}\mathbf{V} - \mathbf{A}\mathbf{C} - \mathbf{U} q_0 q_1$. masknmf computes it on tiles of 259-by-259 pixels,
and subtracts the background in the space of the pixels: $(\mathbf{U} q_0)\, q_1$ is 1.72 TFLOP over the frame. The
kernels subtract it in the space of the rank, $\mathbf{V} - q_0 q_1$, 72 GFLOP, before they reconstruct the movie.
Section 4.2 compares the arrays that both write.

### 1.5 No Waits for the GPU Inside an Update

masknmf runs the HALS updates in a Python loop over the groups, and the CPU waits for the GPU 5 times for each group in
the spatial update: three boolean masks (`regression_update.py:65–68`) and twice `int(new_crow[-1])` in
`csr_index_select_rows` (`demixing_utils.py:55`). It waits once more for each group in the temporal update, and 6
times more in each iteration: two `if torch.sum(...)` (`signal_demixer.py:3388` and `3424`) and four
`int(crow[...])` (`signal_demixer.py:2404`). Each residual correlation image also copies $\mathbf{U}$ to the CPU, 224
MB (`demixing_arrays/residual_correlation_images.py:49`). These are the waits that the Python code shows, without
those inside PyTorch.

The kernels record the updates of all groups into one command buffer, one dispatch for each group, and each dispatch
reads the row of its group in a uniform buffer. Figure 3 shows this for two groups.

![A uniform buffer with one row for each dispatch](figures/uniform_rows.svg)

**Figure 3** A uniform buffer with one row for each dispatch.

The CPU waits for the GPU 5 times in each iteration: 3 times in the update of the background, for the QR decomposition
and the two eigendecompositions, and twice for the sums of the footprints and of the traces, from which it deletes the
signals whose sum is 0. In the 7 iterations that estimate the rank of the background, it waits 8 times.

### 1.6 U in Cell Tiles

The kernels store $\mathbf{U}$ as one dense tile for each cell, a square of 16-by-16 pixels: the columns of
$\mathbf{U}$ of the blocks that contain the cell, with the values of the cell's 256 pixels in each column. Figure 4
shows the tile of a cell.

![The tile of cell (1, 1), stored column by column](figures/cell_tile.svg)

**Figure 4** The tile of cell (1, 1), stored column by column.

As shown, the tiles store one column index for 256 values, and they take 44.7 MB. masknmf stores $\mathbf{U}$ in CSR
with int64 indices, 136.5 MB, the local projector of the compression in the same way, and COO copies of $\mathbf{U}$
of 224 MB for the correlation images. Each of its products with the CSR reads 12 bytes for each nonzero: the value and
its int64 column index. For one frame of
$\mathbf{U}\mathbf{V}$, the tiles were 3.5 times faster than a CSR kernel on the RTX A1000 (0.73 against 2.58 ms).

---

## 2. Registers and Local Memory

The data of a kernel can be in four places. Figure 5 shows them.

![The memory of the GPU, the L2 cache, workgroup memory and registers](figures/memory_levels.svg)

**Figure 5** The memory of the GPU, the L2 cache, workgroup memory and registers on the Radeon 780M.

- The memory of the GPU holds the storage buffers. The Radeon 780M has no memory of its own and uses the laptop's
  memory, which it reads at about 80 GB/s.
- The L2 cache, 2 MB, holds data of the memory that was read or written recently. Reads that hit it run at 854 GB/s.
- Workgroup memory belongs to a workgroup (Section 3).
- Registers belong to an invocation, or to a subgroup for the scalar registers (Section 2.4), and the arithmetic
  instructions work on them.

WGSL has no local memory. In this document, local memory means the variables that an invocation declares for itself,
with `var` in a function (the function address space) or with `var<private>` (the private address space). The compiler
can keep a variable of local memory in registers when it knows every index into it once the compute pipeline is
created. Otherwise, it may place the variable in scratch memory, which is part of the memory of the GPU. Table 2 lists
what the driver reports for the kernels of the demixing.

**Table 2** Registers and workgroup memory of the kernels of the demixing on the Radeon 780M

| Kernel | Vector registers | Spilled registers | Scratch memory | Workgroup memory (bytes) | Subgroups per SIMD |
|---|---|---|---|---|---|
| `temporal_gram` | 48 | 0 | 0 | 1,024 | 20 |
| `spatial_hals_diff` | 168 | 0 | 0 | 18,432 | 6 |
| `spatial_hals_u_diff` | 16 | 0 | 0 | 512 | 32 |
| `spatial_hals` | 16 | 0 | 0 | 512 | 32 |
| `temporal_hals_w` | 16 | 0 | 0 | 512 | 32 |
| `temporal_hals_ring_w` | 16 | 0 | 0 | 0 | 32 |
| `temporal_hals_projection` | 16 | 0 | 0 | 512 | 32 |
| `temporal_hals_partials` | 72 | 0 | 0 | 0 | 14 |
| `temporal_hals` | 24 | 0 | 0 | 0 | 32 |
| `gemm_nt` | 168 | 0 | 0 | 33,792 | 6 |
| `gemm_nn` | 128 | 0 | 0 | 16,384 | 8 |
| `cell_spmm` | 56 | 0 | 0 | 2,560 | 18 |
| `cell_spmm_t` | 56 | 0 | 0 | 10,240 | 18 |
| `ring` | 80 | 0 | 0 | 1,024 | 12 |
| `cell_gram`, the cells' Gram matrices of $\mathbf{V}$ | 80 | 0 | 0 | 19,456 | 12 |
| `cell_quadratic_form` | 96 | 0 | 0 | 5,120 | 10 |
| `standardize` | 16 | 0 | 0 | 2,048 | 32 |
| `standard_image_bitmasks` | 96 | 0 | 0 | 21,504 | 10 |
| `bitmask_overlaps` | 16 | 0 | 0 | 1,024 | 32 |
| `rank_1_nmf_fit` | 32 | 0 | 0 | 1,536 | 32 |
| `trace_products` | 48 | 0 | 0 | 1,024 | 20 |
| `residual_pixels_x` | 8 | 0 | 0 | 0 | 32 |
| `residual_pixels` | 24 | 0 | 0 | 0 | 32 |
| `residual_support_values` | 16 | 0 | 0 | 1,024 | 32 |
| `residual_traces` | 80 | 0 | 0 | 9,728 | 12 |
| `trace_statistics` | 40 | 0 | 0 | 4,608 | 24 |
| `neighbor_correlations` | 48 | 0 | 0 | 39,424 | 8 |

The vector registers are those of one invocation, each 32 bits. A SIMD is the unit of the GPU that executes subgroups,
and the last column is the number of subgroups that a SIMD can hold at once, which the driver computes from the
registers and the workgroup memory of the kernel. The cells have up to 75 columns of $\mathbf{U}$. The workgroup arrays
of `spatial_hals` and `rank_1_nmf_fit` grow with the signals, and were compiled for 16 pairs or neighbors of a signal
and 8 members of a merge.

### 2.1 Structs Instead of Arrays

`spatial_hals_diff` keeps the vec4s that an invocation stages in the fields of a struct instead of an array:

```wgsl
// the vec4s of a chunk that an invocation stages, named rather than an array so that they stay in registers
struct Staged {
    s0: vec4<f32>,
    s1: vec4<f32>,
    s2: vec4<f32>,
    s3: vec4<f32>,
    s4: vec4<f32>,
    s5: vec4<f32>,
    s6: vec4<f32>,
    s7: vec4<f32>,
}
```

As shown, the code names each field, so the compiler knows which registers every instruction reads and writes. The
register tile of the kernel, `RegisterTile`, has the 16 fields `a00` to `a33`, `temporal_hals_partials` has the 32
variables `acc0` to `acc31`, and `gemm_nn` stages the vec4s of its second operand in named fields too.

### 2.2 What the Registers of `spatial_hals_diff` Hold

`spatial_hals_diff` computes the dot products of the rows of $\mathbf{V}$ of a work item with its traces. Each
invocation computes 4 rows of $\mathbf{V}$ with 4 traces, a submatrix of 16 dot products, as a sum of vec4s over the
frames. Figure 6 shows the variables of an invocation that stay in registers through its loop over the chunks of
frames.

![The variables of an invocation of spatial_hals_diff that stay in registers](figures/spatial_hals_diff_registers.svg)

**Figure 6** The variables of an invocation of `spatial_hals_diff` that stay in registers.

As shown, `acc` holds the 64 sums of the current chunk, `sums0` to `sums3` and `totals0` to `totals3` hold the sums over
the chunks in two levels, which keeps the rounding error of float32 sums over 19,498 frames small, and `staged` holds
the vec4s of the next chunk while they're loaded. Each step of a chunk reads 4 vec4s of rows of $\mathbf{V}$ and 4 of
traces from workgroup memory, and performs 16 FMAs on vec4s: 64 FMAs for 8 reads.

### 2.3 Loads in Flight During the Products

A load from memory takes much longer than an FMA, and an invocation waits for a load only when it uses the loaded
value. `spatial_hals_diff` goes through the frames in chunks of 32, and loads the next chunk before it multiplies the
current one:

```wgsl
for (var t0 = 0u; t0 < n4; t0 += chunk4) {
    store_chunk(staged, t0, lid);
    workgroupBarrier();

    if (t0 + chunk4 < n4) {
        staged = load_chunk(rows, t0 + chunk4, lid);
    }

    if (is_computing) {
        var acc = RegisterTile();
        for (var t = lane; t < chunk4; t += n_lanes) {
            acc = tile_fma(
                acc,
                v_tile[v_start + t],
                v_tile[v_start + v_step + t],
                v_tile[v_start + 2u * v_step + t],
                v_tile[v_start + 3u * v_step + t],
                c_tile[c_start + t],
                c_tile[c_start + c_step + t],
                c_tile[c_start + 2u * c_step + t],
                c_tile[c_start + 3u * c_step + t],
            );
        }
```

As shown, each invocation stores the vec4s of the current chunk into `v_tile` and `c_tile`, and after the
`workgroupBarrier` it starts the loads of the next chunk into `staged` before its FMAs read the current chunk from
workgroup memory. Figure 7 shows the chunks over time.

![The chunks of a workgroup of spatial_hals_diff over time](figures/diff_chunk_steps.svg)

**Figure 7** The loads, the stores into workgroup memory and the FMAs of the chunks of a workgroup of
`spatial_hals_diff`.

The loads have no bounds checks: the frames beyond the last one read the last one and are set to 0 when they're stored
into workgroup memory, and the rows beyond the work item's rows read row 0 and only feed sums that aren't written. In
the compiled code, a load inside a bounds check waited for its data before the next load was issued. With the padding
of Section 3.1, the loads into registers took the kernel from 32.4 to 25.3 ms. `gemm_nt` and `gemm_nn` load their next
chunks into registers in the same way.

### 2.4 Values That Are the Same for a Subgroup

RADV loads a value that is the same for all invocations of a subgroup, from a uniform buffer or a read-only storage
buffer, with one scalar load into a scalar register, which the invocations of the subgroup share. On the Radeon 780M,
an FMA with one factor in a scalar register also runs faster than an FMA with all its operands in vector registers.
Table 3 lists the rates of a microbenchmark of FMAs.

**Table 3** Rate of FMAs on the Radeon 780M by where their operands are, in TFLOP/s

| Operands | Rate |
|---|---|
| Constants: the peak | 8.08 |
| Three vector registers | 4.36 |
| One factor in a scalar register | 6.36 or 7.24, depending on the factor |

As shown, the FMAs reach 79–90% of the peak with a scalar operand, and 54% with three vector registers. Two kernels of
the HALS updates are written so that one factor of their FMAs is such a value.

`temporal_hals_partials` computes the partial sums of $a_i^\mathsf{T}\mathbf{U}\mathbf{V}$ for a work item of up to 32
signals of a superblock of 4-by-4 blocks. Each invocation computes two frames of the 32 partial rows, and for each
column of the work item, it multiplies its two frames of the column's row of $\mathbf{V}$ by the 32 weights of the
column. The weights are the same for all invocations. Figure 8 shows the registers of one column.

![The registers of one column of a work item of temporal_hals_partials](figures/partials_scalar_weights.svg)

**Figure 8** The registers of one column of a work item of `temporal_hals_partials`.

`gemm_nn` computes the background term of the temporal update, $(a_i^\mathsf{T}\mathbf{U} q_0)\, q_1$. Each subgroup
of 64 invocations computes 8 rows of the output, so the values of the first operand in a chunk are the same for the
whole subgroup, and each invocation computes 8 columns from a chunk of the second operand in workgroup memory. Figure 9
shows a chunk.

![A chunk of b in workgroup memory, and the values of a that one subgroup multiplies by it](figures/gemm_nn_chunk.svg)

**Figure 9** A chunk of `b` in workgroup memory, and the values of `a` that subgroup 2 multiplies by it.

With the scalar operands, this product took 2.9 ms instead of 3.9 ms, and `gemm_nn` takes 0.62 times the time of
`gemm_nt` for its shape.

### 2.5 A Trace in Registers: `trace_statistics`

The local correlation image needs, for every pixel, the median of its residual trace over all frames and the median of
the absolute deviations from it. masknmf computes them with `torch.median` on a tile of the movie, and writes the
deviations, a boolean mask and a weighted copy of the tile (`signal_demixer.py:747–761`). `trace_statistics` holds the
trace of one pixel in the registers of one workgroup, in an array of the private address space:

```wgsl
var<private> keys: array<vec4<u32>, max_slots>;
```

Each invocation holds up to 8 vec4s of frames, its slots. For 19,498 frames, the workgroup has 1,024 invocations of 5
slots each. Figure 10 shows the slots for a trace of 4,096 frames.

![The slots of the invocations of trace_statistics for a trace of 4,096 frames](figures/trace_statistics_slots.svg)

**Figure 10** The slots of the invocations of `trace_statistics` for a trace of 4,096 frames.

The values are stored as 32-bit keys whose order is the order of the floats, and the workgroup finds the median without
sorting them: it determines the bits of the median one at a time, from the highest down, by counting the keys below a
candidate. For the median of the absolute deviations, each invocation replaces its keys by those of the deviations, and
a bit mask records the frames below the median, so no second array of registers is needed. The driver reports 40
registers and no scratch memory.

---

## 3. Workgroup Memory

Workgroup memory belongs to a workgroup. Every invocation of the workgroup can read and write it, and
`workgroupBarrier` makes each invocation wait until all invocations of the workgroup reach it, after which each can
read what the others wrote. On the Radeon 780M, a workgroup can have at most 65,536 bytes of workgroup memory. The
kernels of the demixing use it where invocations read the same values, and where they combine their results. Table 4
lists the main ones.

**Table 4** Workgroup memory in the main kernels of the demixing

| Kernel | Bytes | What it holds |
|---|---|---|
| `neighbor_correlations` | 39,424 | The normalized traces of a cell, the row above it and the columns to its left and right, 32 frames at a time |
| `gemm_nt` | 33,792 | Chunks of 32 columns of both operands, each row padded by one vec4 |
| `standard_image_bitmasks` | 21,504 | The rows of $\mathbf{V}\tilde{\mathbf{C}}^\mathsf{T}$ for the cell's columns and 64 signals, and the bits of their images |
| `cell_gram` | 19,456 | A chunk of 32 columns of the rows of the cell, then the partial sums of the invocations |
| `spatial_hals_diff` | 18,432 | A chunk of 32 frames of the rows of $\mathbf{V}$ and of the traces of a work item, each row padded by one vec4 |
| `gemm_nn` | 16,384 | A chunk of 8 rows of the second operand |
| `cell_spmm_t` | 10,240 | 16 pixels of the cell's tile columns and of the other operand at a time |
| `residual_traces` | 9,728 | A chunk of $\mathbf{V} - q_0 q_1$ for the cell's columns |
| `cell_quadratic_form` | 5,120 | A panel of 16 columns of the cell's matrix |
| `trace_statistics` | 4,608 | The counts of the subgroups, and the keys left after 12 bits |
| `ring` | 1,024 | Two rows of the pixels that the rings reach |

### 3.1 `spatial_hals_diff`: Padded Rows

The invocations of a subgroup read the same row of consecutive submatrices at the same time. In `v_tile` and `c_tile`,
each row of a chunk has one vec4 of padding, and the four rows of a submatrix are a quarter of the rows apart (the
function `quad_major`), so that these reads fall into different banks of workgroup memory. Figure 11 shows the
positions of the rows.

![The rows of v_tile in the order of quad_major](figures/v_tile_positions.svg)

**Figure 11** The rows of `v_tile` in the order of `quad_major`.

As shown, the four rows of the submatrix of rows 4 to 7 are at the positions 1, 25, 49 and 73. Each row of
$\mathbf{V}$ and each trace of a chunk is loaded from memory once for the work item, and the invocations of all
submatrices of its rows read it from workgroup memory. With superblocks of 2-by-2 blocks, work items of up to 32
signals and chunks of 32 frames, the kernel went from 24.9 to 14.6 ms.

### 3.2 `ring`: Two Rows at a Time

`ring` computes the ring model. It treats each of the $r_q$ columns of the spatial part of the background as an image,
and computes for each pixel the sum of the pixels at a distance of `ring_radius` from it. A workgroup of 64
invocations computes 16 rows and 64 columns of pixels, one column of 16 pixels for each invocation, and its rings reach
`ring_radius` rows and columns beyond them. Figure 12 shows the pixels
that a workgroup reads.

![The pixels that a workgroup of ring reads, and the two rows in workgroup memory](figures/ring_region.svg)

**Figure 12** The pixels that a workgroup of `ring` reads, and the two rows in workgroup memory.

As shown, the workgroup stages the rows one at a time in two arrays of one row, and each invocation adds the taps of
its 16 pixels in the staged row. The rows alternate between the two arrays, so the invocations can write the next row
while others still read the current one, and one `workgroupBarrier` per row is enough. The kernel's code is generated
for the taps of the ring, so each tap is added from a constant offset. masknmf computes the same sums with FFTs of the
padded images (Section 1.3).

### 3.3 `neighbor_correlations`: A Cell and Its Border

`neighbor_correlations` computes the products of the normalized residual trace of each pixel with those of 4 of its
neighbors: to its left, above, above left and above right. A workgroup has one invocation for each pixel of a cell, and
stages the traces of the cell, of the row above it and of the columns to its left and right in workgroup memory, 32
frames at a time. Figure 13 shows them.

![The region of a workgroup of neighbor_correlations in workgroup memory](figures/neighbor_correlations_region.svg)

**Figure 13** The region of a workgroup of `neighbor_correlations` in workgroup memory.

As shown, invocation 0 reads its own pixel and 4 pixels around it. Each staged value is loaded from memory once and read
by up to 5 invocations.

### 3.4 `standard_image_bitmasks`: Products and Bits

`standard_image_bitmasks` computes the standard correlation images of 64 signals at the pixels of a cell, a small
product of the cell's tile with the rows of $\mathbf{V}\tilde{\mathbf{C}}^\mathsf{T}$ of the cell's columns. The
workgroup copies these rows into `w_tile`, and each invocation computes 16 signals at 4 pixels, 64 values in registers.
Figure 14 shows what invocation 65 reads.

![w_tile in workgroup memory and the tile columns that invocation 65 reads](figures/bitmask_reads.svg)

**Figure 14** `w_tile` in workgroup memory, and the tile columns that invocation 65 of `standard_image_bitmasks` reads.

Each invocation normalizes its 64 values, compares them with the threshold, and sets the bits of those above it in the
workgroup variable `word_tile` with `atomicOr`. After a `workgroupBarrier`, the workgroup writes the words of its 64
signals, 8 words for each signal.

### 3.5 Panels, Compaction and Pairs of Pixels

Three more kernels use workgroup memory to keep its size small or to read each value once:

- `cell_quadratic_form` computes $u_x^\mathsf{T} M_c u_x$ for the pixels $x$ of a cell from the cell's Gram matrix
  $M_c$, which it stages in panels of 16 columns. The workgroup memory grows with the number of columns of a cell
  rather than its square: at 180 columns, 12 KB instead of 130 KB, which exceeds the limit. The panels took the kernel
  from 2.24 to 0.46 ms on the small movie, and from 3.08 to 3.27 ms on the demixing dataset.
- `trace_statistics` adds the counts of a bit with the sums of the subgroups and one exchange through workgroup memory.
  After 12 bits, it moves the keys that are left into `active_keys`, one for each invocation, so that each later count
  compares one key. With the keys in registers, these took the statistics of a band of 16 rows from 96 to 21 ms.
- `residual_traces` stages a chunk of $\mathbf{V} - q_0 q_1$ for the cell's columns, and each invocation computes two
  pixels, half a cell apart, so that each value that it reads serves both: 18 to 15 ms per band.

### 3.6 Kernels Without Workgroup Memory

Some kernels use no workgroup memory because their invocations share no values except those of the scalar loads:

- In `temporal_hals_partials`, each value of $\mathbf{V}$ is read by one invocation, and the weights come from scalar
  loads (Section 2.4).
- In `temporal_hals`, each invocation updates its own vec4 of frames of a trace.
- In `residual_pixels_x`, each invocation computes one pixel of a cell, and for each tile column of the cell, the sum
  of the row of $\mathbf{V} - q_0 q_1$ over the frames is the same for the whole workgroup.

---

## 4. Kernel Fusion

masknmf runs every step as PyTorch operations. Each operation runs as one or more kernels, which read their inputs
from memory and write their result to memory, where the next operation reads it. A fused kernel performs several steps
on a value while the value is in registers or workgroup memory, and writes only the last result to memory.

### 4.1 The Temporal Update of a Group

For each group of signals, masknmf runs nine operations and the CPU waits for the GPU once. `temporal_hals` updates
the traces of a group in one dispatch. Figure 15 compares them.

![masknmf's operations for a group, and temporal_hals](figures/temporal_group_fusion.svg)

**Figure 15** masknmf's operations for a group of the temporal update, and the kernel `temporal_hals`.

While executing `temporal_hals`, an invocation performs six steps:

1. It finds its signal $i$ in the group from the uniform `group` and `wid.y`, and its vec4 of frames from `wid.x` and
   `lid`.
2. It reads its vec4 of $c_i$, and adds $\lVert a_i \rVert^2 c_i$ and $(a_i \cdot a_j)\, c_j$ for each neighbor $j$ of
   $i$, from the vec4s of their traces.
3. It adds its vec4 of each partial row of $i$, which gives $a_i^\mathsf{T}\mathbf{U}\mathbf{V}$.
4. It subtracts its vec4 of the background term and $a_i \cdot b$.
5. It computes $c_i + (\text{sum} - \text{ac}) / \lVert a_i \rVert^2$, clips it at 0, and sets the frames beyond the
   last frame to 0.
6. It writes the vec4 into $c_i$, in place.

The signals of a group don't overlap, so the traces of the neighbors don't change during the group, and every signal
of a group is updated from the traces before the group, as in masknmf.

### 4.2 The Local Correlation Image

masknmf computes the local correlation image on 4 tiles of 259-by-259 pixels. For each tile, it writes about 13 arrays
of the size of the tile's movie, 5.2 GB each (`signal_demixer.py:1031–1120` and `747–761`). The kernels compute the
image in bands of 16 rows. Figure 16 compares them.

![masknmf's arrays of a tile, and the kernels of a band](figures/local_correlation_fusion.svg)

**Figure 16** masknmf's arrays of a tile of the local correlation image, and the kernels of a band.

As shown, the kernels write the residual traces of one band, 639 MB, and only small results after them.
`trace_statistics` computes the median, the threshold, the mean and the normalizer of a trace in one workgroup, and
`neighbor_correlations` normalizes the traces and multiplies them with their neighbors from workgroup memory. With the
changes of Sections 2.5 and 3.5, a local correlation image went from 4.77 to 1.72 s.

### 4.3 The Other Fused Kernels

Table 5 lists the other kernels of the demixing that replace several of masknmf's operations, and what each kernel
writes to memory.

**Table 5** masknmf's operations and the fused kernels

| masknmf's operations | Kernel | What the kernel writes |
|---|---|---|
| For each group: `v @ c_sub`, `q[1] @ c_sub`, `q[0] @ ...`, `-=`, `/=` and `c.T @ c_sub` (`regression_update.py:71–76`) | `spatial_hals_diff`: the dot products that are used, the background term in the same register tile, and the division by $\lVert c_i \rVert^2$ | The entries of each $\Delta_i$ |
| For each group: two selections of rows, gathers, products and `index_add_` for $\mathbf{U}$ and for $\mathbf{A}$, an addition, `relu_` and `masked_scatter_` (`regression_update.py:79–83`) | `spatial_hals_u_diff`: for each entry, $(\mathbf{U}\Delta_i)_x$ from the cell's tile, for all groups at once. `spatial_hals`: the term of the neighbors and the clipping at 0 | $(\mathbf{U}\Delta_i)_x$ of each entry, then the new values of the footprints |
| `support * images`, `pad`, `rfft2`, a product, `irfft2`, a crop, a reshape and `weights *` (`background_estimation.py:113–159`), twice | `ring` and `ring_weights` | The sums of the rings, and the weight of each pixel |
| The images of all signals, a reshaped copy, `> threshold`, `nonzero` and counts from sorted keys | `standard_image_bitmasks` and `bitmask_overlaps` | One bit per pixel and signal, and the overlap of each pair |
| For each merged component, in a Python loop: dense vectors of $p$ values and 5 alternating updates as separate products (`signal_demixer.py:2186–2203` and `2230`) | `rank_1_nmf_fit`: one workgroup for each component, the dot products in workgroup memory | The merged footprint and trace |
| The sums of the traces, $\mathbf{C}^\mathsf{T}$ times the traces of a group | `temporal_gram`: $c_i \cdot \mathbf{1}$, $\lVert c_i \rVert^2$ and $c_i \cdot c_j$ of the pairs that overlap | Three kinds of sums |
| `sparse.mm(a_sparse_t, u_sparse)`, the products with $q_0$, $\mathbf{A}^\mathsf{T} b$ and $\mathbf{A}^\mathsf{T}\mathbf{A}$ (`regression_update.py:118–140`) | `temporal_hals_w`, `temporal_hals_ring_w` and `temporal_hals_projection` | $a_i^\mathsf{T}\mathbf{U}$, $a_i^\mathsf{T}\mathbf{U} q_0$, $a_i \cdot b$, $\lVert a_i \rVert^2$ and $a_i \cdot a_j$ |

---

## 5. What Is Left

The update of the background is the largest cost of an iteration: 156 ms at rank 168, against 61 ms for the HALS
updates. Its product $\mathbf{V} N^\mathsf{T}$ runs at 1.7 TFLOP/s, 21% of the peak of the FMAs, and the factorizations
on the CPU are 4–7% of an iteration.

The kernels still write these intermediate results to memory and read them back:

- $\mathbf{V}\tilde{\mathbf{C}}^\mathsf{T}$, an $r$-by-$k$ matrix of 65.5 MB, in each update of the supports
- the entries of the $\Delta_i$ and the partial rows of the HALS updates, in each iteration
- the values that the first entry point of `spatial_hals.wgsl`, `residual_pixels.wgsl` and `residual_image_values.wgsl`
  writes for the second one, one value per entry, pixel or coordinate, so that each kernel binds at most the 16 storage
  buffers that Chrome gives
- $\mathbf{C} q_1^\mathsf{T}$ and the background term of the temporal update, $k$ rows of $T$ values, in each iteration
- $\mathbf{V} - q_0 q_1$, 852 MB, and the residual traces of a band, 639 MB, for the local correlation image

The times in this document come from the report, and some kernels changed after its measurements: `cell_quadratic_form`,
`trace_statistics`, `standard_image_bitmasks`, `temporal_hals_partials`, `temporal_hals`, and the update of the
background in `python/w_fastophys/demix/_background.py`.
