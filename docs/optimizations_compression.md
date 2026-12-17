# Optimizations of the Compression

This document compares the compression of the WGSL pipeline, `Compressor` in
`python/w_fastophys/compress/_compressor.py`, with masknmf's PyTorch compression, `compression_routine` in
`masknmf/compression/decomposition.py`, and explains where the kernels save time. Section 1 presents the largest gains.
Sections 2, 3 and 4 explain how the kernels use registers and local memory, how they use workgroup memory, and how they
fuse steps that masknmf runs as separate operations. Section 5 lists the data that still goes through memory.
`docs/pipeline.md` describes every kernel of the compression.

The numbers in this document come from three sources:

- the times of the kernels were measured on the Radeon 780M, and those of masknmf with CUDA on the RTX A1000
- the bytes that masknmf and the kernels read and write are counted from their code, for the default parameters of
  masknmf's `CompressStrategy`
- the registers and the workgroup memory of each kernel are those that the RADV driver reports
  (`RADV_DEBUG=shaderstats`) when it compiles the compute pipelines on the Radeon 780M with the overridden variables of
  the large movie

Two movies serve as examples:

- the large movie: 11,796 frames of 512-by-512 pixels, 6.2 GB in int16
- the small movie: 2,000 frames of 60-by-80 pixels

Only the small movie has a measured comparison. Its compression takes 0.18 s on the Radeon 780M, and masknmf takes
0.71–0.81 s with CUDA on the RTX A1000. The motion correction and the compression of the large movie take 8.6 s on the
Radeon 780M. There's no measurement of masknmf's compression of the large movie, so this document compares the two on it
by counting bytes and operations.

1. [The Largest Gains](#1-the-largest-gains)
2. [Registers and Local Memory](#2-registers-and-local-memory)
3. [Workgroup Memory](#3-workgroup-memory)
4. [Kernel Fusion](#4-kernel-fusion)
5. [What Still Goes Through Memory](#5-what-still-goes-through-memory)

## The Compression of a Block

masknmf compresses the movie in blocks of 32-by-32 pixels that start every 16 pixels, so that neighboring blocks overlap
by half. A frame of 512-by-512 pixels has 31 rows of 31 blocks: 961 blocks. In this document, $X$ denotes one block of
the normalized movie, a 1024-by-$T$ matrix, where $T$ is the number of frames. Row $x$ of $X$ is pixel $x$ of the block
in all frames, and its element ($x$, $t$) is $(y_x(t) - \mu_x)/\sigma_x$, where $y_x(t)$ is the value of the pixel in
frame $t$, $\mu_x$ is its mean over the frames, and $\sigma_x$ is the standard deviation of its noise. masknmf
decomposes each block in five steps:

1. The sketch $S_1 = X\Omega$, where $\Omega$ is a $T$-by-25 matrix of standard normal values, and $Q$ from the QR
   decomposition of $S_1$.
2. The projection $P_1 = Q^\mathsf{T} X$, a 25-by-$T$ matrix, and its SVD.
3. The temporal basis $D$: the right singular vectors of the projection of $P_1$ onto its left singular vectors of the
   20 largest singular values, with the mean of each row subtracted (masknmf's PCA).
4. The sketch $S_2 = X D^\mathsf{T}$, and $O$, its left singular vectors.
5. $M = O^\mathsf{T} S_2$ and its SVD, which give the spatial and the temporal components of the block.

masknmf also decomposes 250 blocks of standard normal noise, with one component each, and the roughness of their
components sets the thresholds that select the components of the movie.

masknmf runs these steps for one block at a time, in a Python loop over the blocks, as PyTorch operations on the GPU.
Each operation runs as one or more kernels, which read their inputs from memory and write their results to memory. The
kernels of `Compressor` run each step for a batch of blocks at once: the blocks of a group of consecutive rows of
blocks, up to 310 blocks for the large movie, or the 250 noise blocks. The products with the blocks and the sums over
the frames run on the GPU in four stages, and the factorizations of small matrices run on the CPU in float64 between the
stages. Figure 1 shows the stages.

![The four GPU stages of the decomposition of a batch of blocks](figures/compression_stages.svg)

**Figure 1** The four GPU stages of the decomposition of a batch of blocks.

---

## 1. The Largest Gains

This section presents the five largest gains of the kernels over masknmf's compression: fewer and smaller reads of the
blocks, noise that is never stored, one dispatch for a batch of blocks, Gram matrices instead of SVDs of long matrices,
and statistics that are computed once for each pixel.

### 1.1 Three Reads of a Block in int16

For each block, masknmf copies the block out of the movie, normalizes it, and multiplies it by five matrices. Table 1
lists the operations that read or write an array of the size of the block, a 1024-by-$T$ float32 array: 48 MB for the
large movie.

**Table 1** masknmf's operations on arrays of the size of a block

| Number | Operation | Reads | Writes |
|---|---|---|---|
| 1 | `dataset[frames, slice_dim1, slice_dim2]`: a copy of the block | 1 | 1 |
| 2 | `subset.mean(dim=0)` | 1 | 0 |
| 3 | `subset - subset_mean` | 1 | 1 |
| 4 | `subset ** 2` | 1 | 1 |
| 5 | `torch.sum(..., dim=0)` of the squares | 1 | 0 |
| 6 | `subset[1:, :, :] * subset[:-1, :, :]` | 2 | 1 |
| 7 | `torch.sum(..., dim=0)` of the lag products | 1 | 0 |
| 8 | `subset /= subset_noise_std` | 1 | 1 |
| 9 | `subset * subset_pixel_weighting` | 1 | 1 |
| 10 | `subset_weighted *= subset_frame_weighting` | 1 | 1 |
| 11 | `input_matrix @ random_data`: $X\Omega$ | 1 | 0 |
| 12 | `q.T @ input_matrix`: $Q^\mathsf{T} X$ | 1 | 0 |
| 13 | `lowres_spatial_basis_r.T @ spatial_pooled_subset_r` | 1 | 0 |
| 14 | `subset_weighted_r @ temporal_basis_from_downsample.T` | 1 | 0 |
| 15 | `subset_r @ temporal_basis_from_downsample.T` | 1 | 0 |

As shown, the operations read the block 16 times and write an array of its size 7 times. With the default parameters,
the pixel weights and the frame weights are all 1, but operations 9 and 10 still read and write the block. For a movie
with more frames than masknmf's `frame_batch_size`, such as the large movie, operation 1 also corrects the motion of the
block (Section 1.5). For the large movie, the 23 reads and writes are 1.1 GB per block and 1.07 TB for the 961 blocks.
The kernels read each block 3 times, in int16: 72 MB per block, 70 GB for the 961 blocks. `pixel_statistics` reads the
movie twice more, 12 GB, which gives 82 GB in total. Figure 2 shows the reads and writes of one block.

![The reads and writes of the memory of the GPU for one block](figures/block_memory_passes.svg)

**Figure 2** The reads and writes of the memory of the GPU for one block of the large movie, in masknmf and in the
kernels.

Three changes account for the difference:

- The kernels normalize each value of the movie in registers when they read it (Section 4), so nothing is written for
  operations 1 to 10.
- The motion correction stores the movie in int16, two values in each 32-bit word, which halves the bytes of every
  read. The rounding has an error with a standard deviation of 0.29 raw units, and the noise of the large movie has a
  standard deviation of 87 raw units at the 1st percentile of its pixels. The detrender isn't ported to int16 values:
  with a detrender, the motion corrected movie is passed as an array and stored in float32, and the reads of the
  kernels are twice as large.
- Two of masknmf's five products are computed from smaller matrices. With $L$ the left singular vectors of $P_1$ of the
  20 largest singular values, operation 13 computes $(QL)^\mathsf{T} X$, which equals $L^\mathsf{T} P_1$, so the
  kernels compute $D$ from the 25 rows of $P_1$ instead of the 1,024 rows of $X$. Operations 14 and 15 compute the same
  product $X D^\mathsf{T}$ when the weights are 1, and the kernels compute it once, as $S_2$.

The kernels read a block in two orders. An invocation of `block_sketch` loops over the frames of two pixels, and an
invocation of `block_projection` loops over the rows of the block in two frames. The movie is stored in tiles: a tile
is 16 adjacent pixels of a row of a frame, and the buffer holds each tile in all frames one after the other, so that
both orders read consecutive bytes. Figure 3 shows the words of a tile.

![The 16 int16 values of a tile in one frame](figures/movie_tile_words.svg)

**Figure 3** The 16 int16 values of a tile in one frame.

As shown, four consecutive frames of a tile fill a cache line of 128 bytes. Table 2 lists the times of kernels that
only read the movie in the order of the block products, for a batch of 310 blocks of the large movie.

**Table 2** Time of the reads of the movie for a batch of 310 blocks, in ms

| Order of the reads | Frame after frame | Tiles |
|---|---|---|
| `block_projection` | 111 | 49 |
| `block_sketch` | 241 | 34 |

The motion correction writes the tiles in 41 ms per batch, against 29 ms frame after frame. With the tiles and the
current `block_sketch` and `block_projection`, the block products of a batch went from about 2.45 s to 0.54 s, and the
motion correction and compression of the large movie from 14.7 s to 8.65 s.

### 1.2 Noise That Is Never Stored

For each of the 250 noise blocks, masknmf draws a $T$-by-1024 matrix with `torch.randn`, 48 MB for the large movie, and
runs it through operations 3 and 8 to 15 of Table 1, with a mean of 0 and a noise standard deviation of 1. That is 14
reads and writes of 48 MB per block, 169 GB for the 250 blocks, and the 250 matrices would take 12 GB if they were
stored together.

`block_sketch` and `noise_projection` generate each value of the noise in registers, where they multiply it. Figure 4
shows how an invocation generates the values of a pixel in two frames.

![How an invocation generates the noise of a pixel in two frames](figures/noise_pair.svg)

**Figure 4** How an invocation generates the noise of a pixel in two frames.

As shown, a PCG hash of the seed of the block and the index of the value gives two uniform values, and the Box–Muller
transform turns them into the values of two consecutive frames. A value depends only on the seed and the index, so
every kernel that multiplies a noise block generates the same values. `noise_projection` has one invocation for each
two frames, so each transform gives the two values that the invocation multiplies. On the small movie, where the noise
blocks are most of the work, generating the values in pairs and multiplying them where they're generated, instead of
first copying them into workgroup memory, took the compression from 0.36 s to 0.28 s.

### 1.3 One Dispatch for a Batch of Blocks

masknmf decomposes the 961 blocks of the large movie and the 250 noise blocks one at a time, in a Python loop. Each
block runs a QR decomposition and four SVDs on the GPU, and the CPU waits for the GPU whenever the next step depends on
a value that is on the GPU. For a block of the movie, this happens at least 13 times:

- four tests `if torch.count_nonzero(...) == 0` of singular values and standard deviations
- seven boolean masks, such as `sing[indices_to_keep]`, whose results have a size that depends on the data
- `torch.nonzero` and `.item()` in the PCA

The kernels compute each product for a batch of up to 310 blocks in one dispatch. A batch of the movie takes ten
dispatches, `pixel_statistics` and the nine of Figure 1, and the CPU waits for the GPU four times, once after each
stage. The QR decompositions, the eigendecompositions and the SVDs run on the CPU in float64, those of all blocks of the
same shape in one numpy call. `_run_stages` runs the noise blocks and the batches of the movie as two generators of
stages. In each round, it records and submits the next stage of each, and then reads the results of both, so that the
CPU work of one overlaps the GPU work of the other, and each round waits for the GPU once. On the small movie, this
took the compression from 283 ms to 210 ms, and the factorizations of all blocks of the same shape in one call took it
to 179 ms.

### 1.4 Gram Matrices Instead of SVDs of Long Matrices

For every block, masknmf computes on the GPU the SVD of $P_1$, a 25-by-$T$ matrix, and in its PCA the SVD of a matrix
of up to 20 rows and $T$ columns. The kernels need only the left singular vectors and the singular values of $P_1$,
which are the eigenvectors and the square roots of the eigenvalues of the 25-by-25 Gram matrix $P_1 P_1^\mathsf{T}$.
`cell_gram` computes the Gram matrices of all blocks of a batch in one dispatch, and `row_sums` the sums of the rows of
$P_1$, from which the means of the PCA follow. The CPU reads back 28-by-28 values and 28 sums per block, and computes
the SVD of $P_1$ and the PCA from them in float64. $P_1$ itself never leaves the GPU, and the PCA becomes the
coefficients of one product with the rows of $P_1$ and a row of ones, which `rows_combination` computes
(Section 4.2).

### 1.5 Statistics Computed Once for Each Pixel

Each pixel lies in up to four blocks. Figure 5 shows this for the pixels of a cell, a square of 16-by-16 pixels, which
lies in four blocks.

![The four blocks that contain cell (1, 1)](figures/cells_and_blocks.svg)

**Figure 5** The four blocks that contain cell (1, 1).

masknmf computes the mean and the noise standard deviation of each pixel again for every block that contains it
(operations 2 to 7 of Table 1), and with a detrender it detrends the traces of the pixels of every block.
`pixel_statistics` computes the mean and the noise standard deviation of each pixel once, and `SplineDetrender`
detrends each trace once, in place in the tiles.

When a movie has more frames than masknmf's `frame_batch_size`, 10,000 by default, masknmf reads each block from the
motion corrected movie, which corrects the frames when they're read. Each block is therefore corrected again from the
raw frames, in a window of 75-by-75 pixels around its 32-by-32 pixels. For a frame of the large movie, the windows of
the 961 blocks have 5.4 million pixels, 17 times the 313,600 pixels of the window of the whole frame. The kernels
correct each frame once and store it in the tiles.

---

## 2. Registers and Local Memory

The data of a kernel can be in four places. Figure 6 shows them.

![The memory of the GPU, the L2 cache, workgroup memory and registers](figures/memory_levels.svg)

**Figure 6** The memory of the GPU, the L2 cache, workgroup memory and registers on the Radeon 780M.

- The memory of the GPU holds the storage buffers. The Radeon 780M has no memory of its own and uses the laptop's
  memory, which it reads at about 80 GB/s.
- The L2 cache, 2 MB, holds data of the memory that was read or written recently. Reads that hit it run at 854 GB/s.
- Workgroup memory belongs to a workgroup (Section 3).
- Registers belong to an invocation, or to a subgroup for the scalar registers (Section 2.4), and the arithmetic
  instructions work on them.

WGSL has no local memory. In this document, local memory means the variables that an invocation declares for itself,
with `var` in a function (the function address space) or with `var<private>` (the private address space). The compiler
can keep a variable of local memory in registers when it knows every index into it once the compute pipeline is
created. Otherwise, it may place the variable in scratch memory, which is part of the memory of the GPU. The driver
reports no scratch memory for any kernel of the compression (Table 3).

### 2.1 Structs Instead of Arrays

`block_products.wgsl` keeps the 28 sums of a pixel or a frame in the fields of a struct instead of an array:

```wgsl
// the columns of a pixel or frame, 4 per vec4, those from n_columns4 on not used
struct Columns {
    c0: vec4<f32>,
    c1: vec4<f32>,
    c2: vec4<f32>,
    c3: vec4<f32>,
    c4: vec4<f32>,
    c5: vec4<f32>,
    c6: vec4<f32>,
}
```

The number of vec4s of columns is the overridden variable `n_columns4`, and every function that works on a `Columns`
tests it. The following function of `block_projection` adds the products of a pixel with its row of `w` to the sums of
a frame:

```wgsl
// x + y w_row
fn add_pixel(x: Columns, y: f32, w_row: Columns) -> Columns {
    let y4 = vec4<f32>(y);
    var z = x;
    z.c0 = fma(y4, w_row.c0, x.c0);
    if (n_columns4 > 1u) {
        z.c1 = fma(y4, w_row.c1, x.c1);
    }
    if (n_columns4 > 2u) {
        z.c2 = fma(y4, w_row.c2, x.c2);
    }
    if (n_columns4 > 3u) {
        z.c3 = fma(y4, w_row.c3, x.c3);
    }
    if (n_columns4 > 4u) {
        z.c4 = fma(y4, w_row.c4, x.c4);
    }
    if (n_columns4 > 5u) {
        z.c5 = fma(y4, w_row.c5, x.c5);
    }
    if (n_columns4 > 6u) {
        z.c6 = fma(y4, w_row.c6, x.c6);
    }
    return z;
}
```

As shown, the code names each field, so the compiler knows which sums every instruction reads and writes. The tests of
`n_columns4` are resolved when the compute pipeline is created, so the pipeline for 20 columns has no instructions for
`c5` and `c6`. The structs `Frames`, `Words` and `RowWords` hold the 16 normalized values of a step, the words of 16
frames and the words of a row of a block in the same way, and `ColumnsPair` holds the sums of the two pixels or the two
frames of an invocation (Section 2.5). `add_row` calls `add_row_pixel` for the 32 pixels of a row with constant
offsets, so the `switch` of `row_word`, which picks the word of a pixel, has a constant argument in each call.

One kernel keeps arrays in local memory, indexed by loops whose bounds are known when the compute pipeline is created:
`noise_projection` keeps its sums in arrays of `max_columns4` vec4s, indexed by loops over `n_columns4`. The driver
reports no scratch memory for it. The first pass of the rolling minimum of `maximin` keeps its 16 values in four vec4
variables, which stay in registers. Table 3 lists what the driver reports for each kernel.

**Table 3** Registers and workgroup memory of the kernels of the compression on the Radeon 780M

| Kernel | Vector registers | Spilled registers | Scratch memory | Workgroup memory (bytes) | Subgroups per SIMD |
|---|---|---|---|---|---|
| `block_sketch`, 28 columns | 240 | 0 | 0 | 0 | 4 |
| `block_sketch`, 20 columns | 168 | 0 | 0 | 0 | 6 |
| `block_projection`, 28 columns | 248 | 0 | 0 | 0 | 4 |
| `block_sketch`, noise, 8 columns | 96 | 0 | 0 | 0 | 10 |
| `noise_projection`, 8 columns | 40 | 0 | 0 | 0 | 24 |
| `pixel_statistics` | 16 | 0 | 0 | 0 | 32 |
| `normal` | 16 | 0 | 0 | 0 | 32 |
| `cell_gram`, 28 rows | 72 | 0 | 0 | 16,384 | 14 |
| `row_sums` | 16 | 0 | 0 | 2,048 | 32 |
| `rows_combination` | 16 | 0 | 0 | 0 | 32 |
| `row_roughness` | 16 | 0 | 0 | 1,024 | 32 |
| `maximin`, a window of 441 frames | 32 | 0 | 0 | 19,456 | 14 |
| `subtract_trend` | 32 | 0 | 0 | 0 | 32 |

The vector registers are those of one invocation, each 32 bits. A SIMD is the unit of the GPU that executes subgroups,
and the last column is the number of subgroups that a SIMD can hold at once, which the driver computes from the
registers and the workgroup memory of the kernel. `maximin` and `subtract_trend` were compiled for the large movie in
float32 tiles.

### 2.2 What the Registers of `block_sketch` Hold

Figure 7 shows the variables of an invocation of `block_sketch` that stay in registers through its loop over the
frames of its two pixels.

![The variables of an invocation of block_sketch that stay in registers](figures/block_sketch_registers.svg)

**Figure 7** The variables of an invocation of `block_sketch` that stay in registers, with 28 columns.

As shown, the sums take 168 registers, 84 for each pixel, in three levels: `sum` adds 64 frames, `sum16` adds 16 of
these sums, and `total` adds the sums of 1,024 frames, which keeps the rounding error of float32 sums over 11,796 frames
small. `y0` and `y1` hold the 16 normalized values of each pixel in the current step, and `next0` and `next1` hold the
words of the next 16 frames, which are loaded while the current step is multiplied (Section 2.3). Before it schedules
the instructions, the compiler needs 209 registers, and the driver allocates 240. With 20 columns, the compiler needs
161 registers and the driver allocates 168.

The variables of `block_projection` that stay in registers through its loop over the rows of the block take 176
registers: for each of its two frames, the 28 sums of the frame in `total`, the 28 sums of the current row in
`row_sum`, the 16 words of the 32 pixels of the current row, and the 16 words of the next row. Before it schedules the
instructions, the compiler needs 181 registers, and the driver allocates 248.

More registers for each invocation leave room for fewer subgroups on a SIMD: 4 for `block_sketch` and
`block_projection` with 28 columns, against 32 for the kernels with 16 registers.

### 2.3 Loads in Flight During the Products

A load from memory takes much longer than an FMA, and an invocation waits for a load only when it uses the loaded
value. `block_sketch` loops over the frames in steps of 16, and loads the words of the next step before it multiplies
the current one:

```wgsl
for (var s = 0u; s < n_steps; s++) {
    let t = 16u * s;
    var y0: Frames;
    var y1: Frames;
    if (noise) {
        y0 = noise_frames(offset, p0, t);
        y1 = noise_frames(offset, p1, t);
    } else {
        let words0 = next0;
        let words1 = next1;
        next0 = load_words(index0, t + 16u);
        next1 = load_words(index1, t + 16u);
        y0 = movie_frames(words0, col0, mean0, noise_std0, t);
        y1 = movie_frames(words1, col1, mean1, noise_std1, t);
    }
    sum = add_step(sum, y0, y1, b, 4u * s);
    if (s % 4u == 3u) {
        sum16 = add_columns_pair(sum16, sum);
        sum = ColumnsPair();
        if (s % 64u == 63u) {
            total = add_columns_pair(total, sum16);
            sum16 = ColumnsPair();
        }
    }
}
```

As shown, `words0` and `words1` hold the words that the previous step loaded, and `next0` and `next1` receive the words
of the next step, whose loads are in flight while the invocation multiplies `y0` and `y1`. Figure 8 shows the steps
over time.

![The loads and the FMAs of the steps of an invocation of block_sketch](figures/block_sketch_prefetch.svg)

**Figure 8** The loads and the FMAs of the steps of an invocation of `block_sketch`.

`block_projection` loads the next row of its block while it multiplies the current row, and `cell_gram` loads the next
chunk of 32 columns into registers while it multiplies the current chunk in workgroup memory (Section 3.2).

### 2.4 Values That Are the Same for a Subgroup

`block_sketch` reads the matrix that it multiplies from the storage buffer `w`: $\Omega^\mathsf{T}$ for $S_1$ and $D$
for $S_2$, with one row for each column of the sketch and one column for each frame. The values of `w` that an
invocation multiplies depend on the block and the frame, but not on the pixel, so they're the same for all invocations
of a workgroup. RADV loads a value that is the same for all invocations of a subgroup, from a uniform buffer or a
read-only storage buffer, with one scalar load into a scalar register, which the invocations of the subgroup share.
Figure 9 shows one FMA instruction of a subgroup of `block_sketch`.

![One FMA instruction of a subgroup of block_sketch](figures/scalar_operands.svg)

**Figure 9** One FMA instruction of a subgroup of `block_sketch`, with the pixels in a vector register and a value of
`w` in a scalar register.

As shown, each invocation loads its own pixels into vector registers, and one scalar load gives the value of `w` to
the 64 invocations for the FMAs of both of their pixels. On the Radeon 780M, an FMA with one factor in a scalar register
also runs faster than an FMA with all its operands in vector registers. Table 4 lists the rates of a microbenchmark of
FMAs.

**Table 4** Rate of FMAs on the Radeon 780M by where their operands are, in TFLOP/s

| Operands | Rate |
|---|---|
| Constants: the peak | 8.08 |
| Three vector registers | 4.36 |
| One factor in a scalar register | 6.36 or 7.24, depending on the factor |

As shown, the FMAs reach 79–90% of the peak with a scalar operand, and 54% with three vector registers. In
`block_projection`, whose invocations compute frames, the values of $Q$ and the means and noise standard deviations of
the pixels are the same for a whole workgroup too, and so are the entries of the sparse matrix in `rows_combination`.

### 2.5 Two Pixels or Two Frames in Each Invocation

An invocation of `block_sketch` computes two pixels of its block, pixels i and i + 256 of the 512 of its workgroup,
and an invocation of `block_projection` computes two frames, frames i and i + 256 of the 512 of its workgroup. The
invocation loads each value of `w` once and multiplies it with both pixels or both frames, so the kernels do half the
scalar loads for the same FMAs. Each sum adds the same products in the same order as with one pixel or one frame per
invocation, so the results are equal bit for bit. Table 5 lists the GPU times of the block products, from timestamps at
the beginning and the end of each compute pass, for one compression of frames 0 to 2,999 of the motion corrected large
movie in float32.

**Table 5** GPU time of one compression of 3,000 frames of the large movie in float32, in ms: one pixel or frame per
invocation → two

| GPU | `block_sketch` | `block_projection` | All kernels of the compression |
|---|---|---|---|
| Radeon 780M | 822–824 → 916–940 | 965–974 → 902–908 | 2,510–2,525 → 2,546–2,574 |
| RTX A1000 | 1,163–1,168 → 733–737 | 1,409–1,416 → 1,155–1,159 | 3,333–3,347 → 2,645–2,650 |
| RTX 3080 | 259–262 → 164–165 | 314–317 → 251–252 | 751–757 → 593–594 |

As shown, on the two NVIDIA GPUs the sketches take 37% less time, the projections 18% to 20% less, and the whole
compression 21% less GPU time. On the Radeon 780M, the sketches take 13% more time and the projections 7% less, and
the whole compression takes 2% more GPU time. The kernels keep the sums of two pixels or two frames, so they need about
twice the registers (Table 3), and a SIMD of the Radeon 780M holds 4 of their subgroups instead of 8 and 10.

Three other ways to share loads were measured in the same way, each against two pixels or two frames per invocation:

- two blocks in each invocation of `block_sketch`: the same bits, and sketches that take 30% to 72% more time on the
  three GPUs
- two blocks in each invocation of `block_projection`: the same bits, and projections that take 16% less time on the
  RTX A1000 and 23% less on the RTX 3080, but 28% more on the Radeon 780M
- in `block_projection`, the sums over tiles of 16-by-16 pixels, then over the 4 tiles of each block: other bits, as
  the order of the sums changes, and projections that take 8% less time on the RTX A1000 and 14% less on the RTX 3080,
  but 2% more on the Radeon 780M

---

## 3. Workgroup Memory

Workgroup memory belongs to a workgroup. Every invocation of the workgroup can read and write it, and
`workgroupBarrier` makes each invocation wait until all invocations of the workgroup reach it, after which each can
read what the others wrote. On the Radeon 780M, a workgroup can have at most 65,536 bytes of workgroup memory. The
kernels of the compression use it only where invocations share data: to share the loads of a chunk of a matrix, to add
the partial sums of invocations, and to keep a segment of a trace through several stages. Table 6 lists them.

**Table 6** Workgroup memory in the kernels of the compression

| Kernel | Bytes | What it holds |
|---|---|---|
| `cell_gram` | 16,384 | A chunk of 32 columns of $P_1$, then the partial submatrices of the invocations |
| `row_sums` | 2,048 | The sums of the invocations, and the sums of the chunks of a row |
| `row_roughness` | 1,024 | The sums of the invocations |
| `maximin` | Up to 64,000 | A segment of a trace and its halos, in two arrays of up to 8,000 floats |
| `block_sketch`, `block_projection`, `noise_projection`, `pixel_statistics`, `normal`, `rows_combination`, `subtract_trend` | 0 | |

### 3.1 The Block Products: Shared Pixels Through the L2 Cache

The invocations of `block_sketch` and `block_projection` share no values except those of the scalar loads
(Section 2.4), so these kernels use no workgroup memory. The kernel that `block_projection` replaced copied the rows of
a block into workgroup memory first, and the current one gives bitwise identical results without it. What the
workgroups of the block products share is the movie: each pixel lies in up to four blocks (Figure 5), and the
workgroups of these blocks read the same words. When they run at about the same time, the L2 cache serves the later
reads. `get_sketch_chunks` orders the workgroups of `block_sketch` by the row of the frame of their first pixel, and
then by column. Figure 10 shows the order for a frame of 64-by-64 pixels.

![The order of the workgroups of block_sketch](figures/sketch_dispatch_order.svg)

**Figure 10** The order of the workgroups of `block_sketch` for the 9 blocks of a frame of 64-by-64 pixels.

As shown, the six workgroups that read rows 16 to 31 are dispatched one after the other, and workgroups 3 and 4, 5 and
6, and 7 and 8 read the same pixels. With the earlier workgroups of 256 pixels, one pixel for each invocation, reading
the movie in this order took 34 ms instead of 85 ms for a batch of 310 blocks of the large movie. `block_projection`
dispatches its workgroups with the blocks varying fastest, so that neighboring blocks read their shared pixels at about
the same time.

### 3.2 `cell_gram`: One Load for Seven Invocations

`cell_gram` computes the Gram matrices $P_1 P_1^\mathsf{T}$ of the blocks of a batch, one workgroup per block. The 25
rows of $P_1$, padded to 28, give a 28-by-28 Gram matrix of 7-by-7 submatrices of 4-by-4 values, and 28 of these
submatrices lie on or above the diagonal. Each invocation computes one of the 28 submatrices over part of the columns,
so the 256 invocations of the workgroup form 9 groups of 28, and 4 invocations are idle.

The workgroup takes the columns of $P_1$ 32 at a time, in chunks. For each chunk, invocations 0 to 223 each load one
vec4 from the buffer, 4 consecutive columns of one row of $P_1$, and store its 4 values into workgroup memory column by
column, so that a vec4 of workgroup memory holds 4 rows at one column. Figure 11 shows a chunk in workgroup memory and
the submatrices.

![A chunk of P1 in the workgroup memory of cell_gram](figures/cell_gram_workgroup.svg)

**Figure 11** A chunk of $P_1$ in the workgroup memory of `cell_gram`, and the submatrices of $P_1 P_1^\mathsf{T}$.

As shown, for each column of the chunk that its group takes, an invocation reads the vec4 of the 4 rows of its
submatrix and the vec4 of its 4 columns, and adds their outer product to its sums: 16 FMAs. Each vec4 of the chunk is
loaded from memory once, and the 7 invocations of a group whose submatrices contain its rows read it from workgroup
memory. At the end, the groups add their partial submatrices through workgroup memory, 4 vec4s for each invocation,
which takes the 16,384 bytes of Table 6.

### 3.3 Sums of Rows: `row_sums` and `row_roughness`

`row_sums` and `row_roughness` sum the values of a row with one workgroup per row. Each invocation adds the values of
the row at its positions, and `workgroup_sum` adds the 256 partial sums by a tree in workgroup memory. Figure 12 shows
the tree for 8 invocations.

![workgroup_sum of 8 invocations](figures/reduction_tree.svg)

**Figure 12** `workgroup_sum` of 8 invocations: each step halves the number of invocations that add.

The order of the additions is fixed, so the sums are deterministic. `row_roughness` calls `workgroup_sum` four times on
the same 1,024 bytes: for the mean of the row, and for the three sums of the roughness and the standard deviation.

### 3.4 `maximin`: All Stages of a Segment in Workgroup Memory

`maximin` computes the lower envelope of the traces for the detrending: each trace smoothed by a Gaussian, its rolling
minimum, and the rolling maximum of that. One workgroup computes one segment of a trace, at most 1,536 frames, and
reads the halos of frames that the Gaussian and the rolling windows need on both sides of the segment. The segment and
its halos stay in workgroup memory through all stages, in two arrays `a` and `b` of at most 8,000 floats. Figure 13
shows the stages.

![The stages of a workgroup of maximin](figures/maximin_stages.svg)

**Figure 13** The stages of a workgroup of `maximin`.

As shown, the workgroup reads the trace once and writes only the envelope. The smoothing gives each invocation a block
of 5 consecutive frames: the invocation reads the 5 + 2 `radius` values that the block needs once, keeps 5 of them in
registers and moves them by one value per tap, 4 taps per loop iteration. The frames outside whole blocks, near the
ends of the trace and at the end of the segment, go one to an invocation, so that no invocation computes several of
them while the others wait at the barrier. The rolling minimum and maximum are computed by doublings that move the
values between `a` and `b`, and their first pass runs three doublings in registers: each invocation reads 16
consecutive values and writes the extrema of 9 runs of 8 values.

Both counts are odd because of the banks of workgroup memory. Workgroup memory has 32 banks of 4 bytes, and a read of
32 floats that lie 4 apart hits only 8 of the banks, 4 floats in each, which the bank reads one after the other.
Floats that lie 5 or 9 apart are in 32 different banks.

Segments of 1,536 frames were the fastest on the Radeon 780M for a window of 221 frames, and within 1% of the fastest
for a window of 441 frames. Shorter segments need less workgroup memory, so that more workgroups run at once, but they
read and compute more halos.

---

## 4. Kernel Fusion

masknmf runs every step as PyTorch operations. Each operation runs as one or more kernels, which read their inputs
from memory and write their result to memory, where the next operation reads it. A fused kernel performs several steps
on a value while the value is in registers or workgroup memory, and writes only the last result to memory. Figure 14
compares masknmf's operations from the movie to the sketch $X\Omega$ with the kernel `block_sketch`.

![masknmf's operations and block_sketch](figures/eager_and_fused.svg)

**Figure 14** masknmf's operations from the movie to the sketch of a block, and the kernel `block_sketch`.

As shown, masknmf writes seven arrays of the size of the block before `input_matrix @ random_data` reads the last of
them. `block_sketch` reads the int16 words of a pixel once and writes its 28 sums.

### 4.1 The Steps of an Invocation of `block_sketch`

While executing `block_sketch`, an invocation performs seven steps:

1. It reads its block and the first of the 512 pixels of its workgroup from `chunks[wid.x]`, and adds `lid` and
   `lid + 256` to get its two pixels.
2. It reads the mean and the noise standard deviation of its two pixels.
3. It loads the words of its two pixels in frames 0 to 15.
4. For each step of 16 frames, it starts the loads of the next 16 frames.
5. It unpacks the 16 int16 values of each pixel in the step, subtracts the mean, divides by the noise standard
   deviation, and sets the values beyond the last frame to 0.
6. It multiplies the 16 values of each pixel by the values of the 28 rows of `w` at the same frames, each value of `w`
   for both pixels, and adds the products to `sum`. Every 4 steps it adds `sum` to `sum16`, and every 64 steps `sum16`
   to `total`.
7. After the last step, it writes the 28 sums of each pixel: the rows of the sketch of its two pixels. A second pixel
   beyond the block is the first pixel again, and its sums are not written.

Step 5 is the function `movie_values4`, for 4 frames at a time:

```wgsl
// the normalized values of the frames t:t + 4 of the pixel of column col
fn movie_values4(words: vec4<u32>, col: u32, mean: f32, noise_std: f32, t: u32) -> vec4<f32> {
    let x = vec4<f32>(
        word_value(words.x, col),
        word_value(words.y, col),
        word_value(words.z, col),
        word_value(words.w, col),
    );
    let y = (x - mean) / noise_std;
    return select(y, vec4<f32>(), vec4<u32>(t) + vec4<u32>(0u, 1u, 2u, 3u) >= vec4<u32>(n_frames));
}
```

As shown, `word_value` takes the 16 bits of the pixel from its word and converts them to a float, and the value is
normalized and set to 0 beyond the last frame in registers. A value goes from its word in the movie to an FMA without
being written anywhere, and the mean and the noise standard deviation are read once for all frames.

### 4.2 The Other Fused Kernels

Table 7 lists the other kernels of the compression that replace several of masknmf's operations, and what each kernel
writes to memory.

**Table 7** masknmf's operations and the fused kernels

| masknmf's operations | Kernel | What the kernel writes |
|---|---|---|
| Operations 2 to 7 of Table 1, and `torch.sqrt` | `pixel_statistics`: a loop over the frames for the mean, then a loop for the squares and the lag products, with the previous value in a register | The mean and the noise standard deviation of each pixel |
| `torch.randn`, then the operations of Table 1 | `block_sketch` and `noise_projection`: the noise generated in registers (Section 1.2) | The products |
| Operation 13, `torch.std`, the removal of the rows of standard deviation 0, the subtraction of the means, and `torch.linalg.svd` in the PCA | `rows_combination`: $D$ from the rows of $P_1$ and a row of ones, with coefficients that the CPU computes from the Gram matrices | $D$ |
| `torch.abs`, the second differences and `torch.mean` of the temporal roughness, and `std` of the temporal components | `row_roughness`: a loop over a component for its mean, then one loop for the second differences, the absolute values and the squares | 4 sums for each component |
| `F.pad`, `F.conv1d`, a negation, `F.pad`, `F.max_pool1d`, a negation, `F.pad` and `F.max_pool1d` | `maximin`: all stages in workgroup memory (Section 3.4) | The envelope |
| `basis @ coeffs` and `data - trend` | `subtract_trend`: the trend of each value from the coefficients and the basis, subtracted in place | The movie, in place |

### 4.3 What the CPU Reads Back

Between the stages, the CPU reads only what the factorizations need. Table 8 lists the reads of a batch of 310 blocks
of the large movie.

**Table 8** What the CPU reads for a batch of 310 blocks of the large movie

| When | What | Values per block | Bytes for the batch |
|---|---|---|---|
| After stage 1 | The sketch $S_1$ | 1,024 × 28 | 35.6 MB |
| After stage 2 | The Gram matrix $P_1 P_1^\mathsf{T}$ and the sums of the rows of $P_1$ | 28 × 28 and 28 | 1.0 MB |
| After stage 3 | The sketch $S_2$ | 1,024 × 20 | 25.4 MB |
| After stage 4 | The sums of the roughness | 20 × 4 | 0.1 MB |
| At the end | The temporal components | 20 × 11,796 | 293 MB |

As shown, $P_1$, 410 MB for the batch, never leaves the GPU, and the CPU never reads the movie back.

---

## 5. What Still Goes Through Memory

The kernels still write some intermediate results to memory and read them back:

- `normal` writes $\Omega^\mathsf{T}$ for all blocks of a batch, 28 rows of $T$ values per block, 410 MB for a batch
  of 310 blocks of the large movie, and `block_sketch` reads it.
- `block_projection` writes $P_1$, 410 MB per batch, and `cell_gram`, `row_sums` and `rows_combination` read it.
- The first `rows_combination` writes $D$, 293 MB per batch, and `block_sketch` and the second `rows_combination` read
  it.
- The second `rows_combination` writes the temporal components, 293 MB per batch, and `row_roughness` and the CPU read
  them.

The CPU waits for the GPU four times per batch, and the factorizations on the CPU between the stages are among the
largest costs left in the pipeline. With one frame per invocation, `block_projection` was limited by its scalar loads:
with every read of the movie replaced by a cache hit, it still took 87 ms, and 35 ms with a seventh of the loads of
$Q$. Two frames per invocation halve these loads (Section 2.5).
