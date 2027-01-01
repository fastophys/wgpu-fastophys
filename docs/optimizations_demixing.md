# Optimizations of the Demixing

This document explains how fastophys demixes a 2p recording on the GPU. fastophys runs the pipeline of masknmf, a
PyTorch library, on the GPU with WebGPU. Its kernels are programs in WGSL that run on the GPU. The document follows one
pass of the demixing, step by step, in the order of the HALS algorithm. For each step, it compares the kernels of
fastophys with the PyTorch code of masknmf and shows where the kernels do less work. All counts come from one real 2p
recording, and all arrays of the demixing stay in GPU memory.

`docs/pipeline.md` describes each kernel in full. The masknmf code is that of commit 38d3bc8 (November 8, 2026). The
masknmf file paths in this document start at `masknmf/demixing/`, and the fastophys file paths at
`python/w_fastophys/demix/`.

- [The Recording](#the-recording)

1. [The Model](#1-the-model)
2. [The Data in GPU Memory](#2-the-data-in-gpu-memory)
3. [A Pass](#3-a-pass)
4. [Step 1: Initialization](#4-step-1-initialization)
5. [Step 2: The Background](#5-step-2-the-background)
6. [Step 3: The Spatial Update](#6-step-3-the-spatial-update)
7. [Step 4: The Temporal Update](#7-step-4-the-temporal-update)
8. [Step 5: The Updates of the Supports](#8-step-5-the-updates-of-the-supports)
9. [Step 6: The End of a Pass](#9-step-6-the-end-of-a-pass)
10. [The Products With V in a Pass](#10-the-products-with-v-in-a-pass)
11. [Remaining Work](#11-remaining-work)

## The Recording

The recording is `ek350_250610_00001`, a recording of 2p calcium imaging with $512 \times 512$ pixels and 11,796 frames
at 19.66 Hz. The 2p pipeline of the web app ran the motion correction, the compression and the demixing of the
recording. Its export, `data/ek350_250610_00001_2p_results.hdf5`, holds masknmf's `DemixingResults`. The numbers of this
document come from this file: the compression, and the signals at the end of the demixing. Table 1 lists the sizes of
the recording and their symbols.

**Table 1** The sizes of the recording

| Symbol | Meaning | Value |
|---|---|---|
| $p$ | The number of pixels, 512 × 512 | 262,144 |
| $T$ | The number of frames | 11,796 |
| $r$ | The rank of the compression | 10,602 |
| $k$ | The number of signals | 319 |
| $r_q$ | The rank of the background | 232 |

---

## 1. The Model

The compression approximates the motion corrected movie by the product $\mathbf{U}\mathbf{V}$. The movie is a
$p \times T$ matrix: row $x$ holds the values of pixel $x$ in the $T$ frames. The pixels have the numbers 0 to $p - 1$,
in row-major order of the frame. $\mathbf{U}$ is a sparse $p \times r$ matrix, and $\mathbf{V}$ is a dense $r \times T$
matrix. The demixing then fits this model:

```math
\mathbf{U}\mathbf{V} \approx \mathbf{A}\mathbf{C} + \mathbf{U} q_0 q_1
```

The terms of the model are as follows:

- $\mathbf{A}$ is a sparse $p \times k$ matrix with one column for each signal. Column $a_i$ is the footprint of
  signal $i$, and $a_{xi}$ is the weight of the signal at pixel $x$.
- $\mathbf{C}$ is a dense $k \times T$ matrix with one row for each signal. The trace of signal $i$ is the column
  vector $c_i \in \mathbb{R}^T$, and row $i$ of $\mathbf{C}$ is $c_i^\mathsf{T}$. $c_i(t)$ is the activity of the
  signal in frame $t$.
- $\mathbf{U} q_0 q_1$ is the background, the light that does not come from the signals. $q_0$ is an $r \times r_q$
  matrix and $q_1$ is an $r_q \times T$ matrix. masknmf's code calls them `F1` and `F2`.

masknmf's model also has a static baseline, one value for each pixel. masknmf multiplies the baseline by 0 in each
iteration (`signal_demixer.py:3091`), so this document does not include it. Figure 1 shows the matrices of the model
with the sizes of the recording.

![The matrices of the model for the recording](figures/demixing_model.svg)

**Figure 1** The matrices of the model for the recording, not to scale.

A footprint is nonzero only at a few pixels. The support $\mathcal{S}_i$ of signal $i$ is the set of the pixels $x$ at
which $\mathbf{A}$ stores a value $a_{xi}$. At all other pixels, $a_{xi} = 0$. An entry $(x, i)$ of $\mathbf{A}$ is a
pixel $x \in \mathcal{S}_i$ with its value $a_{xi}$. The bars $\lvert \cdot \rvert$ give the number of elements of a
set. The recording has $\sum_i \lvert \mathcal{S}_i \rvert = 62{,}968$ entries, and its supports have 34 to 460 pixels,
with a median of 193.

The demixing fits $\mathbf{A}$, $\mathbf{C}$ and the background by hierarchical alternating least squares (HALS). Each
iteration of HALS has two updates:

1. The spatial update computes new footprints, with the traces constant (Section 6).
2. The temporal update computes new traces, with the footprints constant (Section 7).

Each update computes one signal from the current values of the other signals. Two signals $i$ and $j$ with
$\mathcal{S}_i \cap \mathcal{S}_j = \emptyset$ do not change the update of each other. HALS thus updates them at the
same time (Section 2.3).

---

## 2. The Data in GPU Memory

This section presents how fastophys stores $\mathbf{U}$, $\mathbf{V}$, $\mathbf{C}$ and $\mathbf{A}$ on the GPU. It
also presents the structures that the kernels use to find their values.

### 2.1 U: Blocks and Cells

A frame has 512 frame rows and 512 frame columns. This document says frame row and frame column for the image, and row
and column for a matrix. Pixel $x$ is in frame row $m(x)$ and frame column $n(x)$, in row-major order:

```math
x = 512\, m(x) + n(x), \qquad 0 \le m(x),\ n(x) < 512
```

masknmf compresses the movie in blocks. A block is a set of $32 \times 32$ pixels. The block whose top-left pixel is
in frame row $m_0$ and frame column $n_0$ is

```math
\mathcal{B}_{m_0 n_0} = \{\, x : m_0 \le m(x) < m_0 + 32,\ n_0 \le n(x) < n_0 + 32 \,\},
\qquad m_0, n_0 \in \{0, 16, 32, \dots, 480\}
```

The blocks start every 16 pixels in both directions. A frame thus has $31 \times 31 = 961$ blocks, each of
$\lvert \mathcal{B} \rvert = 1{,}024$ pixels. Two adjacent blocks overlap by half, 16 pixels:
$\mathcal{B}_{m_0 n_0} \cap \mathcal{B}_{m_0, n_0 + 16}$ has $32 \times 16$ pixels.

fastophys also divides the frame into cells, so that all pixels of a cell lie in the same blocks. A cell is a set of
$16 \times 16$ pixels: its side is 16, the step between two block starts. The cell whose top-left pixel is in frame row
$m_0$ and frame column $n_0$ is

```math
\mathcal{C}_{m_0 n_0} = \{\, x : m_0 \le m(x) < m_0 + 16,\ n_0 \le n(x) < n_0 + 16 \,\},
\qquad m_0, n_0 \in \{0, 16, 32, \dots, 496\}
```

The $32 \times 32 = 1{,}024$ cells do not overlap, and each pixel is in exactly one cell. Each cell has
$\lvert \mathcal{C} \rvert = 256$ pixels. Each block is the union of four cells, with $\mathcal{C}_{m_0 n_0}$ as its
top-left cell:

```math
\mathcal{B}_{m_0 n_0} = \mathcal{C}_{m_0 n_0} \cup \mathcal{C}_{m_0,\, n_0 + 16} \cup \mathcal{C}_{m_0 + 16,\, n_0}
\cup \mathcal{C}_{m_0 + 16,\, n_0 + 16}
```

Thus a cell is either completely in a block or completely outside it: $\mathcal{C} \subseteq \mathcal{B}$ or
$\mathcal{C} \cap \mathcal{B} = \emptyset$. The blocks that contain the cell $\mathcal{C}_{m_0 n_0}$ are the blocks
$\mathcal{B}_{m_0' n_0'}$ with

```math
m_0' \in \{m_0 - 16,\ m_0\} \cap \{0, 16, \dots, 480\},
\qquad n_0' \in \{n_0 - 16,\ n_0\} \cap \{0, 16, \dots, 480\}
```

Thus each cell is in 1, 2 or 4 blocks:

- The 900 cells with $16 \le m_0 \le 480$ and $16 \le n_0 \le 480$ are in 4 blocks.
- The 4 corner cells, with $m_0, n_0 \in \{0, 496\}$, are in 1 block.
- The 120 other cells with $m_0$ or $n_0$ in $\{0, 496\}$ are in 2 blocks.

This section uses the cell $\mathcal{C}_{176,176}$ as its example. Figure 2 shows how two adjacent blocks overlap, and
the four blocks that contain $\mathcal{C}_{176,176}$.

![Two adjacent blocks that overlap, and the four blocks that contain the cell at frame row 176 and frame column 176](figures/block_cell_sets.svg)

**Figure 2** The blocks and the cells at the frame rows and frame columns 160 to 223. Each square is one cell of
$16 \times 16$ pixels. At the top, the blocks $\mathcal{B}_{160,160}$ and $\mathcal{B}_{160,176}$ overlap in 16 frame
columns. At the bottom, the four blocks that contain the cell $\mathcal{C}_{176,176}$.

For each block $\mathcal{B}$, the compression approximates the movie at the pixels of $\mathcal{B}$ by at most 20
components. It computes them from these 1,024 pixels only. Component $l$ is column $l$ of $\mathbf{U}$, its values at
the pixels, and row $l$ of $\mathbf{V}$, its values in the frames. $\mathcal{L}_{\mathcal{B}}$ is the set of the
indices $l$ of the components of $\mathcal{B}$. Thus column $l \in \mathcal{L}_{\mathcal{B}}$ is zero outside
$\mathcal{B}$:

```math
U_{xl} = 0 \quad \text{for each pixel } x \notin \mathcal{B} \text{ and each } l \in \mathcal{L}_{\mathcal{B}}
```

Column $l$ thus has at most $\lvert \mathcal{B} \rvert = 1{,}024$ nonzero values among its $p = 262{,}144$ rows: 0.39%.
The rows of the 1,024 pixels of $\mathcal{B}$ are 32 runs of 32 consecutive rows, one run for each frame row $m$ of the
block:

```math
\mathcal{B}_{m_0 n_0} = \bigcup_{m = m_0}^{m_0 + 31} \{\, 512\, m + n_0,\ \dots,\ 512\, m + n_0 + 31 \,\}
```

The runs start 512 rows apart. Figure 3 shows a column $l \in \mathcal{L}_{\mathcal{B}_{160,160}}$. Its first run is
the rows 82,080 to 82,111, and its last run is the rows 97,952 to 97,983.

![A column of U of the block at frame row 160 and frame column 160](figures/u_block_column.svg)

**Figure 3** A column $l \in \mathcal{L}_{\mathcal{B}}$ of $\mathbf{U}$ for $\mathcal{B} = \mathcal{B}_{160,160}$, as an
image of the frame and as a vector of $p$ rows.

In the recording, $\lvert \mathcal{L}_{\mathcal{B}} \rvert$ is 1 to 20, with a median of 10. The 961 sets
$\mathcal{L}_{\mathcal{B}}$ partition the columns: $\sum_{\mathcal{B}} \lvert \mathcal{L}_{\mathcal{B}} \rvert = r$. In
$\mathbf{U}$, the columns of each block are consecutive, and the blocks follow each other in row-major order of their
top-left pixels. $\mathcal{B}_{m_0 n_0}$ is thus block number $31\, m_0/16 + n_0/16$. For example,
$\mathcal{B}_{160,160}$ is block 320, with $\mathcal{L}_{\mathcal{B}} = \{3{,}760, \dots, 3{,}779\}$.

masknmf stores all 1,024 values of each column, also the values that are 0. $\mathbf{U}$ thus stores
$1{,}024\, r = 10{,}856{,}448$ values, and 323,639 of them are 0.

masknmf stores $\mathbf{U}$ in the CSR (compressed sparse row) format of PyTorch (`signal_demixer.py:2824`). CSR holds
three arrays:

1. the stored values, row by row, as float32
2. the column of each stored value, as int64
3. the position of the first value of each row, as int64, with one more position for the end

A product with $\mathbf{U}$ thus reads 12 bytes for each stored value: 4 for the value and 8 for its column.

The columns of a cell are the columns of the blocks that contain it:

```math
\mathcal{L}_{\mathcal{C}} = \bigcup_{\mathcal{B} \supseteq \mathcal{C}} \mathcal{L}_{\mathcal{B}},
\qquad r_{\mathcal{C}} = \lvert \mathcal{L}_{\mathcal{C}} \rvert \le 4 \cdot 20 = 80
```

Let $x$ be a pixel of $\mathcal{C}$. Let $l$ be a column of a block $\mathcal{B}$ that does not contain $\mathcal{C}$.
Then $\mathcal{C} \cap \mathcal{B} = \emptyset$, so $x \notin \mathcal{B}$ and $U_{xl} = 0$. Thus the rows of the 256
pixels of $\mathcal{C}$ are zero outside the columns $\mathcal{L}_{\mathcal{C}}$. In the recording, $r_{\mathcal{C}}$
is 5 to 80, with a median of 40.5.

Table 2 lists the four blocks that contain the example cell $\mathcal{C}_{176,176}$. Their columns give
$r_{\mathcal{C}} = 55$ and $\mathcal{L}_{\mathcal{C}} = \{3{,}760, \dots, 3{,}786\} \cup \{4{,}145, \dots, 4{,}172\}$.

**Table 2** The blocks that contain the cell $\mathcal{C}_{176,176}$

| Block | Block number | $\mathcal{L}_{\mathcal{B}}$ | $\lvert \mathcal{L}_{\mathcal{B}} \rvert$ |
|---|---|---|---|
| $\mathcal{B}_{160,160}$ | 320 | 3,760 to 3,779 | 20 |
| $\mathcal{B}_{160,176}$ | 321 | 3,780 to 3,786 | 7 |
| $\mathcal{B}_{176,160}$ | 351 | 4,145 to 4,164 | 20 |
| $\mathcal{B}_{176,176}$ | 352 | 4,165 to 4,172 | 8 |

Each set $\mathcal{L}_{\mathcal{B}}$ is a run of consecutive columns, and the block numbers 320, 321, 351 and 352
increase down Table 2. Thus, in increasing order, $\mathcal{L}_{\mathcal{C}}$ is $\mathcal{L}_{\mathcal{B}_{160,160}}$,
then $\mathcal{L}_{\mathcal{B}_{160,176}}$, then $\mathcal{L}_{\mathcal{B}_{176,160}}$, then
$\mathcal{L}_{\mathcal{B}_{176,176}}$. The same order holds for each cell. The blocks
$\mathcal{B}_{m_0 - 16, n_0 - 16}$, $\mathcal{B}_{m_0 - 16, n_0}$, $\mathcal{B}_{m_0, n_0 - 16}$ and
$\mathcal{B}_{m_0 n_0}$ have increasing block numbers. $\mathcal{C}_{m_0 n_0}$ is in those of them that exist.

For a set $\mathcal{X}$ of rows and a set $\mathcal{Y}$ of columns, $\mathbf{U}[\mathcal{X}, \mathcal{Y}]$ is the
submatrix of $\mathbf{U}$ with these rows and columns. The rows and the columns stay in increasing order. A colon in
place of a set keeps all rows or all columns. One index in place of a set keeps one row or one column. For a vector
$v$, $v[\mathcal{Y}]$ keeps the values at the indices in $\mathcal{Y}$, in increasing order. The other matrices and
vectors of this document use the same notation.

The tile of a cell $\mathcal{C}$ is the submatrix of $\mathbf{U}$ with the rows of its pixels and the columns
$\mathcal{L}_{\mathcal{C}}$:

```math
\mathbf{U}_{\mathcal{C}} = \mathbf{U}[\mathcal{C}, \mathcal{L}_{\mathcal{C}}]
\in \mathbb{R}^{256 \times r_{\mathcal{C}}}
```

Let $\mathcal{C} = \mathcal{C}_{m_0 n_0}$ and $0 \le \mu, \nu < 16$. The rows of $\mathbf{U}_{\mathcal{C}}$ follow the
pixels of $\mathcal{C}$ in increasing order. Thus row $16\mu + \nu$ of the tile belongs to the pixel in frame row
$m_0 + \mu$ and frame column $n_0 + \nu$:

```math
\mathbf{U}_{\mathcal{C}}[16\mu + \nu, :] = \mathbf{U}[x, \mathcal{L}_{\mathcal{C}}],
\qquad x = 512\, (m_0 + \mu) + n_0 + \nu
```

The tile column of $l \in \mathcal{L}_{\mathcal{C}}$ is $\mathbf{U}[\mathcal{C}, l]$: the 256 values of column $l$ at
the pixels of $\mathcal{C}$.

Each column $l$ of $\mathbf{U}$ has one tile column in each of the 4 cells of its block. The tiles thus hold each of
the 10,856,448 stored values of $\mathbf{U}$ once, in $\sum_{\mathcal{C}} r_{\mathcal{C}} = 4r = 42{,}408$ tile columns.

Let $\Phi$ be a matrix with $r$ rows. For a pixel $x \in \mathcal{C}$, row $x$ of $\mathbf{U}\Phi$ needs only the
columns $\mathcal{L}_{\mathcal{C}}$ of row $x$ of $\mathbf{U}$:

```math
(\mathbf{U}\Phi)[x, :] = \sum_{l=0}^{r-1} U_{xl}\, \Phi[l, :]
= \sum_{l \in \mathcal{L}_{\mathcal{C}}} U_{xl}\, \Phi[l, :]
```

For the 256 pixels of $\mathcal{C}$ together, this is the product identity:

```math
(\mathbf{U}\Phi)[\mathcal{C}, :] = \mathbf{U}_{\mathcal{C}}\, \Phi[\mathcal{L}_{\mathcal{C}}, :]
```

A product with $\mathbf{U}$ is thus 1,024 small dense products, one for each cell. For $\mathcal{C}_{176,176}$, it
multiplies the $256 \times 55$ tile by 55 rows of $\Phi$. Figure 4 shows this tile in $\mathbf{U}$, the product
identity, and the storage of the cell.

![The tile of the cell at frame row 176 and frame column 176 in U, and its storage](figures/u_cell_tile.svg)

**Figure 4** The tile $\mathbf{U}_{\mathcal{C}} = \mathbf{U}[\mathcal{C}, \mathcal{L}_{\mathcal{C}}]$ of the cell
$\mathcal{C} = \mathcal{C}_{176,176}$, and the product identity for a matrix $\Phi$ with $r$ rows. The figure also shows
the storage of the 256 rows of $\mathcal{C}$ in fastophys and in PyTorch CSR.

`CompressionBuffers` (`python/w_fastophys/compress/_buffers.py`) stores $\mathbf{U}$ in three buffers. The cells are in
row-major order: $\mathcal{C}_{m_0 n_0}$ is cell $32\, m_0/16 + n_0/16$. Let $l_0 < l_1 < \dots < l_{r_\mathcal{C} - 1}$
be the columns in $\mathcal{L}_\mathcal{C}$, so that tile column $\lambda$ is $\mathbf{U}[\mathcal{C}, l_\lambda]$. Let
$\pi_\mathcal{C}$ be the sum of $r_{\mathcal{C}'}$ over the cells $\mathcal{C}'$ before $\mathcal{C}$. For
$0 \le \lambda < r_\mathcal{C}$ and $0 \le \mu, \nu < 16$, the buffers hold these values:

1. Position $\pi_\mathcal{C} + \lambda$ of `cell_cols` holds the column index $l_\lambda$, as uint32.
2. Position $256\,(\pi_\mathcal{C} + \lambda) + 16\mu + \nu$ of `tiles` holds
   $\mathbf{U}_\mathcal{C}[16\mu + \nu, \lambda]$, as float32. Each tile column is thus 256 adjacent values, 1 KB.
3. `cell_col_ptr` holds $\pi_\mathcal{C}$ for each cell, and $\sum_\mathcal{C} r_\mathcal{C} = 42{,}408$ at the end.
   Thus the value after $\pi_\mathcal{C}$ is $\pi_\mathcal{C} + r_\mathcal{C}$.

For $\mathcal{C}_{176,176}$, cell 363, $\pi_\mathcal{C} = 15{,}850$. Its tile is at the positions 4,057,600 to 4,071,679
of `tiles`.

A vec4 is a vector of 4 float32 values that one instruction loads. The kernels read a tile column as 64 vec4s. Vec4
$\kappa$, for $0 \le \kappa < 64$, holds the values $4\kappa$ to $4\kappa + 3$ of the tile column. These are 4
horizontally adjacent pixels in frame row $m_0 + \lfloor \kappa/4 \rfloor$, from frame column
$n_0 + 4\,(\kappa \bmod 4)$. Figure 5 shows the vec4s of a tile column.

![The vec4s of a tile column](figures/tile_column_vec4s_sets.svg)

**Figure 5** The 64 vec4s of a tile column $\mathbf{U}[\mathcal{C}, l]$, on the $16 \times 16$ pixels of the cell
$\mathcal{C} = \mathcal{C}_{m_0 n_0}$.

Table 3 compares the memory of $\mathbf{U}$ in CSR and in cells. CSR stores the column of each value, so it repeats
$\mathcal{L}_{\mathcal{C}}$ in each of the 256 rows of a cell. The cells store $\mathcal{L}_{\mathcal{C}}$ once, as
uint32 values.

**Table 3** The memory of $\mathbf{U}$ for the recording, in CSR and in cells

| Array | CSR of masknmf | Cells of fastophys |
|---|---|---|
| Values | 10,856,448 float32: 43.4 MB | 10,856,448 float32: 43.4 MB |
| Column indices | 10,856,448 int64: 86.9 MB | 42,408 uint32: 0.17 MB |
| Starts | 262,145 int64, one for each row and one for the end: 2.1 MB | 1,025 uint32, one for each cell and one for the end: 0.004 MB |
| Total | 132.4 MB | 43.6 MB |

For the 256 rows of $\mathcal{C}_{176,176}$, CSR stores 14,080 values, 14,080 int64 column indices and 256 int64 row
starts: 171,008 bytes. The cell stores the same 14,080 values and 55 uint32 column indices: 56,540 bytes. A product
with $\mathbf{U}$ thus reads about 4 bytes for each stored value, instead of 12.

A kernel runs as a grid of workgroups. A workgroup is a set of invocations, the threads of the GPU, that run together.
The invocations of a workgroup share workgroup memory, a small and fast memory.

Kernels that multiply by $\mathbf{U}$, such as `cell_spmm`, apply the product identity. Each of their workgroups
computes rows of one cell. For example, the update of the background uses `cell_spmm` for the projected residual of
Section 5.1. A workgroup of `cell_spmm` computes $(\mathbf{U}\Phi)[\mathcal{C}, \mathcal{F}]$ for one cell
$\mathcal{C}$ and a set $\mathcal{F}$ of 8 consecutive columns of $\Phi$. The workgroup has 64 invocations and runs
three steps:

1. It copies $\Phi[\mathcal{L}_{\mathcal{C}}, \mathcal{F}]$, $r_{\mathcal{C}} \times 8$ values, into workgroup memory.
2. Invocation $\kappa$ computes the 4 pixels $x$ of vec4 $\kappa$. For each $l \in \mathcal{L}_{\mathcal{C}}$, it reads
   vec4 $\kappa$ of the tile column of $l$. It adds $U_{xl}\, \Phi[l, \mathcal{F}]$ to the 8 sums of each of its 4
   pixels: 32 multiply-adds.
3. Invocation $\kappa$ writes $(\mathbf{U}\Phi)[x, \mathcal{F}]$ for its 4 pixels.

Step 1 reads each value of $\Phi[\mathcal{L}_{\mathcal{C}}, \mathcal{F}]$ from memory once for the 256 pixels of the
cell. In step 2, the 64 invocations read this value from workgroup memory. Column $l$ of $\mathbf{U}$ is in
$\mathcal{L}_{\mathcal{C}}$ for exactly the 4 cells $\mathcal{C} \subseteq \mathcal{B}$ of its block $\mathcal{B}$. The
kernel thus reads each value of $\Phi[l, :]$ from memory 4 times. A CSR product reads it once for each stored value of
column $l$: 1,024 times. Also in step 2, the 64 invocations read the 1 KB of a tile column in one contiguous piece.

Figure 6 shows these reads for the cell $\mathcal{C}_{176,176}$.

![A workgroup of cell_spmm for the cell at frame row 176 and frame column 176](figures/cell_spmm_tiles_sets.svg)

**Figure 6** A workgroup of `cell_spmm` for $\mathcal{C}_{176,176}$ and a set $\mathcal{F}$ of 8 columns of $\Phi$. It
copies the $55 \times 8$ values $\Phi[\mathcal{L}_\mathcal{C}, \mathcal{F}]$ into workgroup memory once. Invocation
$\kappa$ reads vec4 $\kappa$ of each of the 55 tile columns.

On the RTX A1000, the product $\mathbf{U}\, \mathbf{V}[:, t]$ for one frame $t$ took 0.73 ms with the cells
(`uv_frame`). The CSR kernel `spmv_csr_vector` took 2.58 ms. It stores the column indices as uint32, so it reads 8
bytes for each stored value. The 32 invocations of one of its workgroups compute the value of one pixel together. This
measurement used another recording of $512 \times 512$ pixels, with rank 10,923.

### 2.2 V and C

$\mathbf{V}$ and $\mathbf{C}$ are dense. fastophys stores them row by row: row $l$ of $\mathbf{V}$ for each column $l$
of $\mathbf{U}$, and the trace $c_i$ for each signal $i$. Each row holds $T$ values. The kernels read a row as vec4s,
so each load reads 4 consecutive frames. masknmf stores $\mathbf{C}^\mathsf{T}$, a $T \times k$ matrix with one column
for each trace. In the rows of fastophys, the frames of a trace are next to each other in memory.

fastophys pads each row to a multiple of 4 frames. 11,796 is a multiple of 4, so the rows of the recording have no
padding. For the recording, $\mathbf{V}$ takes 500.2 MB and $\mathbf{C}$ 15.1 MB.

### 2.3 A: Entries, Pairs and Groups

fastophys stores $\mathbf{A}$ as its entries. The buffer `a_values` holds the values of the entries signal after
signal, with the pixels of each signal in increasing order. Index structures give the entries of each signal, and the
entries at each pixel. An example makes these structures clear. It has three signals in frame row 0:

- $\mathcal{S}_0 = \{5, 6, 9\}$
- $\mathcal{S}_1 = \{6, 7\}$
- $\mathcal{S}_2 = \{20, 21, 22, 23\}$

Figure 7 shows their supports.

![The supports of three signals](figures/signal_supports_sets.svg)

**Figure 7** The supports of three signals in frame row 0.

`a_ptr`, `a_pixels` and `a_values` hold $\mathbf{A}$ in the CSC (compressed sparse column) format. The entries of
signal $i$ are at the positions `a_ptr[i]` to `a_ptr[i + 1] - 1` of `a_pixels` and `a_values`.

`pixel_ptr`, `pixel_entries` and `pixel_signals` give the same entries in CSR order, pixel after pixel. The entries at
pixel $x$ are at the positions `pixel_ptr[x]` to `pixel_ptr[x + 1] - 1` of `pixel_entries` and `pixel_signals`. For
each entry, `pixel_entries` holds its position in `a_values`, and `pixel_signals` holds its signal. A kernel that
computes one pixel uses this second order to find the entries of all signals at the pixel. Figure 8 shows both orders.

![The entries of the three signals, signal after signal and pixel after pixel](figures/signal_entries_sets.svg)

**Figure 8** The entries of the three signals, signal after signal and pixel after pixel.

A pair $(i, \mathcal{B})$ is a signal $i$ and a block $\mathcal{B}$ with $\mathcal{S}_i \cap \mathcal{B} \ne \emptyset$.
The columns of the pairs of signal $i$ are

```math
\mathcal{L}_i = \bigcup_{\mathcal{B} \cap \mathcal{S}_i \ne \emptyset} \mathcal{L}_{\mathcal{B}}
```

Let $\mathcal{C}$ be a cell with a pixel of $\mathcal{S}_i$. Each block that contains $\mathcal{C}$ also has this pixel,
so $\mathcal{L}_{\mathcal{C}} \subseteq \mathcal{L}_i$. Thus the rows $(\mathbf{U}\Phi)[x, :]$ for $x \in \mathcal{S}_i$
need only the rows $\Phi[\mathcal{L}_i, :]$.

In the example, the pixels 5 to 9 are in $\mathcal{C}_{0,0}$, which is only in $\mathcal{B}_{0,0}$. The pixels 20 to 23
are in $\mathcal{C}_{0,16}$, which is in $\mathcal{B}_{0,0}$ and $\mathcal{B}_{0,16}$. Thus the example has four pairs:
$(0, \mathcal{B}_{0,0})$, $(1, \mathcal{B}_{0,0})$, $(2, \mathcal{B}_{0,0})$ and $(2, \mathcal{B}_{0,16})$.
$\mathcal{L}_0$ and $\mathcal{L}_1$ are $\mathcal{L}_{\mathcal{B}_{0,0}}$, and $\mathcal{L}_2$ is
$\mathcal{L}_{\mathcal{B}_{0,0}} \cup \mathcal{L}_{\mathcal{B}_{0,16}}$.

The buffer `diff` of the spatial update (Section 6.3) holds the values of the pairs, pair after pair. Pair
$(i, \mathcal{B})$ has one value for each column $l \in \mathcal{L}_{\mathcal{B}}$. No two blocks share a column, so
signal $i$ has $\lvert \mathcal{L}_i \rvert$ values. `pair_value_offsets` gives the position $o_{i\mathcal{B}}$ of the
first value of each pair. Figure 9 shows the pairs of the example and where their values start.

![The pairs of the three signals and where their values start](figures/signal_pairs_sets.svg)

**Figure 9** The pairs of the three signals and where their values start, with
$\lvert \mathcal{L}_{\mathcal{B}} \rvert = 20$ for each block.

In the recording, each signal has 2 to 17 pairs, with a median of 9. The 2,828 pairs have
$\sum_i \lvert \mathcal{L}_i \rvert = 42{,}339$ values in all.

The neighbors of signal $i$ are the other signals whose supports share a pixel with $\mathcal{S}_i$:

```math
\mathcal{N}(i) = \{\, j \ne i : \mathcal{S}_i \cap \mathcal{S}_j \ne \emptyset \,\}
```

The overlap graph connects each signal $i$ with each signal $j \in \mathcal{N}(i)$. In Figure 7,
$\mathcal{N}(0) = \{1\}$, $\mathcal{N}(1) = \{0\}$ and $\mathcal{N}(2) = \emptyset$. In the recording, the overlap graph
has 268 edges. Of the 319 signals, 254 have at least one neighbor, and no signal has more than 7.

A group $\mathcal{G}$ is a set of signals of which no two are neighbors: $j \notin \mathcal{N}(i)$ for all
$i, j \in \mathcal{G}$. HALS updates the signals of a group at the same time. masknmf colors the overlap graph with
networkx's `greedy_color` (`demixing_utils.py:144`). It colors the signals with more neighbors first, and each signal
gets the smallest color that none of its neighbors has. Then it splits the signals of each color into groups of at
most `frame_batch_size` signals, 300 in the 2p pipeline. fastophys computes the same groups (`compute_hals_schedule` in
`_buffers.py`).

In Figure 7, the groups are $\{0, 2\}$ and $\{1\}$. The recording has four groups, of 163, 114, 38 and 4 signals.

---

## 3. A Pass

masknmf demixes in passes, and fastophys does the same. A pass has three parts:

1. The initialization finds new signals (Section 4).
2. 40 iterations refine the new signals and the signals of the last pass. Each iteration updates the background
   (Section 5), the footprints (Section 6) and the traces (Section 7). Every 4 iterations, it also merges, deletes and
   expands the supports of the signals (Section 8).
3. The end of the pass deletes the small islands of the footprints. It updates the background and the traces once
   more, and it moves a part of the background into the traces. Then it computes the outputs of the pass (Section 9).

The 2p pipeline of the web app demixes the recording in one pass. Before this pass, there are no signals. Thus the
initialization finds the signals in $\mathbf{U}\mathbf{V}$, and the 319 signals of the recording are those at the end
of the pass. Figure 10 shows the steps of the iterations and of the end of a pass.

![The steps of a pass of the demixing](figures/demixing_pass.svg)

**Figure 10** The steps of the iterations and of the end of a pass.

Table 4 lists the parameters of a pass of the 2p pipeline. They are masknmf's defaults of `SuperpixelInitConfig` and
`NMFConfig`, with the values of `TwoPhotonCalciumPipeline`. The first six parameters are those of the initialization,
and the others are those of the iterations.

**Table 4** The parameters of a pass of the 2p pipeline

| Parameter | Value | Meaning |
|---|---|---|
| `mad_threshold` | 1 | The threshold of the kept frames, in median absolute deviations (Section 4.2) |
| `sign` | `positive` | The kept frames are above the median (Section 4.2) |
| `mad_correlation_threshold` | 0.6 | The peaks of the local correlation image are above this value (Section 4.5) |
| `min_peak_distance` | 3 | The window of a peak is 7 × 7 pixels: 3 pixels on each side of the peak (Section 4.5) |
| `patch_size` | 40 × 40 | The size of the patches of the selection of pure superpixels, in pixels (Section 4.6) |
| `residual_threshold` | 0.3 | The threshold of the selection of pure superpixels (Section 4.6) |
| `maxiter` | 40 | The number of iterations |
| `update_frequency` | 4 | The updates of the supports run every 4 iterations |
| `background_downsampling_factor` | 30 | The side of the bins of the background, in pixels |
| `ring_radius` | 10 | The radius of the ring model of the background, in pixels |
| `merge_threshold`, `merge_overlap_threshold` | 0.6, 0.6 | The thresholds of the merge test |
| `deletion_threshold` | 0.2 | The threshold of the deletion test |
| `support_threshold` | 0.95 to 0.4 | The threshold of the mask expansion, linear over the iterations |
| `frame_batch_size` | 300 | The largest number of signals of a group |

A pass thus updates the background 41 times, once in each iteration and once at its end, and it updates the supports
10 times. After each update of the supports, the next update of the background first estimates the rank of the
background again. With the first update of the pass, 11 updates of the background estimate the rank.

---

## 4. Step 1: Initialization

The initialization finds new signals in the residual of the signals of the last pass. It runs six steps:

1. It computes the residual trace of each pixel, one band of the frame at a time (Section 4.1).
2. It keeps the frames in which each residual trace is far above its median. Then it normalizes the trace on these
   frames (Section 4.2).
3. It computes the local correlation image: the mean correlation of each pixel with its adjacent pixels (Section 4.3).
4. It finds the peaks of the image, the superpixels (Section 4.5).
5. It fits the superpixels and the signals of the last pass together (Section 4.5).
6. It selects the pure superpixels: the superpixels whose traces differ most from the traces of the other superpixels
   (Section 4.6).

Section 4.4 compares the kernels of the local correlation image with the arrays of masknmf.

### 4.1 The Residual Traces, One Band at a Time

The residual trace of pixel $x$ is its trace in $\mathbf{U}\mathbf{V}$, minus the signals of the last pass at $x$, minus
a slow trend:

```math
e_x(t) = (\mathbf{U}\mathbf{V})_{xt} - \sum_{i \,:\, x \in \mathcal{S}_i} a_{xi}\, c_i(t) - \operatorname{trend}_x(t)
```

A spline detrender computes $\operatorname{trend}_x$ from the first two terms. In the 2p pipeline, `carry_background` is
false. Thus the initialization does not subtract the background of the last pass, and $e_x$ has no background term.
The recording has no signals of a last pass, so $e_x(t) = (\mathbf{U}\mathbf{V})_{xt} - \operatorname{trend}_x(t)$.

The residual traces of all pixels take $p \times T \times 4$ bytes, 12.4 GB for the recording. For this reason,
`LocalCorrelationImage` (`_local_correlation.py`) computes them one band at a time. Band $h$ holds the 32 cells of the
frame rows $16h$ to $16h + 15$:

```math
\mathcal{H}_h = \{ x : 16h \le m(x) < 16h + 16 \}
= \mathcal{C}_{16h, 0} \cup \mathcal{C}_{16h, 16} \cup \dots \cup \mathcal{C}_{16h, 496},
\qquad 0 \le h < 32
```

A band has $\lvert \mathcal{H}_h \rvert = 8{,}192$ pixels. The residual traces of one band take 386.5 MB. Figure 11
shows the bands of a frame.

![The bands of a frame](figures/local_correlation_bands_sets.svg)

**Figure 11** The bands $\mathcal{H}_h$ of a frame, each with its 32 cells, and the frame row above $\mathcal{H}_1$
(Section 4.3).

`residual_traces` computes the first two terms of $e_x$ for the pixels of a band. One workgroup computes a chunk of 32
frames at the 256 pixels of one cell $\mathcal{C}$ of the band. The chunk holds the frames $32f$ to $32f + 31$, for an
integer $f \ge 0$. The product identity of the tile $\mathbf{U}_{\mathcal{C}}$ gives these values:

```math
(\mathbf{U}\mathbf{V})[\mathcal{C}, \{32f, \dots, 32f + 31\}] = \mathbf{U}_{\mathcal{C}}\,
\mathbf{V}[\mathcal{L}_{\mathcal{C}}, \{32f, \dots, 32f + 31\}]
```

The workgroup runs three steps:

1. It copies $\mathbf{V}[\mathcal{L}_{\mathcal{C}}, \{32f, \dots, 32f + 31\}]$ into workgroup memory. These are
   $32\, r_{\mathcal{C}}$ values, at most 2,560 values (10 KB) in the recording.
2. Each of its 128 invocations computes two rows of the product: two pixels of the cell, 8 frame rows apart. Thus each
   value that an invocation reads from workgroup memory serves its two pixels.
3. Each invocation subtracts $a_{xi}\, c_i(t)$ for the entries at its two pixels.

`SplineDetrender` then subtracts $\operatorname{trend}_x$ from each trace of the band, in place.

### 4.2 The Kept Frames and the Normalized Traces

masknmf keeps the frames in which the residual trace of a pixel is far above its median. $\operatorname{med}(e_x)$ is
the median of $e_x(t)$ over the $T$ frames. $\operatorname{MAD}(e_x)$, the median absolute deviation, is the median of
$\lvert e_x(t) - \operatorname{med}(e_x) \rvert$ over the frames. Both are lower medians: of an even number of values,
the smaller of the two middle values. For the 11,796 frames of the recording, this is the value at position 5,897 in
increasing order, where the first position is 0.

With the sign `positive` of the 2p pipeline, and with `mad_threshold` 1 as the factor of the MAD, the kept frames of
pixel $x$ are

```math
\mathcal{T}_x = \{ t : e_x(t) > \operatorname{med}(e_x),
\quad e_x(t) - \operatorname{med}(e_x) \ge \operatorname{MAD}(e_x) \}
```

On the kept frames, masknmf centers and scales the trace. It sets the other frames to 0:

```math
\tilde{e}_x(t) = \begin{cases}
\big(e_x(t) - \bar{e}_x\big) / \zeta_x & t \in \mathcal{T}_x \\
0 & t \notin \mathcal{T}_x
\end{cases}
```

```math
\bar{e}_x = \frac{1}{\lvert \mathcal{T}_x \rvert} \sum_{t \in \mathcal{T}_x} e_x(t),
\qquad
\zeta_x = \sqrt{\sum_{t \in \mathcal{T}_x} \big(e_x(t) - \bar{e}_x\big)^2 + T \eta^2}
```

$\eta$ is masknmf's noise term, `robust_noise_term`. It is the 0.1 quantile, over all pixels, of the standard deviation
of $(\mathbf{U}\mathbf{V})_{xt}$ over the frames. The term $T \eta^2$ makes $\tilde{e}_x$ small at a pixel with little
activity. Thus such a pixel has small correlations with all pixels.

`trace_statistics` computes four values of one trace in one workgroup: $\operatorname{med}(e_x)$, `mad_threshold` times
$\operatorname{MAD}(e_x)$, $\bar{e}_x$ and $1 / \zeta_x$. The workgroup holds the trace in the registers of its
invocations: each invocation holds at most 8 vec4s of frames, its slots. For the recording, the workgroup has 512
invocations. Each invocation holds every 512th vec4 of the trace, at most 6 vec4s. Figure 12 shows the slots for a trace
of 11,796 frames.

![The slots of the invocations of trace_statistics for a trace of 11,796 frames](figures/trace_statistics_slots_sets.svg)

**Figure 12** The slots of the invocations of `trace_statistics` for a trace of 11,796 frames.

The workgroup finds the median without a sort. It stores each value as a 32-bit integer key whose order is the order of
the floats. The median is the key at position 5,897. The workgroup finds the bits of this key one at a time, from the
highest bit to the lowest:

1. The candidate is the bits found so far, with the current bit set to 1 and the lower bits set to 0.
2. Each invocation counts its keys below the candidate, and the workgroup adds the counts.
3. If at most 5,897 keys are below the candidate, the bit is 1. If not, the bit is 0.

After 12 bits, the workgroup counts the keys that share the bits found so far. If there are at most 512, it moves them
into workgroup memory, one key for each invocation. Each later count then compares only one key per invocation. For the
MAD, each invocation replaces its keys by the keys of $\lvert e_x(t) - \operatorname{med}(e_x) \rvert$, in the same
registers. It also keeps one bit for each of its frames: whether $e_x(t)$ is below the median.

### 4.3 The Local Correlation Image

The local correlation image $\rho^{\mathrm{loc}}$ gives each pixel the mean of its correlations with its adjacent
pixels:

```math
\rho^{\mathrm{loc}}(x) = \frac{1}{\lvert \mathcal{A}_x \rvert} \sum_{x' \in \mathcal{A}_x} \sum_{t=0}^{T-1}
\tilde{e}_x(t)\, \tilde{e}_{x'}(t),
\qquad
\mathcal{A}_x = \{ x' \ne x : \lvert m(x') - m(x) \rvert \le 1,\ \lvert n(x') - n(x) \rvert \le 1 \}
```

$\mathcal{A}_x$ holds the 8 pixels around $x$, 5 at an edge of the frame and 3 at a corner. `neighbor_correlations`
computes the sums $\sum_t \tilde{e}_x(t)\, \tilde{e}_{x'}(t)$ of $x$ with 4 of these pixels. These are the pixels to
its left, above it, above left and above right. Of two adjacent pixels, exactly one has the other among these four.
Thus the kernel computes each sum once. Figure 13 shows the pixel that holds each of the 8 sums of $x$.

![The 8 adjacent pixels of pixel x and the pixels that hold their sums with x](figures/neighbor_pairs_sets.svg)

**Figure 13** The 8 adjacent pixels of pixel $x$, and the pixel that holds each of their sums with $x$.

A workgroup of `neighbor_correlations` has one invocation for each pixel of a cell. It reads the residual traces of the
cell and of its border, 32 frames at a time. It writes their normalized traces into workgroup memory. The border is the
frame row above the cell and the frame columns to its left and right. The workgroup computes $\tilde{e}_x(t)$ from
$e_x(t)$ and the four values of `trace_statistics`. Figure 14 shows this region of $17 \times 18$ pixels.

![The region of a workgroup of neighbor_correlations in workgroup memory](figures/neighbor_correlations_region_sets.svg)

**Figure 14** The region of a workgroup of `neighbor_correlations` in workgroup memory, for the cell
$\mathcal{C}_{m_0 n_0}$.

Figure 14 shows that each value in workgroup memory comes from memory once, and that up to 5 invocations read it. The
kernel divides the frames into 8 ranges, and each workgroup sums over one range. The frame row above a band is the last
frame row of the band before it. After each band, `copy_buffer_to_buffer` copies the traces and the statistics of its
last frame row for the next band.

`neighbor_average` then computes $\rho^{\mathrm{loc}}(x)$, with one invocation for each pixel. For each sum of $x$ with
a pixel of $\mathcal{A}_x$, the invocation adds the parts of the 8 ranges of frames. Then it divides the total of these
sums by $\lvert \mathcal{A}_x \rvert$.

### 4.4 The Arrays of masknmf

masknmf computes the local correlation image on squares of the frame (`signal_demixer.py:978–995`). A square has at
most $\lfloor 300\, p / T \rfloor = 6{,}666$ pixels, where 300 is `frame_batch_size`. Thus the squares have at most
$81 \times 81$ pixels. They overlap by one frame row or frame column, and the frame has $7 \times 7 = 49$ squares. For a
square of $81 \times 81 = 6{,}561$ pixels, masknmf writes about 14 arrays of 6,561 pixels by $T$ frames, most of them
310 MB. Figure 15 compares them with the kernels of a band.

![masknmf's arrays for a square of the frame, and the kernels of a band](figures/local_correlation_fusion.svg)

**Figure 15** masknmf's arrays for a square of $81 \times 81$ pixels, and the kernels of a band.

Figure 15 shows that the kernels write the residual traces of a band, 386.5 MB. After them, they write only 4 values
for each pixel, and 4 sums for each pixel and range of frames. `trace_statistics` keeps the trace in registers, and
`neighbor_correlations` normalizes the traces while it copies them into workgroup memory.

In the initialization of the recording, masknmf does not write its arrays of the signals and of the background, and
`subtract_ring` does not run.

### 4.5 The Superpixels

A superpixel is a peak of the local correlation image. $\hat{\rho}^{\mathrm{loc}}$ is $\rho^{\mathrm{loc}}$ with the
value 0 on the border of the frame: the frame rows and frame columns 0 and 511. The window of pixel $x$ is the set of
the pixels of the frame in the $7 \times 7$ square around $x$:

```math
\mathcal{W}_x = \{ x' : \lvert m(x') - m(x) \rvert \le 3,\ \lvert n(x') - n(x) \rvert \le 3 \}
```

Pixel $x$ is a peak if no pixel of its window has a larger value, and if its value is above
`mad_correlation_threshold`, 0.6:

```math
\hat{\rho}^{\mathrm{loc}}(x) > 0.6
\quad \text{and} \quad
\hat{\rho}^{\mathrm{loc}}(x) \ge \hat{\rho}^{\mathrm{loc}}(x') \ \text{ for all } x' \in \mathcal{W}_x
```

masknmf computes the largest value of each window with `max_pool2d` (`find_local_peaks_2d`,
`signal_demixer.py:1636–1665`). `local_peaks` tests each pixel in one invocation. The invocation compares
$\hat{\rho}^{\mathrm{loc}}(x)$ with the values of $\mathcal{W}_x$, at most 49 values. The CPU then reads the peaks from
the GPU.

Each peak $x$ becomes a superpixel: a signal $i$ with the support $\mathcal{S}_i = \{x\}$, the value $a_{xi} = 1$ and
the trace $c_i = 0$. Then one temporal update and one spatial update fit the signals of the last pass and the
superpixels together (Sections 7 and 6). The two updates use no background. For the recording, the updates fit only the
superpixels.

Before each of the two updates, `row_sums` and `a_spmv` compute masknmf's static baseline of this fit. For the
recording, it is the mean of $\mathbf{U}\mathbf{V}$ over the frames minus $\mathbf{A}$ times the means of the traces.
The two updates subtract this baseline from each frame of $\mathbf{U}\mathbf{V}$.

### 4.6 The Pure Superpixels

masknmf then selects the pure superpixels in each patch of $40 \times 40$ pixels. The patches start every 40 pixels in
both directions, so the frame has $13 \times 13 = 169$ patches. The patches at the bottom edge of the frame have 32
frame rows, and the patches at the right edge have 32 frame columns. A superpixel is in the patch that holds its peak.

In each patch, masknmf selects traces one at a time by successive projection. $\mathcal{Z}$ is the set of the selected
superpixels of the patch, at first $\emptyset$. $\operatorname{proj}_{\mathcal{Z}}(c_i)$ is the orthogonal projection of
$c_i$ onto the span of the traces $c_j$, $j \in \mathcal{Z}$. $\xi_i$ is the part of its norm that $c_i$ keeps after
this projection:

```math
\xi_i = \frac{\lVert c_i - \operatorname{proj}_{\mathcal{Z}}(c_i) \rVert}{\lVert c_i \rVert}
```

Each step of the selection has three parts:

1. It computes $\xi_i$ for each superpixel $i \notin \mathcal{Z}$ of the patch.
2. If the largest $\xi_i$ is at most 0.3, `residual_threshold`, the selection stops.
3. If not, it adds the superpixel with the largest $\xi_i$ to $\mathcal{Z}$.

masknmf first divides each trace by its L1 norm, which does not change $\xi_i$. The selection needs only the L1 norms
of the traces of the patch and their Gram matrix. The Gram matrix holds the dot products $c_i \cdot c_j$.

`trace_products` computes these dot products on the GPU. One workgroup computes the products of one trace with itself
and with the traces that follow it in its patch, 4 traces at a time. Each of its 256 invocations adds the products of
every 256th vec4 of frames, and the workgroup adds the 256 sums. The traces are not negative, so their L1 norms are
their sums, which `row_sums` computed for the fit. The CPU reads the products and runs the successive projection in
float64.

masknmf runs the successive projection of each patch on the GPU (`signal_demixer.py:1774–1789`). The `while` loop of
`successive_projection` (`signal_demixer.py:1348–1350`) tests a value on the GPU before each step. Thus the CPU waits
for the GPU in each step. Figure 16 shows the kernels of the initialization.

![The kernels of the initialization](figures/initialization_flow_sets.svg)

**Figure 16** The kernels of the initialization.

---

## 5. Step 2: The Background

The update of the background computes the factors $q_0 \in \mathbb{R}^{r \times r_q}$ and
$q_1 \in \mathbb{R}^{r_q \times T}$ of the background $\mathbf{U} q_0 q_1$. The 2p pipeline runs it at the start of
each iteration, before the spatial update. The update starts from the residual, the movie minus the signals:

```math
\mathbf{E} = \mathbf{U}\mathbf{V} - \mathbf{A}\mathbf{C} \in \mathbb{R}^{p \times T}
```

The update has four steps:

1. It averages $\mathbf{E}$ over the bins. The result is the downsampled residual $M$.
2. It computes $q_1$ from a randomized singular value decomposition (SVD) of $M$ and a second SVD at full resolution.
3. It computes the spatial part $H$ of the background from $\mathbf{E}$ and $q_1$.
4. It fits the ring model to $H$, which gives $q_0$.

### 5.1 The Math of an Update

A bin is a set of $30 \times 30$ pixels: its side is `background_downsampling_factor`, 30 pixels. The bin whose
top-left pixel is in frame row $m_0$ and frame column $n_0$ is

```math
\mathcal{D}_{m_0 n_0} = \{ x : m_0 \le m(x) < m_0 + 30,\ n_0 \le n(x) < n_0 + 30 \},
\qquad m_0, n_0 \in \{0, 30, \dots, 480\}
```

The $17 \times 17 = 289$ bins cover the frame rows and frame columns 0 to 509. The last two frame rows and the last two
frame columns, 2,044 pixels, are in no bin. For a matrix $\mathbf{X}$ with $p$ rows, $\mathrm{ds}(\mathbf{X})$ has one
row for each bin $\mathcal{D}$, the mean of the rows of the pixels of $\mathcal{D}$:

```math
\mathrm{ds}(\mathbf{X})[\mathcal{D}, :] = \frac{1}{900} \sum_{x \in \mathcal{D}} \mathbf{X}[x, :]
```

The downsampled residual is

```math
M = \mathrm{ds}(\mathbf{E}) = \mathrm{ds}(\mathbf{U}\mathbf{V}) - \mathrm{ds}(\mathbf{A})\,\mathbf{C}
\in \mathbb{R}^{289 \times T}
```

The randomized SVD of $M$ has three steps:

1. $\Omega \in \mathbb{R}^{T \times (r_q + 5)}$ holds independent standard normal values. Its columns are the random
   columns.
2. $Q \in \mathbb{R}^{289 \times (r_q + 5)}$ is the factor with orthonormal columns of the QR decomposition of
   $M\Omega$.
3. The rows of $N \in \mathbb{R}^{(r_q + 5) \times T}$ are the right singular vectors of $Q^\mathsf{T} M$.

The rows of $N$ are orthonormal. They approximate the right singular vectors of $M$ for its $r_q + 5$ largest
singular values. The update then projects the residual onto the rows of $N$ and keeps $r_q$ directions:

```math
\mathbf{E} N^\mathsf{T} = \mathbf{U}(\mathbf{V} N^\mathsf{T}) - \mathbf{A}(\mathbf{C} N^\mathsf{T})
\in \mathbb{R}^{p \times (r_q + 5)},
\qquad
q_1 = W_1^\mathsf{T} N
```

The columns of $W$ are the right singular vectors of the projected residual $\mathbf{E} N^\mathsf{T}$. Its singular
values are $\sigma_1 \ge \sigma_2 \ge \dots$, in the order of the columns of $W$. $W_1$ is the first $r_q$ columns of
$W$. Thus the rows of $q_1$ are orthonormal, $q_1 q_1^\mathsf{T} = I$. They are the right singular vectors of
$\mathbf{E} N^\mathsf{T} N$ for its $r_q$ largest singular values.

`cell_spmm` computes $\mathbf{E} N^\mathsf{T}$ (Section 2.1). The product identity gives
$\mathbf{U}(\mathbf{V} N^\mathsf{T})$, and each invocation subtracts $\mathbf{A}(\mathbf{C} N^\mathsf{T})$ at its 4
pixels.

The spatial part of the background is the residual times $q_1^\mathsf{T}$, projected onto the components of the
compression:

```math
H = \mathbf{U} Z \in \mathbb{R}^{p \times r_q},
\qquad
Z = \mathbf{U}_{\mathrm{proj}}^\mathsf{T}\, \mathbf{E}\, q_1^\mathsf{T} \in \mathbb{R}^{r \times r_q}
```

$\mathbf{U}_{\mathrm{proj}} \in \mathbb{R}^{p \times r}$ is masknmf's local projector,
`spatial_compressed_local_projector`. It stores values at the same positions as $\mathbf{U}$, and $\mathbf{U}$ is
$\mathbf{U}_{\mathrm{proj}}$ with weights. For a block $\mathcal{B}$, a column $l \in \mathcal{L}_\mathcal{B}$ and a
pixel $x \in \mathcal{B}$:

```math
U_{xl} = \frac{\psi_\mathcal{B}(x)}{\sum_{\mathcal{B}' \ni x} \psi_{\mathcal{B}'}(x)}\,
(\mathbf{U}_{\mathrm{proj}})_{xl}
```

$\psi_\mathcal{B}(x)$ is masknmf's weight of block $\mathcal{B}$ at pixel $x$, from 1 at the edge of the block to 16 at
its center. The sum adds the weights of all blocks that contain $x$.

`cell_spmm` also computes $H = \mathbf{U} Z$, without the term of $\mathbf{A}$.

The ring of pixel $x$ is the set of the pixels at a distance within 0.5 pixels of `ring_radius`, 10 pixels:

```math
\mathcal{R}(x) = \Big\{ x' : 9.5 \le \sqrt{(m(x') - m(x))^2 + (n(x') - n(x))^2} \le 10.5 \Big\}
```

A ring has at most 56 pixels. Near the edge of the frame, a ring has fewer pixels, down to 15 at a corner. Figure 17
shows a ring.

![The ring of a pixel for ring_radius 10](figures/ring_pixels_sets.svg)

**Figure 17** The ring $\mathcal{R}(x)$ of a pixel $x$ for `ring_radius` 10: 56 pixels.

The ring model predicts the background at pixel $x$ from the background on the ring of $x$. The ring sums
$\mathcal{R}H \in \mathbb{R}^{p \times r_q}$ and the weights $\gamma_x$ are

```math
(\mathcal{R}H)[x, :] = \sum_{x' \in \mathcal{R}(x)} H[x', :],
\qquad
\gamma_x = \frac{(\mathcal{R}H)[x, :]\, H[x, :]^\mathsf{T}}{(\mathcal{R}H)[x, :]\, (\mathcal{R}H)[x, :]^\mathsf{T}}
```

Here $\mathcal{R}$ is also the $p \times p$ matrix with $\mathcal{R}_{xx'} = 1$ for $x' \in \mathcal{R}(x)$ and 0 at the
other positions. $\gamma_x$ is 0 where the denominator is 0. Elsewhere, $\gamma_x (\mathcal{R}H)[x, :]$ is the
multiple of $(\mathcal{R}H)[x, :]$ nearest to $H[x, :]$, the least squares fit. The weighted ring sums, projected onto
the components of the compression, give $q_0$:

```math
q_0 = \mathbf{U}_{\mathrm{proj}}^\mathsf{T} \operatorname{diag}(\gamma)\, \mathcal{R}H
```

$\operatorname{diag}(\gamma)$ is the $p \times p$ diagonal matrix of the weights $\gamma_x$.

The steps above use $r_q$. At the first update of a pass and after each update of the supports, $r_q$ is unknown.
Then the update first computes $N$ and the singular values $\sigma_s$ with 305 random columns: masknmf's
`background_sketch` of 300, plus 5. $r_q$ is the smallest number that satisfies

```math
\sum_{s=1}^{r_q} \sigma_s^2 \ge 0.99 \sum_{s=1}^{300} \sigma_s^2
```

For the recording, $M\Omega$ has 289 rows, so $Q$ has only 289 columns. Then the projected residual has 289 singular
values, and the sum to 300 adds all of them. For the recording, $r_q$ is 232, so the updates use 237 random columns.

### 5.2 One Product With V Instead of Four

$\mathbf{U}$ and $\mathbf{V}$ do not change during the demixing. Thus `FluctuatingBaseline` (`_background.py`)
computes $\mathrm{ds}(\mathbf{U}\mathbf{V}) = \mathrm{ds}(\mathbf{U})\,\mathbf{V}$ once, a $289 \times T$ matrix. Each
update then subtracts $\mathrm{ds}(\mathbf{A})\,\mathbf{C}$ from it to get $M$. With $M$, the products $M\Omega$ and
$Q^\mathsf{T} M$ take 1.6 GFLOP each. masknmf multiplies $\mathbf{V}$ by $\Omega$ and by
$\mathrm{ds}(\mathbf{U})^\mathsf{T} Q$ in each update instead.

masknmf computes $\mathbf{E} q_1^\mathsf{T}$ for $Z$ with one more product, $\mathbf{V} q_1^\mathsf{T}$. fastophys
uses $q_1^\mathsf{T} = N^\mathsf{T} W_1$ and the projected residual instead:

```math
\mathbf{E}\, q_1^\mathsf{T} = (\mathbf{E} N^\mathsf{T})\, W_1
= \big(\mathbf{U}(\mathbf{V} N^\mathsf{T}) - \mathbf{A}(\mathbf{C} N^\mathsf{T})\big)\, W_1
```

As a result, $\mathbf{V} N^\mathsf{T}$ is the only product with $\mathbf{V}$ of an update. Table 5 lists the large
products of an update in masknmf and in fastophys.

**Table 5** The large products of one update of the background, for the recording

| Product | masknmf | GFLOP | fastophys |
|---|---|---|---|
| $\mathbf{V}\Omega$ | `signal_demixer.py:3056` | 59.3 | $M\Omega$, 1.6 GFLOP |
| $(\mathrm{ds}(\mathbf{U})^\mathsf{T} Q)^\mathsf{T}\mathbf{V}$ | `signal_demixer.py:3067` | 59.3 | $Q^\mathsf{T} M$, 1.6 GFLOP |
| $\mathbf{V} N^\mathsf{T}$ | `signal_demixer.py:2242` | 59.3 | $\mathbf{V} N^\mathsf{T}$, 59.3 GFLOP |
| $\mathbf{V} q_1^\mathsf{T}$ | `signal_demixer.py:3176` | 58.0 | none |
| Total | | 235.9 | 62.5 |

An update that estimates $r_q$ adds three products with $\mathbf{V}$ to masknmf's update, 220.9 GFLOP:

- $\mathbf{V}\Omega$, with 305 columns: 76.3 GFLOP
- $(\mathrm{ds}(\mathbf{U})^\mathsf{T} Q)^\mathsf{T}\mathbf{V}$, with 289 rows: 72.3 GFLOP
- $\mathbf{V} N^\mathsf{T}$, with 289 columns: 72.3 GFLOP

It adds only $\mathbf{V} N^\mathsf{T}$ to the update of fastophys, 72.3 GFLOP. masknmf also downsamples $\mathbf{U}$
again in each update (`downsample_sparse`, `masknmf/compression/decomposition.py:685`). It builds a COO tensor of the
10.9 million stored values of $\mathbf{U}$, a list of their rows, columns and values. Then it coalesces the tensor,
which sorts the stored values.

### 5.3 The Factorizations on the CPU

An update has three small factorizations: the QR decomposition of $M\Omega$ and the two SVDs. fastophys gets each SVD
from the eigendecomposition of a Gram matrix of $(r_q + 5) \times (r_q + 5)$ values:

```math
(Q^\mathsf{T} M)(Q^\mathsf{T} M)^\mathsf{T} = Y \Lambda Y^\mathsf{T},
\qquad
N = \Lambda^{-1/2}\, Y^\mathsf{T} Q^\mathsf{T} M
```

```math
(\mathbf{E} N^\mathsf{T})^\mathsf{T} (\mathbf{E} N^\mathsf{T})
= W \operatorname{diag}(\sigma_1^2, \sigma_2^2, \dots)\, W^\mathsf{T}
```

The columns of $Y$ are the eigenvectors, and the diagonal matrix $\Lambda$ holds the eigenvalues. For the recording,
$M\Omega$ is a $289 \times 237$ matrix, and the two Gram matrices are $237 \times 237$. The GPU computes $M\Omega$ and
the Gram matrices. The CPU copies them from the GPU and computes the factorizations in float64, on one BLAS thread.
With the default threads of OpenBLAS, the factorizations ran about 10 times slower in the demixing of another recording.

The CPU thus waits for the GPU 3 times in each update, once for each factorization. An update that estimates $r_q$
adds 3 waits. masknmf computes a QR decomposition, an SVD and an eigendecomposition on the GPU
(`signal_demixer.py:3063`, `3071` and `2253`). Figure 18 shows the kernels and the factorizations of an update.

![The kernels and the factorizations of an update of the background](figures/ring_model_flow_sets.svg)

**Figure 18** The kernels and the factorizations of an update of the background.

### 5.4 The Ring Sums

masknmf computes $\mathcal{R}H$ with fast Fourier transforms (FFTs), in `background_estimation.py:103–145`. For each
column of $H$, it runs four steps:

1. It takes the column as an image of $512 \times 512$ pixels.
2. It pads the image by the ring radius.
3. It multiplies the FFT of the image by the FFT of the ring.
4. It computes the inverse FFT.

masknmf computes $H$ and $\mathcal{R}H$ twice in each update, once for the weights $\gamma_x$ and once for $q_0$. Each
time, it takes the columns in batches of 100.

fastophys computes $H$ and $\mathcal{R}H$ once in each update. The kernel `ring` computes the ring sums directly. Python
generates the code of `ring` for the 56 pixels of the ring. Thus the kernel adds each pixel of the ring from a constant
offset, without a loop.

By default, a workgroup of 64 invocations computes 16 frame rows and 64 frame columns of one image. Each invocation
computes one frame column of 16 pixels. Figure 19 shows the pixels that a workgroup reads.

![The pixels that a workgroup of ring reads, and the two frame rows in workgroup memory](figures/ring_region_sets.svg)

**Figure 19** The pixels that a workgroup of `ring` reads, and the two frame rows in workgroup memory.

Figure 19 shows that the workgroup copies the frame rows that its rings reach into workgroup memory, one frame row at a
time. The frame rows alternate between two arrays, so the invocations can write the next frame row while other
invocations read the current frame row. `ring_weights` then computes the weights $\gamma_x$, with one invocation for
each pixel.

---

## 6. Step 3: The Spatial Update

The spatial update computes new values for the entries of $\mathbf{A}$. For the entry $(x, i)$, it computes:

```math
a_{xi} \leftarrow \max\Big(0,\ a_{xi} + \big(\mathbf{U}\Delta_i\big)_x
- \sum_j a_{xj} \frac{c_j \cdot c_i}{\lVert c_i \rVert^2}\Big),
\qquad
\Delta_i = \frac{\mathbf{V} c_i - q_0 (q_1 c_i)}{\lVert c_i \rVert^2}
```

The sum includes each signal $j$ with $x \in \mathcal{S}_j$: signal $i$ and the neighbors $j \in \mathcal{N}(i)$ whose
supports contain $x$. $\Delta_i$ has $r$ values, one for each column of $\mathbf{U}$. The update computes the signals of
a group at the same time, and the groups one after another.

### 6.1 Only the Values That the Update Uses

Let $\mathcal{C}$ be the cell that contains the pixel $x$. The row $\mathbf{U}[x, :]$ is zero outside the columns
$\mathcal{L}_\mathcal{C}$. Thus the update uses only the values $\Delta_i[\mathcal{L}_\mathcal{C}]$ at $x$:

```math
(\mathbf{U}\Delta_i)_x = \mathbf{U}[x, \mathcal{L}_\mathcal{C}]\, \Delta_i[\mathcal{L}_\mathcal{C}]
```

Section 2.3 shows that $\mathcal{L}_\mathcal{C} \subseteq \mathcal{L}_i$ for each cell $\mathcal{C}$ that meets
$\mathcal{S}_i$. Thus the update of signal $i$ needs only $\Delta_i[\mathcal{L}_i]$.

Signal 122 of the recording is an example. Its support has 202 pixels: 192 in $\mathcal{C}_{176,160}$ and 10 in
$\mathcal{C}_{176,176}$. These two cells lie in six blocks: $\mathcal{B}_{160,144}$, $\mathcal{B}_{160,160}$,
$\mathcal{B}_{160,176}$, $\mathcal{B}_{176,144}$, $\mathcal{B}_{176,160}$ and $\mathcal{B}_{176,176}$. Their columns
give $\lvert \mathcal{L}_{122} \rvert = 86$, so the update of signal 122 needs 86 of the 10,602 values of
$\Delta_{122}$. At its 10 pixels in $\mathcal{C}_{176,176}$, it uses the 55 values
$\Delta_{122}[\mathcal{L}_{\mathcal{C}_{176,176}}]$.

For all signals, the update needs $\sum_i \lvert \mathcal{L}_i \rvert = 42{,}339$ values. These are 1.25% of the
$r k = 3{,}382{,}038$ values of $\Delta_1, \dots, \Delta_k$.

For each group, masknmf computes $\mathbf{V}$ times the traces of the group, `diff_sub = v @ c_sub`
(`regression_update.py:72`). Over the four groups, this product computes all $r k$ values of
$\mathbf{V}\mathbf{C}^\mathsf{T}$, 79.8 GFLOP. It also reads the 500.2 MB of $\mathbf{V}$ at least once for each group,
2.0 GB in each iteration. `c.T @ c_sub` (`regression_update.py:76`) adds the dot products $c_i \cdot c_j$ of all signals
$i$ and $j$, 2.4 GFLOP.

`spatial_hals_diff` is a sampled dense-dense matrix product (SDDMM): a product of two dense matrices that computes only
some of its values. It writes only the 42,339 values $\Delta_i[\mathcal{L}_i]$. `temporal_gram` computes the sum and
$\lVert c_i \rVert^2$ of each trace $c_i$, and $c_i \cdot c_j$ only for $j \in \mathcal{N}(i)$. These are
$319 + 268 = 587$ dot products, against the $k^2 = 101{,}761$ of `c.T @ c_sub`. Figure 20 shows the values of
$\mathbf{V}\mathbf{C}^\mathsf{T}$ that masknmf computes and the values that the spatial update uses.

![The values of V C^T that masknmf computes and the values that the spatial update uses](figures/spatial_sampled_products.svg)

**Figure 20** The values of $\mathbf{V}\mathbf{C}^\mathsf{T}$ that masknmf computes and the values that the spatial
update uses. The example has 4 blocks with $\lvert \mathcal{L}_\mathcal{B} \rvert = 4$ and 6 signals. In column $i$,
the update uses the rows $l \in \mathcal{L}_i$.

### 6.2 The Work Items of spatial_hals_diff

A superblock is a set of blocks whose top-left pixels form a square of $2 \times 2$ or $4 \times 4$ block starts.
`spatial_hals_diff` uses the superblocks of $2 \times 2$ blocks:

```math
\mathcal{P}^{(2)}_{m_0 n_0} = \{ \mathcal{B}_{m_0' n_0'} : m_0 \le m_0' < m_0 + 32,\ n_0 \le n_0' < n_0 + 32 \},
\qquad m_0, n_0 \in \{0, 32, 64, \dots, 480\}
```

Only the blocks that exist belong to a superblock, so a superblock at the bottom or right edge of the frame has fewer
blocks. The superblocks of one size partition the blocks. The columns of a superblock $\mathcal{P}$ are
$\mathcal{L}_\mathcal{P} = \bigcup_{\mathcal{B} \in \mathcal{P}} \mathcal{L}_\mathcal{B}$. For the superblocks of one
size, each column of $\mathbf{U}$ belongs to exactly one set $\mathcal{L}_\mathcal{P}$. The signals of $\mathcal{P}$
are the signals $i$ of the pairs $(i, \mathcal{B})$ with $\mathcal{B} \in \mathcal{P}$.

The frame has $16 \times 16 = 256$ superblocks $\mathcal{P}^{(2)}_{m_0 n_0}$. Each of them is the set of the blocks
that contain the cell $\mathcal{C}_{m_0+16,\, n_0+16}$, so $\mathcal{L}_\mathcal{P} = \mathcal{L}_\mathcal{C}$ for this
cell. For example, $\mathcal{P}^{(2)}_{160,160}$ holds the four blocks that contain $\mathcal{C}_{176,176}$. Figure 21
shows the superblocks at the top-left corner of the frame.

![The 16 blocks at the top-left corner of the frame, and the superblocks of 2 × 2 blocks that hold them](figures/superblocks_sets.svg)

**Figure 21** The blocks $\mathcal{B}_{m_0 n_0}$ with $m_0, n_0 < 64$, and the superblocks $\mathcal{P}^{(2)}_{m_0 n_0}$
that hold them.

A work item $w$ of `spatial_hals_diff` is a superblock $\mathcal{P}$ of $2 \times 2$ blocks and a set $\mathcal{I}_w$
of its signals, at most 32. A superblock with more than 32 signals has several work items. The set $\mathcal{L}_w$
holds the columns of the blocks of $\mathcal{P}$ that meet a support $\mathcal{S}_i$ with $i \in \mathcal{I}_w$:

```math
\mathcal{L}_w = \mathcal{L}_\mathcal{P} \cap \bigcup_{i \in \mathcal{I}_w} \mathcal{L}_i
```

The work item reads the rows $\mathbf{V}[\mathcal{L}_w, :]$. One workgroup computes each work item in three steps:

1. It computes the dense product of the rows and the traces of the work item:

   ```math
   \mathbf{V}[\mathcal{L}_w, :]\, \mathbf{C}[\mathcal{I}_w, :]^\mathsf{T}
   \in \mathbb{R}^{\lvert \mathcal{L}_w \rvert \times \lvert \mathcal{I}_w \rvert}
   ```

2. It subtracts $q_0[\mathcal{L}_w, :]\, (q_1 c_i)$ from the column of signal $i$, and it divides the column by
   $\lVert c_i \rVert^2$. This gives $\Delta_i[\mathcal{L}_w]$ for each $i \in \mathcal{I}_w$.
3. It writes the values $\Delta_i[\mathcal{L}_i \cap \mathcal{L}_\mathcal{P}]$ and drops the other values.

The block of a pair $(i, \mathcal{B})$ belongs to one superblock, and signal $i$ to one work item of this superblock.
Thus the work items write each of the 42,339 values once.

The workgroup of work item $w$ has 256 invocations. By default, it reads the frames in chunks of 32 frames. It copies
each chunk of its rows of $\mathbf{V}$ and of its traces into workgroup memory, so it reads each value from memory
once. It divides the product into submatrices of 4 rows and 4 signals, and it keeps their sums in registers. Each step
of a submatrix reads 8 vec4s from workgroup memory and performs 64 multiply-adds. Before the products of a chunk, each
invocation starts the loads of the next chunk into registers, so these loads run during the products.

No work item of the recording has more than 90 submatrices, so 2 to 8 of the 256 invocations compute each submatrix.
They divide the 8 vec4s of frames of a chunk among them, and they add their sums at the end.

The recording has 195 work items, one for each superblock with signals. A superblock has at most 20 signals, so no
superblock has several work items. The work items have 4 to 80 rows, with a median of 49, and 1 to 20 signals, with a
median of 6. They read 9,063 rows of $\mathbf{V}$, 0.43 GB.

The work items compute 88,960 dot products of a row of $\mathbf{V}$ and a trace, 2.1 GFLOP. The update uses only 42,339
of them, 1.0 GFLOP. The extra products have two causes:

- A work item multiplies each trace $c_i$ with $i \in \mathcal{I}_w$ by all its rows $\mathcal{L}_w$, also by the rows
  outside $\mathcal{L}_i$. Thus the dense products have
  $\sum_w \lvert \mathcal{L}_w \rvert\, \lvert \mathcal{I}_w \rvert = 72{,}929$ dot products.
- The submatrices of $4 \times 4$ values increase $\lvert \mathcal{L}_w \rvert$ and $\lvert \mathcal{I}_w \rvert$ to the
  next multiple of 4. This adds 16,031 dot products.

Table 6 shows the work item of $\mathcal{P}^{(2)}_{160,160}$. For its blocks $\mathcal{B}_{160,160}$,
$\mathcal{B}_{160,176}$, $\mathcal{B}_{176,160}$ and $\mathcal{B}_{176,176}$, $\lvert \mathcal{L}_\mathcal{B} \rvert$ is
20, 7, 20 and 8. Together, its 12 signals meet all four blocks, so $\mathcal{L}_w$ is $\mathcal{L}_\mathcal{C}$ of
$\mathcal{C}_{176,176}$, with 55 rows. The work item computes $55 \times 12 = 660$ dot products, and 672 with the
submatrices. The update uses 441 of them.

**Table 6** The signals of the work item of $\mathcal{P}^{(2)}_{160,160}$ and the values of $\Delta_i$ that it writes

| Signals $i$ | Blocks of $\mathcal{P}^{(2)}_{160,160}$ that meet $\mathcal{S}_i$ | Values written, $\lvert \mathcal{L}_i \cap \mathcal{L}_\mathcal{P} \rvert$ |
|---|---|---|
| 105, 116, 121, 122, 129 | $\mathcal{B}_{160,160}$, $\mathcal{B}_{160,176}$, $\mathcal{B}_{176,160}$, $\mathcal{B}_{176,176}$ | 55 for each signal |
| 108 | $\mathcal{B}_{160,160}$, $\mathcal{B}_{176,160}$ | 40 |
| 131, 133 | $\mathcal{B}_{176,160}$, $\mathcal{B}_{176,176}$ | 28 for each signal |
| 98 | $\mathcal{B}_{160,160}$, $\mathcal{B}_{160,176}$ | 27 |
| 145 | $\mathcal{B}_{176,160}$ | 20 |
| 112 | $\mathcal{B}_{160,176}$, $\mathcal{B}_{176,176}$ | 15 |
| 143 | $\mathcal{B}_{176,176}$ | 8 |
| All 12 signals | | 441 of the 660 dot products |

### 6.3 The New Footprints

$(\mathbf{U}\Delta_i)_x$ does not depend on $\mathbf{A}$, so `spatial_hals_u_diff` computes it for all entries in one
dispatch, before the groups. A dispatch is one run of a kernel on a grid of workgroups. Each invocation computes one
entry $(x, i)$ from the tile $\mathbf{U}_\mathcal{C}$ of the cell $\mathcal{C}$ that contains $x$, one block at a time:

```math
(\mathbf{U}\Delta_i)_x = \sum_{\mathcal{B} \supseteq \mathcal{C}}
\mathbf{U}[x, \mathcal{L}_\mathcal{B}]\, \Delta_i[\mathcal{L}_\mathcal{B}]
```

The columns of $\mathbf{U}_\mathcal{C}$ are $\mathcal{L}_\mathcal{C}$ in increasing order, so the columns
$\mathcal{L}_\mathcal{B}$ of each block are adjacent in the tile (Section 2.1). `spatial_hals_diff` writes the values
$\Delta_i[\mathcal{L}_\mathcal{B}]$ of each pair $(i, \mathcal{B})$ as adjacent values of the buffer `diff`. For each
column $l \in \mathcal{L}_\mathcal{B}$, position $o_{i\mathcal{B}} + l - \min \mathcal{L}_\mathcal{B}$ of `diff` holds
$\Delta_i[l]$.

A workgroup of `spatial_hals_u_diff` computes up to 64 entries of one signal $i$ in three steps:

1. It copies the blocks of the pairs of signal $i$, and their positions $o_{i\mathcal{B}}$, into workgroup memory.
2. For each block $\mathcal{B} \supseteq \mathcal{C}$, each invocation finds the pair $(i, \mathcal{B})$ in this list
   with a binary search.
3. The invocation multiplies the $\lvert \mathcal{L}_\mathcal{B} \rvert$ values $\mathbf{U}[x, \mathcal{L}_\mathcal{B}]$
   of the tile by the values of the pair, in order.

For a pixel of signal 122 in $\mathcal{C}_{176,176}$, the invocation adds four runs of products, one run for each block
that contains the cell. The runs have 20, 7, 20 and 8 products. Figure 22 shows these four runs for the pixel 91,312,
and the six pairs of signal 122 in `diff`.

![The values of a pixel of signal 122 in its tile and the values of diff that they multiply](figures/spatial_hals_lookup_sets.svg)

**Figure 22** The values $\mathbf{U}[x, \mathcal{L}_\mathcal{C}]$ of a pixel $x$ of signal 122 in
$\mathcal{C} = \mathcal{C}_{176,176}$, and the values of `diff` that they multiply.

`spatial_hals` then computes the new footprints of one group in one dispatch. Each invocation updates one entry $(x, i)$
in three steps:

1. It adds $(\mathbf{U}\Delta_i)_x$ to $a_{xi}$.
2. It subtracts the sum over the signals $j$ with $x \in \mathcal{S}_j$, which it computes from the entries of
   $\mathbf{A}$ at $x$.
3. It clips the result at 0.

A workgroup updates up to 64 entries of one signal, so several workgroups update the entries of a large support. The
four groups of the recording have 587, 411, 130 and 13 workgroups.

### 6.4 All Groups in One Command Buffer

masknmf updates the groups in a Python loop, and the CPU waits for the GPU 5 times for each group:

- Three waits come from indexing with boolean masks (`regression_update.py:65`, `67` and `68`). For each of them,
  PyTorch reads the size of the result from the GPU before it continues.
- Two waits come from `csr_index_select_rows` (`demixing_utils.py:55`), which reads the number of nonzeros of its
  result. `_eval_sparse_dense_matmul` calls it for $(\mathbf{U}\Delta_i)_x$ and for the sum over $j$
  (`regression_update.py:79` and `80`).

For the four groups of the recording, the CPU waits 20 times in each spatial update.

fastophys records the dispatches of all groups into one command buffer. A command buffer is a list of dispatches that
the CPU records first and then submits to the GPU. The GPU runs the command buffer with no wait for the CPU. Each
dispatch reads the parameters of its group from its own row of a uniform buffer, a small buffer of parameters.
`spatial_hals` lists the workgroups of all groups in one buffer, group after group. The row of a group holds the
position of its first workgroup in this list and its number of workgroups.

---

## 7. Step 4: The Temporal Update

The temporal update computes new traces. For frame $t$ of the trace of signal $i$, it computes:

```math
c_i(t) \leftarrow \max\Big(0,\ c_i(t) + \frac{\big(a_i^\mathsf{T} \mathbf{U}\mathbf{V}\big)_t
- \big(a_i^\mathsf{T} \mathbf{U} q_0 q_1\big)_t
- \sum_j (a_i \cdot a_j)\, c_j(t)}{\lVert a_i \rVert^2}\Big)
```

The sum includes each signal $j \in \{i\} \cup \mathcal{N}(i)$. As in masknmf, the update does not clip at 0 in the
last iteration and at the end of a pass (Section 9).

For a column $l \in \mathcal{L}_\mathcal{B}$, the value $(a_i^\mathsf{T}\mathbf{U})_l$ is a sum over the pixels of the
block $\mathcal{B}$ only:

```math
(a_i^\mathsf{T}\mathbf{U})_l = \sum_{x \in \mathcal{S}_i \cap \mathcal{B}} a_{xi}\, U_{xl},
\qquad l \in \mathcal{L}_\mathcal{B}
```

This sum is empty unless $(i, \mathcal{B})$ is a pair, so $(a_i^\mathsf{T}\mathbf{U})_l = 0$ for
$l \notin \mathcal{L}_i$. Thus
$a_i^\mathsf{T}\mathbf{U}\mathbf{V} = (a_i^\mathsf{T}\mathbf{U})[\mathcal{L}_i]\, \mathbf{V}[\mathcal{L}_i, :]$. For all
signals of the recording, the update needs the 42,339 values $(a_i^\mathsf{T}\mathbf{U})[\mathcal{L}_i]$.

### 7.1 The Product With V in Partial Rows

masknmf computes $\mathbf{A}^\mathsf{T}\mathbf{U}$ as a sparse product (`regression_update.py:120`), and then its
product with $\mathbf{V}$ (`regression_update.py:122`): 1.0 GFLOP for the recording.

fastophys computes $a_i^\mathsf{T}\mathbf{U}\mathbf{V}$ in parts, one part for each superblock of $4 \times 4$ blocks:

```math
\mathcal{P}^{(4)}_{m_0 n_0} = \{ \mathcal{B}_{m_0' n_0'} : m_0 \le m_0' < m_0 + 64,\ n_0 \le n_0' < n_0 + 64 \},
\qquad m_0, n_0 \in \{0, 64, 128, \dots, 448\}
```

The frame has $8 \times 8 = 64$ of these superblocks. The partial row of signal $i$ and superblock $\mathcal{P}$ is the
row of $T$ values:

```math
z_{i\mathcal{P}} = (a_i^\mathsf{T}\mathbf{U})[\mathcal{L}_i \cap \mathcal{L}_\mathcal{P}]\,
\mathbf{V}[\mathcal{L}_i \cap \mathcal{L}_\mathcal{P}, :]
```

fastophys computes $z_{i\mathcal{P}}$ only when $i$ is a signal of $\mathcal{P}$. For the other superblocks,
$\mathcal{L}_i \cap \mathcal{L}_\mathcal{P} = \emptyset$. Each column of $\mathbf{U}$ belongs to exactly one set
$\mathcal{L}_\mathcal{P}$, so the sets $\mathcal{L}_i \cap \mathcal{L}_\mathcal{P}$ partition $\mathcal{L}_i$. Thus the
sum of the partial rows of signal $i$ is the product of the update:

```math
a_i^\mathsf{T}\mathbf{U}\mathbf{V} = (a_i^\mathsf{T}\mathbf{U})[\mathcal{L}_i]\, \mathbf{V}[\mathcal{L}_i, :]
= \sum_\mathcal{P} z_{i\mathcal{P}}
```

The 2,828 pairs of the recording give 697 partial rows, 1 to 4 for each signal, with a median of 2. Thus the kernels
write and read 697 rows of $T$ values, 32.9 MB, instead of 2,828 rows, one for each pair. For example, the six blocks of
signal 122 lie in $\mathcal{P}^{(4)}_{128,128}$, so $a_{122}^\mathsf{T}\mathbf{U}\mathbf{V}$ is one partial row.

These kernels compute the terms of the update:

- `temporal_hals_w` computes $(a_i^\mathsf{T}\mathbf{U})[\mathcal{L}_\mathcal{B}]$ for each pair $(i, \mathcal{B})$. It
  has one workgroup for each pair, and one invocation for each column $l \in \mathcal{L}_\mathcal{B}$.
- `temporal_hals_partials` computes the partial rows $z_{i\mathcal{P}}$.
- `temporal_hals_ring_w`, `temporal_hals_projection` and `gemm_nn` compute $a_i^\mathsf{T}\mathbf{U} q_0 q_1$,
  $\lVert a_i \rVert^2$, and $a_i \cdot a_j$ for $j \in \mathcal{N}(i)$.

A work item $w$ of `temporal_hals_partials` is a superblock $\mathcal{P}$ of $4 \times 4$ blocks and a set
$\mathcal{I}_w$ of its signals, at most 32. Its columns are
$\mathcal{L}_w = \mathcal{L}_\mathcal{P} \cap \bigcup_{i \in \mathcal{I}_w} \mathcal{L}_i$. The weight of column $l$ and
signal $i$ is $(a_i^\mathsf{T}\mathbf{U})_l$, so the weights of the work item form the matrix
$(\mathbf{U}^\mathsf{T}\mathbf{A})[\mathcal{L}_w, \mathcal{I}_w]$. The work item computes all its partial rows in one
dense product:

```math
(\mathbf{U}^\mathsf{T}\mathbf{A})[\mathcal{L}_w, \mathcal{I}_w]^\mathsf{T}\, \mathbf{V}[\mathcal{L}_w, :]
\in \mathbb{R}^{\lvert \mathcal{I}_w \rvert \times T}
```

The row of signal $i$ of this product is $z_{i\mathcal{P}}$, because $(a_i^\mathsf{T}\mathbf{U})_l = 0$ for
$l \notin \mathcal{L}_i$. `temporal_hals_w` writes the weights at the columns $l \in \mathcal{L}_i$, and the other
weights stay 0. fastophys keeps the weights of a work item in slabs, one slab for each 16 of its signals. A slab holds
16 weights for each column of $\mathcal{L}_w$, one for each signal.

By default, a workgroup of `temporal_hals_partials` has 256 invocations and computes 512 frames of one work item. Each
invocation computes two frames of the up to 32 partial rows of its work item: 64 sums in registers. For each column
$l \in \mathcal{L}_w$, it loads its two frames of the row $\mathbf{V}[l, :]$. It also loads the 16 weights of the column
in each slab, which are the same for all invocations. A subgroup is a set of invocations that run in lockstep. On AMD
GPUs, the compiler can load such a value once for each subgroup, into a scalar register.

Figure 23 shows what a workgroup and one of its invocations read and write.

![The rows of V and the partial rows of a work item of temporal_hals_partials](figures/temporal_hals_partials_reads_sets.svg)

**Figure 23** The rows $\mathbf{V}[l, :]$ with $l \in \mathcal{L}_w$ and the partial rows of a work item $w$ of
`temporal_hals_partials`. The second workgroup of the work item computes the frames 512 to 1,023.

The recording has 57 work items: 56 superblocks have signals, and one of them has 35 signals and two work items. The
work items write the 697 partial rows and read 9,184 rows of $\mathbf{V}$, 0.43 GB. They have 7 to 302 columns, with a
median of 180, and 1 to 32 signals, with a median of 12. For example, the work item of $\mathcal{P}^{(4)}_{128,128}$ has
28 signals and $\lvert \mathcal{L}_w \rvert = 253$, all the columns of its 16 blocks.

The kernel computes more products than the 42,339 products with the weights at $l \in \mathcal{L}_i$, for two reasons:

- Each signal of a work item multiplies all columns $\mathcal{L}_w$, also the columns where its weight is 0. This gives
  $\sum_w \lvert \mathcal{L}_w \rvert\, \lvert \mathcal{I}_w \rvert = 149{,}337$ products for each frame.
- Each invocation multiplies all 16 weights of a slab, also in a slab with fewer than 16 signals. This increases the
  products to 214,160 for each frame.

As a result, the kernel computes 5.05 GFLOP, 5 times the 1.0 GFLOP of masknmf's sparse product. In exchange, it reads
each value of $\mathbf{V}$ once for each work item, and all invocations read the same weights.

### 7.2 The Traces of a Group in One Dispatch

For each group, masknmf runs nine operations, and the CPU waits for the GPU once, in `csr_index_select_rows`
(`regression_update.py:149–159`). `temporal_hals` updates the traces of a group in one dispatch. Figure 24 compares
them.

![masknmf's operations for a group, and temporal_hals](figures/temporal_group_fusion.svg)

**Figure 24** masknmf's operations for a group $\mathcal{G}$ of the temporal update, and the kernel `temporal_hals`.

Each invocation of `temporal_hals` updates 4 frames of one trace $c_i$. It reads the same 4 frames of three kinds of
rows:

- the trace $c_i$, and the traces $c_j$ of the neighbors $j \in \mathcal{N}(i)$
- the partial rows $z_{i\mathcal{P}}$ of signal $i$
- the background term $a_i^\mathsf{T}\mathbf{U} q_0 q_1$

Then it computes the new values and writes them into $c_i$, in place. The signals of a group are not neighbors, so the
traces $c_j$ do not change during the dispatch.

The signals of all groups are in one list, group after group. Each dispatch reads the position of its first signal in
this list, and its number of signals, from its own row of a uniform buffer. Each row starts at a multiple of the offset
alignment, the limit `min-uniform-buffer-offset-alignment` of the GPU: 32 bytes on the Radeon 780M. Figure 25 shows
these rows and the list for the groups $\{0, 2\}$ and $\{1\}$.

![A uniform buffer with one row for each dispatch](figures/uniform_rows_sets.svg)

**Figure 25** A uniform buffer with one row for each dispatch of `temporal_hals`, for the groups $\{0, 2\}$ and
$\{1\}$.

---

## 8. Step 5: The Updates of the Supports

The updates of the supports change the supports $\mathcal{S}_i$ of the signals. They run after the temporal update of
every fourth iteration: in iterations 4, 8, ..., 40. An update of the supports has three steps:

1. The merge test finds the signals that have the same activity on the same pixels. The merge replaces each set of such
   signals by one signal (Section 8.2).
2. The deletion test deletes the dim signals, and the signals whose trace has a low correlation with the residual
   (Section 8.3).
3. The mask expansion computes a new support for each signal (Section 8.4).

These steps use two correlation images of each signal (Section 8.1).

### 8.1 The Correlation Images

In Sections 8 and 9, $\mathbf{1} \in \mathbb{R}^T$ is the vector of $T$ ones. A bar gives the mean over all $T$ frames,
for example $\bar{c}_i = \mathbf{1}^\mathsf{T} c_i / T$. The standardized trace of signal $i$ is its trace minus its
mean, divided by the norm of the result:

```math
\tilde{c}_i = \frac{c_i - \bar{c}_i \mathbf{1}}{\lVert c_i - \bar{c}_i \mathbf{1} \rVert}
```

$\tilde{\mathbf{C}}$ is the $k \times T$ matrix whose row $i$ is $\tilde{c}_i^\mathsf{T}$. The trace of pixel $x$ in
$\mathbf{U}\mathbf{V}$ is $y_x = (\mathbf{U}\mathbf{V})[x, :]^\mathsf{T}$. The standard correlation image of signal $i$
compares $y_x$ with $c_i$ at each pixel $x$:

```math
\rho_i(x) = \frac{\langle y_x - \bar{y}_x \mathbf{1},\ \tilde{c}_i \rangle}
{\sqrt{\lVert y_x - \bar{y}_x \mathbf{1} \rVert^2 + T \eta^2}}
```

Without the term $T \eta^2$, $\rho_i(x)$ is the correlation of $y_x$ and $c_i$. $\eta$ is the noise term of Section 4.2:
the 0.1 quantile of the standard deviations of the traces $y_x$ of all pixels. The term $T \eta^2$ prevents high values
at the pixels whose traces have little variance.

The background trace of pixel $x$ is $g_x = (\mathbf{U} q_0 q_1)[x, :]^\mathsf{T}$. The residual correlation image
compares $c_i$ with the trace of pixel $x$ minus the background and minus the other signals:

```math
y^{\mathrm{res}}_{xi} = y_x - g_x - \sum_{j \ne i} a_{xj}\, c_j
```

In this sum, $a_{xj}$ is 0 for $x \notin \mathcal{S}_j$. The residual correlation image of signal $i$ is:

```math
\rho^{\mathrm{res}}_i(x) = \frac{\langle y^{\mathrm{res}}_{xi} - \bar{y}^{\mathrm{res}}_{xi} \mathbf{1},
\ \tilde{c}_i \rangle}
{\sqrt{\lVert y^{\mathrm{res}}_{xi} - \bar{y}^{\mathrm{res}}_{xi} \mathbf{1} \rVert^2 + T \eta^2}}
```

The merge test needs $\rho_i$ at all pixels. The deletion test and the mask expansion need $\rho^{\mathrm{res}}_i$ only
near the support of signal $i$.

### 8.2 The Merge Test

The merge test compares only the signals whose supports are near each other. The dilated support
$\operatorname{dil}(\mathcal{S}_i)$ of signal $i$ holds the pixels of $\mathcal{S}_i$ and the pixels near
$\mathcal{S}_i$. A pixel is near $\mathcal{S}_i$ if it is at most 5 frame rows and 5 frame columns from a pixel of
$\mathcal{S}_i$:

```math
\operatorname{dil}(\mathcal{S}_i) = \Big\{ x : \min_{x' \in \mathcal{S}_i}
\max\big(\lvert m(x) - m(x') \rvert,\ \lvert n(x) - n(x') \rvert\big) \le 5 \Big\}
```

Thus each pixel of $\mathcal{S}_i$ adds the square of $11 \times 11$ pixels around it, inside the frame. Two signals
$i < j$ are merge candidates if
$\operatorname{dil}(\mathcal{S}_i) \cap \operatorname{dil}(\mathcal{S}_j) \ne \emptyset$. For the 319 signals at the end
of the pass, the dilated supports have 274 to 1,687 pixels, with a median of 663. They give 945 sets $\{i, j\}$ of two
merge candidates.

For each signal, the merge test uses the pixels of the whole frame where its standard correlation image is above
`merge_threshold`, 0.6:

```math
\mathcal{M}_i = \{ x : \rho_i(x) > 0.6 \}
```

At the end of the pass, these sets have 31 to 5,328 pixels, with a median of 162. Two merge candidates $i$ and $j$ merge
if more than the fraction `merge_overlap_threshold`, also 0.6, of each set lies in the other set:

```math
\frac{\lvert \mathcal{M}_i \cap \mathcal{M}_j \rvert}{\max(\lvert \mathcal{M}_i \rvert,\ 1)} > 0.6,
\qquad
\frac{\lvert \mathcal{M}_i \cap \mathcal{M}_j \rvert}{\max(\lvert \mathcal{M}_j \rvert,\ 1)} > 0.6
```

Both inequalities must be true. The maximum with 1 is masknmf's rule for an empty set (`_compute_indices_to_merge`,
`signal_demixer.py:885–899`).

The merge graph connects the merge candidates that pass the test. The merge replaces the signals of each connected
component $\mathcal{K}$ of this graph by one signal, with the footprint $a_\mathcal{K}$ and the trace $c_\mathcal{K}$.
This signal is masknmf's rank-1 nonnegative fit of $\sum_{j \in \mathcal{K}} a_j c_j^\mathsf{T}$. The fit starts with
the mean of the footprints $a_j$ as $a_\mathcal{K}$. Then it runs these two updates 5 times:

```math
c_\mathcal{K} \leftarrow \max\Big(0,\ \frac{\sum_{j \in \mathcal{K}} (a_j \cdot a_\mathcal{K})\, c_j}
{\lVert a_\mathcal{K} \rVert^2}\Big),
\qquad
a_\mathcal{K} \leftarrow \max\Big(0,\ \frac{\sum_{j \in \mathcal{K}} a_j\, (c_j \cdot c_\mathcal{K})}
{\lVert c_\mathcal{K} \rVert^2}\Big)
```

$a_\mathcal{K}$ stays 0 at the pixels where its first value is 0. The support of the merged signal is the set of the
pixels where $a_\mathcal{K} > 0$. The merged signals come after the signals that the merge does not change.

### 8.3 The Deletion Test

The brightness of signal $i$ is the largest absolute value of its footprint times the largest absolute value of its
trace:

```math
\beta_i = \max_{x \in \mathcal{S}_i} \lvert a_{xi} \rvert \cdot \max_t \lvert c_i(t) \rvert
```

The deletion test runs on the signals after the merge. It keeps signal $i$ if both of these conditions are true:

```math
\max_{x \in \mathcal{S}_i} \rho^{\mathrm{res}}_i(x) > 0.2,
\qquad
\beta_i \ge \beta_{\min}
```

It deletes the other signals. The value 0.2 is `deletion_threshold`. $\beta_{\min}$ rises linearly from 0 in iteration
1 to `min_brightness`, 1, in iteration 40. Thus the updates of the supports use $\beta_{\min} = 0.08$ in iteration 4
and $\beta_{\min} = 1$ in iteration 40. At the end of the pass, the largest value of $\rho^{\mathrm{res}}_i$ on
$\mathcal{S}_i$ is 0.79 to 0.996, with a median of 0.96.

### 8.4 The Mask Expansion

The mask expansion computes a new support $\mathcal{S}_i'$ for each signal from this threshold:

```math
\theta_i = \tau \max_{x \in \mathcal{S}_i} \rho^{\mathrm{res}}_i(x)
```

$\tau$ falls linearly from 0.95 in iteration 1 to 0.4 in iteration 40, the two values of `support_threshold`. Thus the
updates of the supports use $\tau = 0.91$ in iteration 4 and $\tau = 0.40$ in iteration 40.

The new support is the union of two sets. The first set holds the pixels of the dilated support where the image
reaches $\theta_i$. The second set holds the pixels of the support where the image is largest:

```math
\mathcal{S}_i' = \{ x \in \operatorname{dil}(\mathcal{S}_i) : \rho^{\mathrm{res}}_i(x) \ge \theta_i \}
\ \cup\ \{ x \in \mathcal{S}_i : \rho^{\mathrm{res}}_i(x) = \max_{x' \in \mathcal{S}_i} \rho^{\mathrm{res}}_i(x') \}
```

The second set keeps the peak of the image, so no support becomes empty. The footprint keeps its values at the pixels
of $\mathcal{S}_i \cap \mathcal{S}_i'$, and it is 0 at the new pixels. The next spatial update computes the values of
the new pixels.

The mask expansion thus needs $\rho^{\mathrm{res}}_i$ at the pixels of $\operatorname{dil}(\mathcal{S}_i)$. For the 319
signals at the end of the pass, these are 221,282 values, and 158,314 of them are off the supports.

### 8.5 Two Products With V Instead of Four to Six

The mean of $\tilde{c}_i$ is 0, so the means $\bar{y}_x$ and $\bar{y}^{\mathrm{res}}_{xi}$ have no effect on the
numerators of the images:

```math
\langle y_x - \bar{y}_x \mathbf{1},\ \tilde{c}_i \rangle = \mathbf{U}[x, :]\, \mathbf{V} \tilde{c}_i,
\qquad
\langle y^{\mathrm{res}}_{xi} - \bar{y}^{\mathrm{res}}_{xi} \mathbf{1},\ \tilde{c}_i \rangle
= \mathbf{U}[x, :]\, (\mathbf{V} - q_0 q_1)\, \tilde{c}_i - \sum_{j \ne i} a_{xj}\, (c_j \cdot \tilde{c}_i)
```

For all signals, both numerators thus need the $r \times k$ matrix $\mathbf{V}\tilde{\mathbf{C}}^\mathsf{T}$: 79.8 GFLOP
for the recording. The term of the background is $q_0 (q_1 \tilde{\mathbf{C}}^\mathsf{T})$, which needs no product
with $\mathbf{V}$.

The denominator of $\rho_i(x)$ needs $\lVert y_x - \bar{y}_x \mathbf{1} \rVert^2 = \lVert y_x \rVert^2 - T \bar{y}_x^2$.
For a pixel $x$ of a cell $\mathcal{C}$, a quadratic form with a small matrix of the cell gives $\lVert y_x \rVert^2$:

```math
\lVert y_x \rVert^2 = \mathbf{U}[x, \mathcal{L}_\mathcal{C}]\;
(\mathbf{V}\mathbf{V}^\mathsf{T})[\mathcal{L}_\mathcal{C}, \mathcal{L}_\mathcal{C}]\;
\mathbf{U}[x, \mathcal{L}_\mathcal{C}]^\mathsf{T}
```

fastophys computes the matrices $(\mathbf{V}\mathbf{V}^\mathsf{T})[\mathcal{L}_\mathcal{C}, \mathcal{L}_\mathcal{C}]$
once for the recording, 29.9 GFLOP. For the same norms, masknmf computes $\mathbf{U}\mathbf{V}$ at the start of each
pass (`signal_demixer.py:2896`), 256.1 GFLOP.

The denominator of $\rho^{\mathrm{res}}_i$ starts from the norm of the trace of each pixel in
$\mathbf{U}(\mathbf{V} - q_0 q_1)$. It then adds the terms of the signals $j$ with $x \in \mathcal{S}_j$. For this norm,
the matrix of the cell comes from this expansion:

```math
(\mathbf{V} - q_0 q_1)(\mathbf{V} - q_0 q_1)^\mathsf{T} = \mathbf{V}\mathbf{V}^\mathsf{T}
+ q_0 (q_1 q_1^\mathsf{T})\, q_0^\mathsf{T}
- q_0 (\mathbf{V} q_1^\mathsf{T})^\mathsf{T} - (\mathbf{V} q_1^\mathsf{T})\, q_0^\mathsf{T}
```

In each update, `set_uv_norms` adds the terms of the background to the matrices of the cells. Of these terms, only
$\mathbf{V} q_1^\mathsf{T}$ needs a product with $\mathbf{V}$, 58.0 GFLOP. masknmf computes
$\mathbf{V} q_1^\mathsf{T}$ each time that it computes the residual correlation images. Table 7 lists the products
with $\mathbf{V}$ of one update, with the 319 signals of the end of the pass and no merges.

**Table 7** The products with $\mathbf{V}$ of one update of the supports, for the recording

| Step | masknmf | GFLOP | fastophys |
|---|---|---|---|
| The standard correlation images of the merge test | `demixing_arrays/standard_correlation_images.py:163` | 79.8 | $\mathbf{V}\tilde{\mathbf{C}}^\mathsf{T}$, 79.8 GFLOP |
| The residual correlation images | `signal_demixer.py:412` | 79.8 | the columns of the merged signals |
| The norms of the residual at the pixels | `signal_demixer.py:352` | 58.0 | $\mathbf{V} q_1^\mathsf{T}$, 58.0 GFLOP |
| The residual correlation images again, after a deletion | `signal_demixer.py:412` | 79.8 | none |
| The norms of the residual again, after a deletion | `signal_demixer.py:352` | 58.0 | none |
| The mask expansion | `signal_demixer.py:2162` | 79.8 | none |
| Total | | 297.4 to 435.2 | 137.8 |

Table 7 shows that fastophys computes $\mathbf{V}\tilde{\mathbf{C}}^\mathsf{T}$ once in each update, with `gemm_nt`.
After a merge, `gemm_nt` computes only the columns of the merged signals, 0.25 GFLOP for each. After a deletion, it
computes no column. The residual correlation images and the mask expansion use the same columns.

### 8.6 One Bit Instead of a Float

The merge test needs only the sets $\mathcal{M}_i$ and the sizes of their intersections. masknmf computes the images of
300 signals at a time as a dense array of 314.6 MB (`demixing_arrays/standard_correlation_images.py:189`). Then it
compares this array with 0.6, which writes a boolean array of 78.6 MB (`signal_demixer.py:832`).

fastophys stores each set $\mathcal{M}_i$ as a bit mask, with one bit for each pixel. The bit of pixel $x$ is 1 if
$x \in \mathcal{M}_i$. For the 319 signals of the recording, the bit masks take 10.5 MB.

The row of signal $i$ in the buffer `bits` holds 8 words of 32 bits for each cell, with the cells in row-major order.
For the pixel $x = 512\,(m_0 + \mu) + n_0 + \nu$ of $\mathcal{C}_{m_0 n_0}$, the bit and the word in this row are:

```math
\text{bit } (16\mu + \nu) \bmod 32 \ \text{ of word } \ 8\,(32\, m_0/16 + n_0/16) + \lfloor \mu/2 \rfloor
```

Tile row $16\mu + \nu$ thus gives the bit, and each word holds 2 frame rows of the cell. Figure 26 shows the words of a
signal and the bits of $\mathcal{C}_{0,16}$, cell 1, in its words 8 to 15.

![The words of bits of a signal](figures/bitmask_layout_sets.svg)

**Figure 26** The words of bits of a signal: 8 words for each cell, and 2 frame rows of the cell in each word. The cell
at the bottom is $\mathcal{C}_{0,16}$.

`standard_image_bitmasks` computes the bits. One workgroup computes the images of a set $\mathcal{J}$ of 64 signals at
the 256 pixels of a cell $\mathcal{C}$. Signal $i$ has column $i$ of $\mathbf{V}\tilde{\mathbf{C}}^\mathsf{T}$, so
$\mathcal{J}$ is also a set of 64 columns. The numerators of the images are the product of the tile with these columns:

```math
\big(\mathbf{U}\mathbf{V}\tilde{\mathbf{C}}^\mathsf{T}\big)[\mathcal{C}, \mathcal{J}]
= \mathbf{U}_\mathcal{C}\, \big(\mathbf{V}\tilde{\mathbf{C}}^\mathsf{T}\big)[\mathcal{L}_\mathcal{C}, \mathcal{J}]
```

The workgroup copies $(\mathbf{V}\tilde{\mathbf{C}}^\mathsf{T})[\mathcal{L}_\mathcal{C}, \mathcal{J}]$ into workgroup
memory once. Each of its 256 invocations computes 16 of the 64 signals at 4 horizontally adjacent pixels: 64 values in
registers. Figure 27 shows what invocation 65 reads.

![w_tile in workgroup memory and the tile columns that invocation 65 reads](figures/bitmask_reads_sets.svg)

**Figure 27** $(\mathbf{V}\tilde{\mathbf{C}}^\mathsf{T})[\mathcal{L}_\mathcal{C}, \mathcal{J}]$ in workgroup memory
(`w_tile`), and the tile columns of $\mathbf{U}_\mathcal{C}$ that invocation 65 of `standard_image_bitmasks` reads, for
$\mathcal{J} = \{0, \ldots, 63\}$.

Each workgroup then runs three steps:

1. Each invocation computes the images from its 64 numerators and compares them with 0.6.
2. It sets the bits in workgroup memory with `atomicOr`.
3. The workgroup writes 8 words for each of its signals.

`bitmask_overlaps` counts $\lvert \mathcal{M}_i \cap \mathcal{M}_j \rvert$ for all merge candidates $i < j$. It also
counts $\lvert \mathcal{M}_i \rvert$ for each signal $i$ of these merge candidates. A count is the number of 1 bits in
the AND of two masks, from `countOneBits`.

### 8.7 The Kernels of an Update

`Demixer._update_supports` (`_demixer.py`) runs the steps with `CorrelationImages` (`_correlation.py`) and
`SignalMerger` (`_merge.py`). The main kernels compute these values:

- `standardize`: $\tilde{c}_i$, $\bar{c}_i$ and $\max_t \lvert c_i(t) \rvert$
- `gemm_nt`: $\mathbf{V}\tilde{\mathbf{C}}^\mathsf{T}$, $\mathbf{V} q_1^\mathsf{T}$ and the small products with $q_0$
  and $q_1$
- `cell_gram` and `cell_quadratic_form`: the norms of the traces of the pixels in $\mathbf{U}(\mathbf{V} - q_0 q_1)$
- `standard_image_bitmasks` and `bitmask_overlaps`: the bit masks of the sets $\mathcal{M}_i$ and the sizes of their
  intersections
- `rank_1_nmf_fit`: $a_\mathcal{K}$ and $c_\mathcal{K}$ of each merged signal, in one workgroup
- `trace_products`: $c_j \cdot \tilde{c}_i$ for the signals $j$ with an entry in $\operatorname{dil}(\mathcal{S}_i)$
- `residual_pixels` and `residual_support_values`: $\rho^{\mathrm{res}}_i$ on $\mathcal{S}_i$, its largest value and
  $\beta_i$
- `residual_image_values`: $\rho^{\mathrm{res}}_i$ on $\operatorname{dil}(\mathcal{S}_i)$
- `scatter`: the values of the footprints on the new supports

Figure 28 shows the methods of an update and their kernels.

![The methods of an update of the supports and their kernels](figures/support_update_flow_sets.svg)

**Figure 28** The methods of an update of the supports and their kernels.

---

## 9. Step 6: The End of a Pass

After iteration 40, the pass runs the end of masknmf's loop:

1. It deletes the small detached islands of each footprint: masknmf's `despeckle`, with islands of at most 3 pixels.
2. It updates the background and the traces once more. This temporal update does not clip the traces at 0.
3. It moves the part of the background that a graph Laplacian $\mathbf{L}$ assigns to the signals into their traces.
   It also subtracts this part from the background term.

Step 3 changes the traces as follows:

```math
\mathbf{C} \leftarrow \mathbf{C}
+ (\mathbf{A}^\mathsf{T} \mathbf{L} \mathbf{A})^{-1} \mathbf{A}^\mathsf{T} \mathbf{L}\, \mathbf{U} q_0 q_1
```

In the graph of $\mathbf{L}$, the edges connect each pixel $x$ with at most 8 other pixels:

```math
\{ x' \ne x : m(x') - m(x) \in \{-5, 0, 5\},\ n(x') - n(x) \in \{-5, 0, 5\} \}
```

Then the pass computes its outputs:

1. The residual correlation images $\rho^{\mathrm{res}}_i$ on the supports, with the kernels of Section 8.
2. The background images: for each pixel $x$, the mean $\bar{g}_x$ of the background trace $g_x$ (Section 8.1), and the
   norm $\lVert g_x - \bar{g}_x \mathbf{1} \rVert$.
3. The local correlation image of the residual $y_x - g_x - \sum_j a_{xj} c_j$ minus its trend, with the kernels of
   Section 4.

For the background images, masknmf multiplies $\mathbf{U}$ by the $r \times T$ matrix $q_0 q_1$ at all pixels
(`signal_demixer.py:3725` and `556`). This takes 58.0 GFLOP for $q_0 q_1$ and 256.1 GFLOP for the product with
$\mathbf{U}$. fastophys needs only small matrices, because the row $\mathbf{U}[x, :]$ is 0 outside the columns
$\mathcal{L}_\mathcal{C}$ of the cell $\mathcal{C}$ of $x$. For a pixel $x \in \mathcal{C}$:

```math
\lVert g_x \rVert^2 = \mathbf{U}[x, \mathcal{L}_\mathcal{C}]\;
\big(q_0 (q_1 q_1^\mathsf{T})\, q_0^\mathsf{T}\big)[\mathcal{L}_\mathcal{C}, \mathcal{L}_\mathcal{C}]\;
\mathbf{U}[x, \mathcal{L}_\mathcal{C}]^\mathsf{T}
```

`gemm_nt` computes $q_1 q_1^\mathsf{T}$ and $q_0 (q_1 q_1^\mathsf{T})$. `cell_gram` computes the
$r_\mathcal{C} \times r_\mathcal{C}$ matrix of each cell, and `cell_quadratic_form` computes $\lVert g_x \rVert^2$ and
$\bar{g}_x$ for each pixel. For the recording, these kernels compute 4.7 GFLOP.

For the local correlation image, `subtract_ring` computes $\mathbf{V} - q_0 q_1$ once: 500.2 MB and 58.0 GFLOP.
`residual_traces` then reads this matrix in place of $\mathbf{V}$. masknmf subtracts the background in each square of
Section 4.4 as $(\mathbf{U} q_0)\, q_1$ (`signal_demixer.py:986`). Its 49 squares overlap by one frame row or frame
column, so they hold 268,324 pixels in total. Thus its products with $q_1$ compute 1,468.6 GFLOP.

---

## 10. The Products With V in a Pass

Table 8 adds the products with $\mathbf{V}$ of one pass for the recording. It counts the 319 signals of the end of the
pass in every iteration. It counts 40 spatial updates, 41 temporal updates and 41 updates of the background. It also
counts 11 estimates of the rank of the background and 10 updates of the supports. It does not count the products at the
start of the pass and the outputs at its end.

**Table 8** The products with $\mathbf{V}$ of one pass, in GFLOP

| Step | masknmf | fastophys |
|---|---|---|
| The spatial updates | 3,192 | 84 |
| The temporal updates | 41 | 207 |
| The updates of the background | 9,672 | 2,431 |
| The estimates of the rank of the background | 2,430 | 795 |
| The updates of the supports | 2,974 to 4,352 | 1,378 |
| Total | 18,309 to 19,687 | 4,895 |

Table 8 shows that the kernels compute about a quarter of masknmf's products with $\mathbf{V}$.

The waits of the CPU for the GPU differ too. In an iteration without an update of the supports, the CPU of fastophys
waits 5 times. It waits 3 times for the factorizations of the background. It waits twice for the sums of the footprints
and of the traces, to delete the signals whose sum is 0. An update that estimates the rank of the background adds 3
waits.

masknmf's CPU waits 5 times for each group in the spatial update and once for each group in the temporal update. For
the four groups of the recording, these are 24 waits in each iteration.

---

## 11. Remaining Work

This document gives no times of the demixing of this recording. The kernels changed after the last measurements, so
their times on this recording need new measurements.

The update of the background computes 3.2 of the 4.9 TFLOP of Table 8, all in the product $\mathbf{V} N^\mathsf{T}$.

`temporal_hals_partials` computes 5 times the products that the update uses. Each signal of a work item multiplies all
columns of the work item, and each invocation multiplies all 16 weights of a slab.

The kernels still write these intermediate results to memory, and later kernels read them from memory:

- the values $\Delta_i[\mathcal{L}_i]$ of the spatial update and the partial rows of the temporal update, in each
  iteration
- $\mathbf{V}\tilde{\mathbf{C}}^\mathsf{T}$, an $r \times k$ matrix of 13.5 MB, in each update of the supports
- $\mathbf{V} - q_0 q_1$, 500.2 MB, and the residual traces of a band, 386.5 MB, for the local correlation image
