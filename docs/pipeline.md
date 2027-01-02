# How the WGSL masknmf pipeline runs

This document explains how the code in `python/w_fastophys/` and `kernels/` runs masknmf on the GPU with WebGPU. masknmf
processes a calcium imaging movie in four steps: motion correction, compression, initialization and demixing. Its
one-photon pipeline combines these steps (Section 7). For each step, this document presents the math, the WGSL kernels
that perform it, and the Python classes that run these kernels. It names each Python module by its path in
`python/w_fastophys/`, for example `core/_gpu.py`.

The first two parts present the concepts that the rest of the document relies on.
[Compute Shaders](#compute-shaders) explains how a kernel is executed by invocations organized into workgroups, and
[Matrices](#matrices) explains how this document denotes matrices and how they're stored in buffers. Section 1 presents
the Python code that runs the kernels, and the kernels that multiply matrices. Figure 1 shows the steps of the pipeline,
the buffers that connect them, and the sections that describe them.

![The steps of the pipeline](figures/pipeline_overview.svg)

**Figure 1** The steps of the pipeline.

1. [Running Kernels](#1-running-kernels)
2. [Data on the GPU](#2-data-on-the-gpu)
3. [Motion Correction](#3-motion-correction)
4. [Compression](#4-compression)
5. [Initialization](#5-initialization)
6. [Demixing](#6-demixing)
7. [The 1p Pipeline](#7-the-1p-pipeline)
8. [Viewers and Scripts](#8-viewers-and-scripts)
9. [Kernel Index](#9-kernel-index)
10. [Kernel Tests](#10-kernel-tests)

## Compute Shaders

Every kernel in this project is a compute shader: a program written in the WebGPU Shading Language (WGSL) that reads
data from buffers, computes, and writes its results to buffers. Compute shaders are executed by invocations organized
into workgroups, and how a kernel divides its processing among invocations and workgroups is the main subject of this
document. This part explains invocations and workgroups, the memory they can access, and the built-in variables that
identify them.

### Workgroups and Invocations

To understand how compute shaders execute, you need to be familiar with two terms:

- an invocation is a single execution of a compute shader
- a workgroup is a collection of invocations

The Python code sets the number of workgroups, and the compute shader sets the number of invocations in each workgroup.
If there are 40 workgroups and each workgroup contains 256 invocations, the compute shader executes 10,240 times.

Workgroups are important for two reasons: memory and synchronization. Every invocation can read and write the storage
buffers, which are stored in the memory of the GPU. In addition, the invocations of a workgroup can access the workgroup
memory of that workgroup. Workgroup memory is much smaller than the memory of the GPU, but invocations can access it
much faster, so it's a good place to store data that several invocations of a workgroup need. Figure 2 shows what this
looks like.

![Invocations and workgroups](figures/workgroups_and_invocations.svg)

**Figure 2** Invocations and workgroups.

When an invocation starts, it uses its IDs ([Built-in Variables](#built-in-variables)) to find the data it needs in the
storage buffers. Then it works with the other invocations of its workgroup to process the data, through workgroup
memory. Once the processing is finished, the invocation writes its portion of the result to a storage buffer.

In this document, memory without an adjective is the memory of the GPU, which holds the storage buffers.

### Dispatching Workgroups

The Python code runs a kernel by recording a dispatch: one execution of the kernel by a grid of workgroups. The method
`encode(encoder, nx, ny, nz)` of the class `ComputeShader` (Section 1.1) records a dispatch into a command encoder by
calling wgpu's `dispatch_workgroups(nx, ny, nz)`. The three arguments specify how many workgroups the grid has in each
dimension, and `ny` and `nz` are 1 by default. For example, the following code records a dispatch of a 4-by-3 grid of
workgroups:

```python
shader.encode(encoder, 4, 3)
```

A grid can't have more than 65,535 workgroups in any dimension. Many kernels in this project create one workgroup for
each row of a matrix, and a matrix can have more rows than that. For these kernels, the Python code calls the function
`dispatch_grid(n)`, which returns a grid of n workgroups with at most 65,535 workgroups in the x dimension and as many
as needed in the y dimension. The kernel computes the index of its workgroup from its built-in variables. For example,
`row_sums.wgsl` computes the index `i` of its workgroup as `wid.y * nwg.x + wid.x`, and returns immediately if `i` is
`n_rows` or greater.

WebGPU makes no guarantees regarding when one workgroup executes relative to another, and the invocations of different
workgroups can't wait for each other. But each dispatch sees everything that the dispatches recorded before it wrote to
the storage buffers. For this reason, when a step of a computation needs the results of all the workgroups of the step
before it, the two steps are recorded as separate dispatches.

### An Example Kernel

The kernel `x_sub_y.wgsl` shows how a compute shader accesses storage buffers and built-in variables. It computes
`out[i] = x[i] - y[i * y_stride]` for `i` from 0 to n − 1, and each invocation computes one element of `out`. Its code
is given as follows:

```wgsl
@group(0) @binding(0)
var<storage, read> x: array<f32>;
@group(0) @binding(1)
var<storage, read> y: array<f32>;
@group(0) @binding(2)
var<storage, read_write> out: array<f32>;
// x: n, y: y_stride; uniforms, since they change with the signals
@group(0) @binding(3)
var<uniform> sizes: vec4<u32>;

const wg_size: u32 = 256u;

@compute @workgroup_size(wg_size)
fn x_sub_y(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) nwg: vec3u) {
    let i = gid.y * nwg.x * wg_size + gid.x;
    if (i >= sizes.x) {
        return;
    }
    out[i] = x[i] - y[i * sizes.y];
}
```

As shown, the kernel accesses three storage buffers: `x`, `y` and `out`. Because the declaration of `out` contains the
keyword `read_write`, the kernel can write to `out`, and it can only read `x` and `y`. The uniform buffer `sizes` holds
n and `y_stride`. A uniform buffer is a small buffer of parameters, and the Python code writes it with the method
`set_uniform` of `ComputeShader`.

A kernel binds at most 16 storage buffers, the number that Chrome gives (`maxStorageBuffersPerShaderStage`). Firefox
and wgpu-native give more, but the browser version runs the same kernels in Chrome. For this reason,
`spatial_hals.wgsl`, `temporal_hals_projection.wgsl`, `residual_pixels.wgsl` and `residual_image_values.wgsl` each have
two entry points, and the second one reads values that the first one writes (Sections 6.3 to 6.5).

The entry point, `x_sub_y`, is preceded by `@compute` and `@workgroup_size(wg_size)`, and `wg_size` is 256, so each
workgroup contains 256 invocations. The Python code dispatches `dispatch_grid(⌈n / 256⌉)` workgroups. As a result,
there is one invocation for each element of `out`, and the invocations whose index `i` is n or greater return without
writing. Each invocation computes `i` from the built-in variables `gid` and `nwg`, which the following discussion
explains.

### Built-in Variables

A compute shader accesses information about its invocation and its workgroup through built-in variables, which the
entry point declares as parameters with `@builtin`. Table 1 lists the built-in variables that the kernels of this
project use, and the names that the kernels give them.

**Table 1** Built-in variables in the kernels

| Built-in variable | Name in the kernels | Data type | Description |
|---|---|---|---|
| `workgroup_id` | `wid` | `vec3<u32>` | ID of the invocation's workgroup in the grid |
| `local_invocation_index` | `lid` | `u32` | Index of the invocation in its workgroup, from 0 |
| `global_invocation_id` | `gid` | `vec3<u32>` | ID of the invocation across all invocations |
| `num_workgroups` | `nwg` | `vec3<u32>` | Number of workgroups in each dimension of the grid |

In two kernels, `transpose.wgsl` and `spmv_csr_vector.wgsl`, `lid` is `local_invocation_id` instead: the
three-dimensional ID of the invocation in its workgroup. `spmv_csr_vector.wgsl` also names `workgroup_id` `wgid`.
`gemm_nn.wgsl` and `trace_statistics.wgsl` also use the built-in variables of subgroups ([Subgroups](#subgroups)).

An example will make these IDs clear. Suppose the Python code dispatches 2 workgroups of a kernel whose workgroups
contain 4 invocations. Then `wid.x` runs from 0 to 1, `lid` runs from 0 to 3, and `gid.x` runs from 0 to 7. Two
invocations in different workgroups can have the same `lid`, but no two invocations have the same `gid`. If each
invocation writes the element of `out` given by its `gid.x`, as `x_sub_y` does, the invocations write the elements
shown in Figure 3.

![The IDs of the invocations of two workgroups](figures/invocation_ids.svg)

**Figure 3** The IDs of the invocations of two workgroups.

In general, `gid` is `wid` multiplied by the size of a workgroup, plus the ID of the invocation in its workgroup, in
each dimension. In `x_sub_y`, a workgroup has 256 invocations, so `gid.x` is `256 * wid.x + lid`, and
`gid.y * nwg.x * wg_size + gid.x` numbers the invocations of all the workgroups of a grid from `dispatch_grid` one after
another.

In this document, "workgroup (1, 0)" is the workgroup whose `wid.x` is 1 and whose `wid.y` is 0, and "invocation 33" is
the invocation whose `lid` is 33 in its workgroup. The text of a kernel can also name workgroups with letters that say
what they count. For example, workgroup (x, c) of `cell_spmm` in Section 2.4 is the workgroup whose `wid.x` is x and
whose `wid.y` is c, where c is a cell. The text of each kernel defines its letters, and they hold only for that kernel.

### Workgroup Size and Overridden Variables

The values inside the parentheses of `@workgroup_size` set the size of a workgroup. Most kernels in this project declare
the size as a constant named `wg_size`, which is usually 256. The size of a workgroup is limited. WebGPU's default limit
is 256 invocations, and on the Radeon 780M, a workgroup can contain up to 1,024 invocations. `select_adapter`
(Section 1.3) requests the limit of the device, because `trace_statistics.wgsl` uses 1,024 invocations in a workgroup.

A kernel can also declare overridden variables, whose values are set when the compute pipeline is created. For example,
`row_sums.wgsl` sums the elements of each row of a matrix from column `first` up to, but not including, column `last`.
It declares these columns and the number of vec4s in a row, `x_stride4`, as overridden variables:

```wgsl
override x_stride4: u32;
// columns of the sums, first <= last <= 4 x_stride4 and at most 4 wg_size^2 columns
override first: u32;
override last: u32;
```

Because these declarations start with `override`, the Python code sets their values with the method `set_constant` of
`ComputeShader`. A new value creates a new compute pipeline, so overridden variables hold values that rarely change,
such as sizes. Values that change often, such as the number of signals, are stored in uniform buffers. Ten kernels
declare `wg_size` as an overridden variable, so that the size of their workgroups is set when the compute pipeline is
created.

### Workgroup Memory and Barriers

A kernel declares workgroup memory with `var<workgroup>`. For example, `gemm_nt.wgsl` (Section 1.5) declares the
following variable, which holds 32 rows of 33 vectors of four floating-point values:

```wgsl
var<workgroup> a_tile: array<array<vec4<f32>, a_row>, BK>;
```

Every invocation of a workgroup can access the workgroup memory of its workgroup, but not the workgroup memory of other
workgroups. The Python code can't write workgroup memory, and the content of workgroup memory is lost when the workgroup
finishes, so a kernel writes its results to a storage buffer before it ends.

Workgroup memory is limited. On the Radeon 780M, a workgroup can have at most 65,536 bytes of workgroup memory.
wgpu-native doesn't check this limit, and a kernel that exceeded it hung the Radeon 780M. For this reason,
`ComputeShader` computes the size of the workgroup memory of a kernel from its `var<workgroup>` declarations, and raises
an error instead of creating a compute pipeline that exceeds the limit. Many GPUs give 32,768 bytes, and every kernel of
the 2p pipeline runs with that limit: `gemm_nt`, `block_svd` and `neighbor_correlations` then stage less data in
workgroup memory at once, with the same results (`get_fitting_constant`, Section 1.3).

Normally, there's no way to know when one invocation executes relative to another. WGSL's `workgroupBarrier` makes it
possible to synchronize the invocations of a workgroup. When an invocation reaches `workgroupBarrier`, it halts until
every invocation of its workgroup has reached it. After the barrier, the invocation can read what the other invocations
wrote to workgroup memory before the barrier. Many kernels perform three steps: each invocation writes a value to
workgroup memory, the invocations call `workgroupBarrier`, and each invocation reads values that other invocations
wrote. WGSL also provides `storageBarrier` for storage buffers, but no kernel in this project uses it.

### Subgroups

The GPU executes the invocations of a workgroup in groups called subgroups, and the invocations of a subgroup execute
the same instruction at the same time. On the Radeon 780M, a subgroup contains 64 invocations, and on the RTX A1000, it
contains 32. WGSL's subgroup functions, such as `subgroupAdd`, make it possible for the invocations of a subgroup to
combine their values without workgroup memory or barriers. Subgroups are an optional feature of WebGPU, and two kernels
rely on them: `trace_statistics.wgsl` calls `subgroupAdd`, and `gemm_nn.wgsl` assigns 8 rows of its output to each
subgroup (Section 1.5). `get_subgroup_size` (Section 1.3) returns the size of the subgroups of the device.

## Matrices

Most of the data of this pipeline is stored in matrices, and most of its kernels operate on matrices. This part
presents the notation for matrices, shows how a matrix is stored in a buffer, and lists the matrices of masknmf.

### Overview of Matrices

A matrix is a grid of numbers. Figure 4 depicts a typical matrix and the notation used for its rows and columns.

![Notation for matrix rows and columns](figures/matrix_notation.svg)

**Figure 4** Notation for matrix rows and columns.

If a matrix has m rows and n columns, it's referred to as an m-by-n matrix. The numbers that make up a matrix are called
elements, and each element is identified by its row and its column. In this document, as in the code, the rows and the
columns are numbered from 0. The element $x_{12}$ of the matrix $X$ in Figure 4 belongs to row 1 and column 2, and this
document calls it element (1, 2) of $X$. In this part, $X$ and $A$ are example matrices, written in italics. The
matrices of masknmf, such as the bold $\mathbf{A}$, are listed in [The Matrices of masknmf](#the-matrices-of-masknmf).

The transpose of a matrix $X$, denoted $X^\mathsf{T}$, is obtained by reflecting each element across the diagonal, so
that element (i, j) of $X$ becomes element (j, i) of $X^\mathsf{T}$. After a transpose, rows become columns and columns
become rows. Figure 5 shows this for the matrix of Figure 4: column 2 of $X$ becomes row 2 of $X^\mathsf{T}$.

![Matrix transposition](figures/matrix_transpose.svg)

**Figure 5** Matrix transposition.

Two matrices can be multiplied if the number of columns of the first matrix equals the number of rows of the second.
Each element of the product is the dot product of a row of the first matrix and a column of the second: element (i, j)
of the product is the dot product of row i of the first matrix and column j of the second. Figure 6 shows this for a
4-by-3 matrix $A$ and the 3-by-4 matrix $X$. Element (1, 2) of their product is
$a_{10} x_{02} + a_{11} x_{12} + a_{12} x_{22}$.

![Matrix multiplication](figures/matrix_product.svg)

**Figure 6** Matrix multiplication.

The product has the rows of the first matrix and the columns of the second, so $AX$ is a 4-by-4 matrix.

### Storing a Matrix in a Buffer

A buffer is a one-dimensional array, so a matrix must be flattened before it can be stored in a buffer. The dense
matrices of this project, such as $\mathbf{V}$ and $\mathbf{C}$ ([The Matrices of masknmf](#the-matrices-of-masknmf)),
are stored row by row: the elements of row 0 come first, followed by the elements of row 1, and so on. Section 2
explains how the movie and the sparse matrices $\mathbf{U}$ and $\mathbf{A}$ are stored.

Many kernels declare their storage buffers as arrays of `vec4<f32>`, vectors of four floating-point values, so that one
read loads four consecutive elements of a row. For this reason, the number of values in each row of a buffer is a
multiple of 4. A matrix with one column for each frame of the movie has `n_frames_padded` values in each row of its
buffer: the number of frames rounded up to a multiple of 4. Figure 7 shows how a 2-by-6 matrix $\mathbf{V}$, the
compression of a movie of 6 frames, is stored.

![A 2-by-6 matrix stored row by row](figures/buffer_layout.svg)

**Figure 7** A 2-by-6 matrix stored row by row, with each row padded to 8 values.

As shown, element (i, j) of $\mathbf{V}$ is at index 8i + j of the buffer, and the last two values of each row are
zeros. In general, element (i, j) of a matrix whose rows have `n_frames_padded` values is at index
i × `n_frames_padded` + j, which is component j % 4 of vec4 (i × `n_frames_padded` + j) / 4.

### The Matrices of masknmf

masknmf treats a movie as a matrix. The pixels of a frame are numbered row by row: pixel 0 is the first pixel of the
top row of the image, and the pixels of each row of the image follow those of the row above it. The movie is a
$p$-by-$T$ matrix $\mathbf{Y}$, where $p$ is the number of pixels in a frame and $T$ is the number of frames. Column
$t$ of $\mathbf{Y}$ holds the $p$ pixels of frame $t$, and row $x$ holds pixel $x$ in all $T$ frames. Figure 8 shows
this for a movie of 4 frames of 2-by-3 pixels.

![The movie as a matrix](figures/movie_matrix.svg)

**Figure 8** A movie of 4 frames of 6 pixels as a 6-by-4 matrix.

The following list presents the symbols and the matrices that this document uses throughout. In it, $x$ denotes a
pixel, $t$ a frame, and $i$ and $j$ signals.

- $p$—the number of pixels in a frame
- $T$—the number of frames
- $\mathbf{Y}$—the motion corrected movie, a $p$-by-$T$ matrix. Its element ($x$, $t$), $y_x(t)$, is the value of
  pixel $x$ in frame $t$.
- $\mathbf{U}$, $\mathbf{V}$, $r$—the compression $\mathbf{U}\mathbf{V}$ of the normalized movie. $\mathbf{U}$ is a
  sparse $p$-by-$r$ matrix, $\mathbf{V}$ is an $r$-by-$T$ matrix, and $r$ is the rank of the compression. $u_x$ is row
  $x$ of $\mathbf{U}$, and $l$ denotes a column of $\mathbf{U}$, which is also a row of $\mathbf{V}$.
- $\mathbf{A}$, $k$—the spatial footprints of the $k$ signals, a $p$-by-$k$ matrix. Column $i$ of $\mathbf{A}$, $a_i$,
  is the footprint of signal $i$, and $a_{xi}$ is its value at pixel $x$.
- $\mathbf{C}$—the temporal traces of the signals, a $k$-by-$T$ matrix. Row $i$ of $\mathbf{C}$, $c_i$, is the trace of
  signal $i$, and $c_i(t)$ is its value in frame $t$.
- $b$—the static baseline, one value $b_x$ for each pixel $x$. masknmf's demixing loop sets it to 0.
- $q_0$, $q_1$, $r_q$—masknmf's factorized ring term. The background movie is $\mathbf{U} q_0 q_1$, where $q_0$ is an
  $r$-by-$r_q$ matrix, $q_1$ is an $r_q$-by-$T$ matrix, and $r_q$ is the rank of the background.
- $\eta$—masknmf's robust noise term, one value for all pixels
- $\mathbf{1}$—a vector of ones

A bar over a trace denotes its mean over the frames, for example $\bar{c}_i$. Bold capital letters are the movie and
the matrices of the compression and the demixing. Every other symbol is defined where it's used and holds only in that
section. The same letter can mean different things in different sections, such as $X$ in Sections 2.4, 4 and 6.2, and
each section defines it again.

---

## 1. Running Kernels

This section presents the Python code that runs the kernels: the class `ComputeShader` and what I added to it, the
helper functions, the base class `GPUComputation`, the classes that multiply matrices, the WGSL code that several
kernels include, the timing of compute passes, and the kernel config of the adapter.

### 1.1 The Starting Point

The project started from the code of my previous report. Its module `_spmv.py` contained the class `ComputeShader`,
which I adapted from pygfx, the function `create_storage_buffer`, the dataclass `MatrixCSR` and the viewer `SpMVImage`.
Its kernels were `spmv_csr_scalar.wgsl`, `spmv_csr_vector.wgsl`, `matvec.wgsl` and `matvec_coalesced.wgsl`. Now
`ComputeShader` is in `core/_shader.py`, `create_storage_buffer` in `core/_gpu.py`, and `MatrixCSR` and `SpMVImage` in
`core/_spmv.py`.

A `ComputeShader` holds one entry point of a WGSL module, the values of its overridden variables, and the buffers and
textures that it accesses. Table 2 lists the methods that it had at the start of the project.

**Table 2** Methods of `ComputeShader` at the start of the project

| Method | Description |
|---|---|
| `set_constant(name, value)` | Sets the value of an overridden variable |
| `set_resource(index, resource)` | Binds a buffer or a texture to `@binding(index)` |
| `set_uniform(index, data)` | Writes a small uniform buffer for `@binding(index)` with `queue.write_buffer` |
| `dispatch(nx, ny, nz)` | Runs the kernel on an nx-by-ny-by-nz grid of workgroups |

`dispatch` creates the shader module, the compute pipeline and the bind group if they don't exist yet. Then it records
one compute pass into a new command encoder, and submits the command encoder to the queue of the device. A compute pass
is a sequence of compute commands in a command encoder: `begin_compute_pass` opens it, `set_pipeline` and
`set_bind_group` set the compute pipeline and the bind group, `dispatch_workgroups` dispatches the workgroups, and `end`
closes it. The compute pipeline is created again only when the value of an overridden variable changes, and the bind
group only when a resource changes. The following code shows how a `ComputeShader` is used:

```python
shader = ComputeShader(wgsl, entry_point="spmv_csr", report_time=True)
shader.set_constant("wg_size", 32)               # a new pipeline when the value changes
shader.set_resource(0, indptr)                   # a new bind group when the resource changes
shader.set_uniform(4, np.array([t], np.uint32))  # written with queue.write_buffer
ms = shader.dispatch(nx, ny)                     # waits for the GPU because of report_time
```

As shown, with `report_time=True`, `dispatch` waits for the GPU and returns the elapsed time in milliseconds.

`SpMVImage` computes the frame $\mathbf{A}\mathbf{C}_{:,t}$ with one of the CSR kernels. It writes the frame into the
texture of a fastplotlib `TextureArray` created with `cpu_buffer=False` and `STORAGE_BINDING` usage, and an
`ImageGraphic` renders this texture, so the frame never leaves the GPU. All viewers of this project work this way
(Section 8).

### 1.2 What I Added to `ComputeShader`

I added three things to `ComputeShader` during the project: the method `encode`, uniform buffers with one row for each
dispatch, and a check of the size of the workgroup memory.

`encode(encoder, nx, ny, nz, uniform_entry=0)` records the dispatch as one compute pass into a command encoder that the
caller creates, and `dispatch` now calls `encode` and submits. With `encode`, a whole HALS iteration, a stage of the
compression or the correction of a chunk of frames of the movie (Section 3.6) is recorded into one command encoder and
submitted once. Figure 9 shows the objects that a `ComputeShader` creates and the compute pass that `encode` records.

![The objects of a ComputeShader](figures/compute_shader_objects.svg)

**Figure 9** The objects of a `ComputeShader` and the compute pass that `encode` records.

As shown, the WGSL code becomes a shader module, and the shader module and the values of the overridden variables
become a compute pipeline. The storage and uniform buffers become bind groups, which tell the compute pipeline which
buffer each `@binding` of the kernel accesses. The compute pass sets the compute pipeline and a bind group and
dispatches the workgroups, and the GPU executes it when the command encoder is submitted to the queue.

`set_uniform` also accepts a 2D array, with one row of parameters for each dispatch. HALS needs this because masknmf
updates the signals in groups. Signals whose footprints don't overlap can be updated at the same time, so masknmf colors
the graph of overlapping signals and updates the signals of one color at a time, each group from the values that the
groups before it wrote. masknmf calls these groups blocks, but the code calls them groups, because blocks are the
32-by-32 pixel blocks of $\mathbf{U}$ (Section 2.2). `HALS.temporal_update` records one dispatch of `temporal_hals.wgsl`
for each group, and each dispatch needs its own parameters: where the group starts in the list of signals and how many
signals it has. The local correlation image likewise records one dispatch for each band of 16 rows of pixels, and each
dispatch needs the index of its band.

All these dispatches are recorded into one command encoder and run in one submission, so a uniform buffer can't be
rewritten between them: `queue.write_buffer` takes effect before the submission starts, and every dispatch would read
the last value written. For this reason, `set_uniform` writes all rows into one buffer, each at an offset that is a
multiple of `min-uniform-buffer-offset-alignment`, 32 bytes on the Radeon 780M, and creates one bind group for each row.
`encode(encoder, nx, ny, nz, uniform_entry=g)` sets the bind group of row g, so dispatch g reads its own row. Figure 10
shows this for the two groups of the example of Section 2.3: signals 0 and 2, then signal 1.

![A uniform buffer with one row for each dispatch](figures/uniform_rows.svg)

**Figure 10** A uniform buffer with one row for each dispatch.

As shown, each row of the uniform buffer `group` of `temporal_hals.wgsl` holds two values: `start`, the position of the
group's first signal in the list `group_signals`, and `count`, the number of signals of the group. `set_uniform` rounds
the size of a row up to a multiple of 16 bytes, so each row takes 16 bytes, and the next row starts at the next multiple
of 32 bytes. The dispatch of a group has `count` rows of workgroups, and workgroup (x, y) updates the signal
`group_signals[start + y]`.

Before it creates a compute pipeline, `ComputeShader` computes the size of the workgroup memory of the module with
`get_workgroup_storage_size`, from its `var<workgroup>` declarations and the values of the overridden variables. It
raises an error if the size exceeds `max-compute-workgroup-storage-size`
([Workgroup Memory and Barriers](#workgroup-memory-and-barriers)).

### 1.3 Helper Functions

`core/_gpu.py` holds the helper functions that all classes use. Table 3 lists them.

**Table 3** Helper functions in `core/_gpu.py`

| Function | Description |
|---|---|
| `create_empty_buffer(device, nbytes)` | Creates a zeroed storage buffer with `STORAGE`, `COPY_DST` and `COPY_SRC` usage. It's at least 16 bytes long, so that an empty array can still be bound. `create_buffer(device, data)` also writes `data` into it. |
| `check_buffer_size(buffer, nbytes)` | Returns the buffer if it holds `nbytes`. Otherwise it returns a new buffer: of `nbytes` if `buffer` is None, and of 1.5 times `nbytes` if it's too small, so that a buffer whose size changes often isn't created again every time. |
| `read_buffer(buffer, dtype, shape)` | Reads a buffer back into a numpy array. It waits for the GPU. |
| `load_shader(filename, entry_point=None, reductions=False, label=None, random=False)` | Creates a `ComputeShader` from a file in `kernels/`. With `reductions` or `random`, it prepends `reductions.wgsl` or `random.wgsl` (Section 1.6). |
| `set_constants_and_resources(shader, constants, resources)` | Sets overridden variables and resources together. Only the values that changed create the compute pipeline or the bind group again. |
| `get_fitting_constant(filename, constants, name, values)` | Returns the first of `values` for the overridden variable `name` of a kernel whose workgroup memory, with the other `constants`, fits the limit of the device. `gemm_nt`, `block_svd` and `neighbor_correlations` choose with it how much they stage in workgroup memory at once (`tile_k`, `pair_batch` and `chunk4`), which doesn't change their results. |
| `dispatch_grid(n)` | Returns a grid of n workgroups with at most 65,535 workgroups in the x dimension ([Dispatching Workgroups](#dispatching-workgroups)) |
| `round_up(n, m)`, `next_power_of_two(n)` | Index arithmetic for the structures that are built on the CPU |
| `get_subgroup_size()` | Runs a small kernel once and returns the size of the subgroups of compute shaders: 64 on the Radeon 780M, 32 on the RTX A1000, and None without the subgroups feature |

`select_adapter(adapter, tune=False)` in `core/_adapter.py` must be called before a fastplotlib `Figure` is created. It
selects the adapter for fastplotlib, and requests the limits of the adapter for the size of buffers, the number of
storage buffers per shader stage and the size of workgroups, because `trace_statistics.wgsl` uses up to 1,024
invocations in a workgroup. It also enables the subgroups feature when the adapter has it, which wgpu-native calls
`subgroup`, and the `timestamp-query` feature. Then it sets the kernel config of the adapter (Section 1.8).

`select_adapter` also registers `keep_driver_libraries` with `atexit`. At the exit of the process, the exit handler of
the NVIDIA driver's `libEGL_nvidia` unloads the libraries that the driver loaded, while a thread of the driver can still
run their code. With driver 575 on the RTX A1000, about two exits in three crashed with a segmentation fault.
`keep_driver_libraries` runs before the exit handlers of the C libraries, and marks every mapped NVIDIA library as never
unloaded (`RTLD_NODELETE`).

### 1.4 `GPUComputation`

`GPUComputation` in `core/_computation.py` is the base class of every class that runs several kernels:
`MotionCorrection`, `Compressor`, `CompressionFilters`, `SplineDetrender`, `FluctuatingBaseline`, `CorrelationImages`,
`SignalMerger`, `LocalCorrelationImage` and `Demixer`. It keeps the shaders, GEMMs and scratch buffers of a computation
by name, and creates each of them the first time it's used. Table 4 lists its methods.

**Table 4** Methods of `GPUComputation`

| Method | Description |
|---|---|
| `_shader(name, key=None, reductions=False, random=False, entry_point=None)` | Returns the `ComputeShader` of the kernel `name.wgsl` for `key`, with the entry point `name`, or `entry_point` for a file with two entry points. Two uses of one kernel with different values of its overridden variables get different keys, so that each keeps its own compute pipeline. |
| `_gemm(name, target_workgroups=512, n_splits=None, accumulate_splits=False)` | Returns the `GEMM` of `name` (Section 1.5) |
| `_gram(name, n_rows)` | Returns the `Gram` of `name` for `n_rows` rows, one for each number of rows, because the number of rows is an overridden variable of its kernel (Section 1.5) |
| `_buffer(name, nbytes)` | Returns the scratch buffer of `name`, made larger with `check_buffer_size` when needed |
| `_encode_x_sub_y`, `_encode_transpose`, `_encode_row_sums` | Record the small kernels that several steps use: `x_sub_y.wgsl`, `transpose.wgsl` and `row_sums.wgsl` |
| `_new_encoder()`, `_submit(encoder)` | Create a command encoder and submit it. `TimedFluctuatingBaseline` in `benchmark_background.py` overrides them to time each compute pass. |

Every computation is written in the same way. The following code shows the merge test of Section 6.5, shortened from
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

As shown, the computation records the dispatches of several kernels into one command encoder and submits it once.
`_submit` doesn't wait for the GPU, so the CPU goes on while the GPU executes the commands, and `read_buffer` waits for
the GPU when the CPU needs the results.

### 1.5 Matrix Multiplication

Many steps of this pipeline multiply matrices, such as the filtered compression, the ring model of the background, the
HALS updates, the correlation images and the detrending. Three classes in `core/_gemm.py` multiply matrices that are
stored row by row: `GEMM`, `GEMMNN` and `Gram`. Each class has two methods. `set_arguments` sets the buffers and the
sizes of a product, and `encode(encoder)` records the dispatches of the product into a command encoder. This section
explains `GEMM` and its kernel, `gemm_nt.wgsl`, and then presents `GEMMNN` and `Gram`.

#### What `gemm_nt` Computes

`GEMM` multiplies an $M$-by-$K$ matrix `a` by the transpose of an $N$-by-$K$ matrix `b`. That is, it computes the
$M$-by-$N$ matrix $\texttt{out} = \texttt{a}\,\texttt{b}^\mathsf{T}$. In this section, $M$, $N$ and $K$ are the sizes of
a product, the arguments `m`, `n` and `k` of `set_arguments`, and $K$ isn't the number of signals.

Row j of `b` is column j of $\texttt{b}^\mathsf{T}$, so element (i, j) of `out` is the dot product of row i of `a` and
row j of `b`. Figure 11 shows what this looks like for element (1, 2) of a product of 4-by-4 matrices.

![Matrix multiplication with gemm_nt](figures/gemm_nt_product.svg)

**Figure 11** Matrix multiplication with `gemm_nt`.

As a result, the kernel reads both `a` and `b` row by row, and the $K$ elements of each dot product are consecutive in
both buffers. The following code shows how the Python code uses `GEMM`:

```python
g = GEMM("w")                          # the label of the compute pipelines
g.set_arguments(a, b, out, m, n, k)    # n and k must be multiples of 4
g.encode(encoder)                      # records the dispatches of gemm_nt.wgsl
```

As shown, the constructor accepts a label, which identifies the compute pipelines of the `GEMM` in error messages and
in the timings of Section 1.7. `set_arguments` accepts the three buffers and the three sizes, and `encode` records the
dispatches. The constructor has three more arguments, `GEMM(label, target_workgroups=512, n_splits=None,
accumulate_splits=False)`, which [Splitting the Sums](#splitting-the-sums) explains.

#### The Buffers

`gemm_nt.wgsl` accesses the four storage buffers listed in Table 5. `GEMM` binds the buffer `out` of `set_arguments`
to the kernel's `out`, except when the kernel writes the partial products of several splits
([Splitting the Sums](#splitting-the-sums)). In that case, `GEMM` binds a buffer of partial products to the kernel's
`out`, and the buffer `out` of `set_arguments` to the kernel's `result`.

**Table 5** Storage buffers of `gemm_nt.wgsl`

| Buffer | Description |
|---|---|
| `a` | The $M$-by-$K$ matrix `a`, read as vec4s |
| `b` | The $N$-by-$K$ matrix `b`, read as vec4s |
| `out` | The $M$-by-$N$ product, or the partial products of the splits, one $M$-by-$N$ matrix after another |
| `result` | The sum of the partial products, written by the second entry point of the kernel, `gemm_nt_reduce` |

The kernel reads the sizes of the product from the uniform buffer `params`, whose fields are listed in Table 6.
`set_arguments` writes `params` with `set_uniform`. Because the sizes are in a uniform buffer and not in overridden
variables, one compute pipeline serves every product of a `GEMM`.

**Table 6** Fields of the uniform buffer `params`

| Field | Description |
|---|---|
| `M`, `N`, `K` | The sizes of the matrices. `N` and `K` are multiples of 4. |
| `lda`, `ldb`, `ldc` | The number of values in a row of `a`, `b` and `out`. `GEMM` sets them to `K`, `K` and `N`. |
| `k_per_split` | The number of columns of `a` and `b` in each split, a multiple of 32 |
| `n_splits` | The number of splits |
| `m_fastest` | 1 if `wid.x` selects the rows of the submatrix of a workgroup and `wid.y` its columns, 0 if it's the other way around |
| `first_split` | The split of the workgroups whose `wid.z` is 0 |

The kernel also declares the constants and the overridden variable listed in Table 7.

**Table 7** Constants and the overridden variable of `gemm_nt.wgsl`

| Variable | Value | Description |
|---|---|---|
| `BM`, `BN` | 128 | The number of rows and columns of `out` that a workgroup computes |
| `BK` | 32 | The number of columns of `a` and `b` in a chunk ([Workgroup Memory](#workgroup-memory)) |
| `TM`, `TN` | 8 | The number of rows and columns of `out` that an invocation computes |
| `wg_size` | 256 | The number of invocations in a workgroup |
| `accumulate` | false | Overridden variable. If it's true, every split after the first adds its partial product to `out`. |
| `tile_k` | 32 | Overridden variable. The number of columns of a chunk in workgroup memory at once: 32, or 16 or 8 on a device with less workgroup memory ([Workgroup Memory](#workgroup-memory)) |

#### Workgroups

`gemm_nt` divides `out` into submatrices of 128 rows and 128 columns, and each workgroup computes one submatrix. To
compute its submatrix, a workgroup needs 128 rows of `a` and 128 rows of `b`. Figure 12 shows this for an `out` of 384
rows and 640 columns, which has 3-by-5 submatrices and is computed by 15 workgroups.

![The submatrices of out and the workgroups that compute them](figures/gemm_nt_workgroups.svg)

**Figure 12** The submatrices of `out` and the workgroups that compute them.

`set_arguments` chooses the grid of workgroups. If `out` has more columns than rows, as in Figure 12, `wid.x` selects
the rows of a submatrix and `wid.y` its columns. Otherwise, it's the other way around. Either way, the workgroups with
consecutive `wid.x` and the same `wid.y` read the same rows of the larger of `a` and `b`. GPUs generally start the
workgroups of a grid in the order of `wid.x`, so these workgroups run at about the same time, and the rows that they
share can be read from memory once instead of once for each workgroup.

#### Invocations

Each workgroup contains 256 invocations, and each invocation computes 64 elements of the submatrix of its workgroup,
in 8 rows and 8 columns. These elements form four submatrices of 4 rows and 4 columns. With
$\texttt{tx} = \texttt{lid} \,\%\, 16$ and $\texttt{ty} = \texttt{lid} / 16$, invocation `lid` computes rows
$4\,\texttt{ty}$ to $4\,\texttt{ty} + 3$ and $64 + 4\,\texttt{ty}$ to $64 + 4\,\texttt{ty} + 3$ of the submatrix, in
columns $4\,\texttt{tx}$ to $4\,\texttt{tx} + 3$ and $64 + 4\,\texttt{tx}$ to $64 + 4\,\texttt{tx} + 3$. Figure 13
shows the submatrix of a workgroup as 32-by-32 squares of 4-by-4 elements, numbered with the `lid` of the invocation
that computes them.

![The invocations of a workgroup and the elements of its submatrix](figures/gemm_nt_invocations.svg)

**Figure 13** The invocations of a workgroup and the elements of its submatrix that they compute.

For example, invocation 33 has `tx` = 1 and `ty` = 2, so it computes rows 8 to 11 and 72 to 75 of the submatrix, in
columns 4 to 7 and 68 to 71. These are the four dark squares of Figure 13. The invocation keeps its 64 elements in
registers, in the 16 vec4s of the struct `RegisterTile`, until it has computed them. Then it writes them to `out`.

#### Workgroup Memory

A dot product runs over the $K$ columns of `a` and `b`, and $K$ can be thousands of columns, such as the frames of the
movie. The 128 rows of `a` and the 128 rows of `b` that a workgroup needs don't fit in workgroup memory. For this
reason, the workgroup processes the columns in chunks of 32. It loads a chunk of its rows of `a` and `b` into workgroup
memory, and its invocations update their elements with the 32 columns of the chunk. Then the workgroup moves on to the
next chunk. Table 8 lists the workgroup variables that hold a chunk.

**Table 8** Workgroup variables of `gemm_nt.wgsl`

| Workgroup variable | Description |
|---|---|
| `a_tile` | The chunk of the workgroup's 128 rows of `a`: `tile_k` rows of 33 vec4s, one row for each column of the chunk |
| `b_tile` | The chunk of the workgroup's 128 rows of `b`, stored in the same way |

Each invocation loads 4 rows and 4 columns of the chunk of `a`, and the same rows and columns of the chunk of `b`.
Invocation `lid` loads rows $4\,(\texttt{lid} / 8)$ to $4\,(\texttt{lid} / 8) + 3$ of the workgroup's rows, in columns
$4\,(\texttt{lid} \,\%\, 8)$ to $4\,(\texttt{lid} \,\%\, 8) + 3$ of the chunk, so the 256 invocations load the 128 rows
and 32 columns of the chunk between them. Figure 14 shows the 4-by-4 submatrices of a chunk of `a`, numbered with the
`lid` of the invocation that loads them. Invocation 33, in dark gray, loads rows 16 to 19 of columns 4 to 7.

![The invocations that load a chunk of a](figures/gemm_nt_loads.svg)

**Figure 14** The invocations that load a chunk of `a`.

The invocations store a chunk transposed. Row `kk` of `a_tile` holds column `kk` of the chunk: its first vec4 holds
rows 0 to 3 of the workgroup's rows, its second vec4 rows 4 to 7, and so on, so its first 32 vec4s hold the 128 rows.
Figure 15 shows `a_tile`, where invocation 33 stores its 4-by-4 submatrix of `a`, and the vec4s that invocation 33
reads.

![a_tile in workgroup memory](figures/gemm_nt_a_tile.svg)

**Figure 15** `a_tile` in workgroup memory.

Each row of `a_tile` has a 33rd vec4 of padding. Workgroup memory is divided into banks, and when the invocations of a
subgroup access different addresses in the same bank, the accesses happen one after another. The padding shifts each
row of `a_tile` by one vec4 relative to the row above it, so that the vec4s that the invocations store at the same time
are spread over more banks.

With 32 columns, `a_tile` and `b_tile` take 33,792 bytes, more than the 32,768 bytes that many GPUs give. On such a
device, `GEMM` sets `tile_k` to 16, and `a_tile` and `b_tile` hold 16 columns of the chunk, 16,896 bytes. The
invocations still load chunks of 32 columns, and store and use each chunk in two parts: first the invocations that
loaded columns 0 to 15 store them, and every invocation performs the steps of these 16 columns, then the same for
columns 16 to 31. The FMAs are the same and in the same order, so `out` is bitwise equal to the `out` of 32 columns.

#### The Steps of an Invocation

While executing `gemm_nt`, each invocation performs four steps:

1. It determines the first row `m0` and the first column `n0` of its workgroup's submatrix from `wid.x` and `wid.y`,
   the columns `k_start` to `k_end` of its split from `wid.z` ([Splitting the Sums](#splitting-the-sums)), and its `tx`
   and `ty` from `lid`.
2. It loads its 4-by-4 submatrices of the first chunk of `a` and `b` into registers.
3. For each chunk of the split, it performs five operations:
   1. It stores the values it loaded in `a_tile` and `b_tile`, transposed. The values of rows beyond $M$ or $N$, and of
      columns beyond `k_end`, are stored as zeros.
   2. It calls `workgroupBarrier`, so that the whole chunk is in workgroup memory before any invocation reads it.
   3. It loads its 4-by-4 submatrices of the next chunk into registers. The GPU reads them from memory while the
      invocation performs the next operation.
   4. For each of the 32 columns `kk` of the chunk, it reads vec4s `ty` and `ty` + 16 of row `kk` of `a_tile`, and vec4s
      `tx` and `tx` + 16 of row `kk` of `b_tile`. It multiplies each of the 8 values from `a_tile` by each of the 8
      values from `b_tile`, and adds the 64 products to its 64 elements.
   5. It calls `workgroupBarrier`, so that no invocation stores the next chunk while other invocations still read this
      one.
4. It writes its 64 elements to `out`.

In operation 4, the invocation performs 64 fused multiply-adds (FMAs) for each 4 reads of workgroup memory. An FMA
multiplies two values and adds a third in one instruction. The following code presents the entry point of the kernel:

```wgsl
@compute @workgroup_size(wg_size)
fn gemm_nt(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) lid: u32) {
    let m0 = select(wid.y, wid.x, params.m_fastest == 1u) * BM;
    let n0 = select(wid.x, wid.y, params.m_fastest == 1u) * BN;
    let k_start = (params.first_split + wid.z) * params.k_per_split;
    let k_end = min(params.K, k_start + params.k_per_split);

    // register tile: rows 4 * ty:4 * ty + 4 and 64 + 4 * ty:64 + 4 * ty + 4, cols likewise with tx, so that
    // adjacent invocations read adjacent vec4s of workgroup memory without bank conflicts
    let tx = lid % 16u;
    let ty = lid / 16u;
    var acc = RegisterTile();

    let a_valid = valid_rows(m0, params.M, lid);
    let b_valid = valid_rows(n0, params.N, lid);

    var ra = load_a(m0, k_start, k_end, lid);
    var rb = load_b(n0, k_start, k_end, lid);

    for (var k = k_start; k < k_end; k += BK) {
        // zero the rows beyond M and N and the vec4s beyond the end of the split
        let k_valid = vec4<bool>(k + 4u * (lid % 8u) < k_end);
        store_chunk(masked(ra, a_valid & k_valid), masked(rb, b_valid & k_valid), lid);
        workgroupBarrier();

        // prefetch the next chunk while this one is used, after the last chunk this reads its last vec4s again
        ra = load_a(m0, k + BK, k_end, lid);
        rb = load_b(n0, k + BK, k_end, lid);

        acc = chunk_fma(acc, tx, ty);
        workgroupBarrier();
    }

    write_row(m0 + 4u * ty + 0u, n0 + 4u * tx, wid.z, acc.a00, acc.a01);
    write_row(m0 + 4u * ty + 1u, n0 + 4u * tx, wid.z, acc.a10, acc.a11);
    write_row(m0 + 4u * ty + 2u, n0 + 4u * tx, wid.z, acc.a20, acc.a21);
    write_row(m0 + 4u * ty + 3u, n0 + 4u * tx, wid.z, acc.a30, acc.a31);
    write_row(m0 + 64u + 4u * ty + 0u, n0 + 4u * tx, wid.z, acc.a40, acc.a41);
    write_row(m0 + 64u + 4u * ty + 1u, n0 + 4u * tx, wid.z, acc.a50, acc.a51);
    write_row(m0 + 64u + 4u * ty + 2u, n0 + 4u * tx, wid.z, acc.a60, acc.a61);
    write_row(m0 + 64u + 4u * ty + 3u, n0 + 4u * tx, wid.z, acc.a70, acc.a71);
}
```

As shown, `m0` and `n0` are the first row and the first column of the workgroup's submatrix. WGSL's
`select(f, t, c)` returns `t` if `c` is true and `f` otherwise, so `wid.x` selects the rows of the submatrix if
`m_fastest` is 1. `k_start` is the first column of the workgroup's split, and `k_end` is the column after its last
column.

The functions `load_a` and `load_b` return the 4-by-4 submatrices of `a` and `b` that an invocation loads, as the struct
`Rows` of four vec4s. They don't check whether a row is beyond $M$ or $N$, or a column beyond `k_end`. Instead, they
clamp the row to the last row of the matrix and the column to the last vec4 of the split, and `masked` replaces the
values of these rows and columns with zeros before `store_chunk` stores them. With a check, the Radeon 780M waited for
each load to finish before it started the next one. Without one, the 8 loads of an invocation are in flight at the same
time.

`chunk_fma` performs operation 4 for the 32 columns of a chunk. Its 32 steps are written out instead of a loop, so that
`kk` is a constant in each step, and each read of workgroup memory is at a fixed offset from one of four addresses. As a
loop, which the compiler didn't unroll, each step also executed 12 vector instructions to compute addresses, and 9
scalar instructions and 3 branches of loop control.

The two groups of 4 rows of an invocation are 64 rows apart, and so are its two groups of 4 columns. As a result, the
16 invocations with the same `ty` read the same two vec4s of `a_tile` in each step, and invocations with consecutive
`tx` read consecutive vec4s of `b_tile`.

`write_row` writes 8 elements of a row of `out`: the 4 elements from column $\texttt{n0} + 4\,\texttt{tx}$ and the 4
elements from column $\texttt{n0} + 64 + 4\,\texttt{tx}$. It skips the rows beyond $M$ and the columns beyond $N$.

#### Splitting the Sums

When `out` has few submatrices, `gemm_nt` has few workgroups, and most of the GPU has nothing to do. For example, a
256-by-256 `out` has 4 submatrices. In this case, `GEMM` splits the $K$ columns of `a` and `b` into parts called splits,
and creates one workgroup for each submatrix and split. The workgroups whose `wid.z` is s compute the partial products
of their submatrices over the columns of split s, and write them to the partial product of split s in the kernel's
`out`. Then the second entry point of the kernel, `gemm_nt_reduce`, adds the partial products into `result`. Figure 16
shows this for $K$ = 1000.

![Splitting the sums](figures/gemm_nt_splits.svg)

**Figure 16** Splitting the sums of a 256-by-256 `out` with $K$ = 1000.

The function `compute_split_k` chooses the splits. By default, it chooses as many splits as give about
`target_workgroups` workgroups, 512 by default. With `GEMM(label, n_splits=s)`, it chooses s splits instead, so that
each dot product is a sum of shorter partial sums, which is more accurate. Either way, there are at most $K$ / 256
splits, rounded down, and the number of columns of a split, `k_per_split`, is a multiple of 32, so that a split is a
whole number of chunks. The last split can have fewer columns. In Figure 16, 512 workgroups would need 128 splits of
the 4 submatrices, but $K$ = 1000 allows only 3, of 352, 352 and 296 columns.

`gemm_nt_reduce` adds the partial products in the order of the splits, so the result is the same in every run. Each of
its invocations computes one vec4 of `result`.

With `GEMM(label, accumulate_splits=True)`, `GEMM` records one dispatch for each split, one after another, and each
split adds its partial product to `out` instead of writing it to a buffer of partial products. These are the same
additions in the same order, without the buffer of partial products, which is `n_splits` times the size of `out`. For
this, `set_arguments` writes one row of `params` for each split, and the dispatch of split s reads the row whose
`first_split` is s (Section 1.2). The overridden variable `accumulate` is true, so every split after the first adds its
partial product to `out`.

#### `GEMMNN` and `gemm_nn.wgsl`

`GEMMNN` multiplies an $M$-by-$K$ matrix `a` by a $K$-by-$N$ matrix `b`: it computes the $M$-by-$N$ matrix
$\texttt{out} = \texttt{a}\,\texttt{b}$ with the kernel `gemm_nn.wgsl`. `GEMMNN(label)` creates it, and
`set_arguments(a, b, out, m, n, k)` writes $M$, $N$ and $K$ into a uniform buffer, where $N$ and $K$ are multiples of 4.
`HALS` uses `GEMMNN` for the ring term of the temporal update (Section 6.4), but only when the subgroups of the device
have 64 invocations. Otherwise, it uses `GEMM` with the transpose of `b`.

`gemm_nn` assigns the rows of `out` to subgroups. A workgroup has 256 invocations, 4 subgroups of 64, and computes 32
rows and 512 columns of `out`. Each subgroup computes 8 of the rows, and each invocation computes 8 columns of the rows
of its subgroup, 64 elements. The built-in variables `subgroup_id` and `subgroup_invocation_id`, which the kernel calls
`sid` and `lane`, give the subgroup of an invocation in its workgroup and its index in that subgroup, from 0 to 63. The
invocation with `lane` computes the columns $4\,\texttt{lane}$ to $4\,\texttt{lane} + 3$ and $256 + 4\,\texttt{lane}$
to $256 + 4\,\texttt{lane} + 3$ of the workgroup's columns: the vec4s `lane` and `lane` + 64 of its 128 vec4s. Figure 17
shows this.

![The elements of out that the invocations of a workgroup of gemm_nn compute](figures/gemm_nn_invocations.svg)

**Figure 17** The elements of `out` that the invocations of a workgroup of `gemm_nn` compute.

Table 9 lists the constants of the kernel.

**Table 9** Constants of `gemm_nn.wgsl`

| Constant | Value | Description |
|---|---|---|
| `S` | 64 | The number of invocations in a subgroup that the kernel is written for |
| `wg_size` | 256 | The number of invocations in a workgroup, 4 subgroups |
| `TM` | 8 | The number of rows of `out` that a subgroup computes |
| `BM` | 32 | The number of rows of `out` that a workgroup computes |
| `BN4` | 128 | The number of vec4s in a row of the workgroup's part of `out`, 512 columns |
| `BK` | 8 | The number of columns of `a`, and of rows of `b`, in a chunk |

Like `gemm_nt`, the workgroup processes the $K$ columns of `a` in chunks, here chunks of 8. The 256 invocations load
the 8 rows of `b` of a chunk at the workgroup's 512 columns, 4 vec4s each, and store them in the workgroup variable
`b_tile`. Each subgroup loads the 8 rows and 8 columns of `a` that it multiplies by the chunk. Figure 18 shows a chunk.

![A chunk of b in workgroup memory, and the values of a that a subgroup multiplies by it](figures/gemm_nn_chunk.svg)

**Figure 18** A chunk of `b` in workgroup memory, and the values of `a` that subgroup 2 multiplies by it.

As shown, the 64 values of `a` that a subgroup uses for a chunk are the same for all its invocations. The GPU loads
them with scalar loads, which load one value for the whole subgroup, and keeps them in scalar registers, which hold one
value for the whole subgroup. In each of the 8 steps of a chunk, an invocation reads its two vec4s of one row of
`b_tile`, and multiplies them by the 8 values of `a` in that column: 64 FMAs, each with a scalar register as one
operand. On the Radeon 780M, I measured that an FMA runs at about half of its peak rate when its three operands are in
vector registers, which hold one value for each invocation, and at 80 to 90% of its peak when one of them is a scalar
register. This is why `gemm_nn` assigns the rows of `out` to subgroups, and why it needs subgroups of 64 invocations.
While the invocations multiply a chunk, they load the next chunk of `b` into registers, as in `gemm_nt`.

#### `Gram` and `gram.wgsl`

`Gram` computes the Gram matrix of the rows of a matrix `x`, the `n_rows`-by-`n_rows` matrix
$\texttt{out} = \texttt{x}\,\texttt{x}^\mathsf{T}$, with the kernel `gram.wgsl`. Element (i, j) of `out` is the dot
product of rows i and j of `x`. `Gram(label)` creates it, and `set_arguments(x, out, n_rows, n_cols)` sets the sizes
as overridden variables, where `n_rows` is a multiple of 8 and `n_cols` a multiple of 4. `GEMM` could compute the same
product with `a` = `b` = `x`, but `out` is symmetric: element (i, j) equals element (j, i). For this reason, `gram.wgsl`
computes only the elements on and above the diagonal, and writes each of them also at its transposed position, with
about half the FMAs of `GEMM`.

The columns of `x` are split as `GEMM` splits $K$ ([Splitting the Sums](#splitting-the-sums)), with one workgroup for
each split, and `gemm_nt_reduce` adds the partial products. A workgroup computes the whole matrix over the columns of
its split. Its invocations compute submatrices of 8 rows and 8 columns: each invocation computes one submatrix on or
above the diagonal, and the submatrices are numbered row by row. Figure 19 shows the submatrices of a 40-by-40 Gram
matrix.

![The submatrices of a 40-by-40 Gram matrix and the invocations that compute them](figures/gram_submatrices.svg)

**Figure 19** The submatrices of a 40-by-40 Gram matrix and the invocations that compute them.

As shown, the 40 rows have 5 submatrices on each side, and invocations 0 to 14 compute the 15 submatrices on or above
the diagonal. Invocation 7 computes rows 8 to 15 and columns 24 to 31, and writes the transpose of its submatrix at rows
24 to 31 and columns 8 to 15. Each element is the same sequence of FMAs as in `gemm_nt`, and its transposed copy the
same sequence with the two factors of each product swapped, so `out` is bitwise equal to the result of `GEMM`. Table 10
lists the overridden variables of the kernel, which calls the 8-by-8 submatrices tiles.

**Table 10** Overridden variables of `gram.wgsl`

| Variable | Value | Description |
|---|---|---|
| `n_rows` | from `set_arguments` | The number of rows of `x`, a multiple of 8 |
| `n_cols` | from `set_arguments` | The number of columns of `x`, a multiple of 4 |
| `cols_per_split` | from `set_arguments` | The number of columns in a split, `GEMM`'s `k_per_split` |
| `n_tiles` | `n_rows` / 8 | The number of 8-by-8 submatrices on each side of `out` |
| `wg_size` | at least `n_rows`, a multiple of 64 | The number of invocations in a workgroup: the number of 8-by-8 submatrices on or above the diagonal, or `n_rows` if it's larger, rounded up to a multiple of 64 |
| `n_blocks` | `n_rows` / 4 × 8 | The number of 4-by-4 submatrices in a chunk of 32 columns |
| `n_staged` | 1 or 2 | The number of 4-by-4 submatrices that an invocation loads for each chunk |

The invocations beyond the 8-by-8 submatrices compute the submatrix at row 0 and column 0, and don't write it. The
workgroup has at least `n_rows` invocations, so that each invocation loads at most 2 of the 4-by-4 submatrices of a
chunk.

The workgroup stores chunks of 32 columns of all rows in the workgroup variable `x_tile`, in slots of 4 rows. A slot
holds the 32 columns of the chunk for its 4 rows, one vec4 per column, and one vec4 of padding. Rows 8t to 8t + 3 are in
slot t, and rows 8t + 4 to 8t + 7 are in slot `n_tiles` + t, so that invocations with adjacent submatrices of a row read
adjacent slots. Figure 20 shows the slots for 40 rows.

![The slots of x_tile for 40 rows](figures/gram_x_tile.svg)

**Figure 20** The slots of `x_tile` for 40 rows.

As shown, invocation 7 reads slots 1 and 6, rows 8 to 15, and slots 3 and 8, rows 24 to 31, one column at a time. As
in `gemm_nt`, the 32 steps of a chunk are written out instead of a loop, so that the column of each read is a constant.

`Gram.supports(n_rows)` tells whether `gram.wgsl` takes `n_rows` rows on the device. A workgroup needs `wg_size`
invocations and 2 `n_tiles` slots of 33 vec4s of workgroup memory. On the Radeon 780M, with at most 1,024 invocations
and 65,536 bytes of workgroup memory, it takes up to 352 rows. `FluctuatingBaseline._gram_eig` uses `GEMM` above that.
`wg_size` must also be at most `gram_max_invocations` of the kernel config (Section 1.8), because on some GPUs `GEMM` is
faster for large Gram matrices, and on an Apple M4 `gram` gave wrong sums with every WGSL compiler (naga, Tint and
WebKit's), while `GEMM` gave the right ones. With the 32 steps of a chunk as a loop, the sums were right.
`gram_loop.wgsl` is this variant: `gram.wgsl` with `chunk_fma` as a loop over the columns of the chunk, the same FMAs
in the same order, so its bits equal those of `gram` and `GEMM` where these are right. The tuner chooses it where the
bits of `gram` differ from those of `GEMM` (Section 1.8). On the M4 it took 0.36 ms for 128 rows and 0.69 ms for 192
rows in Chrome, where `GEMM` took 0.50 ms and 1.56 ms.

### 1.6 WGSL Includes

Several kernels need the same functions, and WGSL can't include a file in another. For this reason, `load_shader`
prepends the code of `reductions.wgsl` or `random.wgsl` to a kernel when it's asked to (Section 1.3). With `fft=True`,
it appends the FFTs of `fft.wgsl` after the kernel (Section 3.3). These functions use the declarations of the kernel,
and naga panics on an override constant that a function uses before its declaration.

`reductions.wgsl` contains the functions `workgroup_sum` and `workgroup_max`. Each invocation of a workgroup gives one
value, and the function returns the sum or the largest of the values of the workgroup to every invocation. The values
are combined in a tree through the workgroup variable `reduction_scratch`, in a fixed order, so a sum is the same in
every run. First, each invocation stores its value at position `lid` of `reduction_scratch`. In the first step,
invocation `lid` adds the value at position `lid + wg_size / 2` to its own, for each `lid` below `wg_size / 2`, and each
further step halves the number of invocations that add. Figure 21 shows this for a workgroup of 8 invocations.

![workgroup_sum for a workgroup of 8 invocations](figures/reduction_tree.svg)

**Figure 21** `workgroup_sum` for a workgroup of 8 invocations.

As shown, after the last step, position 0 of `reduction_scratch` holds the sum, and every invocation reads it. A
`workgroupBarrier` separates the steps, so a kernel must call the functions from uniform control flow, where every
invocation of the workgroup reaches the same calls. The kernel that includes `reductions.wgsl` declares `wg_size`, which
must be a power of two.

`random.wgsl` contains the function `standard_normal(seed, index)`, which returns a value of a standard normal
distribution for each index. The PCG hash of the seed and of index / 2, rounded down, gives two uniform values, and the
Box–Muller transform turns them into the values of two consecutive indices, the even index and the odd index after it.
A value depends only on the seed and its index, not on the dispatch, so a kernel can generate the random values that it
needs where it uses them.

### 1.7 Timing

`time_compute_passes(record)` in `core/_roofline.py` measures the time of compute passes on the GPU with timestamp
queries, which need the `timestamp-query` feature. It calls `record` with a command encoder wrapped in
`_TimestampEncoder`, which adds a timestamp at the beginning and at the end of each compute pass that `record` begins.
It returns the milliseconds of the compute passes summed by label, and the time from the beginning of the first compute
pass to the end of the last one. `measure_bandwidth` measures the bandwidth of the memory with a kernel that copies
vec4s, and `measure_fma_throughput` measures the rate of FMAs with independent chains of FMAs. `benchmark_hals.py`,
`tune_hals.py` and `benchmark_segments.py` use them, and `benchmark_background.py` uses `_TimestampEncoder` to time each
compute pass of the ring model. The tuner of the kernel config (Section 1.8) uses `time_compute_passes`.

### 1.8 The Kernel Config of the Adapter

The fastest values of some parameters of the kernels depend on the GPU. For example, `maximin` (Section 4) computes the
envelope of a trace in segments, and the segment length that keeps the GPU busy depends on the number of workgroups
that run at the same time and on the workgroup memory. On the RTX A1000, `subtract_trend_rows`, with 4 traces per
invocation, takes a third of the time of `subtract_trend`, and on the Radeon 780M it takes more time.

`core/_kernel_config.py` holds these parameters in a `KernelConfig`, and `tuning.py` measures them for each adapter.
Each tuned value gives the same results, bit for bit, as the default value: the tuner keeps only the candidates whose
outputs have the same bits as the outputs of the default. The kernel config has these parameters:

- `maximin_segments`: the segment length of `maximin` for the points of a grid of layouts, windows and frame counts.
  Without tuned lengths, the segments have at most 1,536 frames.
- `subtract_trend_traces_per_invocation`: 1 for `subtract_trend`, or 4 for `subtract_trend_rows`, for traces in rows.
  Traces in tiles always use `subtract_trend`.
- `gram_max_invocations`: the largest workgroup of `gram` that `Gram.supports` accepts, `None` for the limit of the
  device. By default, it's 0: the Gram matrices use `GEMM`. The tuner raises it where the kernel of the Gram matrices
  is faster than `GEMM`: `gram`, or `gram_loop` where the bits of `gram` differ from those of `GEMM`, as on an Apple M4
  (Section 1.5).
- `block_sketch_prefetch`: whether `block_sketch` loads its two pixels in the next 16 frames while it multiplies the
  current 16 (Section 4). By default it does. The RTX A1000 is faster with these loads, the Radeon 780M without them.
- `block_projection_prefetch`: whether `block_projection` loads the next row of the block in its two frames while it
  multiplies the current row (Section 4). By default it does. The RTX A1000 is faster with these loads, the Radeon 780M
  without them.
- `ring_term_kernel`: `gemm_nn` or `gemm_nt` for the ring term of HALS (Section 6.4). Only GPUs with subgroups of 64
  can run `gemm_nn`.
- `ring_tile`: the rectangle of the kernel `ring`, (columns, rows) (Section 6.2). By default, it's (64, 16).
- `shaders`: the files that replace kernel files: `cell_spmm_t_unrolled.wgsl` for `cell_spmm_t.wgsl`, and
  `trace_statistics_unrolled.wgsl` for `trace_statistics.wgsl`, or on GPUs without subgroups of 32 or more,
  `trace_statistics_workgroup_unrolled.wgsl` for `trace_statistics_workgroup.wgsl`. Each variant writes out a loop of
  the original, except `gram_loop.wgsl` for `gram.wgsl`, which writes the steps of `gram` as a loop, where the bits
  of `gram` differ from those of `GEMM` (Section 1.5). `load_shader` loads the replacement and keeps the entry point
  of the original.

The classes read the kernel config when they're created. `set_kernel_config(config)` sets it, and
`get_kernel_config()` returns it.

`select_adapter` loads the kernel config of the adapter from a YAML file in `python/configs/tuned/`. The name of the
file is the vendor ID, the device ID and a hash of the backend, the driver, the version of wgpu and `TUNING_VERSION`.
So a new driver or a new version of wgpu gives a new name, and the config is measured again. If there's no file, or with
`tune=True`, `select_adapter` calls `tune_kernel_config()` and stores its result. When a tuned kernel or a list of
candidates changes, `TUNING_VERSION` must increase.

`tune_kernel_config` took 19.0 s on the Radeon 780M and 12.7 s on the RTX A1000. It does these steps:

1. `measure_hardware` measures values that WebGPU doesn't give, with `hardware_probes.wgsl`. `read_sweep` reads 512 MiB
   from the first n bytes of a buffer, for n from 256 KiB to 64 MiB. Its read bandwidth drops when the n bytes no longer
   fit in the L2 cache, so the size before the largest drop is the size of the L2 cache, rounded up to a power of two.
   The bandwidth at 64 MiB is the bandwidth of the memory. `occupy` runs workgroups that use all the workgroup memory.
   Their time stays the same until more workgroups are dispatched than can run at the same time, so the largest number
   of workgroups whose time is at most 1.3 times the time of one workgroup is the number that runs at the same time.
2. `tune_maximin` times each segment length on one batch of traces of `SplineDetrender.encode`, 256 MiB of traces, for
   each point of the grid. The grid has traces in tiles, as the compression has them, with windows of 40 s, and traces
   in rows, as the demixing has them, with windows of 20 s, each at 10, 20 and 40 Hz, for 12,000 and 30,000 frames. The
   candidates are 1,024, 1,536, 2,048, 3,072 and 4,096 frames, at most what the workgroup memory holds. For a movie,
   `get_segment_frames` takes the tuned length of the nearest window, then of the nearest number of frames, and then
   the length of equal segments that is nearest to the tuned length.
3. `tune_detrender_variants` times `subtract_trend_rows` in the demixing detrender of a long one-photon movie, 23,711
   frames at rank 248, on the traces of one submission.
4. `tune_gram` times `gram`, `gram_loop` and `GEMM` for 128 to 352 rows and 12,000 columns. The kernel of the Gram
   matrices is the first of `gram` and `gram_loop` whose bits equal those of `GEMM` for all of them.
5. `tune_block_products` times `block_sketch` with and without the loads of the next 16 frames, and `block_projection`
   with and without the loads of the next row, on a row of 16 blocks of a movie of random int16 values of 12,000
   frames, with 28 columns.
6. `tune_ring_term` times `gemm_nn` and `gemm_nt` for the ring term, on GPUs with subgroups of 64.
7. `tune_ring` times `ring` for the rectangles of `RING_TILES`, on 32 images of 512 x 512 normal values with a ring of
   radius 10, and keeps the fastest whose output has the bits of (64, 16).
8. `tune_shader_variants` times the variants of `cell_spmm_t` and of the trace statistics, on a random compression of
   256 x 256 pixels and 6,000 frames.

For each candidate, the tuner runs the kernels once, so that they compile, and then times three runs with
`time_compute_passes` and keeps the median time. The segment lengths and the parameters of the motion correction are
timed in three rounds instead, each of which times every candidate once, so that a change of the clocks of the GPU
affects all candidates, and the median of the times of a candidate is its time. With the shorter of two times, the tuner
of the browser version chose slow candidates where WebKit 27.2 on an Apple M4 read a compute pass far shorter than it
ran. `count_differences.wgsl` counts the 32-bit words where the output of a candidate differs from the output of the
default, on the GPU.

The kernel config also stores what the tuner measured: the hardware values, the time of each candidate, and the
candidates whose bits differ. The browser version tunes the same parameters, except the kernel of the ring term,
when the page is opened for the first time, and stores the kernel config of each adapter in the browser
(`js/docs/computation.md`).

---

## 2. Data on the GPU

This section explains how the data of the pipeline is stored in buffers: the motion corrected movie, the compression
$\mathbf{U}\mathbf{V}$ and the signals. It ends with the kernels that multiply by $\mathbf{U}$ in the way that it's
stored.

### 2.1 The Motion Corrected Movie: Tiles of 16 Pixels

The compression reads the motion corrected movie as the values of a few adjacent pixels in all frames (Section 4). For
this reason, the movie isn't stored frame after frame. Instead, it's stored in tiles. A tile is 16 horizontally
adjacent pixels of one row of a frame (`TILE_WIDTH = 16`). Figure 22 shows the tiles of a frame.

![The tiles of a frame](figures/movie_frame_tiles.svg)

**Figure 22** The tiles of a frame.

A row of 512 pixels has 32 tiles, and `get_tiled_width(width)` rounds the width of a row up to whole tiles. The buffer
of the movie holds one tile after the other, row by row, and each tile holds its 16 pixels in frame 0, then its 16
pixels in frame 1, and so on to the last frame. Figure 23 shows this.

![The movie in tiles in a buffer](figures/movie_tiles_buffer.svg)

**Figure 23** The movie in tiles in a buffer.

As shown, a line of the figure is one tile in all $T$ frames, and a box is the 16 values of the tile in one frame. With
$w$ the number of pixels in a row of a frame and $n = \lceil w/16 \rceil$ the number of tiles in a row, the value of the
pixel in row $x_1$ and column $x_2$ of frame $t$ is at index

```math
\big((x_1 n + \lfloor x_2/16 \rfloor)\, T + t\big)\, 16 + (x_2 \bmod 16)
```

The values are int16, and WGSL has no 16-bit integer type, so two values share a 32-bit word. The first 16 bits of a
word are a pixel of an even column, and the second 16 bits are the pixel to its right. A tile in one frame is 8 words,
or 32 bytes, so four consecutive frames of a tile fill a cache line of 128 bytes. Figure 24 shows the words of a tile.

![The 16 int16 values of a tile in one frame](figures/movie_tile_words.svg)

**Figure 24** The 16 int16 values of a tile in one frame.

A kernel takes the 16 bits of a pixel, shifts them to the top of a word, and shifts them back with an arithmetic shift,
which restores the sign. A uint16 movie is stored minus 32,768, and the kernels add this `offset` back. The following
code shows how a kernel reads the value at `index`:

```wgsl
let half = select(word & 0xffffu, word >> 16u, (index & 1u) == 1u);
let value = f32(i32(half << 16u) >> 16u) + offset;
```

As shown, `word & 0xffffu` keeps the first 16 bits of the word and `word >> 16u` the second 16 bits, and `select` picks
the first for an even index and the second for an odd index.

The compression kernels read the movie in two ways, and both read the memory in order. An invocation of
`pixel_statistics` loops over the frames of one pixel, and an invocation of `block_sketch` over the frames of two
pixels, so the 16 invocations of a tile read the 32 bytes of the tile in one frame at a time. An invocation of
`block_projection` loops over the pixels of a block in two frames, so adjacent invocations read adjacent 32 bytes.
Figure 25 shows both.

![The two ways in which the compression kernels read a tile](figures/movie_tile_reads.svg)

**Figure 25** The two ways in which the compression kernels read a tile.

`tile_frames.wgsl` writes the movie in tiles. It copies the int16 rows of the motion correction (Section 3.5). For a
movie that isn't motion corrected on the GPU, it writes float32 frames, one value per 32-bit word.
`untile_movie(values, n_frames, width)` turns the tiles back into frames on the CPU.

### 2.2 `CompressionBuffers`: $\mathbf{U}$ Stored per Cell, and $\mathbf{V}$

`CompressionBuffers(compression)` in `compress/_buffers.py` uploads a compression to the GPU. The compression is the
dict that `get_compression(compression_array)` makes from a masknmf `CompressionArray`, or the path of a masknmf
`DemixingResults` file, which `load_compression` reads.

masknmf compresses the movie in blocks of 32-by-32 pixels that start every 16 pixels, so neighboring blocks overlap by
half (Section 4). Each column of $\mathbf{U}$ belongs to one block and is zero outside it, and a block has up to 20
columns. `compute_blocks` lists the columns of each block (`block_col_ptr`), the block of each column (`col_block`) and
the rectangle of each block (`block_rects`).

$\mathbf{U}$ is stored per cell. A cell is a square of pixels whose side is the greatest common divisor of the starts
and the sizes of the blocks and of the sides of the frame, and it must be a multiple of 4. It's 16 pixels when the sides
of the frame are multiples of 16, and this document assumes cells of 16-by-16 pixels. Cell (r, c) is the cell in row r
and column c of the grid of cells. A block is 2-by-2 cells, and a cell lies either entirely inside a block or entirely
outside it, so all 256 pixels of a cell are nonzero on the same columns of $\mathbf{U}$: the columns of the blocks that
contain the cell. A cell away from the edges of the frame lies in four blocks. Figure 26 shows them for cell (1, 1).

![The four blocks that contain cell (1, 1)](figures/cells_and_blocks.svg)

**Figure 26** The four blocks that contain cell (1, 1).

As shown, the 256 pixels of cell (1, 1) are nonzero on the columns of these four blocks, 80 columns when each block has
20. For each cell, `compute_cell_tiles` stores the dense matrix of these values: 256 rows, one for each pixel of the
cell, and 80 columns, one for each column of $\mathbf{U}$ of the cell. This matrix is the tile of the cell, and each of
its columns, the 256 values of one column of $\mathbf{U}$ at the pixels of the cell, is a tile column. Figure 27 shows
the tile of cell (1, 1) and how it's stored.

![The tile of cell (1, 1), stored column by column](figures/cell_tile.svg)

**Figure 27** The tile of cell (1, 1), stored column by column.

The cells are numbered row by row, and cell c is the cell with number c.
`cell_cols[cell_col_ptr[c] : cell_col_ptr[c + 1]]` lists the columns of $\mathbf{U}$ of cell c in increasing order, so
the columns of one block are next to each other, and the buffer `tiles` holds the tile columns of all cells in the order
of `cell_cols`. A tile column holds the 256 pixels of its cell row by row, as 64 vec4s, and each vec4 holds 4
horizontally adjacent pixels. Figure 28 shows the vec4s of a tile column.

![The vec4s of a tile column](figures/tile_column_vec4s.svg)

**Figure 28** The vec4s of a tile column.

The kernels that multiply by $\mathbf{U}$ use one workgroup for each cell. A workgroup loads the values of the other
operand that the cell needs into workgroup memory once, such as the values $\mathbf{V}_{l,t}$ for the columns $l$ of the
cell, and each invocation computes 4 adjacent pixels, one vec4 of each tile column (Section 2.4).

`CompressionBuffers` checks that every column of a block is a column of each cell of the block, so that the columns of
a block are consecutive among the columns of each of its cells. `spatial_hals` walks the columns of a cell one block at
a time, and `temporal_hals_w` reads the columns of a block from the position of its first one (Section 6). Table 11
lists the buffers of a `CompressionBuffers`.

**Table 11** Buffers of `CompressionBuffers`

| Buffer | Description |
|---|---|
| `spatial_compressed` | $\mathbf{U}$ per cell: a `CellTiles` of `cell_col_ptr`, `cell_cols` and `tiles` |
| `spatial_compressed_local_projector` | masknmf's `spatial_compressed_local_projector`, which this document denotes $\mathbf{U}_{\mathrm{proj}}$ (Section 4), in the same cells |
| `temporal_compressed` | $\mathbf{V}$, `rank` rows of `n_frames_padded` values |
| `mean_image`, `noise_variance_image` | masknmf's `mean_image` and `noise_variance_image` |
| `block_col_ptr`, `col_block`, `block_rects` | The columns of $\mathbf{U}$ of each block, the block of each column and the rectangle of each block, from `compute_blocks` and `get_column_blocks` |

`get_cell_structure()` and `get_block_structure()` return copies of the structures of the cells and of the blocks on
the CPU. `max_cell_cols`, `max_block_cols` and `max_block_cells` are the largest number of columns of a cell, of columns
of a block and of cells of a block.

### 2.3 `SignalBuffers`: $\mathbf{A}$, $\mathbf{C}$, $b$ and the Ring Term

`SignalBuffers(compression, a, c, b, factorized_ring_term=None, frame_batch_size=None)` in `demix/_buffers.py` uploads
the signals of a masknmf demixing state, and `SignalBuffers.from_buffers(...)` creates them from buffers that are
already on the GPU. Table 12 lists its buffers.

**Table 12** Buffers of `SignalBuffers`

| Buffer | Description |
|---|---|
| `a_values` | The values of $\mathbf{A}$ at its entries, sorted by signal and then by pixel |
| `temporal_demixed` | $\mathbf{C}$, `n_signals` rows of `n_frames_padded` values |
| `b` | $b$, one value per pixel |
| `ring_left`, `ring_right`, `ring_right_t` | $q_0$, $q_1$ and $q_1^\mathsf{T}$, with $r_q$ rounded up to a multiple of 4 (`ring_rank_padded`) |

$\mathbf{A}$ is sparse. An entry of $\mathbf{A}$ is a pixel of the support of a signal, with the value of the signal's
footprint at that pixel. `compute_signal_structures` builds index structures of $\mathbf{A}$ on the CPU, and
`SignalBuffers` uploads them too. Table 13 lists them.

**Table 13** Index structures of `SignalBuffers`

| Structures | Description |
|---|---|
| `a_ptr`, `a_pixels` | The entries of each signal |
| `pixel_ptr`, `pixel_entries`, `pixel_signals` | The entries at each pixel |
| `neighbor_ptr`, `neighbors`, `neighbor_reverse`, `upper_ptr`, `upper_edges` | The overlap graph, which connects the signals whose supports share a pixel (`compute_overlap_graph`) |
| `pair_ptr`, `pair_blocks`, `pair_signals`, `pair_value_offsets` | The blocks of $\mathbf{U}$ that overlap the support of each signal |
| `group_ptr`, `group_signals` | masknmf's groups of signals that are updated together, from `compute_hals_schedule` |

An example will make these structures clear. Take three signals in a frame of 512 pixels per row: signal 0 at pixels
5, 6 and 9, signal 1 at pixels 6 and 7, and signal 2 at pixels 20 to 23. Figure 29 shows their supports.

![The supports of three signals](figures/signal_supports.svg)

**Figure 29** The supports of three signals.

`a_values` and `a_pixels` hold the entries signal after signal, the pixels of a signal in increasing order, and `a_ptr`
gives the first entry of each signal. `pixel_entries` holds the same entries pixel after pixel, `pixel_ptr` gives the
first entry of each pixel, and `pixel_signals` gives their signals, so that a kernel that computes a pixel finds the
entries of all signals at the pixel. Figure 30 shows both orders.

![The entries of the three signals, signal by signal and pixel by pixel](figures/signal_entries.svg)

**Figure 30** The entries of the three signals, signal by signal and pixel by pixel.

Signals 0 and 1 share pixel 6, so they're neighbors in the overlap graph, and signal 2 has no neighbors. Signals 0 and 1
can't be updated at the same time, so the groups are signals 0 and 2, then signal 1: `group_signals` is 0, 2, 1 and
`group_ptr` is 0, 2, 3.

The pixels 5 to 9 lie in cell (0, 0), which only the block at cell (0, 0) contains, and the pixels 20 to 23 lie in cell
(0, 1), which the blocks at cells (0, 0) and (0, 1) contain (Section 2.2). The pairs list these blocks signal after
signal. Some buffers hold one value for each pair and each column of $\mathbf{U}$ of its block, such as the entries of
$\Delta_i = (\mathbf{V} c_i - q_0 (q_1 c_i)) / \lVert c_i \rVert^2$ of the spatial update of signal $i$ (Section 6.3),
and `pair_value_offsets` gives the first value of each pair. Figure 31 shows the pairs of the example.

![The pairs of the three signals and where their values start](figures/signal_pairs.svg)

**Figure 31** The pairs of the three signals and where their values start.

`compute_hals_schedule` computes the groups as masknmf does. It colors the overlap graph of the entries of $\mathbf{A}$,
explicit zeros included, greedily, signals of the largest degree first, as networkx's `greedy_color` does for masknmf,
and splits each color into groups of at most `frame_batch_size` signals. No two signals of a group overlap.

The index structures of a `SignalBuffers` never change. When the supports change, after a merge, a deletion or a mask
expansion, a new `SignalBuffers` is created, which shares the buffers that didn't change. `index_select(indices)` keeps
the given signals: it copies their entries and traces with `encode_copy` and builds new structures.
`set_factorized_ring_term` and `set_ring_term_buffers` set the ring term, and `get_a`, `get_c`, `get_trace`, `get_b` and
`get_factorized_ring_term` read the signals back.

### 2.4 Kernels on the Cells of $\mathbf{U}$

Four kernels work cell by cell on the tiles of Section 2.2, and the compression, the initialization and the demixing use
them. Table 14 lists them. The products with $\mathbf{U}_{\mathrm{proj}}$ are the same kernels on the tiles of
$\mathbf{U}_{\mathrm{proj}}$. In this section, j denotes a column of the other operand of a product, not a signal.

**Table 14** Kernels on the cells of $\mathbf{U}$

| Kernel | Computes | Workgroups |
|---|---|---|
| `cell_spmm` | $\mathbf{U}\Phi - \mathbf{A}\Psi$ | One for each cell and 8 columns j |
| `cell_spmm_t`, `col_reduce` | $\mathbf{U}^\mathsf{T} X$ | One for each cell and 64 columns j |
| `cell_gram` | $P_c Q_c^\mathsf{T}$ for each cell c | One or more for each cell |
| `cell_quadratic_form` | $u_x^\mathsf{T} M_c u_x$ and $u_x^\mathsf{T} s$ for each pixel $x$ | One for each cell |

#### `cell_spmm`

`cell_spmm` computes $\mathbf{U}\Phi - \mathbf{A}\Psi$ for two dense matrices: $\Phi$, with `rank` rows and $n_j$
columns, and $\Psi$, with `n_signals` rows and $n_j$ columns. It writes the result transposed, one row of `out` for each
column j, so `out` has $n_j$ rows of $p$ values. The term of $\mathbf{A}$ is optional (`with_signals`). Workgroup (x, c)
computes the columns 8x to 8x + 7 for the pixels of cell c, and workgroups with consecutive x compute the other columns
of the same cell, so that they read the same tiles.

A workgroup has 64 invocations, and invocation `lid` computes the 4 pixels of vec4 `lid` of the tile columns, the box
with the number `lid` in Figure 28. The workgroup first copies the 8 values of $\Phi$ of each column of $\mathbf{U}$ of
the cell into the workgroup variable `phi_tile`, two vec4s per column. Then each invocation walks the tile columns of
the cell, reads its vec4 of each, and adds the outer product of its 4 pixels and the 8 values of the column in
`phi_tile` to its 32 sums: 32 FMAs for each tile column. Figure 32 shows what invocation 5 reads.

![phi_tile in workgroup memory and the tile columns that invocation 5 reads](figures/cell_spmm_tiles.svg)

**Figure 32** `phi_tile` in workgroup memory, and the tile columns that invocation 5 of `cell_spmm` reads.

With the term of $\mathbf{A}$, each invocation then subtracts, for each of its 4 pixels, the entries of $\mathbf{A}$ at
the pixel (`pixel_ptr`, Section 2.3) times the rows of $\Psi$ of their signals. It writes its 4 pixels in the 8 rows of
`out`, one vec4 per row.

#### `cell_spmm_t` and `col_reduce`

These two kernels compute $\mathbf{U}^\mathsf{T} X$ for a matrix $X$ with one value for each pixel and column j, stored
transposed like the output of `cell_spmm`, with each pixel multiplied by `scale`. A column of $\mathbf{U}$ lies in
several cells, so `cell_spmm_t` computes one partial sum for each tile column: the dot product of the tile column with
the cell's pixels of $X$. `col_reduce` then adds the partial sums of the tile columns of each column of $\mathbf{U}$.
For each cell, `cell_spmm_t` is a small matrix multiplication: the transpose of the cell's tile times the cell's 256
rows of $X$.

Workgroup (x, c) has 256 invocations and computes the columns j from 64x to 64x + 63 for the tile columns of cell c. It
takes the tile columns 80 at a time, in passes: a pass is one set of 80 tile columns, which the workgroup multiplies
before it goes on to the next 80. With cg = `lid` / 16 and jg = `lid` % 16, invocation `lid` computes the 20 sums of the
tile columns cg, cg + 16, ..., cg + 64 of a pass and the columns jg, jg + 16, jg + 32 and jg + 48 of the workgroup's 64
columns j. Figure 33 shows the sums of invocation 33.

![The sums of a pass of a workgroup of cell_spmm_t](figures/cell_spmm_t_sums.svg)

**Figure 33** The sums of a pass of a workgroup of `cell_spmm_t`, and the 20 sums of invocation 33.

The workgroup stages the cell's pixels 16 at a time, a chunk of 4 vec4s, in workgroup memory. `staged_x` holds the 16
pixels of the workgroup's 64 columns j, each with one vec4 of padding, so that the 16 invocations with the same cg read
different banks. `staged_tiles` holds the 16 pixels of the 80 tile columns of the pass, multiplied by `scale`. Figure 34
shows them.

![staged_x and staged_tiles in workgroup memory](figures/cell_spmm_t_staging.svg)

**Figure 34** `staged_x` and `staged_tiles` in workgroup memory.

For each vec4 of the 16 pixels, an invocation reads its 5 vec4s of `staged_tiles` and its 4 vec4s of `staged_x`, and
adds 20 dot products, so each sum adds the products of the pixels in their order. `cell_spmm_t` writes the partial sums
of the cell's tile columns, one row of $n_j$ values for each tile column, and `col_reduce` has one invocation for each
value of the result, which adds the partial sums of the tile columns of its column of $\mathbf{U}$.

#### `cell_gram`

`cell_gram` computes a small matrix for each cell from two matrices $P$ and $Q$ with one row for each column of
$\mathbf{U}$: $P_c Q_c^\mathsf{T}$, where $P_c$ and $Q_c$ are the rows of $P$ and $Q$ for the columns of $\mathbf{U}$ of
cell c. With `symmetric`, $Q$ is $P$, and the kernel computes the Gram matrix $P_c P_c^\mathsf{T}$. Each invocation
computes one submatrix of 4 rows and 4 columns of a cell's matrix. With `symmetric`, it computes only the submatrices on
and above the diagonal, and writes them also transposed. The submatrices of a cell are numbered row by row, and the
workgroups of cell c take them 256 at a time: invocation `lid` of workgroup (c, n) computes submatrix 256n + `lid` of
cell c. Figure 35 shows the submatrices for a cell of 12 columns.

![The submatrices of the matrix of a cell of 12 columns](figures/cell_gram_submatrices.svg)

**Figure 35** The submatrices of the matrix of a cell of 12 columns.

The workgroup stages the rows of $P_c$ and $Q_c$ in chunks of 32 of their columns, in workgroup memory column by column,
so that one vec4 read gives 4 rows at one column. For each column of a chunk, an invocation reads the vec4 of $P_c$ for
the 4 rows of its submatrix and the vec4 of $Q_c$ for its 4 columns, and adds their outer product: 16 FMAs. When a cell
has fewer submatrices than invocations, such as the 6 submatrices of Figure 35, the invocations split the 32 columns of
each chunk into groups of as many invocations as submatrices, at most 32 groups. Here, there are 32 groups of 6, and
invocation `lid` computes submatrix `lid` % 6 over column `lid` / 6 of each chunk. At the end, the groups add their
partial submatrices through workgroup memory. The compression gives the rows of $P_1$, the projection of a block of the
movie in Section 4, to `cell_gram` as if they were the columns of a cell, one cell for each block.

Each invocation loads 4 rows and 4 columns of a chunk and writes them to workgroup memory as 4 whole vec4s, one per
column. A write to one component of a vec4 may write all of it (WGSL 8.5.1.3), and Apple GPUs do so: when 4
invocations wrote the 4 rows of a vec4 one component each, an Apple M4 kept only one of them.

#### `cell_quadratic_form`

`cell_quadratic_form` computes $u_x^\mathsf{T} M_c u_x$ and $u_x^\mathsf{T} s$ for each pixel $x$ of cell c, where
$M_c$ is the cell's matrix from `cell_gram` and $s$ is a vector with one value for each column of $\mathbf{U}$. From
them it computes, depending on the overridden variable `epilogue`, the mean and the normalizer of the standard
correlation images, the standard deviation of each pixel of $\mathbf{U}\mathbf{V}$, or a norm (Section 6.5). One
workgroup computes the 256 pixels of a cell, 4 per invocation, as in `cell_spmm`. It copies the entries of $s$ for the
cell's columns into workgroup memory, and the columns of $M_c$ in panels of 16 columns of all its rows. For each panel,
each invocation walks the tile columns and adds its 4 pixels' values of each tile column times the panel's row of that
column, which gives $M_c u_x$ at the panel's 16 columns. Then it adds the products of these values with the pixels'
values of the 16 tile columns to $u_x^\mathsf{T} M_c u_x$. As a result, the workgroup memory grows with the number of
columns of the largest cell, not with its square.

---

## 3. Motion Correction

masknmf corrects the motion of a raw movie in two steps. First, it computes a template, an image of the field of view,
and the shift that moves each frame onto the template. Rigid motion correction gives one shift for each frame, and
piecewise rigid motion correction gives one shift for each patch of each frame. Then masknmf applies the shifts at each
read of the movie (`RigidRegistrationArray`, `PiecewiseRigidRegistrationArray`). The subpackage `motion_correct/` runs
both steps on the GPU with masknmf's algorithm, in float32:

- `RigidMotionCorrector` and `PiecewiseRigidMotionCorrector` compute the template (`compute_template`) and the shifts
  (`motion_correct`). `motion_correct` returns masknmf's registration array of the raw movie.
- `MotionCorrection` applies the shifts of a registration array to the raw movie. For the compression, it writes the
  corrected movie in int16, in motion correction reads of the raw movie (Section 3.6). For the viewer, it corrects
  whole frames in float32 (Section 8).
- When the compression has one motion correction read, `MotionCorrectionWithEstimation` can compute the shifts in that
  read. Then the compression reads the raw movie once for both steps (Section 3.6).

Figure 36 shows the path from the raw movie to the corrected movie in tiles, which the compression reads (Section 2.1).
This section presents the raw movie on the GPU, the template, the two kinds of shifts, their application, and the
Python code.

![The path from the raw movie to the corrected movie in tiles](figures/motion_correction_overview.svg)

**Figure 36** The path from the raw movie to the corrected movie in tiles.

### 3.1 The Raw Movie on the GPU

A raw movie has 8-bit or 16-bit integers: `uint8`, `int8`, `uint16` or `int16` (`RAW_FORMATS`). WGSL has no 8-bit or
16-bit integer type. So `get_raw_bytes(frames)` first converts 8-bit values to int16. Then it gives the GPU two 16-bit
values in each 32-bit word. The first 16 bits of a word hold the value at an even index. The second 16 bits hold the
value at the next index. The frames follow each other, and each frame holds its rows one after the other. The following
code shows how a kernel reads the value at `index`:

```wgsl
let half = (input[index >> 1u] >> ((index & 1u) * 16u)) & 0xffffu;
let value = select(f32(half), f32(i32(half << 16u) >> 16u), raw_signed);
```

As shown, `index >> 1u` is the word of the value. For an odd index, the shift by 16 bits moves the second 16 bits of
the word to the first 16 bits, and `& 0xffffu` keeps them. For a signed movie (`raw_signed`), the shift to the top of
the word and the arithmetic shift back restore the sign.

`RawFrameUploader._upload` writes the bytes into the buffer `raw` with `queue.write_buffer`. wgpu keeps a copy of the
bytes in staging memory until the GPU copies them, at the next submit. So `_upload` waits for the GPU while the writes
in flight and the new write hold more than `upload_bytes` of staging memory. This limit is 512 MiB for the estimation
of the shifts (`MAX_PART_BYTES`), and 128 MiB for `MotionCorrection` (`MAX_CORRECTION_BYTES`).

**The lengths of the FFTs.** The FFTs of the motion correction have stages of radix 4, 2, 3, 5 and 7 (Section 3.3).
So their lengths have no other prime factors. masknmf's `next_fast_len(n)` gives the smallest such length of at least
`n` values. The estimation of the shifts pads a frame whose height or width has another prime factor to these lengths.
The rows below the frame are copies of its last row, and the columns to its right are copies of its last column.
Figure 37 shows a frame of 509 rows of 510 pixels in its window of 512 by 512 pixels.

![A frame of 509 rows of 510 pixels padded to 512 by 512 pixels](figures/padded_frame.svg)

**Figure 37** A frame of 509 rows of 510 pixels padded to 512 by 512 pixels.

The padding isn't stored. `real_fft_rows.wgsl` clamps the row `y` and the column `x` that it reads to the last row and
column of the frame:

```wgsl
let index = (t * height + min(y, height - 1u)) * width + min(x, width - 1u);
```

masknmf computes FFTs of any length and doesn't pad the frames for the estimation. So the shifts of such frames differ
a little from masknmf's. A test cropped a raw movie of 11,796 frames to 509 × 510 pixels. Its shifts differed from
masknmf's by 0.011 pixels on average and by 0.05 pixels at most. With the same padded frames, masknmf gave the same
shifts as the kernels. Frames of 512 by 512 pixels need no padding.

### 3.2 The Template

`compute_template(frames)` computes the template as masknmf's `compute_template` does, in four steps:

1. The first template is the median of each pixel over the first 500 frames (`TEMPLATE_FRAMES`), as
   `torch.quantile(frames, 0.5, dim=0)` computes it. With the argument `template`, the corrector starts from that
   template instead.
2. `get_frame_chunks` splits the movie into chunks of 200 consecutive frames (`num_frames_per_split`). The last chunk
   ends at the last frame, so it can overlap the chunk before it. `random.Random(seed).sample` selects 10 chunks
   (`num_splits_per_iteration`), or all chunks of a shorter movie. These are the chunks of masknmf's `random.sample`
   after `random.seed(seed)`.
3. For each selected chunk, the corrector estimates the shift of each frame onto the template (Section 3.3). Then it
   corrects the frames with these shifts (Section 3.5) and computes the mean of the corrected frames.
4. The new template is the median of each pixel over the 10 means, as `np.median` computes it.

Steps 2 to 4 are one iteration, and `compute_template` runs `num_iterations` of them, 3 by default. Each iteration
selects its own chunks. Figure 38 shows the steps for a movie of 11,796 frames, which has 59 chunks.

![The first template and the iterations of compute_template](figures/template_iterations.svg)

**Figure 38** The first template and the iterations of `compute_template`.

**The edges of the corrected frames.** In step 3, the corrector shifts the frames padded as in Section 3.1. Then it
replaces the rows and the columns that the shift moved in from beyond the edge of the frame, as masknmf's
`interpolate_to_border` does. For a shift of 2.3 rows down, rows 0, 1 and 2 of the corrected frame take the values of
row 3. For a shift of 2.3 rows up, the last two rows take the values of the third row from the end. The columns change
in the same way.

**The piecewise rigid template.** `PiecewiseRigidMotionCorrector.compute_template` first computes the template of a
rigid motion correction, with the defaults of masknmf's `RigidMotionCorrector`: 10 chunks of 200 frames and 3
iterations. Then it runs `num_iterations` more iterations, 1 by default. In these iterations, step 3 estimates and
applies the shifts of the patches (Section 3.4). It keeps the edges of the corrected frames, as masknmf's
`register_frames_pwrigid` does. One `random.Random(seed)` selects the chunks of all iterations.

**`pixel_median`.** `pixel_median.wgsl` computes the median of each pixel over a number of frames. For the first
template, these are the first 500 raw frames, and for a new template, the float32 means. A workgroup has 256
invocations and computes 8 pixels (`pixels_per_workgroup`). It performs three steps:

1. The invocations load the values of the 8 pixels in all frames into the workgroup variable `values`, one row of
   `n_padded` values for each pixel. `n_padded` is the number of frames rounded up to a power of two, and the values
   beyond the last frame are the largest f32. Adjacent invocations load adjacent pixels of a frame.
2. The invocations sort the values of each pixel with a bitonic sort. For each block size `k` = 2, 4, ..., `n_padded`,
   the sort has a step for each distance `k / 2`, `k / 4`, ..., 1. In a step, an invocation compares a value with the
   value at that distance, and swaps the two values if they're in the wrong order. A barrier follows each step. The
   largest f32 values go to the end of the row.
3. Invocation `j` of the first 8 writes the median of pixel `j`. This is the middle value, or for an even number of
   frames the mean of the two middle values `a <= b`. For the first template, it computes the mean as
   `torch.quantile` does, `b - (b - a) * 0.5`, and for a new template as `np.median` does, `(a + b) * 0.5`.

For 500 frames, `n_padded` is 512, and `values` holds 8 × 512 values, 16 KiB of workgroup memory.
`_compute_first_template` uploads the first 500 raw frames in bands of rows whose values fit 512 MiB
(`MAX_PART_BYTES`), and runs `pixel_median` on each band. 500 frames of 512 by 512 pixels need 250 MiB, so they're one
band.

**`chunk_mean`.** `chunk_mean.wgsl` computes the mean of the corrected frames of a chunk. `_correct_chunk_mean` corrects
the frames of a chunk in parts of at most 64 frames (`PART_FRAMES`), whose buffers fit 128 MiB each
(`MAX_CORRECTION_BYTES`), into float32 tiles (Section 2.1). After each part, `chunk_mean` runs with one invocation for
each pixel. The invocation adds the values of its pixel in the frames of the part to its sum in the buffer `sums`.
After the last part, it writes the sum divided by the number of frames of the chunk into `means`. The sum runs in
float32 in the order of the frames, as `np.mean` computes it. In the rigid iterations, the invocation reads the value
of a replaced row or column from the row or column that replaces it.

A chunk of 200 frames is one batch of the estimation of the shifts, of 300 frames by default (Section 3.6). If the raw
frames of the batch fit in one part of the estimation, the correction reads them from its buffer. Then the corrector
reads each chunk once. This is the case for frames of 512 by 512 pixels.

### 3.3 Rigid Shifts

`motion_correct(movie)` estimates the shift of each frame onto the template as masknmf's `estimate_rigid_shifts` does,
in batches of `batch_size` frames, 300 by default. The frames of a batch go to the GPU together. Their shifts depend on
each other through one value, the largest cross-correlation of the batch.

**The cross-correlation.** Let $\hat f$ be the 2D FFT of a padded frame (Section 3.1), and $\hat\tau$ the 2D FFT of the
padded template. The cross-correlation of the frame with the template is

```math
\operatorname{cc} = \operatorname{Re}\, \mathcal{F}^{-1}\big(\hat f\, \overline{\hat\tau}\big)
```

where $\mathcal{F}^{-1}$ is the inverse 2D FFT and the bar is the complex conjugate. Its value at a position (row,
column) tells how well the template matches the frame after the template moves by that many rows and columns. The
kernels compute it without the factor of the inverse FFT, one over the number of pixels of the padded frame. This
factor changes no maximum.

**The integer shift.** A row of the cross-correlation is valid if it is at most `max_shifts[0]`, or if it is one of
the last `max_shifts[0]` + 1 rows. A column is valid likewise with `max_shifts[1]`. A position is valid if its row and
its column are valid. The rows and columns at the end are negative shifts. masknmf sets the cross-correlation at the
invalid positions to −|`amax`|, where `amax` is the largest cross-correlation of all frames of the batch. The integer
shift of a frame is the first position, in row-major order, of its largest value. So a valid position wins, unless the
largest valid value is at most −|`amax`|. Figure 39 shows the valid positions of a padded frame of 512 by 512 pixels.

![The valid positions of the cross-correlation of a frame of 512 by 512 pixels](figures/valid_shifts.svg)

**Figure 39** The valid positions of the cross-correlation of a frame of 512 by 512 pixels, with `max_shifts`
(15, 15).

**The subpixel rounds.** Three rounds refine the integer shift to 0.001 pixels (`subpixel_shift_method`). Each round
evaluates the cross-correlation at the points of a grid around the current shift $s = (s_1, s_2)$. Then it moves the
shift to the point with the largest value. Round 1 has 13 × 13 points, with the offsets −0.6, −0.5, ..., 0.6 of a row
and of a column. Rounds 2 and 3 have 12 × 12 points, with the offsets −0.06 to 0.05 and −0.006 to 0.005. Figure 40
shows the grids. The inverse DFT gives the cross-correlation at a fractional shift:

```math
\operatorname{cc}(s) = \operatorname{Re} \sum_{\nu_1, \nu_2} \hat f(\nu_1, \nu_2)\, \overline{\hat\tau(\nu_1, \nu_2)}\,
e^{2\pi \mathrm{i}\, (\nu_1 s_1 + \nu_2 s_2)}
```

where $\nu_1$ and $\nu_2$ run over the FFT frequencies of the rows and of the columns (`torch.fft.fftfreq` of the padded
lengths). $\mathrm{i}$ is the imaginary unit.

![The grids of the three subpixel rounds](figures/subpixel_grids.svg)

**Figure 40** The grids of the three subpixel rounds.

masknmf prefers the center row and the center column of the grid. If the point of the center row in the column of the
maximum has the same value, masknmf keeps the center row. Then it keeps the center column likewise. After the last
round, a shift of at least half the padded length
becomes negative: masknmf subtracts the length. Then it clips the shift to `max_shifts` and changes its sign. So the
shift of the template onto the frame becomes the shift of the frame onto the template.

**The subpixel rounds in float32.** masknmf computes the rounds in complex128. The kernels compute them in float32, as
the differences of the cross-correlation to its value at the center $s_0$ of the grid. For the offsets
$\epsilon = (\epsilon_1, \epsilon_2)$ of a point of the grid, the difference is

```math
\operatorname{cc}(s_0 + \epsilon) - \operatorname{cc}(s_0) = \operatorname{Re} \sum_{\nu_1, \nu_2} \hat f\,
\overline{\hat\tau}\, e^{2\pi \mathrm{i}\, (\nu_1 s_{0,1} + \nu_2 s_{0,2})}\, \big(\phi_1 \phi_2 + \phi_1 + \phi_2\big)
```

with $\phi_1 = e^{2\pi \mathrm{i}\, \nu_1 \epsilon_1} - 1$ and $\phi_2 = e^{2\pi \mathrm{i}\, \nu_2 \epsilon_2} - 1$.
The differences have the same maximum as the cross-correlation. The term at $\nu_1 = \nu_2 = 0$, the largest term of the
cross-correlation, drops out, and float32 gives $\phi_1$ and $\phi_2$ with a small relative error. So the float32 sums
keep the small differences between the points of a grid. The kernels compute the sums in two steps. First, for each
column frequency $\nu_2$ and each row offset $\epsilon_1$ of the grid, they compute

```math
\Gamma(\nu_2) = \sum_{\nu_1} \hat f\, \overline{\hat\tau}\, e^{2\pi \mathrm{i}\, \nu_1 s_{0,1}}, \qquad
\Lambda_{\epsilon_1}(\nu_2) = \sum_{\nu_1} \hat f\, \overline{\hat\tau}\, e^{2\pi \mathrm{i}\, \nu_1 s_{0,1}}\, \phi_1
```

Then each difference is a sum over the column frequencies:

```math
\operatorname{cc}(s_0 + \epsilon) - \operatorname{cc}(s_0) = \operatorname{Re} \sum_{\nu_2}
e^{2\pi \mathrm{i}\, \nu_2 s_{0,2}}\, \Big(\phi_2 \big(\Lambda_{\epsilon_1}(\nu_2) + \Gamma(\nu_2)\big)
+ \Lambda_{\epsilon_1}(\nu_2)\Big)
```

**Results.** A test used a raw movie of 11,796 frames of 512 by 512 pixels. `RigidMotionCorrector` and masknmf on CUDA
each computed the template with seed 0, and then the shifts. 99.86% of the shifts on the Radeon 780M and 99.80% on the
RTX A1000 were equal to masknmf's. The others differed by at most 0.001 pixels, the step of the last round.

**The kernels.** Table 15 lists the kernels of the estimation of the shifts of a batch, in the order in which they run.

**Table 15** The kernels of the estimation of the shifts of a batch

| Kernel | Computes | Workgroups |
|---|---|---|
| `real_fft_rows` | The FFTs of the rows of the padded frames, the first half of each | One for each two rows and frame |
| `fft_columns` | The FFTs of the columns of these half spectra, times the conjugate half spectrum of the template: $\hat f\, \overline{\hat\tau}$ | One for each two columns and frame |
| `ifft_columns` | The inverse FFTs of the columns, 32 frames at a time | One for each two columns and frame |
| `cross_correlation_peaks` | The inverse FFTs of the rows, and the maxima of each row | One for each two rows and frame |
| `integer_shifts` | `amax` and the integer shift of each frame | One |
| `subpixel_sums` | $\Gamma$ and the values of $\Lambda$ of a round | One for each 64 column frequencies and frame |
| `subpixel_step` | The differences of a round, their maximum and the new shift | One for each frame |

**`fft.wgsl`.** The kernels of the motion correction share the FFTs of `fft.wgsl`, which `load_shader` appends to them
(`fft=True`). These are Stockham FFTs in workgroup memory, with stages of radix 4, 2, 3, 5 and 7. Each stage of radix
r combines r transforms into one transform r times as long. A kernel declares the workgroup variable `line`, with twice
`max_length` complex values for each line, where `max_length` is its longest transform. A stage reads the values of a
line from one half of the line, and writes its results into the other half. So the FFT of a line alternates between
the two halves. Figure 41 shows this. `transform(n, inverse, start, base, lid, n_invocations)` runs the stages of one
line with `n_invocations` invocations, and returns the start of the half that holds the result. A kernel with two
lines gives half of its invocations to each line.

![The two lines of workgroup memory of a kernel with two lines](figures/fft_line_halves.svg)

**Figure 41** The two lines of workgroup memory of a kernel with two lines.

**`real_fft_rows`.** Workgroup (y, t) of `real_fft_rows.wgsl` computes the FFTs of rows 2y and 2y + 1 of padded frame
t, with 128 invocations by default. It loads the two real rows as the real and imaginary parts of one complex row, and
computes the FFT of that row. Then it separates the FFTs of the two rows. Let U be the FFT of the complex row and n its
length. The FFT of row 2y is (U[k] + conj(U[n − k])) / 2, and the FFT of row 2y + 1 is (U[k] − conj(U[n − k])) / 2i.
Figure 42 shows this for rows of 8 values. The FFT of a real row is Hermitian. Its values after the first n / 2 + 1 are
the conjugates of the values before them, in reverse order. So the kernel writes only the first `n_half` = n / 2 + 1
values of each FFT into `spectrum`, a buffer of complex values with `padded_height` × `n_half` values for each frame.

![Two real rows as one complex row, and the first halves of their FFTs](figures/real_rows_spectra.svg)

**Figure 42** Two real rows of 8 values as one complex row, and the first halves of their FFTs.

**`fft_columns`.** Workgroup (c, t) of `fft_columns.wgsl` computes the FFTs of columns 2c and 2c + 1 of the half
spectrum of frame t, in place. Half of its 256 invocations compute each column. With `multiply_template`, it multiplies
each value by the conjugate of the half spectrum of the template. Then `spectrum` holds $\hat f\, \overline{\hat\tau}$
at the first `n_half` column frequencies. The two kernels compute the half spectrum of the template too, without
`multiply_template`, once for each new template. Where the workgroup memory of the device doesn't hold two columns, a
workgroup computes one column (`lines` 1), with the same results.

**`ifft_columns` and `cross_correlation_peaks`.** The entry point `ifft_columns` of `fft_columns.wgsl` computes the
inverse FFTs of the columns of 32 frames at a time (`PEAK_FRAMES`) into the buffer `columns`. Then workgroup (y, t) of
`cross_correlation_peaks.wgsl`, with 128 invocations, computes the inverse FFTs of rows 2y and 2y + 1 of frame t. A row
of `columns` is Hermitian, so its inverse FFT is real. The workgroup takes the values of the two full rows from their
first halves. It loads row 2y plus i times row 2y + 1 as one complex row. The real parts of its inverse FFT are row 2y
of the cross-correlation, and the imaginary parts are row 2y + 1. Then each invocation finds the maxima of its columns,
and a reduction over the invocations gives three values for each row:

- the maximum of the row
- the maximum of its valid columns, the lowest f32 for an invalid row
- the first valid column with that maximum

The workgroup writes them into `peaks`, one vec4 for each row of each frame (Figure 43). The reduction uses `line`
again, so a padded side of 2,048 pixels fits in 32 KiB of workgroup memory.

![The workgroup of two rows of cross_correlation_peaks, and the peaks of a frame](figures/correlation_peaks.svg)

**Figure 43** The workgroup of two rows of `cross_correlation_peaks`, and the peaks of a frame.

**`integer_shifts`.** One workgroup of 256 invocations computes the integer shifts of all frames of the batch from
`peaks`. First, the invocations reduce `amax`, the largest maximum of all rows of all frames. Then invocation t walks
the valid rows of frame t in increasing order. It keeps the largest maximum of the valid columns and its first
position. If this value is at most −|`amax`|, the first invalid position in row-major order (`first_invalid`) wins
instead, or the first of the two on a tie. The invocation writes the row and the column of the shift into
`batch_shifts`.

**`subpixel_sums` and `subpixel_step`.** Each round runs the two entry points of `subpixel_shifts.wgsl`. Workgroup
(l, t) of `subpixel_sums` computes $\Gamma$ and the values of $\Lambda$ for 64 column frequencies of frame t
(`wg_sums`), one frequency for each invocation. It loops over the row frequencies in chunks of 64 rows (`chunk`). For
each chunk, the invocations first compute $e^{2\pi \mathrm{i}\, \nu_1 s_{0,1}}$ and $\phi_1$ of its rows into workgroup
memory. The spectrum holds only the first `n_half` column frequencies. So the kernel gets the sums of the other columns
from those of the mirrored columns, as their conjugates. For an even padded height, the row of frequency −1/2 is its
own mirror, and the kernel computes its terms again. It writes the values of $\Lambda$ and $\Gamma$ of each column into
`sums`.

One workgroup of `subpixel_step` for each frame computes the differences of the round, one for each of its first
13 × 13 or 12 × 12 invocations. Each difference is a sum over the column frequencies, with Kahan's compensation.
Invocation 0 then picks the maximum as masknmf does, and writes the new shift into `batch_shifts`. After the last round,
it writes the final shift, wrapped, clipped and with the opposite sign, into the shifts of the movie.

The kernels compute the phases of $e^{2\pi \mathrm{i}\, \nu s}$ in turns, with the integer part of the shift modulo
the length (`exp_frequency`). So float32 keeps them accurate. The points of a grid come from workgroup
memory, because the NVIDIA compiler simplified `(h + spread[a]) - (h + spread[center])` to
`spread[a] - spread[center]`. This moved the points by up to half a float32 step of the shift.

### 3.4 Piecewise Rigid Shifts

`PiecewiseRigidMotionCorrector.motion_correct(movie)` estimates the shift of each patch of each frame onto the same
patch of the template, as masknmf's `_estimate_patchwise_rigid_shifts` does. For each batch, it first estimates the
rigid shifts of the frames (Section 3.3). Then it computes the cross-correlation of each patch with the patch of the
template. It searches the integer shift of the patch near the rigid shift of its frame. Three subpixel rounds follow,
as in Section 3.3. After the rounds, a shift of at least half the patch size becomes negative, and its sign changes.
masknmf doesn't clip the shifts of the patches.

**The patches.** masknmf's `compute_stride_routine` places the patches on each axis in three steps:

1. The number of patches is (`length` − `overlap`) // (`minimum_patch_size` − `overlap`), for the `length` of the
   axis, its `minimum_patch_size` (`minimum_patch_sizes`) and its `overlap` (`overlaps`).
2. Patch i starts at the floor of i (`length` − `overlap`) / `n_patches`.
3. The size of the patches is `length` minus the start of the last patch.

`get_patch_starts` repeats these steps with two changes. First, it rounds the size up to `next_fast_len`, so that the
FFTs of a patch have the radices of `fft.wgsl`. A patch that then crosses the end of the axis starts at `length` minus
the size. Second, it computes the starts in exact integer arithmetic. masknmf's float32 `linspace` gives one pixel
less for some starts: for 141 of 16,140 sides from 51 to 4,096 pixels with 4 sets of parameters. Figure 44 shows the
patches of a side of 512 pixels with the defaults, `minimum_patch_sizes` (50, 50) and `overlaps` (5, 5).

![The patches of a side of 512 pixels](figures/patch_layout.svg)

**Figure 44** The patches of a side of 512 pixels, with masknmf's default parameters.

masknmf's patches of this side have 52 pixels, and these patches have 54 pixels. A test used a raw movie of 11,796
frames of 512 by 512 pixels. On it, masknmf itself gave other patch shifts with 54 × 54 patches than with 52 × 52
patches. They differed by 0.25 pixels on average, by 0.084 pixels in the median and by 5.3 pixels at most.

**The window of the rigid shift.** The integer shift of a patch must be within `max_deviation_rigid` of the rigid
shift of its frame. The cross-correlation of a patch has the convention of the template, so the window is around the
rigid shift with the opposite sign. With $s_1$ the rigid row shift of the frame, masknmf computes the bounds of the
window of the rows in float32 as $-s_1 \mp$ `max_deviation_rigid[0]` + `patch_height` (`_valid_pixel_identifier`). A
row r of the cross-correlation of a patch is valid if r or r + `patch_height` is within these bounds, and a column
likewise. The other positions take the value −|`amax`|, where `amax` is the largest cross-correlation of all patches of
the batch. The integer shift is the first position of the largest value, as for the frames.

**Results.** A test compared the Python version with masknmf on CUDA, with the same 54 × 54 patches, on the raw movie
of 11,796 frames. The batches had 100 frames, because masknmf ran out of memory with 300 frames on the RTX A1000. On
both GPUs, the template differed from masknmf's by 7.7e-4 of its largest value. 87.3% of the patch shifts on the Radeon
780M and 82.7% on the RTX A1000 were equal to masknmf's. The mean differences were 2.8e-4 and 6.2e-4 pixels. With
masknmf's final template, 99.94% of the patch shifts were equal. The template of the piecewise rigid iteration is
sensitive. A small difference of the template can move the maximum of a weak patch to another local maximum. On the
movie cropped to 405 × 405 pixels, the template differed by 6.6e-6 of its largest value, and
97.8% of the patch shifts were equal.

**The kernels.** The estimation of the patches uses the kernels of Section 3.3, with one window for each patch
(`FFTWindows`). `real_fft_rows` reads patch w of frame t from its origin in the buffer `origins`, and writes spectrum
t × `n_patches` + w. `fft_columns` multiplies the spectrum by the conjugate spectrum of the same patch of the template,
and `ifft_columns` computes the inverse FFTs of its columns. Then `patch_shifts.wgsl` computes the integer shifts with
two entry points:

- `patch_peaks` has one workgroup for each patch, with 64 invocations by default. It computes the inverse FFTs of the
  rows of the patch two at a time, as `cross_correlation_peaks` does. It keeps the maximum of the patch, the largest
  value in the window, and the first position of that value in row-major order. A reduction over the invocations gives
  these three values, which the workgroup writes into `patch_peaks`, one vec4 for each patch.
- `patch_integer_shifts` has one workgroup of 256 invocations for the batch. It reduces `amax` over all patches of the
  batch, and gives each patch its integer shift, as `integer_shifts` does for a frame.

The subpixel rounds of `subpixel_shifts.wgsl` take each patch of each frame as one frame, with the patch size as the
padded length.

### 3.5 The Application of the Shifts

`MotionCorrection` applies the shifts of masknmf's registration array to the raw movie, as masknmf's
`RigidRegistrationArray` and `PiecewiseRigidRegistrationArray` do at a read of the movie. A read gives the rows
`first_row:last_row` of all frames, `registration[:, first_row:last_row, :]`. These rows are the band of the read.

**Rigid shifts.** masknmf shifts a frame by a fraction of a pixel. It multiplies the 2D FFT of the frame by a phase
ramp. With $f$ the frame in its window and $s = (s_1, s_2)$ its shift in rows and columns, the corrected frame $g$ is

```math
\hat{f} = \mathcal{F}(f), \qquad
\hat{g}(\nu_1, \nu_2) = \hat{f}(\nu_1, \nu_2)\, e^{-2\pi \mathrm{i}\, \nu_1 s_1}\, e^{-2\pi \mathrm{i}\, \nu_2 s_2}, \qquad
g = \operatorname{Re}\, \mathcal{F}^{-1}(\hat{g})
```

where $\mathcal{F}$ is the 2D FFT, and $\hat{f}$ and $\hat{g}$ are the FFTs of $f$ and $g$. $\nu_1$ and $\nu_2$ are the
FFT frequencies of the rows and of the columns of the window. The ramp is a product of a term for the rows and a term
for the columns. So the 2D shift is a 1D shift of every column, followed by a 1D shift of every row. `get_phase_ramps`
computes the ramps of each frame on the CPU in complex128, as masknmf does, and stores them in complex64. The ramps
include the factor 1 / n of each pair of transforms of length n.

**The window of a band.** masknmf's `RigidRegistrationArray` shifts a band in a window around it (`_window_bounds`).
On each axis, the window adds a guard band on each side. The guard band is the ceil of the largest absolute shift of
the movie on that axis, plus 12 pixels (`sinc_margin`). The length of the window is `next_fast_len` of the band plus
its two guard bands, and the band is in the middle of the window. The columns of a band are all columns of the frame.
The rows and the columns of the window beyond the frame are copies of the edge rows and columns of the frame. Figure 45
shows the window of a band of 96 rows.

![The window of a band of 96 rows of a frame of 512 by 512 pixels](figures/band_window.svg)

**Figure 45** The window of a band of 96 rows of a frame of 512 by 512 pixels.

The phase ramp shifts the window circularly. The guard bands hold the values that a shift moves across the edges of
the band, so the integer part of a shift is exact. The fractional part is a sinc interpolation over the whole window,
whose tails the window cuts. So the values of a band differ a little from those of whole frames, most near the edges of
the band. They depend on the band. A test compressed 1,000 frames of a raw movie of 512 by 512 pixels. One band of all
rows gave a rank of 3,241, and 5 bands a rank of 3,249.

**Piecewise rigid shifts.** The shift $s(x)$ of pixel $x$ is the bilinear interpolation of the shifts of the patches at
masknmf's normalized pixel centers. The corrected value of pixel $x$ is the bicubic interpolation of the raw frame $f$
at $x - s(x)$, as PyTorch's `grid_sample` computes it:

```math
g(x) = \sum_{\alpha=-1}^{2} \sum_{\beta=-1}^{2} \kappa(\delta_1 - \alpha)\, \kappa(\delta_2 - \beta)\;
f\big(\lfloor x - s(x) \rfloor + (\alpha, \beta)\big)
```

where $(\delta_1, \delta_2)$ is the fractional part of $x - s(x)$, and $\kappa$ is the cubic convolution kernel of
`grid_sample`, with the parameter −0.75. Figure 46 shows the 16 pixels that the interpolation weights. A pixel beyond
the frame takes the value of the nearest pixel of its edge. The interpolation of a band reads its rows and
`ceil(largest row shift) + 2` more rows on each side. So the values of a band are those of whole frames.

![The 16 pixels of the raw frame that the bicubic interpolation weights](figures/bicubic_taps.svg)

**Figure 46** The 16 pixels of the raw frame that the bicubic interpolation of pixel $x$ weights.

**The output.** For the compression, the kernels subtract `offset` from the corrected values, 32,768 for a uint16
movie, and round them to int16. They write the rows of the band with two values in each u32 (`int16_rows`).
`tile_frames.wgsl` copies these values into the tiles of the row groups of the compression (Section 2.1). The int16
rows have half the bytes of float32 rows. For the template and for the viewer, the kernels write float32 values in
tiles.

**`apply_rigid_shifts`.** `apply_rigid_shifts.wgsl` has two entry points, one for each 1D shift. Workgroup (x, t) of
`shift_columns` shifts columns 2x and 2x + 1 of frame t of a chunk. Workgroup (y, t) of `shift_rows` shifts rows 2y and
2y + 1 of frame t of `window_rows`, the buffer that `shift_columns` writes. Figure 47 shows the pixels of each
workgroup.

![The pixels that a workgroup of shift_columns and a workgroup of shift_rows shift](figures/shift_workgroups.svg)

**Figure 47** The pixels that a workgroup of `shift_columns` and a workgroup of `shift_rows` shift.

A workgroup of `shift_columns` has 128 invocations. It loads its two columns of the window as the real and imaginary
parts of one complex column. The rows of the window beyond the frame are copies of its edge rows. It computes the FFT
of that column, and separates the FFTs of the two columns as `real_fft_rows` does (Figure 42). Then it multiplies them
by the ramp of $s_1$, and computes two inverse FFTs, one in each line, with 64 invocations for each line. It writes the
rows of the band into `window_rows`, a buffer of complex values with `n_rows` × width values for each frame of the
chunk.

A workgroup of `shift_rows` has 256 invocations by default. It loads its two rows of `window_rows` into the two lines,
with the columns of the window beyond the frame copied from the edge columns. It computes their FFTs, with half of its
invocations for each line, and multiplies them by the ramp of $s_2$. The kernel keeps only the real part of an inverse
FFT. That real part is the inverse FFT of the Hermitian part of the spectrum. So `shift_rows` packs the Hermitian parts
of the two rows into one spectrum. One inverse FFT then gives the first row in its real parts, and the second row in
its imaginary parts. It writes the values of the columns of the frame as int16 rows, or as float32 tiles. Figure 48
shows the steps of both entry points.

![The steps of a workgroup of shift_columns and of a workgroup of shift_rows](figures/shift_steps.svg)

**Figure 48** The steps of a workgroup of `shift_columns` and of a workgroup of `shift_rows`.

Some devices have too little workgroup memory for two lines of the window. There, the same computation runs with one
line in four entry points: `shift_columns_forward`, `shift_columns_inverse`, `shift_rows_forward` and
`shift_rows_inverse`. The spectra go through the buffer `spectra` between them, and the results are the same.

**`apply_pwrigid_shifts`.** `apply_pwrigid_shifts.wgsl` uses no workgroup memory. With `int16_rows`, each invocation
computes the two pixels of one u32 of a row of the band, and else one pixel. An invocation interpolates the shift of
its pixel from the shifts of the patches. Then it samples the 16 pixels of the raw frame around the shifted position.

**`tile_frames`.** `tile_frames.wgsl` copies the int16 rows of a chunk into the tiles of a part of a row group, one u32
of the tiles for each invocation (`int16_values`, `int16_rows`). The columns of a part beyond the frame get 0.

### 3.6 Python

The following code runs the motion correction:

```python
corrector = RigidMotionCorrector(max_shifts=(15, 15))   # or PiecewiseRigidMotionCorrector()
corrector.compute_template(raw_movie)                   # [n_frames, height, width], 8-bit or 16-bit integers
registration = corrector.motion_correct(raw_movie)      # a masknmf RigidRegistrationArray
registration.export("motion_correction.hdf5")           # masknmf's HDF5 file of the motion correction
compression = Compressor().compress(registration, seed=0)
```

As shown, the corrector computes the template and the shifts, and `motion_correct` returns masknmf's registration
array of the raw movie. The `Compressor` corrects the movie of a registration array in its motion correction reads
(Section 4). Table 16 lists the parameters of the two correctors.

**Table 16** The parameters of `RigidMotionCorrector` and `PiecewiseRigidMotionCorrector`

| Parameter | Default | Description |
|---|---|---|
| `max_shifts` | (15, 15) | `RigidMotionCorrector`: the largest shifts in rows and in columns |
| `max_rigid_shifts` | (15, 15) | `PiecewiseRigidMotionCorrector`: the largest rigid shifts of the frames |
| `minimum_patch_sizes` | (50, 50) | The smallest height and width of a patch |
| `overlaps` | (5, 5) | The rows and the columns that adjacent patches share at least |
| `max_deviation_rigid` | (2, 2) | The largest difference of the shift of a patch from the rigid shift of its frame |
| `template` | `None` | The template [height, width], or `None` for `compute_template` to compute it |
| `batch_size` | 300 | The frames whose shifts are estimated together |

`compute_template(frames, num_splits_per_iteration=10, num_frames_per_split=200, num_iterations, seed=0)` runs the
steps of Section 3.2, with `num_iterations` 3 for rigid shifts and 1 for piecewise rigid shifts.
`motion_correct(movie, on_batch=None)` computes the template first if there is none. With `on_batch`, it calls
`on_batch(raw, start, n, shifts)` for each batch after the GPU work of the batch. `raw` is the buffer of the raw frames
of the batch, and `shifts` holds their shifts. `get_estimation_bytes(frames)` gives the bytes of the GPU buffers of
`motion_correct` with `on_batch`, or `None` if the raw frames of a batch don't fit in one part, which `on_batch` needs.

**Batches and parts.** `motion_correct` estimates the shifts of a batch with the buffers of Table 17. Each buffer of a
part holds at most 512 MiB (`MAX_PART_BYTES`) and fits in one storage buffer binding. `_estimate_shifts` sends a batch
to the GPU in parts of frames whose raw frames and spectra fit in such a buffer. Figure 49 shows the two passes over
the parts. With one part, the raw frames and the spectra of the first pass serve the subpixel rounds too. With more
than one part, the second pass comes after the integer shifts of all frames of the batch. It reads, uploads and
transforms the frames of each part again. A batch of 300 frames of 512 by 512 pixels is one part.

![The two passes over the parts of a batch](figures/batch_parts.svg)

**Figure 49** The two passes over the parts of a batch.

**Table 17** The buffers of the estimation of the shifts of a batch, and their bytes for 300 frames of 512 by 512 pixels

| Buffer | Holds | Bytes |
|---|---|---|
| `template` | The template, float32 | 1.0 MiB |
| `template_spectrum` | The half spectrum of the padded template | 1.0 MiB |
| `raw` | The raw frames of a part, two values in each u32 | 150 MiB |
| `spectrum` | The half spectra of the frames of a part, times the conjugate half spectrum of the template | 301 MiB |
| `columns` | The inverse FFTs of the columns of 32 frames | 32 MiB |
| `peaks` | One vec4 for each row of each frame | 2.3 MiB |
| `batch_shifts` | The shift of each frame of the batch, during the rounds | 2.3 KiB |
| `frames_subpixel_sums` | $\Gamma$ and the values of $\Lambda$ of each column of each frame of a part | 16 MiB |
| `shifts` | The shift of each frame of the movie | 8 bytes for each frame |

The staging memory of the uploads holds at most 512 MiB more (Section 3.1). The piecewise rigid estimation adds the
buffers of the patches. These hold the spectra of the patches of the template and the patch shifts of the frames. They
also hold the peaks, the shifts and the sums of the patches of a batch. The spectra and the inverse column FFTs of the
patches use the buffers `spectrum` and `columns` of the rigid estimation, which grow if the patches need more. The
patches of a batch go to the GPU in parts whose spectra fit in 512 MiB, and whose patches fit in one dispatch.

**`MotionCorrection`.** `MotionCorrection(registration)` takes masknmf's rigid or piecewise rigid registration array of
a raw movie of 8-bit or 16-bit integers, which `supports_registration` checks. Table 18 lists its members.

**Table 18** The members of `MotionCorrection`

| Member | Description |
|---|---|
| `correct(groups, part_first_cols, part_width)` | One motion correction read. `groups` holds `(first_row, n_rows, parts)` for each row group of the read. A part holds `part_width` columns from its column of `part_first_cols`, int16 values in tiles (Section 2.1). The band of the read is the rows of all its row groups. |
| `correct_frames(out, frames=None)` | masknmf's corrected whole frames of `frames`, all frames by default, float32 in tiles, into the buffer `out`. `MotionCorrectedFrames` uses it (Section 8). |
| `offset` | 32,768 for a uint16 movie, else 0. `correct` subtracts it from the values before it rounds them to int16. |

`correct` reads the raw frames of its band in chunks, as `movie[start:stop, first:last]`. The rows `first:last` hold
the band and the rows that its window or its interpolation reads (Section 3.5). Each buffer of a chunk holds at most
128 MiB (`MAX_CORRECTION_BYTES`) and fits in one binding. For each chunk, `correct` uploads the raw frames and records
the shift kernels. Then it records `tile_frames` for each part of each row group, and submits without waiting for the
GPU. So `correct` reads and uploads the next chunk while the GPU corrects this one.

**Motion correction reads.** The compression holds the motion corrected movie as int16 values in tiles, in row groups:
groups of consecutive rows of blocks (Section 4). `get_motion_correction_reads` gives the row groups of each motion
correction read. A read holds as many consecutive row groups as fit in the GPU memory with the largest of their
stages, at least one. The compression counts 640 MiB for the motion correction in each stage (`CORRECTION_BYTES`).
Each of the four buffers of a chunk gets 128 MiB. These are the raw frames, the rows of the window, the spectra with one
line and the corrected rows. The last 128 MiB are the staging memory of the uploads. One `correct` fills the row groups
of a read, and then the compression decomposes them. Figure 50 shows the reads of a movie of 6 row groups.

![The motion correction reads of the row groups of the compression](figures/motion_correction_reads.svg)

**Figure 50** The motion correction reads of the row groups of the compression.

The values of rigid shifts depend on the bands of the reads (Section 3.5). The number of reads depends on the GPU
memory. So the compression of the same movie on two GPUs can have other bands, with other values near their edges.

**The estimation in the read.** `Compressor.compress(movie, seed, motion_corrector=corrector)` compresses a raw movie
whose shifts the corrector estimates. If the corrector has no template, `compress` computes it first. If the movie has
one motion correction read and the buffers of the estimation fit beside it (`get_estimation_bytes`), a
`MotionCorrectionWithEstimation` estimates the shifts in that read. Else the corrector estimates the shifts first
(`motion_correct`), and a `MotionCorrection` of the result corrects the reads. In both cases, `compress` returns the
registration array and the compression.

The first `correct` of a `MotionCorrectionWithEstimation` runs `motion_correct` with `on_batch`. For each batch,
`on_batch` gets the buffer of the raw frames of the batch, which the estimation uploaded, and corrects these frames
from that buffer. So the compression reads the raw movie once for both steps. The first read must hold all rows.
masknmf's rigid window depends on the largest shift of all frames. The estimation knows this shift only after the last
batch. So each batch uses the window of the largest shifts so far. The values depend on the largest shifts only
through the lengths of the window, which are `next_fast_len` lengths. After the last batch, `correct` reads and
corrects again the frames that a window of other lengths corrected (Figure 51). The values are then those of a
`MotionCorrection` of the registration array. The piecewise rigid values of a band don't depend on the largest shift,
so `correct` reads no frame twice.

![The batches of the estimation in the read, and the windows that correct them](figures/estimation_in_read.svg)

**Figure 51** The batches of the estimation in the read, and the windows that correct them.

---

## 4. Compression

`Compressor` in `compress/_compressor.py` computes masknmf's compression (`CompressStrategy`, `pmd_decomposition`) with
its default parameters, without spatial or temporal averaging, frame weighting or denoisers. With a pixel weighting
(`Compressor(pixel_weighting=...)`), it decomposes the blocks as masknmf does with its `pixel_weighting`. With a
`SplineDetrender` (`Compressor(detrender=...)`), the trace of each pixel is detrended before the blocks are decomposed,
as masknmf does. This needs a float32 movie, not the int16 values of the GPU motion correction. This section presents
the math of the compression, its kernels, the Python code that runs them, and the two filters of a compression.

### Math

**Detrending.** With a `SplineDetrender`, masknmf's `MaximinSplineDetrend`, the trace of each pixel is replaced by the
trace minus its trend. The trend is the least squares fit, by a B-spline basis $B$ over the frames, of the lower
envelope of the trace: the trace smoothed by a Gaussian, then its rolling minimum and then the rolling maximum of that,
over `window` frames. With `edge_mode` "mirror", the default, each of the three stages reflects the trace at its ends.
With `edge_mode` "line", masknmf's choice for its 1p pipeline, the trace is extended once at each end by 2 `half_window`
+ `radius` frames, and the stages run without other extensions. The extension is the point reflection of the trace
about $a$, the value at the end frame of the least squares line through the last max(2, `half_window`) frames at that
end: frame $-j$ is $2a - y(j)$. A rising or falling trend then continues past the end, where reflected values would
bend it.

**Pixel statistics.** For each pixel $x$, masknmf computes the mean $\mu_x$, and an estimate $\sigma_x$ of the standard
deviation of the noise from the correlation of consecutive frames:

```math
\mu_x = \frac{1}{T}\sum_t y_x(t), \qquad
\sigma_x^2 = \frac{1}{T}\sum_t \big(y_x(t) - \mu_x\big)^2
- \frac{1}{T-1}\sum_{t \ge 1} \big(y_x(t) - \mu_x\big)\big(y_x(t-1) - \mu_x\big)
```

with guards for values close to 0. The normalized movie is $(y_x(t) - \mu_x)/\sigma_x$.

**Blocks.** The frame is covered by blocks of 32-by-32 pixels that overlap by 16 pixels, 961 blocks for 512-by-512
pixels (`get_block_starts`). In this section, $X$ denotes one block of the normalized movie, a 1024-by-$T$ matrix with
one row for each pixel of the block. masknmf decomposes each block into at most 20 components, with a randomized SVD of
25 random columns:

1. The sketch $S_1 = X\Omega$, where $\Omega$ is a $T$-by-25 matrix of standard normal values, 20 columns and 5 more
   (`N_OVERSAMPLES`), and $Q$ from the QR decomposition of $S_1$. Then 4 power iterations (`N_POWER_ITERATIONS`,
   masknmf's `num_power_iters` of `truncated_random_svd`): $Z$ from the QR decomposition of $X^\mathsf{T} Q$, a
   $T$-by-25 matrix, and $Q$ from the QR decomposition of $X Z$. With each iteration, the span of $Q$ approaches the
   span of the left singular vectors of the 25 largest singular values of $X$ (Halko, Martinsson and Tropp,
   Algorithm 4.4). Each iteration costs two more products with the block.
2. The projection $P_1 = Q^\mathsf{T} X$, a 25-by-$T$ matrix, and its SVD, computed from the Gram matrix
   $P_1 P_1^\mathsf{T}$.
3. The temporal basis $D$. masknmf projects $P_1$ onto its left singular vectors of the 20 largest singular values,
   drops the rows of the projection whose standard deviation is 0, subtracts the mean of each row, and keeps the right
   singular vectors of the result until the sum of their squared singular values, computed in float32, reaches the total
   (its PCA with `explained_var_cutoff` 1). The rows of $D$ are orthonormal.
4. The sketch $S_2 = X D^\mathsf{T}$, and $O$, its left singular vectors of nonzero singular values.
5. The projection of the block onto $D$, $O O^\mathsf{T} X D^\mathsf{T} D = O M D$ with $M = O^\mathsf{T} S_2$. With
   the SVD $M = U_M \Sigma_M V_M^\mathsf{T}$, whose factors $U_M$, $\Sigma_M$ and $V_M$ belong to this step and aren't
   $\mathbf{U}$ or $\mathbf{V}$, the spatial components of the block are $O U_M$ and its temporal components are
   $\Sigma_M V_M^\mathsf{T} D$, for the nonzero singular values. $M$ is small, and $O^\mathsf{T} S_2$ needs no other
   product with the block.
6. The selection. A component is kept if its spatial roughness and its temporal roughness are below two thresholds,
   until `max_consecutive_failures` components fail, and if its spatial and temporal standard deviations are above
   $10^{-6}$. The spatial roughness is the mean absolute difference of neighboring pixels, counted as masknmf counts
   them, over the mean absolute value. The temporal roughness of a temporal component $z$ is

   ```math
   \mathrm{roughness}(z) = \frac{\frac{1}{T-2}\sum_t \lvert z(t-1) + z(t+1) - 2z(t) \rvert}
   {\frac{1}{T}\sum_t \lvert z(t) \rvert}
   ```

**Pixel weighting.** With a pixel weighting, let $W$ be the diagonal matrix of the weights of the pixels of a block.
masknmf computes steps 1 to 4 for the weighted block $W X$: the sketches $W X \Omega$ and $W X Z$, the projections, $D$,
and $O$ from the left singular vectors of $W S_2$. Step 5 projects the block without weights, $M = O^\mathsf{T} S_2$, so
$U_M$ isn't the identity. The pixels of weight 0 get spatial components of 0. masknmf's pipelines weight the
compression with the shift mask of their motion correction (`construct_moco_template`): 0 on the rows and the columns
at the edges of the frame into which the shifts move pixels from outside the frame, 1 on the other pixels.

**Thresholds.** masknmf decomposes 250 blocks of standard normal noise into one component each, in the same way, without
weights. The thresholds are the 5th percentiles (`sim_conf`) of their spatial and temporal roughness.

**Assembly.** $\mathbf{U}$ has the kept spatial components of each block, weighted by masknmf's block weights, which are
largest at the center of a block, and divided by the sum of the weights at each pixel. The local projector
$\mathbf{U}_{\mathrm{proj}}$ (`spatial_compressed_local_projector`) has them without weights. $\mathbf{V}$ has the
temporal components of all blocks. With a detrender, the trend coefficients of the pixels and the trend basis, centered
over the frames, are `spatial_trend_basis` and `temporal_trend_basis`, and the mean of the trend is added to the mean
image.

### Kernels

This part presents the kernels of the compression in the order in which they run: the detrending, the pixel
statistics, the random matrices, the products with the blocks, and the kernels that finish the decomposition of the
blocks.

**Detrending.** `SplineDetrender.encode` in `core/_detrend.py` detrends traces in place. `maximin.wgsl` computes the
envelope $y$ of each trace. The coefficients of its trend are $c = (B^\mathsf{T} B)^{-1} B^\mathsf{T} y$, which masknmf
computes as the product of the solve matrix $(B^\mathsf{T} B)^{-1} B^\mathsf{T}$ with $y$. The kernels compute them
from the values of $B$ that can be nonzero: at each frame, 4 consecutive functions of the basis.

1. `block_products` of `spline_coefficients.wgsl` sums $B_{ti} y_t$ over each block of 64 frames for the functions $i$
   of the block, one invocation per function, trace and block. `block_sums` adds the sums of the blocks of each
   function into $r = B^\mathsf{T} y$. Function $i$ can be nonzero on about 4 knot intervals.
2. `band_solve_traces` of `spline_solve.wgsl` solves $L L^\mathsf{T} c = r$. $L$ is the Cholesky factor of the band of
   $B^\mathsf{T} B$, which `band_cholesky` computes in float32 when the detrender is created.
3. `subtract_trend.wgsl` replaces each envelope with $y - B c$. Then `block_products` and `block_sums` compute
   $B^\mathsf{T} (y - B c)$, and `band_solve_corrections` solves for the correction and adds it to $c$: one step of
   iterative refinement. Without it, the coefficients had up to 4 times the error of masknmf's float32 product with
   the solve matrix, with it at most 0.8 times (`sanity_check_detrend.py`).
4. `subtract_trend.wgsl` subtracts the trends $B c$, one invocation per value. For traces in rows, the kernel config
   can replace it with `subtract_trend_rows.wgsl` (Section 1.8).

`maximin` cuts each trace into segments of equal length, of the length that the kernel config gives (Section 1.8), and
workgroup (s, n) computes segment s of the envelope of trace n. Without tuned lengths, the segments have at most 1,536
frames. The Gaussian has 2 `radius` + 1 taps, where `radius` is three times its standard deviation,
rounded down and at least 1. The rolling windows have 2 `half_window` + 1 frames, where `half_window` is half of
`window`, rounded down. The rolling minimum and maximum of a segment need the trace from 2 `half_window` + `radius`
frames before the segment to as many frames after it: the halos of the segment. Figure 52 shows what workgroup (1, n)
reads and writes. With "line" edges (the override `line_edges`), the stages index the trace extended by
2 `half_window` + `radius` frames at each end, `n_extended` frames, without reflections. A workgroup whose halo reaches
past an end computes $a$ once, as the sum of the first or last `n_anchor` frames times the weights of the least squares
line (the buffer `anchor`), and reads $2a - y(j)$ there.

![A trace in segments, the halos of segment 1, and the envelope that its workgroup writes](figures/maximin_segments.svg)

**Figure 52** A trace in segments, the halos of segment 1, and the envelope that its workgroup writes.

The workgroup computes each stage in workgroup memory, in two arrays `a` and `b` of at most 8,000 floats, and moves the
values between them. Their length `capacity` is the largest extent of the stages, rounded up to a multiple of 8 floats
(`CAPACITY_MULTIPLE`) where the workgroup memory holds it: the browser version's WebKit 27.2 zeroes each workgroup
variable at the start of each workgroup with a loop over its bytes, which took up to 12 times as long on an Apple M4 for
sizes that are not multiples of 32 bytes. Figure 53 shows the stages.

![The stages of a workgroup of maximin](figures/maximin_stages.svg)

**Figure 53** The stages of a workgroup of `maximin`.

The rolling minimum is computed by doublings. After doubling d, counted from 0, position q of the array holds the
minimum of the $2^{d+1}$ values from q, and the minimum over a window is the minimum of two such runs of values that
cover it. Figure 54 shows this for a window of 11 values, which needs three doublings.

![The doublings of the rolling minimum](figures/rolling_min_doublings.svg)

**Figure 54** The doublings of the rolling minimum.

The doublings run in passes: a pass reads the values from one of the two arrays and writes its results into the other,
and a `workgroupBarrier` separates it from the next pass. With at least three doublings, the first pass runs doublings
0 to 2 in registers: each invocation reads 16 consecutive values and writes the minimums of the 9 runs of 8 values that
start at the first 9 of them. Each later pass runs two doublings: it takes the minimum of 4 runs that follow each other,
which gives a run 4 times as long. When one doubling is left, the last pass runs it. The rolling maximum runs in the
same way.

**Pixel statistics.** `pixel_statistics.wgsl` computes $\mu_x$ and $\sigma_x$. Each invocation computes one pixel, so
the 16 invocations of a tile (Section 2.1) read its 16 pixels in one frame, then in the next frame (Figure 25). It sums
over the frames in three levels, over 64 frames, over 16 of these sums and over all of them, which keeps the rounding
error of float32 sums small.

**Random matrices.** A batch is the set of blocks that one call of `_decompose_blocks` decomposes: the blocks of one
group of consecutive rows of blocks, or the 250 noise blocks ([Python](#python-1)). `normal.wgsl` writes
$\Omega^\mathsf{T}$ for all blocks of a batch with `random.wgsl`, one invocation per value. The rows of a block are rows
of one larger matrix, so the values of a block don't depend on the batch.

**Products with the blocks.** `block_products.wgsl` multiplies all blocks of a batch with small matrices, in one
dispatch per product, or for `block_sketch` in one or more dispatches, each followed by `sketch_split_sums`. It reads
the movie in tiles (Section 2.1) and normalizes each value as it reads it. Table 19 lists
its entry points.

**Table 19** Entry points of `block_products.wgsl`

| Entry point | Computes | Invocations |
|---|---|---|
| `block_sketch` | The sums of the sketches $S_1 = X\Omega$, $X Z$ of the power iterations and $S_2 = X D^\mathsf{T}$ over each split of 1,024 frames, one row for each pixel of a block | One for each two pixels and split |
| `sketch_split_sums` | The sketches, the sums of the splits of `block_sketch` in order | One for each 4 columns of a pixel |
| `block_projection` | The projection $Q^\mathsf{T} X$, one row for each column of $Q$ and one column for each frame: $(X^\mathsf{T} Q)^\mathsf{T}$ in the power iterations, then $P_1$ | One for each two frames |
| `noise_projection` | The projections of the noise blocks | One for each two frames |

`block_sketch` divides the frames into splits of 1,024 frames, as a GEMM divides its sum (split-K). Workgroup (c, s)
computes chunk c of 512 pixels of a block over split s, two pixels per invocation: invocation i computes pixels i and
i + 256 of the 512. A block of 32-by-32 pixels takes 2 workgroups in each split. Figure 55 shows them.

![The 2 workgroups of block_sketch that compute a block](figures/block_sketch_workgroups.svg)

**Figure 55** The 2 workgroups of `block_sketch` that compute a block in a split, and the two pixels of invocation 0.

An invocation loops over the 1,024 frames of its split in steps of 16. With `prefetch_words`, it loads its two pixels
in the next 16 frames while it multiplies the current 16 by the values of $\Omega$ or $D$ (`block_sketch_prefetch` of
the kernel config). These values depend only on the block and the step, so they're the same for the whole workgroup,
and the GPU reads them with scalar loads. The invocation multiplies each value that it loads with both of its pixels.
It sums over 64 frames, then the 16 sums of 64 frames of its split, and writes these sums to `split_sums`.
`sketch_split_sums` then adds the splits of each value in order. These are the same sums in the same order as one loop
over all frames with sums over 64 frames, over 1,024 frames and in total, so the sketches have the same bits. With the
splits, a dispatch of 16 blocks has 32 workgroups for each 1,024 frames instead of 32 in total, and an invocation holds
two levels of sums instead of three. On a movie of 192 x 192 pixels and 6,000 frames in dispatches of 16 blocks,
`block_sketch` took 44% less time on the RTX A1000 and 22% less on the Radeon 780M. A dispatch has as many chunks as
their split sums fit in 64 MiB (`get_sketch_dispatches`). `get_sketch_chunks` orders the chunks by the rows of the
frame that their pixels lie in, so that the workgroups that read the same rows of the movie run at about the same time.
For the noise blocks, the values of $X$ are generated with `random.wgsl`.

`block_projection` computes the projection $P_1$. Workgroup (b, f) computes the frames 512f to 512f + 511 of block b of
the batch, two per invocation: invocation i computes the frames 512f + i and 512f + 256 + i. An invocation loops over
the 32 rows of the block. A row of a block is two tiles, and the invocation reads the words of both tiles in its two
frames, so adjacent invocations read adjacent 32 bytes of the same tiles. Figure 56 shows what a workgroup and one of
its invocations read.

![The tiles of a block that a workgroup of block_projection reads](figures/block_projection_reads.svg)

**Figure 56** The tiles of a block that a workgroup of `block_projection` reads.

The values of $Q$ that a pixel multiplies are the same for the whole workgroup, and an invocation multiplies each value
that it loads with the pixel in both of its frames. With `prefetch_rows` (`block_projection_prefetch` of the kernel
config), an invocation loads the next row of the block while it multiplies the current row. `noise_projection` computes
the projections of the noise blocks. Each invocation computes two frames, generates the values of $X$ in registers, and
holds its sums in registers, as `block_projection` does. With the sums in arrays that its loops indexed, it took 28
times longer on the RTX A1000 and 1.7 times longer on the Radeon 780M, with the same values.

**Factorizations, Gram matrices and rows.** These kernels finish the decomposition of the blocks:

- `block_qr.wgsl` computes $Q$ of the QR decompositions with Householder reflections, as LAPACK's `sgeqr2` and
  `sorg2r`, which masknmf's `torch.linalg.qr` runs. Step $j$ reflects column $j$ onto a multiple of the unit vector
  $e_j$, and $Q$ is the product of the 25 reflections applied to the first 25 columns of the identity, from the last
  reflection to the first. $Q$ is orthonormal to float32 precision, also for a block of rank less than 25. Its entry
  point `block_qr` computes $Q$ of each sketch $S_1$ and $X Z$, one workgroup per block. Each invocation holds 4 rows
  of the block in registers, 8 `vec4` per row, and the products of a column with all columns are summed over the
  workgroup at once. With a pixel weighting, `block_qr` multiplies each row of the sketch by the weight of its pixel
  when it loads the row, and writes $W Q$, whose products with $X$ are those of $Q$ with $W X$. The other entry points
  compute $Z$ from $X^\mathsf{T} Q$, which has one row per frame, by a tree of QR decompositions (TSQR): the frames in
  leaves of at most 1,024 rows, then the $R$ factors of up to
  $\lfloor 1024 / 25 \rfloor = 40$ children stacked in each parent, up to one root. `tsqr_leaves` replaces each leaf by
  its $Q$, and `tsqr_nodes` replaces the $R$ factors of the children of each parent by the blocks of 25 rows of the $Q$
  of their stack. `tsqr_apply_nodes` and `tsqr_apply_leaves` then multiply each block by the block of its parent, from
  the root down: $X^\mathsf{T} Q$ is the product of the $Q$ of the leaves, the $Q$ of the parents and the $R$ of the
  root. For 3,000 frames, the 3 leaves of a block have one parent, the root.
- `cell_gram.wgsl` computes the Gram matrices $P_1 P_1^\mathsf{T}$ of all blocks of a batch (Section 2.4).
  `_encode_block_gram` gives the rows of $P_1$ of each block to it as if they were the columns of a cell. The 25 rows,
  padded to 28, have 28 submatrices of 4-by-4 values on and above the diagonal, so one workgroup computes the Gram
  matrix of one block of the movie in 9 groups of 28 invocations, which split the columns of each chunk as in
  Section 2.4.
- `row_sums.wgsl` computes the sums of the rows of $P_1$, from which the means of step 3 follow. Each workgroup sums one
  row, 4 values per invocation and then with `workgroup_sum` (Section 1.6).
- `block_pca.wgsl` computes steps 2 and 3 from the Gram matrix and the sums of the rows of $P_1$. The eigenvectors and
  the eigenvalues of the Gram matrix give the left singular vectors and the singular values of $P_1$. The
  eigendecomposition of the centered Gram matrix of the projection gives masknmf's PCA, with its cutoff summed in
  float32 as numpy sums it. The eigendecompositions are cyclic Jacobi sweeps in float32, one workgroup per block. The
  kernel writes the coefficients of $D$ for `rows_combination`, and the number of rows of $D$ of each block.
- `rows_combination.wgsl` multiplies a sparse matrix in CSR format, which stores the columns and the values of the
  nonzero entries of each row, with dense rows. It computes $D$ from the rows of $P_1$ and a row of ones, which
  subtracts the means, and the temporal components $\Sigma_M V_M^\mathsf{T} D$ from the rows of $D$. Each invocation
  computes 4 consecutive values of a row, and the entries of the sparse matrix that it reads are the same for the whole
  workgroup.
- `block_svd.wgsl` computes steps 4 and 5 from the sketch $S_2$, with a one-sided Jacobi SVD (Hestenes) in float32: it
  rotates pairs of columns of $S_2$ until every pair is orthogonal to float32 precision. The singular values are the
  norms of the columns, and $V$ is the product of the rotations. Because $M = O^\mathsf{T} S_2 = \Sigma V^\mathsf{T}$,
  the left singular vectors of $M$ are the identity: the spatial components are $O$, the normalized columns in
  descending order of their singular values, and the temporal components are $\Sigma V^\mathsf{T} D$. The pairs of a
  step have no column in common (the circle method), so a step rotates all of them at once. One workgroup computes one
  block, and the products of the columns of `pair_batch` pairs are summed over the workgroup at once: 12, or 9 with
  32,768 bytes of workgroup memory. With a pixel weighting, the kernel rotates the columns of $W S_2$ and writes $O$.
  Then it sums $M^\mathsf{T} = S_2^\mathsf{T} O$ over the workgroup and rotates the columns of $M^\mathsf{T}$ in the
  same way: the rotated columns are $V_M \Sigma_M$, and the product of the rotations is $U_M$. It writes the spatial
  components $O U_M$ and the coefficients $\Sigma_M V_M^\mathsf{T}$. $M^\mathsf{T}$ has as many columns as $O$, so it
  gives as many singular values as masknmf's SVD in step 5. The columns of $M$ would give one value for each row of
  $D$, the extra ones from rounding errors.
- `row_roughness.wgsl` computes the sums of the temporal roughness and of the standard deviation of each temporal
  component, one workgroup per component.
- `tile_frames.wgsl` writes float32 frames in tiles (Section 2.1), for a movie that isn't motion corrected on the GPU.
  Each invocation writes one value. For a movie that is motion corrected on the GPU, it copies the int16 rows of the
  motion correction into the tiles (Section 3.5).

All these kernels of a batch run in one GPU stage, in float32. The spatial roughness and the selection run on the CPU
in float64, from the spatial components and the sums of `row_roughness`, which `_decompose_blocks` reads back at the end
of the stage.

### Python

The following code shows how the `Compressor` is used:

```python
shift_mask = construct_moco_template(registration.shifts.cpu().numpy(), registration.shape[1:])  # masknmf's
compressor = Compressor(pixel_weighting=shift_mask)  # CompressStrategy's defaults: 32 x 32 blocks, 20 components
compression_array = compressor.compress(registration, seed=0)  # a masknmf CompressionArray
compression = CompressionBuffers(get_compression(compression_array))
```

As shown, `Compressor` uses the defaults of masknmf's `CompressStrategy`: blocks of 32-by-32 pixels and at most 20
components per block. The shift mask is the pixel weighting of masknmf's pipelines after their motion correction. With
`motion_corrector`, `Compressor.compress(dataset, seed, motion_corrector)` takes a raw movie and returns the
registration array of the corrector with the compression (Section 3.6). It weights the pixels with the shift mask of
the shifts that it estimates, times `pixel_weighting` if there is one (`_get_pixel_weighting`). `compress` runs four
steps:

1. `_decompose_movie` splits the blocks into row groups: groups of consecutive rows of blocks (`get_movie_layout`). A
   row group holds as many rows of blocks as fit in 2 GiB (`MAX_ROW_GROUP_BYTES`). Its columns of blocks are in parts
   of one storage buffer binding each, at most 8. For a float32 movie, two consecutive row groups and the other buffers
   of a stage must fit in the GPU memory, less 512 MiB. `measure_device_memory` measures the GPU memory.
   `_write_tiled_movie` reads float32 frames and writes them with `tile_frames`. If `dataset` is a registration array
   that `MotionCorrection` supports, or with `motion_corrector`, the movie is int16. Then one row group must fit with
   the buffers of a stage and of the motion correction. `MotionCorrection.correct` writes the row groups of each motion
   correction read (Section 3.6). Both write the movie in tiles (Section 2.1). For each group, the detrender, if there is one, detrends the rows of the
   group in place (`SplineDetrender.encode`) and keeps the trend coefficients of their pixels. Then `pixel_statistics`
   runs, and then `_decompose_blocks`.
2. `_get_roughness_statistics` runs `_decompose_blocks` with one component on the 250 noise blocks. Their `BlockData`
   has `noise=True` and the seeds of `get_seeds`.
3. `_run_stages` runs the two as generators of GPU stages. In each round, it records and submits the next stage of each
   generator, and then reads the results of both, so that the work of one on the CPU overlaps the work of the other on
   the GPU.
4. `_select_components` selects the components, and `compress` assembles $\mathbf{U}$, $\mathbf{V}$ and
   $\mathbf{U}_{\mathrm{proj}}$ as masknmf does and returns a masknmf `CompressionArray`, with the trend when there is
   a detrender.

`_decompose_blocks(key, data, rank, seed, first_block=0)` is a generator. Its `yield` returns the command encoder of the
GPU stage of the batch and the buffers to read after it, and receives their contents. The power iterations run in the
same stage: `_encode_tsqr` encodes the kernels of the TSQR of each iteration, for the levels of the tree that
`get_tsqr_levels` gives. Figure 57 shows the kernels of the stage and the work on the CPU after it.

![The kernels of the GPU stage of a batch of blocks and the work on the CPU after it](figures/compression_stages.svg)

**Figure 57** The kernels of the GPU stage of a batch of blocks and the work on the CPU after it.

`BlockData` holds the inputs of the kernels of a batch: the movie, the pixel statistics, the offsets of the blocks, the
chunks of 512 pixels of `block_sketch` in the order of `get_sketch_chunks`, in one buffer for each dispatch
(`get_sketch_dispatches`), and with a pixel weighting the weights of the pixels of each block. `BlockDecomposition`
holds the result of a batch. `_get_block_csr` builds the sparse matrices of `rows_combination`, and
`get_spatial_roughness` and `get_temporal_roughness` compute masknmf's roughness statistics.

### Filtered Compression

masknmf's 1p pipeline first demixes a filtered copy of the compression (Section 7). `CompressionFilters` in
`compress/_filters.py` computes masknmf's two filters of a compression (`masknmf.demixing.filters`). Both change
$\mathbf{V}$, the mean image and the noise image, and keep $\mathbf{U}$ and $\mathbf{U}_{\mathrm{proj}}$.

**Global signal filter.** masknmf's `filter_global_signal_compression_array` removes the $r_g$ largest components of the
movie, where $r_g$ = `rank`. A randomized SVD of $\mathbf{U}\mathbf{V}$ with $r_g + 5$ random columns $\Omega$ finds
them: $Q$ from the QR decomposition of $\mathbf{U}\mathbf{V}\Omega$, the SVD $L\,\operatorname{diag}(s)\,R$ of
$B = Q^\mathsf{T}\mathbf{U}\mathbf{V}$, and $G = QL$, of which the first $r_g$ columns of $G$ and rows of $R$ are kept.
The filter subtracts their projection onto the spatial basis from $\mathbf{V}$ and centers the result over the frames:

```math
\mathbf{V}' = \mathbf{V} - \mathbf{U}_{\mathrm{proj}}^\mathsf{T} \big(G\,\operatorname{diag}(s)\big) R, \qquad
\mathbf{V}'' = \mathbf{V}' - \bar{v}'\,\mathbf{1}^\mathsf{T}
```

where $\bar{v}'$ holds the means of the rows of $\mathbf{V}'$. The new mean image is $\mathbf{U}\bar{v}'$, and the noise
image doesn't change.

**Spatial highpass filter.** masknmf's `spatial_filter_compressed_array` filters each frame. Frame $t$ is first
rescaled with the noise image $\sigma$ and the mean image $\mu$ of the compression, as masknmf's `CompressionArray`
rescales its frames: the rescaled frame is $x_t = \sigma \odot \mathbf{U}\mathbf{V}_{:,t} + \mu$, where $\odot$ is the
product pixel by pixel. It's filtered with the kernel $I - K$, where $I$ keeps each pixel and $K$ is a normalized
Gaussian of standard deviation `filter_sigma` that reaches `int(3 * filter_sigma)` pixels from its center, with the
frame's edges reflected, and clipped at 0. The new $\mathbf{V}$ is the projection of the filtered frames $f_t$ onto the
spatial basis, centered over the frames, where $K * x_t$ is the convolution of $x_t$ with $K$:

```math
f_t = \max\big(0,\ x_t - K * x_t\big), \qquad
\mathbf{V}'_{:,t} = \mathbf{U}_{\mathrm{proj}}^\mathsf{T} f_t, \qquad
\mathbf{V}'' = \mathbf{V}' - \bar{v}'\,\mathbf{1}^\mathsf{T}
```

where $\bar{v}'$ holds the means of the rows of $\mathbf{V}'$. The new mean image is $\mathbf{U}\bar{v}'$, and the noise
image is 1 at every pixel.

**Kernels.** The global signal filter runs the kernels of Figure 58, with the factorizations on the CPU between them.

![The kernels of the global signal filter](figures/global_filter_flow.svg)

**Figure 58** The kernels of the global signal filter.

- `normal.wgsl` writes $\Omega^\mathsf{T}$, `gemm_nt.wgsl` computes $\mathbf{V}\Omega$, and `cell_spmm.wgsl`
  (Section 2.4) multiplies it by $\mathbf{U}$, which gives $(\mathbf{U}\mathbf{V}\Omega)^\mathsf{T}$ for the QR
  decomposition on the CPU.
- `cell_spmm_t.wgsl` and `col_reduce.wgsl` (Section 2.4) compute $\mathbf{U}^\mathsf{T} Q$. `transpose.wgsl` writes the
  transposes of $\mathbf{U}^\mathsf{T} Q$ and of $\mathbf{V}$, so that `gemm_nt.wgsl` computes
  $B = (\mathbf{U}^\mathsf{T} Q)^\mathsf{T} \mathbf{V}$ with the sum over the columns of $\mathbf{U}$ along rows. The
  sum runs in splits of 256 columns of $\mathbf{U}$, each added into $B$ (`accumulate_splits`, Section 1.5), for
  accuracy over the large rank of $\mathbf{U}$. `transpose` moves the values through a square of 16-by-16 values in
  workgroup memory, one value per invocation, so that both its reads and its writes are consecutive in memory. The SVD
  of $B$ runs on the CPU in float64.
- `cell_spmm_t` and `col_reduce` then compute $\mathbf{U}_{\mathrm{proj}}^\mathsf{T} (G\,\operatorname{diag}(s))$,
  `row_sums.wgsl` computes the sums of the rows of $\mathbf{V}$, from which $\bar{v}'$ follows, and
  `rows_combination.wgsl` computes $\mathbf{V}''$ from $\mathbf{V}$, the rows of $R$ and a row of ones.

The spatial highpass filter runs in batches of frames: a multiple of 8 frames that fits in 256 MiB. Figure 59 shows its
kernels.

![The kernels of the spatial highpass filter](figures/highpass_flow.svg)

**Figure 59** The kernels of the spatial highpass filter.

- For a batch, `gather_columns.wgsl` takes the batch's columns of $\mathbf{V}$, `cell_spmm.wgsl` computes the frames
  $\mathbf{U}\mathbf{V}_{:,t}$, and `highpass.wgsl` filters them, one invocation per pixel. $K$ is the outer product of
  a 1D Gaussian with itself, so the entry point `blur_rows` rescales the frames and blurs their rows with the 1D
  Gaussian, and the entry point `highpass` blurs the columns of the result and writes $f_t$ over the frames.
  `cell_spmm_t` and `col_reduce` project the filtered frames, and `transpose.wgsl` writes the projections into the rows
  of $\mathbf{V}'^\mathsf{T}$. After the last batch, `transpose` gives $\mathbf{V}'$, and `row_sums` and
  `rows_combination` center it.
- For both filters, `cell_spmm` computes the new mean image $\mathbf{U}\bar{v}'$.

**Python.** The following code shows how the filters are used:

```python
filters = CompressionFilters()
compression, results = filters.filter_global_signal(compression, results, rank=20, num_oversamples=5)
compression, results = filters.filter_spatial_highpass(compression, results, filter_sigma=5)
```

As shown, `filter_global_signal(compression, compression_results, rank=3, num_oversamples=5, seed=0, omega=None)` and
`filter_spatial_highpass(compression, compression_results, filter_sigma=3)` take a compression as its
`CompressionBuffers` and its results, and return the filtered compression in the same two forms. The new
`CompressionBuffers` shares $\mathbf{U}$, $\mathbf{U}_{\mathrm{proj}}$ and their structures with the old one
(`CompressionBuffers.with_temporal`), and the new results have no trend, as masknmf's filtered `CompressionArray`s
don't. The global signal filter draws $\Omega$ on the GPU from `seed`, or takes it as `omega`.

---

## 5. Initialization

`Demixer.initialize_signals` in `demix/_demixer.py` computes masknmf's superpixel initialization. It finds new signals
in the residual of the signals of the last pass, or in $\mathbf{U}\mathbf{V}$ before the first pass of the demixing.
masknmf demixes in passes, and a pass is an initialization of signals, such as this one, followed by one run of
`Demixer.demix` (Section 6.1). This section presents the math of the initialization, its kernels, the Python code that
runs them, and the custom initialization, which starts from given signals instead of superpixels.

### Math

**Robust noise term.** $\eta$ is the 0.1 quantile, over the pixels, of the standard deviation of $\mathbf{U}\mathbf{V}$
over the frames. The correlation images of Section 6.5 use it too.

**Residual traces.** The residual trace of pixel $x$ is

```math
e_x(t) = u_x^\mathsf{T} \big(\mathbf{V} - q_0 q_1\big)_{:,t} - \sum_i a_{xi}\, c_i(t)
```

where the sum runs over the signals of the last pass, and the ring term $q_0 q_1$ is only subtracted with
`carry_background`. Before the first pass, there are no signals, and $e_x(t) = u_x^\mathsf{T} \mathbf{V}_{:,t}$. With a
`SplineDetrender`, each residual trace is detrended first (Section 4).

**Kept frames.** masknmf keeps the frames in which the residual trace deviates from its median by at least $\theta$
times its median absolute deviation, where $\theta$ is `mad_threshold`:

```math
\mathcal{K}_x = \big\lbrace t : \lvert e_x(t) - \operatorname{med}(e_x) \rvert
\ge \theta \operatorname{MAD}(e_x) \big\rbrace
```

Both medians are lower medians: of an even number of values, the median is the smaller of the two middle values. With
the sign `positive`, only the kept frames above the median remain, and with `negative`, only those below it. With
$\theta = 0$, every frame is kept, whatever the sign.

**Normalized traces.** On the kept frames, the trace is centered and normalized with the robust noise term, and on the
other frames it's 0:

```math
\tilde{e}_x(t) = \frac{e_x(t) - \operatorname{mean}_{\mathcal{K}_x}(e_x)}
{\sqrt{\sum_{t' \in \mathcal{K}_x} \big(e_x(t') - \operatorname{mean}_{\mathcal{K}_x}(e_x)\big)^2 + T \eta^2}}
\quad \text{for } t \in \mathcal{K}_x
```

where $\operatorname{mean}_{\mathcal{K}_x}(e_x)$ is the mean of the trace over the kept frames.

**Local correlation image.** The value of the image at pixel $x$ is the mean of
$\sum_t \tilde{e}_x(t)\, \tilde{e}_{x'}(t)$ over the pixels $x'$ adjacent to $x$: the 8 pixels around it, or fewer at
the edges of the frame.

**Superpixels.** The peaks of the image are the pixels whose value is the largest of the 7-by-7 window around them
(`min_peak_distance` 3) and above `mad_correlation_threshold` (0.9). The window is cut at the edges of the frame, and
the pixels on the border of the frame count as 0. Each peak becomes a superpixel: a signal of one pixel, with a
footprint of 1 at the peak and a trace of zeros. One temporal and one spatial HALS update without a ring term then fit
the signals of the last pass and the superpixels together (Sections 6.3 and 6.4).

**Baseline of the fit.** Before each of the two updates, masknmf sets the static baseline to
$b = z - \mathbf{A}\bar{c}$, where $\bar{c}$ holds the means $\bar{c}_i$ of the current traces.
$z = \mathbf{U}\bar{v} - \mathbf{A}\bar{c}$ is computed once, from the traces before the updates, and $\bar{v}$ holds
the means of the rows of $\mathbf{V}$.

**Pure superpixels.** masknmf then selects the pure superpixels in each patch of 100-by-100 pixels (`patch_size`), where
a superpixel belongs to the patch that contains its peak. It divides the trace of each superpixel by its L1 norm, and
selects traces by successive projection: it selects the trace whose norm after the projection out of the traces already
selected, relative to its norm before, is the largest, as long as that ratio is above `residual_threshold` (0.3). The
selection needs only the Gram matrix of the traces of the patch and their L1 norms.

### Kernels

This part presents the kernels of the initialization in the order in which they run: the kernels of the local
correlation image, then `local_peaks`, `a_spmv` and `trace_products`. $\eta$ is computed once, when the `Demixer` is
created, by `CorrelationImages` (Section 6.5): `cell_gram` and `cell_quadratic_form` (Section 2.4) and `row_sums`
(Section 4) compute the standard deviation of $\mathbf{U}\mathbf{V}$ at each pixel, and the CPU takes the quantile.

**The local correlation image.** `LocalCorrelationImage` in `demix/_local_correlation.py` computes the image one band at
a time. A band is one row of cells: 16 rows of pixels of the frame. The buffer `traces` holds the residual traces of the
pixels of one band, one row of `n_frames_padded` values for each pixel, the pixels row by row, so its size grows with
the width of the frame and not with its height. Figure 60 shows the bands of a frame.

![The bands of a frame](figures/local_correlation_bands.svg)

**Figure 60** The bands of a frame.

For each band, four kernels compute the sums of $\tilde{e}_x(t)\, \tilde{e}_{x'}(t)$ for the pixels of the band, and
after the last band, `neighbor_average` computes the image. Table 20 lists these kernels in the order in which they run.
`LocalCorrelationImage` requires subgroups of at least 32 invocations, and at most 32,768 frames. For a movie of more
than 20,000 frames, the `Demixer` computes the image of windows of 10,000 frames that overlap by half, each with a
`LocalCorrelationImage` of its frames of $\mathbf{V}$, and keeps the largest value of each pixel over the windows
(`WindowedCorrelationImage` in `demix/_windows.py`). A shorter movie gets the image of all its frames, as in masknmf:
the windows cost 1.5 to 2 times that image, and help only for neurons that are active in a small part of a long
movie. The argument `window_frames` of the `Demixer`, the `OutOfCoreDemixer` and the pipelines gives other windows
(`get_window_frames`): a movie of at most `window_frames` frames gets the image of all its frames.

**Table 20** Kernels of the local correlation image

| Kernel | Computes | Workgroups |
|---|---|---|
| `subtract_ring` | $\mathbf{V} - q_0 q_1$, once for the image, when the signals have a ring term | One for each 256 vec4s of frames and 8 rows |
| `residual_traces` | The residual traces $e_x$ of the pixels of the band | One for each 32 frames and cell of the band |
| `SplineDetrender.encode` | The detrended residual traces, with a detrender (Section 4) | As in Section 4 |
| `trace_statistics` | The median, the threshold $\theta \operatorname{MAD}$, the mean over the kept frames and the normalizer of each residual trace | One for each trace |
| `neighbor_correlations` | The sums of $\tilde{e}_x(t)\, \tilde{e}_{x'}(t)$ of each pixel of the band with four of its neighbors | One for each range of frames and cell of the band |
| `neighbor_average` | The mean over the neighbors of each pixel: the local correlation image | One for each 256 pixels |

**`subtract_ring`.** `subtract_ring.wgsl` writes $\mathbf{V} - q_0 q_1$ into a buffer of the size of $\mathbf{V}$, which
`residual_traces` reads in place of $\mathbf{V}$. Each invocation computes one vec4 of frames of 8 rows, so that each
vec4 of $q_1$ that it reads serves 8 rows. The values of $q_0$ that it reads are the same for the whole workgroup.

**`residual_traces`.** `residual_traces.wgsl` computes the residual traces of the pixels of a band. Workgroup (f, c) has
128 invocations and computes frames 32f to 32f + 31 of the 256 pixels of cell c of the band. Invocation `lid` computes
two pixels of the cell, half a cell apart: pixels `lid` and `lid` + 128 of the cell, numbered row by row. Figure 61
shows the pixels of each invocation.

![The pixels of a cell and the invocations of residual_traces that compute them](figures/residual_traces_pixels.svg)

**Figure 61** The pixels of a cell and the invocations of `residual_traces` that compute them.

The workgroup first copies the values of $\mathbf{V} - q_0 q_1$ that the cell needs into the workgroup variable
`v_chunk`: for each column of $\mathbf{U}$ of the cell (Section 2.2), frames 32f to 32f + 31 of its row of
$\mathbf{V} - q_0 q_1$, as 8 vec4s. Figure 62 shows `v_chunk`.

![v_chunk in workgroup memory and the tile columns that invocation 1 reads](figures/residual_traces_v_chunk.svg)

**Figure 62** `v_chunk` in workgroup memory, and the tile columns that invocation 1 of `residual_traces` reads.

After a `workgroupBarrier`, each invocation walks the tile columns of the cell. For each tile column, it reads the
values of its two pixels and adds their products with the column's 8 vec4s of `v_chunk` to its sums, 8 vec4s for each
pixel: 16 FMAs on vec4s for each tile column. In this way, each value of `v_chunk` that an invocation reads serves both
of its pixels. Then the invocation subtracts $a_{xi}\, c_i(t)$ for the entries of $\mathbf{A}$ at each of its pixels
(`pixel_ptr`, Section 2.3), and writes the 32 frames of both pixels into `traces`.

**`trace_statistics`.** `trace_statistics.wgsl` computes the statistics of the residual traces of a band. One workgroup
computes one trace and holds it in registers: each invocation holds at most 8 vec4s of frames, its slots. The workgroup
has `wg_size` invocations, the smallest power of two of at least 64 for which 8 slots per invocation hold the trace, and
invocation `lid` holds the vec4s `lid`, `lid` + `wg_size`, `lid` + 2 `wg_size`, and so on. An example will make this
clear. A trace of 4,096 frames is 1,024 vec4s, so the workgroup has 128 invocations, and each holds 8 vec4s. Figure 63
shows the slots of the invocations.

![The slots of the invocations of trace_statistics for a trace of 4,096 frames](figures/trace_statistics_slots.svg)

**Figure 63** The slots of the invocations of `trace_statistics` for a trace of 4,096 frames.

The workgroup holds the values as 32-bit keys whose order is the order of the floats, so that it can compare them as
integers, and the frames beyond the trace get the largest key. A workgroup performs five steps:

1. Each invocation loads its slots of the trace and converts them to keys.
2. The workgroup finds the median $\operatorname{med}(e_x)$ of the trace.
3. Each invocation replaces its keys by those of $\lvert e_x(t) - \operatorname{med}(e_x) \rvert$, and records the
   frames below the median in a bit mask. The workgroup finds the median of the new keys, $\operatorname{MAD}(e_x)$, and
   multiplies it by $\theta$, which gives the threshold.
4. The workgroup sums the trace over the kept frames, which gives the mean, and then the squares of the differences from
   the mean, which give the normalizer: the inverse of the denominator of $\tilde{e}_x$. Its function `workgroup_sum`
   adds the values of each subgroup with `subgroupAdd`, and then the sums of the subgroups through workgroup memory.
5. Invocation 0 writes the median, the threshold, the mean and the normalizer of the trace to `stats`.

With $\theta = 0$, steps 2 and 3 are skipped. A median is the key at position ⌊(T − 1)/2⌋ of the keys in increasing
order, counted from 0, and the workgroup finds it without sorting the keys. The function `kth_smallest(k, lid)`
determines the bits of the key at position `k` one at a time, from the highest bit down. For each bit, the candidate is
the bits found so far, with this bit set and the lower bits cleared. Every invocation counts its keys below the
candidate, and the counts are added over the workgroup. If at most `k` keys are below the candidate, the bit is 1, and
otherwise it's 0. Table 21 shows the four steps for 8 keys of 4 bits, 3, 9, 4, 12, 7, 1, 10 and 6, and position 3.

**Table 21** The steps of `kth_smallest` for position 3 among 8 keys of 4 bits

| Bit | Candidate | Keys below the candidate | Bit of the result |
|---|---|---|---|
| 3 | 1000 = 8 | 3, 4, 7, 1 and 6: 5 keys | 0 |
| 2 | 0100 = 4 | 3 and 1: 2 keys | 1 |
| 1 | 0110 = 6 | 3, 4 and 1: 3 keys | 1 |
| 0 | 0111 = 7 | 3, 4, 1 and 6: 4 keys | 0 |

As shown, the result is 0110 = 6. The keys in increasing order are 1, 3, 4, 6, 7, 9, 10 and 12, and 6 is at position 3.
A count compares every key of the trace. For this reason, after 12 bits, if at most `wg_size` keys share the 12 bits
found so far, the workgroup moves these keys into the workgroup variable `active_keys`, one for each invocation, and
each later count compares one key per invocation.

**`neighbor_correlations` and `neighbor_average`.** `neighbor_correlations.wgsl` computes the sums
$\sum_t \tilde{e}_x(t)\, \tilde{e}_{x'}(t)$ of each pixel $x$ of a band with four of its neighbors $x'$: the pixels to
its left, above, above left and above right. Every pair of adjacent pixels is one of these four for one of its two
pixels, so the sum of each pair is computed once. Figure 64 shows the 8 neighbors of a pixel, and where the sum of each
of them with the pixel is stored.

![The 8 neighbors of pixel x and where their sums with x are stored](figures/neighbor_pairs.svg)

**Figure 64** The 8 neighbors of pixel $x$ and where their sums with $x$ are stored.

The frames are split into 8 ranges of consecutive frames (`n_frame_groups`). Workgroup (g, c) has 256 invocations, one
for each pixel of cell c of the band, and sums over range g of the frames. It copies the values of the pixels of the
cell, of the row above the cell and of the columns to its left and right, a region of 17 by 18 pixels, into the
workgroup variable `values`, `chunk4` vec4s of frames at a time: 8, which take 39,168 bytes, or 6 on a device with
32,768 bytes of workgroup memory. The sums are the same for every `chunk4`. As it copies the values, it computes
$\tilde{e}$ from the statistics of `trace_statistics`. Figure 65 shows the region.

![The region of a workgroup of neighbor_correlations in workgroup memory](figures/neighbor_correlations_region.svg)

**Figure 65** The region of a workgroup of `neighbor_correlations` in workgroup memory.

After a `workgroupBarrier`, each invocation reads the values of its pixel and of its four neighbors, and adds their
products to its four sums: 4 FMAs on vec4s for each vec4 of frames. At the end, it writes the four sums to `partial`,
one vec4 for each pixel and range of frames. The row above a band is the last row of the previous band. After each band,
`copy_buffer_to_buffer` copies the last row of `traces` and of `stats` into `carry_traces` and `carry_stats` for the
next band (Figure 60).

`neighbor_average.wgsl` has one invocation for each pixel. It adds the sums of the 8 ranges of frames in `partial`, and
divides the total of the 4 sums stored at the pixel and of the 4 sums stored at its neighbors to its right, below, below
left and below right (Figure 64) by the number of its neighbors inside the frame.

**Peaks, baseline and pure superpixels.** These kernels finish the initialization:

- `local_peaks.wgsl` marks the peaks of the image, one invocation per pixel, which compares the value of its pixel with
  the values of the 7-by-7 window around it.
- `row_sums.wgsl` sums the traces over the frames (Section 4), and `a_spmv.wgsl` subtracts $\mathbf{A}\bar{c}$ from an
  image, where $\bar{c}$ holds the means of the traces, one invocation per pixel, from the entries of $\mathbf{A}$ at
  the pixel (`pixel_ptr`, Section 2.3). It computes $z$ from the mean image $\mathbf{U}\bar{v}$, and then the baseline
  $b$ from $z$.
- `trace_products.wgsl` computes the dot products of the traces of the superpixels of each patch with each other, and of
  each trace with itself, for the Gram matrices of the patches. One workgroup computes the products of one trace with
  the traces of the superpixels that follow it in its patch, 4 at a time. Each invocation adds the products of every
  256th vec4 of frames, and `workgroup_sum` adds them over the workgroup (Section 1.6).

### Python

The following code shows how the initialization is used:

```python
demixer = Demixer(compression, compression_results)  # compression_results from load_compression
signals = demixer.initialize_signals()               # the signals of the last pass, then the pure superpixels
image, superpixels, pure = demixer.get_superpixels()
```

As shown, `get_superpixels()` returns the local correlation image, the peaks of the superpixels and the peaks of the
pure superpixels of the last call.

`initialize_signals(mad_threshold=1, mad_correlation_threshold=0.9, min_peak_distance=3, residual_threshold=0.3,
patch_size=(100, 100), detrender=None, sign="unconstrained", carry_background=False)` runs six steps:

1. Without `carry_background`, it takes the signals of the last pass without their ring term.
2. `LocalCorrelationImage.compute(noise, mad_threshold, sign, signals, detrender)` computes the local correlation image
   on the first call, after a pass, and when `mad_threshold` or `carry_background` changed since the last call. masknmf
   ignores a change of `sign` or `detrender`. `noise` is $\eta$, `CorrelationImages.robust_noise`.
3. `_get_superpixels` runs `local_peaks` and reads the peaks back.
4. `_update_superpixels` appends the superpixels to the signals with `_extend_signals`, calls `HALS.set_signals`, and
   records `row_sums`, `a_spmv`, `HALS.temporal_update` and `HALS.spatial_update` in one command encoder.
5. `_select_pure_superpixels` builds the patches and the pairs of superpixels of each patch on the CPU (`get_patches`,
   `get_patch_pairs`), computes the products of their traces with `trace_products`, and selects the pure superpixels
   with `select_pure_superpixels`, which runs `successive_projection` in float64 for each patch.
6. It appends the pure superpixels to the signals of the last pass with `_extend_signals`, and copies their footprints
   and traces from the fit with `encode_copy`. With `carry_background`, the new signals keep the ring term of the old
   ones.

Figure 66 shows the kernels of these steps.

![The kernels of initialize_signals](figures/initialization_flow.svg)

**Figure 66** The kernels of `initialize_signals`.

### Custom Initialization

`Demixer.initialize_signals_custom(spatial_footprints, temporal_footprints, c_nonneg=True)` computes masknmf's custom
initialization (`_initialize_signals_custom`, `process_custom_signals`): the new signals are given as footprints and
traces instead of superpixels. The 1p pipeline uses it to start the demixing of the compression from the signals that it
found on the filtered compression (Section 7).

**Math.** In this part, $\mathbf{A}$ and $\mathbf{C}$ are the footprints and the traces of the new signals. The entries
of the footprints, explicit zeros included, are their supports. masknmf first scales the traces to the movie. It fits a
scale $m_i$ for each trace and a baseline $b$ that minimize

```math
\big\lVert \mathbf{U}\mathbf{V} - \mathbf{A}\,\operatorname{diag}(m)\,\mathbf{C} - b\,\mathbf{1}^\mathsf{T} \big\rVert^2
```

(`alternating_least_squares_affine_fit`). It starts from $m = \mathbf{1}$ and $b = \mathbf{1}$ and repeats two steps 25
times. The first step is a coordinate descent on the scales, group by group, with each scale clipped at 0 with
`c_nonneg`:

```math
m_i \leftarrow m_i + \frac{(a_i^\mathsf{T} \mathbf{U}\mathbf{V}) \cdot c_i - (a_i \cdot b)(c_i \cdot \mathbf{1})
- \sum_j (a_i \cdot a_j)(c_i \cdot c_j)\, m_j}{\lVert a_i \rVert^2\, \lVert c_i \rVert^2}
```

The second step sets the baseline of these scales, the mean over the frames of the rest of the movie:

```math
b = \frac{1}{T}\big(\mathbf{U}\mathbf{V} - \mathbf{A}\,\operatorname{diag}(m)\,\mathbf{C}\big)\mathbf{1}
```

The groups are masknmf's colors of the overlap graph of $\mathbf{A}$, in groups of at most 1,500 signals (Section 2.3),
and the signals of a group take their steps together. The traces become $m_i c_i$, and the signals whose scaled trace is
0 are dropped.

**Python.** One GEMM on the GPU computes $W = \mathbf{V}\mathbf{C}^\mathsf{T}$ over the frames, in 8 splits added into
$W$ (`accumulate_splits`, Section 1.5), so that
$(a_i^\mathsf{T} \mathbf{U}\mathbf{V}) \cdot c_i = (a_i^\mathsf{T} \mathbf{U})\, W_{:,i}$, with
$a_i^\mathsf{T} \mathbf{U}$ from the rows of $\mathbf{U}$ at the pixels of the supports. Everything else runs on the CPU
in float64 (`_fit_affine_scales`), with $a_i \cdot b$ from the mean of $\mathbf{U}\mathbf{V}$ over the frames, which
`CorrelationImages` holds. The new signals follow the signals of the last pass, without their ring term, as masknmf's
`append_signals` places them, and $b$ is 0. masknmf's initialization without traces is not ported.

---

## 6. Demixing

This section presents the demixing. Section 6.1 presents a pass and its iterations, Section 6.2 the ring model of the
background, Sections 6.3 and 6.4 the HALS updates of the footprints and the traces, Section 6.5 the updates of the
supports, and Section 6.6 the outputs at the end of a pass.

### 6.1 A Pass

masknmf demixes in passes. A pass is an initialization of signals (Section 5) followed by one run of `Demixer.demix`,
which runs `maxiter` iterations and then computes the outputs of the pass. `Demixer.demix(signals, maxiter=25, ...)` is
a generator: each call of `next` runs one iteration, and the call after the last iteration computes the outputs of the
pass. The following code shows how a pass is run:

```python
iterations = demixer.demix(signals)
for iteration in iterations:          # run_demixer.py calls next() once per rendered frame
    frames.set_signals(demixer.signals)
results = demixer.get_results()       # a masknmf DemixingResults
```

As shown, `demixer.signals` holds the signals of the current iteration, and `get_results()` returns masknmf's
`DemixingResults` of the last pass. `frames` is a `DemixingFrames` (Section 8), which shows the signals. At the start of
a pass, `demix` performs four steps:

1. Unless `carry_background`, it drops the ring term of the signals, as masknmf's `SignalDemixer.demix` does.
2. It sets $b$ to 0, since masknmf multiplies its static baseline by 0 in its loop.
3. It creates a new `FluctuatingBaseline` (Section 6.2) if the downsampling factor or the ring radius changed.
4. It calls `_set_signals`, which gives the signals to `HALS` and to `FluctuatingBaseline`.

Then each iteration runs the steps of Figure 67.

![The steps of an iteration of Demixer.demix](figures/demix_iteration.svg)

**Figure 67** The steps of an iteration of `Demixer.demix`.

As shown, an iteration calls `_update_ring_term`, from iteration `ring_model_start_pt` on, and then `_update_signals`,
which runs the two HALS updates and deletes the signals whose footprint or trace sums to 0. The temporal update is
recorded while the spatial update runs, and recorded again if signals were deleted. The temporal update of the last
iteration is unconstrained, as masknmf's: a trace can then be negative and sum to 0, so `_update_signals` deletes only
the signals whose trace is 0 in every frame (`_delete_zero_traces`). Every `update_frequency` iterations, the iteration
ends with `_update_supports`. Each change of the supports gives new `SignalBuffers`, which `_set_signals` gives to
`HALS` and `FluctuatingBaseline`.

After the last iteration, `demix` runs masknmf's end of the loop. It removes the zeros and the small detached islands
of each footprint (`_despeckle`, masknmf's `despeckle_spatial`), then updates the ring term, if the ring model runs, and
the traces once more, unconstrained. Then, with `reassign_background` and a ring term, it moves the part of the
background that a Laplacian of the footprints attributes to the signals into their traces
(`FluctuatingBaseline.reassign_background_to_signal`) and out of the ring term
(`FluctuatingBaseline.apply_reassignment_background_term`, Section 6.2). Last, it computes the outputs of the pass
(Section 6.6).

### 6.2 The Ring Model of the Background

masknmf estimates the background in every iteration with `fluctuating_baseline_update`, and `FluctuatingBaseline` in
`demix/_background.py` computes it on the GPU. This section presents the math of the ring model, its kernels and its
Python code.

**Math.** $\mathrm{ds}$ denotes the mean over square bins of pixels, whose side is `background_downsampling_factor` of
`demix`, 20 pixels by default. The bins that don't fit entirely in the frame are dropped. The downsampled residual is
$M = \mathrm{ds}(\mathbf{U}\mathbf{V}) - \mathrm{ds}(\mathbf{A})\,\mathbf{C}$, since $b = 0$. For 512-by-512 pixels and
bins of 20-by-20 pixels, $M$ is a 625-by-$T$ matrix. An update of the ring model performs four steps:

1. A randomized SVD of $M$ with $r_q + 5$ random columns $\Omega$: $Q$ from the QR decomposition of $M\Omega$, and $N$,
   the right singular vectors of $Q^\mathsf{T} M$, computed from its Gram matrix.
2. The residual projected onto $N$, $(\mathbf{U}\mathbf{V} - \mathbf{A}\mathbf{C}) N^\mathsf{T}$, which equals
   $\mathbf{U}(\mathbf{V} N^\mathsf{T}) - \mathbf{A}(\mathbf{C} N^\mathsf{T})$, and $W$, its right singular vectors,
   computed from its Gram matrix. With $W_1$ the first $r_q$ columns of $W$, $q_1 = W_1^\mathsf{T} N$.
3. The spatial part of the background, projected onto the spatial basis of the compression: the $p$-by-$r_q$ matrix
   $H = \mathbf{U}\mathbf{U}_{\mathrm{proj}}^\mathsf{T} (\mathbf{U}\mathbf{V} - \mathbf{A}\mathbf{C}) N^\mathsf{T} W_1$.
4. The ring model. With $H_x$ the row of $H$ of pixel $x$, $(\mathcal{R}H)_x$ is the sum of the rows of $H$ of the
   pixels whose distance from $x$ is within 0.5 pixels of `ring_radius`, 10 pixels by default, where the pixels outside
   the frame count as 0. Each pixel gets the weight
   $\gamma_x = \langle (\mathcal{R}H)_x, H_x \rangle / \lVert (\mathcal{R}H)_x \rVert^2$, or 0 where the denominator is
   0, and $q_0 = \mathbf{U}_{\mathrm{proj}}^\mathsf{T} \operatorname{diag}(\gamma)\, \mathcal{R}H$.

Figure 68 shows the pixels of the ring of a pixel for the default radius.

![The ring of a pixel for ring_radius 10](figures/ring_pixels.svg)

**Figure 68** The ring of a pixel for `ring_radius` 10.

The background movie is $\mathbf{U} q_0 q_1$. When $r_q$ isn't known, at the start of a pass whose signals have no ring
term and after each update of the supports with `min_brightness`, steps 1 and 2 first run with 305 random columns
(`background_sketch` + 5). Then $r_q$ is the smallest number of the largest squared singular values of step 2 whose sum
reaches 99% of the sum of the 300 largest. $\mathbf{U}$ and $\mathbf{V}$ don't change during the demixing, so
`FluctuatingBaseline` computes $\mathrm{ds}(\mathbf{U})\mathbf{V}$ once, when it's created, and each update subtracts
$\mathrm{ds}(\mathbf{A})\,\mathbf{C}$ from it.

**Kernels.** An update runs the kernels of Figure 69, with the factorizations on the CPU between them. `_svd` runs steps
1 and 2, and with
$Z = \mathbf{U}_{\mathrm{proj}}^\mathsf{T} (\mathbf{U}\mathbf{V} - \mathbf{A}\mathbf{C}) N^\mathsf{T} W_1$, step 3 is
$H = \mathbf{U} Z$.

![The kernels of an update of the ring model](figures/ring_model_flow.svg)

**Figure 69** The kernels of an update of the ring model.

- `rows_combination.wgsl` (Section 4) computes $\mathrm{ds}(\mathbf{U})\mathbf{V}$ once, and $M$ in each update.
  `a_downsample.wgsl` computes $\mathrm{ds}(\mathbf{A})$, one value for each pair of a bin and a signal, and
  `transpose.wgsl` computes $M^\mathsf{T}$.
- `normal.wgsl` (Section 4) writes $\Omega^\mathsf{T}$.
- `gemm_nt.wgsl` computes the dense products: $M\Omega$, $Q^\mathsf{T} M$, $N$, $\mathbf{V} N^\mathsf{T}$,
  $\mathbf{C} N^\mathsf{T}$, the product with $W_1$ of step 3, $q_1$ and $q_1^\mathsf{T}$.
- `gram.wgsl` computes the Gram matrices (Section 1.5), or `gemm_nt.wgsl` when they have more rows than `gram.wgsl`
  takes.
- `cell_spmm.wgsl` (Section 2.4) computes the transposes of the projected residual of step 2,
  $\mathbf{U}(\mathbf{V} N^\mathsf{T}) - \mathbf{A}(\mathbf{C} N^\mathsf{T})$, and of $H$.
- `cell_spmm_t.wgsl` and `col_reduce.wgsl` (Section 2.4) multiply $\mathbf{U}_{\mathrm{proj}}^\mathsf{T}$ by the
  projected residual, for $Z$, and by $\mathcal{R}H$ with the weights $\gamma_x$ as `scale`, for $q_0$.
- The kernel `ring` computes $\mathcal{R}H$, and `ring_weights.wgsl` computes the weights $\gamma_x$, one invocation per
  pixel.

The QR decomposition of $M\Omega$ and the eigendecompositions of the Gram matrices, of size $(r_q + 5)$-by-$(r_q + 5)$,
run on the CPU in float64, on one BLAS thread (`one_blas_thread`, with threadpoolctl). With the default threads of
numpy's OpenBLAS, they ran about 10 times slower inside the demixing (3.7 s against 0.6 s on msCam), and on a shared
computer with 24 CPUs an eigendecomposition of 100-by-100 took 51 ms instead of 0.6 ms. The browser version runs them
on the GPU in float32, with `QR` and `BlockJacobiEigh` of `linalg.js`, which `core/_linalg.py` repeats in Python.
`qr.wgsl` computes the Q of the QR by block classical Gram-Schmidt run twice, with one dispatch for each panel of 8
rows. `jacobi_eigh.wgsl` computes the eigenvalues and the eigenvectors by two-sided block Jacobi, in sweeps of rounds of
`jacobi_local` and `jacobi_update`.

**The kernel `ring`.** `ring_wgsl(radius, tile)` generates the WGSL of `ring` for the taps of the ring, the offsets of
its pixels from the center. The generated code adds each tap from a constant offset, since in a loop over the taps, most
of the instructions would load the taps and run the loop. The kernel treats each column j of $H$ as an image, and splits
the image into rectangles of `tile` = (columns, rows) of pixels, `ring_tile` of the kernel config: 64 columns and 16
rows without a tuning. Workgroup (x, y, j) has one invocation per column, 64 by default, one subgroup on the Radeon
780M, and computes the rectangle in column x and row y of the rectangles of image j, one column of the rectangle's
pixels per invocation. The rings of the rectangle's pixels reach `radius` rows above and below the rectangle and
`radius` columns to its left and right. Figure 70 shows the pixels that a workgroup reads. Each pixel adds its taps in
the same order for every rectangle, so the rectangle does not change the values. On an Apple M4 the time of `ring` grew
with the statements of a rectangle, not with its work: in the browser version, 224 images of 512 x 512 pixels took 103
ms with rectangles of 64 x 16 and 26 ms with 32 x 2, so the tuner chooses the rectangle (Section 1.8).

![The pixels that a workgroup of ring reads, and the two rows in workgroup memory](figures/ring_region.svg)

**Figure 70** The pixels that a workgroup of `ring` reads, and the two rows in workgroup memory.

The workgroup stages these rows in the workgroup variable `rows` one at a time, alternating between two arrays of one
row, with the pixels outside the frame stored as 0. After a `workgroupBarrier`, each invocation adds, for each of its
pixels whose ring crosses the staged row, the taps of the ring in that row. Because the rows alternate between two
arrays, the invocations can write the next row while others still read the current one, so one `workgroupBarrier` per
row is enough.

**Python.** `FluctuatingBaseline(compression, u, downsampling_factor=20, ring_radius=10, background_sketch=300)` takes
the compression and masknmf's $\mathbf{U}$ as a sparse tensor. `set_signals(signals)` builds the pairs of bins and
signals of $\mathrm{ds}(\mathbf{A})$ with `downsample_bins`. `update(background_rank, seed)` runs steps 1 to 4, writes
$q_0$, $q_1$ and $q_1^\mathsf{T}$ into the ring term buffers of the signals with `set_ring_term_buffers`, and returns
$r_q$. `_svd` runs steps 1 and 2, `ring_taps(radius)` returns the offsets of the pixels of the ring, and
`ring_wgsl(radius, tile)` returns the kernel `ring` for them. `Demixer._update_ring_term` calls `update`, and calls
`HALS.set_signals` when the padded rank changed.

`reassign_background_to_signal(laplacian_offset, c_nonneg)` computes masknmf's `reassign_background_to_signal`. With $L$
the Laplacian of `apply_laplacian`, it adds $X q_1$ to $\mathbf{C}$, with
$X = (\mathbf{A}^\mathsf{T} L \mathbf{A})^{-1} \mathbf{A}^\mathsf{T} L \mathbf{U} q_0$, and clips the sum at 0 with
`c_nonneg`. $\mathbf{A}^\mathsf{T} L$, $\mathbf{A}^\mathsf{T} L \mathbf{A}$ and $X$ are computed in float64 on the CPU,
and $(\mathbf{U} q_0)^\mathsf{T}$ and $\mathbf{A}^\mathsf{T} L \mathbf{U} q_0$ on the GPU with `gather_columns`,
`cell_spmm` and `a_spmm_t`. A GEMM computes $X q_1$, and `x_add_y.wgsl` adds it to $\mathbf{C}$. It returns the buffer
of $X q_1$, masknmf's `c_diff` transposed.

`apply_reassignment_background_term(x_q1)` computes masknmf's `apply_reassignment_background_term`: the part of the
background that the reassignment moved into the traces leaves the ring term,
$q_0 \leftarrow q_0 - \mathbf{U}_{\mathrm{proj}}^\mathsf{T} \mathbf{A}\, (X q_1) q_1^\mathsf{T}$. It runs on the GPU: a
GEMM computes $C' = (X q_1) q_1^\mathsf{T}$, `cell_spmm` with $\mathbf{U}$ times 0 computes
$(0 - \mathbf{A} C')^\mathsf{T}$, `cell_spmm_t` and `col_reduce` compute
$\mathbf{U}_{\mathrm{proj}}^\mathsf{T} (0 - \mathbf{A} C')$, and `x_add_y` adds it to $q_0$. masknmf computes
$(\mathbf{U}_{\mathrm{proj}}^\mathsf{T} \mathbf{A})\, C'$, the same values up to float32 rounding.

### 6.3 HALS Spatial Update

masknmf's `spatial_update_hals` updates the footprints of the signals, and `HALS.spatial_update` in `demix/_hals.py`
computes it on the GPU. This section presents the math of the update and its kernels.

**Math.** The update sets each entry of $\mathbf{A}$, the value $a_{xi}$ of signal $i$ at a pixel $x$ of its support:

```math
a_{xi} \leftarrow \max\Big(0,\ a_{xi} + \big(\mathbf{U}\Delta_i\big)_x
- \sum_j a_{xj} \frac{c_j \cdot c_i}{\lVert c_i \rVert^2}
- b_x \frac{c_i \cdot \mathbf{1}}{\lVert c_i \rVert^2}\Big),
\qquad
\Delta_i = \frac{\mathbf{V} c_i - q_0 (q_1 c_i)}{\lVert c_i \rVert^2}
```

The signals of a group (Section 2.3) are updated at the same time, each from the values of $\mathbf{A}$ before the
group, and the groups are updated one after another. $(\mathbf{U}\Delta_i)_x$ needs only the entries of $\Delta_i$ for
the columns of the blocks that overlap the support of $i$, so `spatial_hals_diff` computes only those entries: a sampled
dense-dense matrix product (SDDMM). Table 22 lists the kernels that `HALS.spatial_update` records, in the order in which
they run.

**Table 22** Kernels of `HALS.spatial_update`

| Kernel | Computes | Workgroups |
|---|---|---|
| `temporal_gram` | $c_i \cdot \mathbf{1}$ and $c_i \cdot c_i$ for each signal $i$, and $c_i \cdot c_j$ for each edge $(i, j)$ of the overlap graph | One for each signal |
| `gemm_nt` | $\mathbf{C} q_1^\mathsf{T}$, when the signals have a ring term (Section 1.5) | Section 1.5 |
| `spatial_hals_diff` | The entries of each $\Delta_i$, in the buffer `diff` | One for each work item: a superblock and up to 32 signals |
| `spatial_hals_u_diff` | $(\mathbf{U}\Delta_i)_x$ for each entry $(x, i)$ of $\mathbf{A}$, in the buffer `u_diff` | One for each 64 entries of a signal |
| `spatial_hals` | The footprints of the signals of a group, one dispatch for each group | One for each 64 entries of a signal |

**`temporal_gram`.** `temporal_gram.wgsl` computes the sums $c_i \cdot \mathbf{1}$ and $c_i \cdot c_i$ of each signal
$i$, and the dot products $c_i \cdot c_j$ for the edges $(i, j)$ of the overlap graph (Section 2.3). Workgroup i has 256
invocations, and invocation `lid` adds the products of the vec4s `lid`, `lid` + 256, and so on, of the frames. Then
`workgroup_sum` adds them over the workgroup (Section 1.6). The workgroup reads $c_i$ once for the two sums, and once
for every 4 neighbors $j > i$ (`upper_ptr`, `upper_edges`), and it writes each product into both edges $(i, j)$ and
$(j, i)$ (`neighbor_reverse`). Figure 71 shows the vec4s that invocation 0 reads for four neighbors $j_1$ to $j_4$.

![The vec4s that invocation 0 of temporal_gram reads](figures/temporal_gram_reads.svg)

**Figure 71** The vec4s that invocation 0 of `temporal_gram` reads for $c_i$ and four neighbors.

**`spatial_hals_diff`.** `spatial_hals_diff.wgsl` computes the entries of the $\Delta_i$. Entry $l$ of $\Delta_i$ is the
dot product of row $l$ of $\mathbf{V}$ with $c_i$, minus the dot product of row $l$ of $q_0$ with row $i$ of
$\mathbf{C} q_1^\mathsf{T}$, divided by $c_i \cdot c_i$. `compute_diff_structures` builds the work items of the kernel
from superblocks. A superblock is a square of 2-by-2 blocks. The blocks start at every cell (Section 2.2), so the
superblocks partition the grid of the cells where the blocks start. Figure 72 shows the superblocks of 4-by-4 blocks.

![The blocks by the cell where they start, and the superblocks](figures/superblocks.svg)

**Figure 72** The blocks by the cell where they start, and the superblocks.

A work item is a superblock and up to 32 of the signals that overlap its blocks, and a superblock with more signals has
several work items. The rows of $\mathbf{V}$ of a work item are the columns of $\mathbf{U}$ of the blocks that overlap
one of its signals, block after block: at most 80 rows for blocks of 20 columns. Workgroup w has 256 invocations and
computes work item w, the dot products of each of its rows of $\mathbf{V}$ with each of its traces. It goes through the
frames in chunks of 32 frames, 8 vec4s (`chunk4`, set by `diff_chunk4` of `HALS.default_tuning`), which it stages in
workgroup memory, so that it reads each of these rows and traces once.

The dot products of a work item form a matrix with one row for each of its rows of $\mathbf{V}$ and one column for each
of its signals. Each invocation computes a submatrix of 4 rows and 4 columns of this matrix, 4 rows of $\mathbf{V}$ with
4 traces, as 16 sums of vec4s in registers (`RegisterTile`). Each step reads 8 vec4s from workgroup memory and performs
16 FMAs on vec4s: 64 FMAs. With `n_tiles` the number of submatrices of the work item, invocation `lid` computes
submatrix `lid` % `n_tiles`. When the work item has few submatrices, several invocations share a submatrix and split the
vec4s of each chunk: invocation `lid` is lane `lid` / `n_tiles` of its submatrix, and a submatrix has `n_lanes` =
min(256 / `n_tiles`, `chunk4`) lanes. The invocations beyond the last lane only stage data. An example will make this
clear. A work item of two blocks of 20 columns and 8 signals has 40 rows and 20 submatrices, so each submatrix has 8
lanes. Figure 73 shows its submatrices.

![The 20 submatrices of a work item of 40 rows and 8 signals](figures/diff_submatrices.svg)

**Figure 73** The 20 submatrices of a work item of 40 rows and 8 signals.

As shown, submatrix 1 holds the rows 4 to 7 and the signals 0 to 3, and the invocations 1, 21, 41, ..., 141 compute it.
A work item of four blocks of 20 columns and 32 signals has 160 submatrices of one lane each.

The workgroup stages a chunk into the workgroup variables `v_tile` and `c_tile`. Each invocation stages vec4 `lid` % 8
of the chunk in up to 8 rows: for blocks of 20 columns, in 3 rows of $\mathbf{V}$ and 1 trace, and `v_tile` has the 96
rows, `v_rows`, that these loads cover. A row of `v_tile` is the chunk's 8 vec4s and one vec4 of padding against bank
conflicts. The function `quad_major` sets the order of the rows: first the rows 0, 4, 8 and so on, then the rows 1, 5, 9
and so on, then the rows 2, 6, 10 and so on, and last the rows 3, 7, 11 and so on, `v_rows` / 4 rows each. In this way,
the 4 rows of a submatrix are `v_rows` / 4 positions apart, and the invocations of adjacent submatrices read adjacent
positions. Figure 74 shows the positions of the rows in `v_tile`.

![The rows of v_tile in the order of quad_major](figures/v_tile_positions.svg)

**Figure 74** The rows of `v_tile` in the order of `quad_major`.

As shown, lane 0 of submatrix 1 reads vec4 0 of the rows 4 to 7, at the positions 1, 25, 49 and 73. `c_tile` holds the
32 traces in the same way, and submatrix 1 reads the traces of the signals 0 to 3 at the positions 0, 8, 16 and 24. A
workgroup performs five steps:

1. Each invocation loads its vec4s of the first chunk into registers.
2. Each invocation stores its vec4s into `v_tile` and `c_tile`, as 0 beyond the last frame, and the workgroup calls
   `workgroupBarrier`.
3. Each invocation loads its vec4s of the next chunk into registers, so that these loads from memory are in flight
   during the FMAs. Each lane adds the products of its vec4s of the chunk to its submatrix, and the workgroup calls
   `workgroupBarrier`. Steps 2 and 3 repeat for each chunk.
4. The lanes add the products of the rows of $-q_0$ and of $\mathbf{C} q_1^\mathsf{T}$ for the rows and the signals of
   their submatrices, which they read from memory.
5. The lanes of each submatrix add their sums through `v_tile`, and lane 0 divides the 16 values by the $c_i \cdot c_i$
   of their signals. It writes each value where its signal overlaps the block of its row, at the offset of the pair in
   `diff` (`item_pair_offsets`, Section 2.3).

A lane sums the products of a chunk for each component of the vec4s, adds the 4 components to `sums` after each chunk,
and adds `sums` to `totals` after every 16 chunks. These three levels of sums keep the float32 rounding error of sums
over thousands of frames small.

**`spatial_hals_u_diff` and `spatial_hals`.** `spatial_hals.wgsl` has two entry points, because one kernel for the
update bound 22 storage buffers ([An Example Kernel](#an-example-kernel)). `spatial_hals_u_diff` computes $(\mathbf{U}\Delta_i)_x$ for every entry
of $\mathbf{A}$ into the buffer `u_diff`, in one dispatch before the groups, because this term doesn't depend on
$\mathbf{A}$. Then `spatial_hals` updates the footprints of the signals of a group, one dispatch for each group. In
both, a workgroup has 64 invocations and computes up to 64 entries of one signal (`compute_spatial_items`), one per
invocation, so the entries of a large footprint are spread over many workgroups: a footprint of 5,000 pixels takes 79
workgroups. Figure 75 shows the workgroups of a group of two signals, with footprints of 151 and 41 pixels.

![The workgroups of spatial_hals for footprints of 151 and 41 pixels](figures/spatial_hals_items.svg)

**Figure 75** The workgroups of `spatial_hals` for footprints of 151 and 41 pixels.

Before it computes the entries, the workgroup copies two arrays of its signal $i$ into workgroup memory. Table 23 lists
them.

**Table 23** Workgroup variables of `spatial_hals.wgsl`

| Workgroup variable | Entry point | Holds |
|---|---|---|
| `signal_blocks` | `spatial_hals_u_diff` | The blocks of the pairs of signal $i$ (Section 2.3), in increasing order |
| `signal_block_offsets` | `spatial_hals_u_diff` | The start of the values of each of these pairs in `diff` |
| `neighbor_ids` | `spatial_hals` | The neighbors $j$ of signal $i$ in the overlap graph |
| `neighbor_ctc` | `spatial_hals` | The weight $c_j \cdot c_i / \lVert c_i \rVert^2$ of each neighbor $j$ |

The size of these arrays is a power of two, at least the largest number of pairs or of neighbors of a signal
(`HALS.set_signals`). Invocation `lid` of `spatial_hals_u_diff` computes $(\mathbf{U}\Delta_i)_x$ for entry `lid` of
the work item, at pixel $x$, from the tile of the pixel's cell (Section 2.2). The columns of the cell are the columns of
its blocks, block after block, and the values of a pair in `diff` follow the columns of its block. For this reason, for
each block of the cell, the invocation finds the pair of $i$ and the block with a binary search in `signal_blocks`, and
multiplies the pixel's values in the block's tile columns by the pair's values, in order. Figure 76 shows this for a
pixel of cell (1, 1).

![A pixel's values in its tile columns and the values of diff that they multiply](figures/spatial_hals_lookup.svg)

**Figure 76** The values of a pixel of cell (1, 1) in its tile columns, and the values of `diff` that they multiply.

Invocation `lid` of `spatial_hals` updates the same entry. It computes the sum over $j$ from the entries of
$\mathbf{A}$ at $x$ (`pixel_ptr`, Section 2.3), with the weight 1 for $i$ and the weight in `neighbor_ctc` for the other
signals, reads $(\mathbf{U}\Delta_i)_x$ from `u_diff`, and writes the new $a_{xi}$. The signals of a group don't
overlap, so the entries of the other signals at $x$ don't change during the group.

### 6.4 HALS Temporal Update

masknmf's `temporal_update_hals` updates the traces of the signals, and `HALS.temporal_update` in `demix/_hals.py`
computes it on the GPU. This section presents the math of the update and its kernels.

**Math.** The update sets each value $c_i(t)$ of the trace of signal $i$:

```math
c_i(t) \leftarrow \max\Big(0,\ c_i(t) + \frac{\big(a_i^\mathsf{T} \mathbf{U}\mathbf{V}\big)_t
- \big(a_i^\mathsf{T} \mathbf{U} q_0 q_1\big)_t - a_i \cdot b
- \sum_j (a_i \cdot a_j)\, c_j(t)}{\lVert a_i \rVert^2}\Big)
```

where $j$ runs over $i$ and the signals that overlap it. `temporal_hals` clips at 0 only with `c_nonneg`, the default of
`Demixer.demix`. $a_i^\mathsf{T} \mathbf{U}$ is nonzero only at the columns of the blocks that overlap the support of
$i$. Its product with $\mathbf{V}$ is computed in parts, one row of partial sums for each signal and superblock of
4-by-4 blocks, and `temporal_hals` adds the parts. Table 24 lists the kernels that `HALS.temporal_update` records, in
the order in which they run.

**Table 24** Kernels of `HALS.temporal_update`

| Kernel | Computes | Workgroups |
|---|---|---|
| `temporal_hals_w` | $a_i^\mathsf{T} \mathbf{U}$ at the columns of the blocks that overlap the support of $i$: the weights `w` of `temporal_hals_partials` | One for each pair of a signal and a block |
| `temporal_hals_ring_w` | $a_i^\mathsf{T} \mathbf{U} q_0$ for each signal $i$, when the signals have a ring term | One for each signal |
| `temporal_hals_projection` | $a_i \cdot b$ and $\lVert a_i \rVert^2$ for each signal $i$, and $a_i \cdot a_j$ for each edge $(i, j)$ | One for each signal |
| `gemm_nn` | The ring term $(a_i^\mathsf{T} \mathbf{U} q_0)\, q_1$ of all signals, when the signals have a ring term | Section 1.5 |
| `temporal_hals_partials` | The partial rows of $a_i^\mathsf{T} \mathbf{U}\mathbf{V}$, one for each signal and superblock | One for each 512 frames and work item: up to 32 signals of a superblock |
| `temporal_hals` | The traces of the signals of a group, one dispatch for each group | One for each 256 frames and signal of the group |

**`temporal_hals_w`.** `temporal_hals_w.wgsl` computes $a_i^\mathsf{T} \mathbf{U}$ at the columns of the blocks that
overlap the support of $i$, and writes it into the weights `w` of `temporal_hals_partials`. Its value at a column of a
block involves only the pixels of $a_i$ in that block. For this reason, workgroup p has 64 invocations and computes pair
p of a signal and a block (`pair_signals`, `pair_blocks`), and invocation `lid` computes column `lid` of the block. For
example, a footprint in the cells (1, 1) and (1, 2) overlaps the six blocks at the cells (0, 0), (0, 1), (0, 2), (1, 0),
(1, 1) and (1, 2), so six workgroups compute its values.

The workgroup first finds where the block's columns start among the columns of each of its 4 cells, with a binary search
in `cell_cols`, and keeps these positions in the workgroup variable `cell_starts`. The entries of $a_i$ are sorted by
pixel, so its pixels in the block are among its entries from the block's first pixel to its last one, which two binary
searches find. Figure 77 shows these entries.

![The entries of a_i that a workgroup of temporal_hals_w walks](figures/temporal_hals_w_entries.svg)

**Figure 77** The entries of $a_i$ that a workgroup of `temporal_hals_w` walks.

Each invocation walks these entries in pixel order, and adds $a_{xi}$ times the value of its column at $x$ for the
entries in the block's columns. It reads four entries per step, so that their loads are in flight together, and finds
the value of its column in the tile of the pixel's cell, at the position in `cell_starts` of the cell plus its column.

The weights of a work item of `temporal_hals_partials` are one slab for each 16 of its signals. A slab holds 16 weights
for each column of the work item, one for each signal, and its columns are block after block
(`compute_superblock_structures`). Invocation `lid` writes its value at `w_offsets[pair]` + 16 `lid`, and a weight stays
0 where its signal doesn't overlap the block of its column. Figure 78 shows the weights that the workgroup of signal 5
of a work item and its second block writes.

![The slabs of weights of a work item and the weights of signal 5](figures/temporal_hals_w_slabs.svg)

**Figure 78** The slabs of weights of a work item, and the weights of signal 5 and its second block.

**`temporal_hals_ring_w` and `temporal_hals_projection`.** `temporal_hals_projection.wgsl` computes the terms that
depend only on $\mathbf{A}$. It has two entry points, because one kernel for all terms bound 19 storage buffers
([An Example Kernel](#an-example-kernel)). In both, workgroup i has 64 invocations and computes terms of signal $i$:

- $a_i^\mathsf{T} \mathbf{U} q_0$, in `temporal_hals_ring_w`, from the weights, only when the signals have a ring term.
  Invocation `lid` computes the columns `lid`, `lid` + 64, `lid` + 128, and so on, of the row of $i$, two at a time. For
  each column $l$ of the blocks of the pairs of $i$, all invocations read the same weight and their own values of row
  $l$ of $q_0$, four columns $l$ per step.
- $a_i \cdot b$ and $\lVert a_i \rVert^2$, in `temporal_hals_projection`. Each invocation adds the products of every
  64th entry of $a_i$, and `workgroup_sum` adds them over the workgroup (Section 1.6).
- $a_i \cdot a_j$ for each neighbor $j$, in `temporal_hals_projection`. Invocation `lid` computes the edges `lid`,
  `lid` + 64, and so on, of $i$. It walks the entries of $a_i$ from the first pixel of $a_j$ to its last one, and finds
  the entry of $j$ at each pixel among the entries of the pixel (`pixel_ptr`, Section 2.3).

**`gemm_nn`.** `gemm_nn.wgsl` (Section 1.5) computes the ring term $(a_i^\mathsf{T} \mathbf{U} q_0)\, q_1$ of all
signals with `GEMMNN` when the subgroups have 64 invocations, and otherwise `gemm_nt.wgsl` computes it with
$q_1^\mathsf{T}$.

**`temporal_hals_partials`.** `temporal_hals_partials.wgsl` computes the rows of partial sums, `partial`. Its
superblocks are squares of 4-by-4 blocks, which partition the grid of blocks as in Section 6.3. There is one partial row
for each signal and each superblock with a block that overlaps the support of the signal. A work item is up to 32 of the
signals of a superblock, one partial row each, and its columns are those of the blocks that its signals overlap, block
after block, so that it reads only the rows of $\mathbf{V}$ that it uses. Workgroup (x, n) has 256 invocations and
computes frames 512x to 512x + 511 of work item n. Invocation `lid` computes two frames, 512x + 2 `lid` and 512x + 2
`lid` + 1, of all partial rows of the work item, as 32 vec2s in registers. For each column $l$ of the work item, an
invocation loads its two frames of row $l$ of $\mathbf{V}$ and the 16 weights of the column in each slab, which are the
same for all invocations, and performs 16 FMAs on vec2s for each slab. In this way, each value of $\mathbf{V}$ is read
once for each work item, and with the zero weights, all partial rows go through all columns of the work item. Figure 79
shows what workgroup (1, n) and its invocation 0 read and write.

![The rows of V and the partial rows of a work item of temporal_hals_partials](figures/temporal_hals_partials_reads.svg)

**Figure 79** The rows of $\mathbf{V}$ and the partial rows of a work item of `temporal_hals_partials`.

In workgroup (x, n), x indexes the frames, so that the workgroups of a work item, which read the same rows of
$\mathbf{V}$, are next to each other in the grid and tend to run at the same time.

**`temporal_hals`.** `temporal_hals.wgsl` updates the traces of the signals of a group, one dispatch for each group.
Workgroup (x, y) has 64 invocations and updates frames 256x to 256x + 255 of signal y of the group, 4 frames per
invocation. An invocation reads its vec4 of $c_i$, of the traces of the neighbors of $i$, of the partial rows of $i$
(`signal_partial_ptr`, `signal_partials`) and of the ring term. It writes the new vec4 of $c_i$ in place, and 0 at the
padding frames. Figure 80 shows what workgroup (1, y) and its invocation 0 read.

![The rows that a workgroup of temporal_hals reads](figures/temporal_hals_reads.svg)

**Figure 80** The rows that a workgroup of `temporal_hals` reads.

The signals of a group don't overlap in $\mathbf{A}$, so the traces of the neighbors don't change during the group.

### HALS in Python

The following code shows how the HALS updates are used:

```python
hals = HALS(compression, signals)                 # pipelines, buffers and index structures
encoder = device.create_command_encoder()
hals.spatial_update(encoder)                      # records; without an encoder it submits itself
hals.temporal_update(c_nonneg=True, command_encoder=encoder)
device.queue.submit([encoder.finish()])
```

As shown, `HALS(compression, signals)` in `demix/_hals.py` loads the HALS kernels, and both updates record their kernels
into a command encoder. `HALS.set_signals(signals)` builds the structures of the partial sums
(`compute_superblock_structures`), the work items of `spatial_hals_diff` (`compute_diff_structures`) and those of
`spatial_hals` (`compute_spatial_items`), and binds all buffers. It writes the groups as uniforms with one row for each
group: for `temporal_hals`, the first signal of the group and its number of signals, and for `spatial_hals`, the first
work item of the group and its number of work items. The uniform of `spatial_hals_u_diff` has one row with all work
items. A compute pipeline is created again only when a workgroup array has to grow past a power of two. `HALS.default_tuning` holds the constants that I tuned for the Radeon 780M.

`Demixer._update_signals` runs the HALS updates and the deletions of Figure 67. It records the spatial update with the
sums of the footprints, and submits it. `a_spmm_t.wgsl` computes these sums: it multiplies $\mathbf{A}^\mathsf{T}$ by a
matrix with one row for each pixel, here a vector of ones, one workgroup per signal. While the GPU runs the spatial
update, it records the temporal update with the sums of the traces (`row_sums`). It then deletes the signals whose
footprint sums to 0 with `SignalBuffers.index_select`, and if it deleted any, it records the temporal update again for
the remaining signals. It submits the temporal update and deletes the signals whose trace sums to 0, or after the
unconstrained update of the last iteration, whose trace is 0 in every frame.

### 6.5 Support Updates

Every `update_frequency` iterations, `Demixer._update_supports` runs masknmf's `merge_signals` and
`support_update_routine`, which change the supports of the signals. It uses `CorrelationImages` in
`demix/_correlation.py` and `SignalMerger` in `demix/_merge.py`. This section presents the math of the updates, their
kernels and their Python code. The code of `_update_supports` is given as follows:

```python
correlation = self._correlation
correlation.set_uv_norms(self._signals)
pairs = correlation.get_merge_pairs(self._signals, merge_threshold, merge_overlap_threshold)
signals, preserved = self._merger.merge(self._signals, pairs)
correlation.update_residual(signals, preserved)
keep = correlation.get_signals_to_keep(deletion_threshold, min_brightness)
# masknmf estimates the background rank again after a deletion test with min_brightness
if min_brightness is not None:
    self._background_rank = None
if keep.size < signals.n_signals:
    signals = signals.index_select(keep, self._frame_batch_size)
    correlation.update_residual(signals, keep)
self._set_signals(correlation.expand_masks(support_threshold, self._frame_batch_size))
```

As shown, an update of the supports merges signals, deletes signals and expands the supports of the remaining ones.
`preserved` holds the old indices of the signals that the merge didn't change.

**Math.** The updates rely on two kinds of correlation images: the standard correlation images, of
$\mathbf{U}\mathbf{V}$, and the residual correlation images, of the residual of the signals.

**Standard correlation images.** The standard correlation image of signal $i$ is the correlation of the trace of each
pixel in $\mathbf{U}\mathbf{V}$ with the trace of the signal. With
$\tilde{c}_i = (c_i - \bar{c}_i)/\lVert c_i - \bar{c}_i \rVert$ the standardized trace, its value at pixel $x$ is

```math
\rho_i(x) = \frac{u_x^\mathsf{T} \mathbf{V} \tilde{c}_i - m_x\, (\tilde{c}_i \cdot \mathbf{1})}{n_x}, \qquad
m_x = \frac{u_x^\mathsf{T} \mathbf{V} \mathbf{1}}{T}, \qquad
n_x = \sqrt{u_x^\mathsf{T} \mathbf{V} \mathbf{V}^\mathsf{T} u_x - 2 m_x\, u_x^\mathsf{T} \mathbf{V} \mathbf{1}
+ T m_x^2 + T \eta^2}
```

$u_x$ is nonzero only at the columns of its cell, so $u_x^\mathsf{T} \mathbf{V}\mathbf{V}^\mathsf{T} u_x$ needs only the
Gram matrix of the rows of $\mathbf{V}$ for these columns. `CorrelationImages` computes these Gram matrices once, when
it's created, and from them $\eta$, $m_x$ and $n_x$. `set_uv_norms` computes the norms of the traces of the pixels in
$\mathbf{U}(\mathbf{V} - q_0 q_1)$, which the residual correlation images need, from the same Gram matrices and the ring
term.

**Merge test.** The candidates are the pairs of signals whose supports overlap after a dilation: a pixel is in the
dilated support of a signal if the square of 11-by-11 pixels centered on it contains a pixel of the support. With
$\mathcal{S}_i$ the pixels of the whole frame where $\rho_i(x)$ is above `merge_threshold`, signals $i$ and $j$ merge if
$\lvert \mathcal{S}_i \cap \mathcal{S}_j \rvert / \lvert \mathcal{S}_i \rvert$ and
$\lvert \mathcal{S}_i \cap \mathcal{S}_j \rvert / \lvert \mathcal{S}_j \rvert$ are both above `merge_overlap_threshold`,
where an area of 0 counts as 1. The defaults of `demix` are 0.8 and 0.4.

**Merge.** The signals of each connected component of the pairs are replaced by one signal: masknmf's rank-1 nonnegative
fit $a c^\mathsf{T}$ of $\sum_j a_j c_j^\mathsf{T}$ over the union of their pixels, where $j$ runs over the members of
the component. The footprint $a$ starts as the mean of the $a_j$, and 5 alternating updates follow, on the pixels where
the first $a$ is positive:

```math
c = \max\Big(0,\ \frac{\sum_j (a_j \cdot a)\, c_j}{\lVert a \rVert^2}\Big), \qquad
a = \max\Big(0,\ \frac{\sum_j a_j\, (c_j \cdot c)}{\lVert c \rVert^2}\Big)
```

The pixels where the final $a$ is positive are the support of the merged signal.

**Residual correlation images.** Let $e_x$ be the residual trace of pixel $x$ of Section 5, with the ring term
subtracted, and $\bar{e}_x$ its mean over the frames. The residual correlation image of signal $i$ is the correlation of
$\tilde{c}_i$ with the residual, to which the signal is added back on its support:

```math
\rho^{\mathrm{res}}_i(x) = \frac{\big\langle e_x - \bar{e}_x + a_{xi}\,(c_i - \bar{c}_i),\ \tilde{c}_i \big\rangle}
{\sqrt{\lVert e_x - \bar{e}_x + a_{xi}\,(c_i - \bar{c}_i) \rVert^2 + T \eta^2}}
```

where $a_{xi}$ is 0 off the support of $i$. The kernels expand the numerator and the denominator in $\mathbf{U}$,
$\mathbf{V} - q_0 q_1$ and the traces, so they need $(\mathbf{V} - q_0 q_1)\tilde{\mathbf{C}}^\mathsf{T}$, where
$\tilde{\mathbf{C}}$ is the matrix of the standardized traces, the norms of `set_uv_norms`, and the products
$c_j \cdot \tilde{c}_i$ of the signals that overlap. They reuse the columns of $\mathbf{V}\tilde{\mathbf{C}}^\mathsf{T}$
of the merge test for the signals that didn't change.

**Deletion.** Signal $i$ is kept if the largest value of its residual correlation image on its support is above
`deletion_threshold` (0.2), and if its brightness, the largest absolute value of its footprint times the largest
absolute value of its trace, is at least `min_brightness`. `min_brightness` rises linearly from 0 to its value (1) over
the pass. With `min_brightness`, the next update of the ring model estimates the background rank again, as masknmf does
after this deletion test.

**Mask expansion.** With $\theta_i$ = `support_threshold` times the largest value of the residual correlation image of
signal $i$ on its support, the new support is the set of the pixels of the dilated support of the merge test where the
image is at or above $\theta_i$, and the pixels of the support where it's largest. The footprint keeps its values at the
pixels of the old support that remain, and it's 0 at the new pixels. `support_threshold` is 0.9 by default, and a pair
of values gives a linear schedule over the iterations.

**Kernels.** `cell_gram` and `cell_quadratic_form` (Section 2.4) compute the parts of the images that depend on
$\mathbf{U}\mathbf{V}$ and the ring term. When `CorrelationImages` is created, `cell_gram` computes the Gram matrix of
the rows of $\mathbf{V}$ for the columns of each cell, and `row_sums` the sums of the rows of $\mathbf{V}$.
`cell_quadratic_form` computes from them the standard deviation of each pixel of $\mathbf{U}\mathbf{V}$, the CPU takes
their 0.1 quantile, $\eta$, and `cell_quadratic_form` then computes $m_x$ and $n_x$. `set_uv_norms` adds the ring term
to a copy of the Gram matrices:

```math
(\mathbf{V} - q_0 q_1)(\mathbf{V} - q_0 q_1)^\mathsf{T} = \mathbf{V}\mathbf{V}^\mathsf{T}
+ q_0 (q_1 q_1^\mathsf{T}) q_0^\mathsf{T} - 2 q_0 (\mathbf{V} q_1^\mathsf{T})^\mathsf{T}
```

`gemm_nt` computes $\mathbf{V} q_1^\mathsf{T}$, $q_1 q_1^\mathsf{T}$ and $q_0 (q_1 q_1^\mathsf{T})$, two `cell_gram`
dispatches add the last two terms on the rows of each cell, and `cell_quadratic_form` computes the norms. The expansion
has $-(\mathbf{V} q_1^\mathsf{T}) q_0^\mathsf{T} - q_0 (\mathbf{V} q_1^\mathsf{T})^\mathsf{T}$ where this formula has
twice the second term, which gives the same quadratic forms. The merge test and the merge run the kernels of Table 25.

**Table 25** Kernels of the merge test and the merge

| Kernel | Computes | Workgroups |
|---|---|---|
| `standardize` | $\tilde{c}_i$, the mean of $c_i$, the norm of $c_i - \bar{c}_i$, the sums of $c_i$ and of $\tilde{c}_i$, and the largest $\lvert c_i \rvert$ | One for each signal |
| `gemm_nt` | $\mathbf{V}\tilde{\mathbf{C}}^\mathsf{T}$, in `w` | Section 1.5 |
| `standard_image_bitmasks` | The bits of the $\mathcal{S}_i$ | One for each 64 signals and cell |
| `bitmask_overlaps` | $\lvert \mathcal{S}_i \cap \mathcal{S}_j \rvert$ for each candidate pair, and $\lvert \mathcal{S}_i \rvert$ | One for each pair |
| `rank_1_nmf_fit` | The merged signal of each connected component of the pairs | One for each component |

**`standardize`.** `standardize.wgsl` computes $\tilde{c}_i$, the mean of $c_i$, the norm of $c_i - \bar{c}_i$, the sums
of $c_i$ and of $\tilde{c}_i$, and the largest absolute value of $c_i$. Workgroup i has 256 invocations and goes through
$c_i$ in chunks of 1,024 frames, one vec4 of each chunk per invocation. It goes through the trace three times: for the
sum and the largest absolute value, for the norm, and for $\tilde{c}_i$ and its sum. For each chunk, `workgroup_sum`
adds the vec4s of the invocations, and invocation 0 stores the sum of the chunk in the workgroup variable `chunk_sums`,
which a last `workgroup_sum` adds. Figure 81 shows the chunks.

![The chunks of a trace in standardize and the vec4s that invocation 0 reads](figures/standardize_chunks.svg)

**Figure 81** The chunks of a trace in `standardize`, and the vec4s that invocation 0 reads.

**`gemm_nt`.** `gemm_nt.wgsl` computes the $r$-by-$k$ matrix $\mathbf{V}\tilde{\mathbf{C}}^\mathsf{T}$ into `w`, in 8
splits of the frames, one dispatch per split, each of which adds its part into `w` (`accumulate_splits`, Section 1.5).

**`standard_image_bitmasks`.** `standard_image_bitmasks.wgsl` computes the bits of the $\mathcal{S}_i$. Workgroup (x, c)
has 256 invocations and computes the signals 64x to 64x + 63 at the pixels of cell c: a small product of the cell's tile
with the rows of $\mathbf{V}\tilde{\mathbf{C}}^\mathsf{T}$ for the cell's columns. The workgroup first copies these
rows, for its 64 signals, into the workgroup variable `w_tile`, 16 vec4s for each column. With the 64 signals of the
workgroup numbered from 0, invocation `lid` computes the signals 16 (`lid` / 64) to 16 (`lid` / 64) + 15 at the 4
horizontally adjacent pixels of vec4 `lid` % 64 of the tile columns, as in Section 2.4: 64 values in registers.
Figure 82 shows what invocation 65 reads.

![w_tile in workgroup memory and the tile columns that invocation 65 reads](figures/bitmask_reads.svg)

**Figure 82** `w_tile` in workgroup memory, and the tile columns that invocation 65 of `standard_image_bitmasks` reads.

From its 64 values, $m_x$, $n_x$ and the sums of the $\tilde{c}_i$, an invocation computes the values of the images and
sets the bits of those above the threshold with `atomicOr` in the workgroup variable `word_tile`. After a
`workgroupBarrier`, the workgroup writes the words of its 64 signals into the buffer `bits`. In workgroup (x, c), x
indexes the signals, so that the workgroups that read the tile of the same cell are next to each other in the grid. The
bits of a signal are stored cell by cell (Section 2.2): a cell of 256 pixels takes 8 words of 32 bits, and bit b of word
w is pixel 32w + b of the cell, with the pixels of the cell numbered row by row. Figure 83 shows the bits of a signal.

![The words of bits of a signal](figures/bitmask_layout.svg)

**Figure 83** The words of bits of a signal: 8 for each cell, each word two rows of the cell.

**`bitmask_overlaps`.** `bitmask_overlaps.wgsl` counts $\lvert \mathcal{S}_i \cap \mathcal{S}_j \rvert$ for a pair
$(i, j)$, or $\lvert \mathcal{S}_i \rvert$ for a pair $(i, i)$, as the number of bits set in both masks. Workgroup e has
256 invocations and counts pair e. Invocation `lid` adds the bits set in the vec4s of words `lid`, `lid` + 256, and so
on, with `countOneBits` of the AND of the words, and `workgroup_sum` adds the counts, which are exact as integers below
$2^{24}$.

**`rank_1_nmf_fit`.** `rank_1_nmf_fit.wgsl` computes the merged signal of each connected component of the pairs.
Workgroup g has 256 invocations and computes component g. `SignalMerger.merge` lists on the CPU the union of the pixels
of the members of each component, and for each union pixel and member, the index of the member's entry in `a_values`, or
none. Figure 84 shows this for a component of 3 members.

![The entries of the members of a component at the union of their pixels](figures/merge_union_entries.svg)

**Figure 84** The entries of the members of a component at the union of their pixels.

The workgroup keeps the dot products of the members, $a_j \cdot a$ and $c_j \cdot c$, in the workgroup variables
`spatial_dots` and `temporal_dots`, and $a$, its mask and $c$ in memory. Invocation `lid` computes the union pixels
`lid`, `lid` + 256, and so on, of $a$, and the vec4s `lid`, `lid` + 256, and so on, of the frames of $c$, so that it
reads back only the values that it wrote. The workgroup performs three steps:

1. Each invocation computes $a$, the mean of the members, at its union pixels, and the mask $a > 0$.
2. The workgroup computes $a_j \cdot a$ for each member into `spatial_dots`, and $\lVert a \rVert^2$, with
   `workgroup_sum`. Then each invocation computes $c$ at its vec4s from the traces of the members and `spatial_dots`.
3. The workgroup computes $c_j \cdot c$ for each member into `temporal_dots`, and $\lVert c \rVert^2$. Then each
   invocation computes $a$ at its union pixels from the entries of the members and `temporal_dots`, times the mask.

Steps 2 and 3 run 5 times. `SignalMerger.merge` reads $a$ back: its nonzero values are the footprint of the merged
signal, and $c$ is its trace.

The residual correlation images, the deletion and the mask expansion run the kernels of Table 26.

**Table 26** Kernels of the residual correlation images and the mask expansion

| Kernel | Computes | Workgroups |
|---|---|---|
| `standardize` | $\tilde{c}_i$ and the statistics of each trace, as for the merge test | One for each signal |
| `gemm_nt`, `assemble_columns` | $\mathbf{V}\tilde{\mathbf{C}}^\mathsf{T}$ of the new signals, in `w` | Section 1.5, and one invocation for each value |
| `gemm_nt`, `row_sums`, `x_sub_y` | $(\mathbf{V} - q_0 q_1)\tilde{\mathbf{C}}^\mathsf{T}$ in `w_prime` and $(\mathbf{V} - q_0 q_1)\mathbf{1}$ in `v_prime`, with a ring term | Sections 1.5 and 4, and one invocation for each value |
| `trace_products` | $c_s \cdot \tilde{c}_i$ for the neighbors $s$ of $i$ in the overlap graph, and $c_i \cdot \tilde{c}_i$ | One for each signal |
| `residual_pixels_x` | $u_x^\mathsf{T} (\mathbf{V} - q_0 q_1)\mathbf{1}$ at each pixel, in `uv_sums`, and $u_x^\mathsf{T} (\mathbf{V} - q_0 q_1)\tilde{c}_i$ for each entry $(x, i)$, in `x_entries` | One for each cell |
| `residual_pixels` | The parts of the images at each pixel | One for each cell |
| `residual_support_values` | $\rho^{\mathrm{res}}_i$ on the support of $i$, its largest value and the brightness | One for each signal |
| `trace_products` | $c_s \cdot \tilde{c}_i$ for the neighbors $s$ of $i$ in the dilated overlap graph | One for each signal |
| `residual_image_values_x` | $u_x^\mathsf{T} (\mathbf{V} - q_0 q_1)\tilde{c}_i$ at the pixels $x$ of the dilated support of $i$ off its support | One for each signal |
| `residual_image_values` | $\rho^{\mathrm{res}}_i$ on the dilated support of $i$ | One for each signal |
| `scatter` | The values of the expanded footprints | One invocation for each old entry |

**`assemble_columns`.** `assemble_columns.wgsl` builds $\mathbf{V}\tilde{\mathbf{C}}^\mathsf{T}$ of the new signals in
`w`, one invocation per value. Row $l$ of `w` holds the columns of the preserved signals, copied from the previous `w`,
then the columns of the other signals, from `gemm_nt`, then zeros up to a multiple of 4 signals. The other signals are
the merged signals after a merge, and all signals when none is preserved. After a deletion, the preserved signals are
the kept ones, and `gemm_nt` computes no column. The two buffers of `w` alternate, so that the previous one is read
while the next one is written.

**`gemm_nt` and `x_sub_y`.** These kernels subtract the ring term. `gemm_nt` computes
$\tilde{\mathbf{C}} q_1^\mathsf{T}$ and $q_0 q_1 \tilde{\mathbf{C}}^\mathsf{T}$, and `x_sub_y` subtracts the latter from
`w`, which gives $(\mathbf{V} - q_0 q_1)\tilde{\mathbf{C}}^\mathsf{T}$ in `w_prime`. Likewise, `row_sums` computes
$q_1 \mathbf{1}$, `gemm_nt` computes $q_0 q_1 \mathbf{1}$, and `x_sub_y` subtracts it from the sums of the rows of
$\mathbf{V}$, which gives $(\mathbf{V} - q_0 q_1)\mathbf{1}$ in `v_prime`.

**`trace_products`.** `trace_products.wgsl` (Section 5) computes $c_s \cdot \tilde{c}_i$ for the neighbors $s$ of $i$ in
a graph, and $c_i \cdot \tilde{c}_i$. For the residual correlation images, the graph is the overlap graph (Section 2.3).
For the mask expansion, it's the dilated overlap graph of `compute_dilated_overlap_graph`, in which the neighbors of $i$
are the signals with an entry at a pixel of the dilated support of $i$.

**`residual_pixels_x` and `residual_pixels`.** `residual_pixels.wgsl` computes the parts of the residual correlation
images at each pixel $x$: the mean of the pixel's trace in $\mathbf{U}(\mathbf{V} - q_0 q_1)$, which is masknmf's
`residual_correlation_image_mean`, the squared norm of $e_x - \bar{e}_x$ (`norm2`), the normalizer
$\sqrt{\lVert e_x - \bar{e}_x \rVert^2 + T \eta^2}$ of the images off the supports, and
$u_x^\mathsf{T} (\mathbf{V} - q_0 q_1)\tilde{c}_i$ for each entry $(x, i)$ of $\mathbf{A}$ at the pixel (`x_entries`).
It has two entry points, because one kernel bound 19 storage buffers ([An Example Kernel](#an-example-kernel)). In
both, workgroup c has 256 invocations, one for each pixel of cell c. First, `residual_pixels_x` computes the products
with the row $u_x$ of $\mathbf{U}$: invocation `lid` reads value `lid` of each tile column of the cell, so that adjacent
invocations read adjacent values (Figure 27). For each tile column, all invocations read the same value of `v_prime`,
for $u_x^\mathsf{T} (\mathbf{V} - q_0 q_1)\mathbf{1}$ (`uv_sums`). For each entry at its pixel, an invocation reads the
column of `w_prime` of the entry's signal at the cell's columns. Then `residual_pixels` reads `uv_sums` and
`x_entries`, and the products of the signals of the other entries at the pixel, and computes the parts.

**`residual_support_values`.** `residual_support_values.wgsl` computes $\rho^{\mathrm{res}}_i$ at the entries of $a_i$
from `x_entries`, `norm2` and the products. Workgroup i has 256 invocations, and invocation `lid` computes the entries
`lid`, `lid` + 256, and so on. `workgroup_max` gives the largest value and the largest $\lvert a_{xi} \rvert$, and the
brightness is the latter times the largest $\lvert c_i \rvert$ of `standardize`.

**`residual_image_values_x` and `residual_image_values`.** `residual_image_values.wgsl` computes
$\rho^{\mathrm{res}}_i$ at the pixels of the dilated support of $i$, which `dilate_supports` lists on the CPU. It has two
entry points, because one kernel bound 17 storage buffers ([An Example Kernel](#an-example-kernel)). In both, workgroup
i has 256 invocations, and invocation `lid` computes the pixels `lid`, `lid` + 256, and so on. At each pixel $x$ off
the support, `residual_image_values_x` computes $u_x^\mathsf{T} (\mathbf{V} - q_0 q_1)\tilde{c}_i$ from the tile of the
pixel's cell and `w_prime`. Then `residual_image_values` copies the value of `residual_support_values` at a pixel of
the support. At another pixel, it subtracts $a_{xs}\, c_s \cdot \tilde{c}_i$ for the signals $s$ with an entry at $x$
from the product of `residual_image_values_x`, and divides by the normalizer of $x$.

**`scatter`.** `scatter.wgsl` builds the values of the expanded footprints. The new supports are computed on the CPU
from the values on the dilated supports, and `scatter` writes the value of each kept entry at its place among the new
entries, one invocation per old entry. The new entries keep the 0 of the new buffer.

**Python.** `CorrelationImages(compression)` computes the Gram matrices of $\mathbf{V}$, $\eta$ (`robust_noise`), and
$m_x$ and $n_x$ of the standard correlation images when it's created. It has the methods `set_uv_norms(signals)`,
`get_merge_pairs(signals, merge_threshold, overlap_threshold)`, `get_merge_candidates()`,
`update_residual(signals, preserved=None)`, `get_signals_to_keep(deletion_threshold, min_brightness)`,
`expand_masks(support_threshold, frame_batch_size)` and `set_background_images(signals)`, and getters for the images and
the normalizers. `dilate_supports`, `get_candidate_pairs` and `compute_dilated_overlap_graph` run on the CPU.
`SignalMerger(compression, frame_batch_size).merge(signals, pairs)` finds the connected components with networkx, and
returns the new signals and the old indices of the preserved signals. Figure 85 shows the methods of an update of the
supports and their kernels.

![The methods of an update of the supports and their kernels](figures/support_update_flow.svg)

**Figure 85** The methods of an update of the supports and their kernels.

### 6.6 End of a Pass

After the last iteration, `demix` computes masknmf's outputs of the pass in three steps:

1. `CorrelationImages.update_residual` computes the residual correlation images with the final traces and ring term.
   When the last iteration updated the supports, `update_residual(signals)` reuses
   $\mathbf{V}\tilde{\mathbf{C}}^\mathsf{T}$ and the norms of that update, since its merges, deletions and mask
   expansion leave them those of the final signals. Otherwise, `set_uv_norms(signals)` and
   `update_residual(signals, [])` compute them again.
2. `CorrelationImages.set_background_images(signals)` computes the mean and the normalizer of the background movie
   $\mathbf{U} q_0 q_1$ at each pixel, or 0 without a ring term. `gemm_nt` computes $q_1 q_1^\mathsf{T}$ and
   $q_0 (q_1 q_1^\mathsf{T})$, and `cell_gram` computes the matrices $q_0 (q_1 q_1^\mathsf{T}) q_0^\mathsf{T}$ of the
   cells. `row_sums` computes $q_1 \mathbf{1}$, `gemm_nt` computes $q_0 q_1 \mathbf{1}$ in the first column of a matrix
   of 4 columns, and `gather_columns` copies this column, one invocation per value. Then `cell_quadratic_form` computes
   the mean and the normalizer as for the standard correlation images, without the noise term.
3. `LocalCorrelationImage.compute(noise, 1, sign, signals, detrender)` computes the global residual correlation image
   with the kernels of Section 5.

`Demixer.get_results()` calls `get_demixing_results` in `demix/_results.py`, which reads the outputs back and builds
masknmf's `DemixingResults`.

---

## 7. The 1p Pipeline

`OnePhotonPipeline(movie, frame_rate, frame_batch_size=300)` in `pipeline/_pipeline.py` runs masknmf's one-photon
pipeline (`OnePhotonCalciumPipeline`) with its `default_configs()` on a raw movie of 8-bit or 16-bit integers. This
section presents the steps of the pipeline and the methods that run them. The frame rate converts the windows of the
detrenders from seconds to frames, and `frame_batch_size` is masknmf's number of frames of a batch of the motion
correction and its largest number of signals in a group (Section 2.3). The following code shows how the pipeline is
used:

```python
pipeline = OnePhotonPipeline(movie, frame_rate=10.0)   # movie [n_frames, height, width], raw
pipeline.motion_correct()                              # without it, compress takes movie as motion corrected
pipeline.compress()
for p, iteration in pipeline.demix_filtered():         # (pass, iteration) after each iteration
    ...
for p, iteration in pipeline.demix_unfiltered():
    ...
pipeline.export(path)                                  # masknmf's DemixingResults of the last pass
```

As shown, `demix_filtered` and `demix_unfiltered` are generators, like `Demixer.demix` (Section 6.1), and give the pass
and the iteration after each iteration. Figure 86 shows the steps of the pipeline.

![The steps of the 1p pipeline](figures/onephoton_flow.svg)

**Figure 86** The steps of the 1p pipeline.

The methods of `OnePhotonPipeline` perform these steps:

1. `motion_correct(exclude_border_radius=0)` runs a `PiecewiseRigidMotionCorrector` with masknmf's
   `motion_correct_config` (patches of at least 100-by-100 pixels that overlap by 30, rigid shifts of at most 30
   pixels, deviations of at most 3) and the highpass filter of its `motion_correct_filter_config`
   (`reference_highpass_sigma` 5): the template and the shifts come from the highpassed frames (Section 3). It keeps
   the registration array and masknmf's shift mask (`construct_moco_template`): 0 on the rows and the columns at the
   edges of the frame into which the shifts move pixels from outside the frame, and on `exclude_border_radius` pixels
   at each edge, 1 on the other pixels.
2. `compress(seed=0)` runs the `Compressor` with masknmf's `compress_config` (blocks of 32-by-32 pixels, 20 components,
   `sim_conf` 5) and the compression detrender, on the registration array with the shift mask as the pixel weighting
   after `motion_correct`. Then it runs `filter_global_signal` with `rank` 20 and 5 oversamples and
   `filter_spatial_highpass` with `filter_sigma` 5 on its result (Section 4). It keeps both compressions.
3. `demix_filtered()` creates a `Demixer` of the filtered compression and runs the two passes of
   `filtered_demixing_config`. Each pass is a superpixel initialization (Section 5) followed by `demix` (Section 6),
   without the ring model (`ring_model_start_pt` None).
4. `demix_unfiltered()` creates a `Demixer` of the compression and runs the two passes of `unfiltered_demixing_config`,
   with the ring model from the first iteration, a ring of radius 50 pixels and bins of 50-by-50 pixels. The first pass
   starts from the signals of the filtered passes with the custom initialization (Section 5): their footprints without
   explicit zeros, which masknmf's dense export drops, and their traces. The second pass starts from a superpixel
   initialization on the residual of the first, ring term included (`carry_background`). At the end,
   `Demixer.get_results` builds the `DemixingResults` of the last pass.
5. `export(path)` writes them to an hdf5 file.

`_run_passes` is masknmf's `run_multipass`: each pass initializes signals and then demixes, and a pass whose
initialization finds no signals ends the passes, or raises an error if it's the first. All passes demix with `sign`
positive, 40 iterations, `update_frequency` 4 and `reassign_background`, which acts only with the ring model.
`OnePhotonPipeline` gives every initialization and every pass the demixing detrender. The detrenders are those of
masknmf's run, set in seconds by `get_spline_detrender`: windows of 15 s, a knot every 10 s, a smoothing of 0.3 s and
the edges of `edge_mode` "line" (Section 4). The knots of the demixing detrender are dense at the start: the first
knot at 0.5 s, each gap 1.5 times the gap before it, at most 10 s (`geometric_knot_positions`).
`TwoPhotonPipeline` has the detrenders of masknmf's 2p run: for the compression, a window of 40 s and a knot every
25 s, and for the demixing, a window of 20 s and a knot every 20 s, both with a smoothing of 0.3 s and mirrored edges.

`sanity_check_pipeline_1p.py` runs `OnePhotonPipeline` on `data/1p.tif`, a raw movie of 1,000 frames of 128-by-128
pixels at 10 frames per second, and masknmf's `OnePhotonCalciumPipeline` twice, with other random draws and without
its denoisers. The shifts, the shift masks and the ranks are the same. 42 to 44 of masknmf's signals match a signal of
`OnePhotonPipeline` with a cosine similarity of the footprints above 0.8, and 38 or 39 match a signal of masknmf's other
run.

Not ported: the denoised compression (the `Compressor` compresses as `CompressStrategy` does), the raw traces
(`estimate_temporal_demixed_raw`), the infill of bad frames and negative indicators (`indicator_polarity`).

---

## 8. Viewers and Scripts

This section presents the classes that compute frames for display on the GPU, and the scripts that use them. Each viewer
writes its frame into the texture of a fastplotlib `TextureArray` created with `cpu_buffer=False`, and shows it with an
`ImageGraphic`.

**`DemixingFrames`.** `DemixingFrames(compression)` in `demix/_viz.py` computes frame $t$ of $\mathbf{U}\mathbf{V}$, of
$\mathbf{A}\mathbf{C}$ and of the residual $\mathbf{U}\mathbf{V} - \mathbf{U} q_0 q_1 - \mathbf{A}\mathbf{C} - b$ into
three textures. `set_signals` sets the signals, and setting `t` computes a frame with the kernels of Figure 87.

![The kernels of DemixingFrames](figures/demixing_frames_flow.svg)

**Figure 87** The kernels of `DemixingFrames`.

`ring_frame.wgsl` computes $q_0 (q_1)_{:,t}$, one invocation per row of $q_0$. `demixing_frames.wgsl` has one workgroup
per cell, which copies the values of frame $t$ of $\mathbf{V}$ and of the ring term at the cell's columns of
$\mathbf{U}$ into the workgroup variables `v_t` and `x_t`. Invocation `lid` computes the 4 pixels of vec4 `lid` of the
cell's tile columns, as `cell_spmm` does (Section 2.4), and sums $a_{xi}\, c_i(t)$ over the entries of $\mathbf{A}$ at
each of its pixels (`pixel_ptr`, Section 2.3).

**Other viewers.** Three other classes compute frames in the same way:

- `MotionCorrectedFrames(registration)` in `motion_correct/_viz.py` corrects frame $t$ in float32 with
  `MotionCorrection.correct_frames`, and `frame_texture.wgsl` copies it into a texture, one invocation per pixel.
- `UVImage(compression)` in `compress/_viz.py` computes frame $t$ of $\mathbf{U}\mathbf{V}$, rescaled with masknmf's
  `noise_variance_image` and `mean_image`, with `uv_frame.wgsl`. Like `demixing_frames`, it has one workgroup per cell
  with the values of $\mathbf{V}$ at the cell's columns in workgroup memory, and 4 pixels per invocation.
- `SpMVImage` in `core/_spmv.py`, the starting point, computes $\mathbf{A}\mathbf{C}_{:,t}$ with $\mathbf{A}$ in CSR
  format.

**Scripts.** The scripts of `python/scripts/run/` use the viewers. `run_compression.py` shows the motion corrected movie
(`MotionCorrectedFrames`), and after "compress" the compressed movie (`Compressor`, `DemixingFrames`). `run_demixer.py`
loads the compression of a masknmf `DemixingResults` file, has the buttons "initialize signals"
(`Demixer.initialize_signals`) and "demix signals" (one iteration of `Demixer.demix` per rendered frame), and shows the
frames of $\mathbf{U}\mathbf{V}$, $\mathbf{A}\mathbf{C}$ and the residual, and the trace of the selected signal.
`run_pipeline.py` does both on a motion corrected movie: "compress", then "initialize signals" and "demix signals".
`run_1p_pipeline.py` runs the 1p pipeline of Section 7 with one button per step, "compress", "demix filtered", "demix
unfiltered" and "export", and shows each pass while it runs. The `sanity_check_*.py` scripts of
`python/scripts/sanity_checks/` compare each step with masknmf's own functions on the same inputs, and the
`benchmark_*.py` scripts and `tune_hals.py` of `python/scripts/benchmarks/` measure the kernels.

---

## 9. Kernel Index

Table 27 lists the kernels in `kernels/`, the entry points of the files whose entry points aren't named after the file,
the methods that run the kernels, and the sections that describe them.

**Table 27** The kernels, the methods that run them, and the sections that describe them

| Kernel | Entry points | Called from | Section |
|---|---|---|---|
| `a_downsample` | | `FluctuatingBaseline._encode_movie` | 6.2 |
| `a_spmm_t` | | `Demixer._encode_a_sums`, `FluctuatingBaseline.reassign_background_to_signal` | 6.2, 6.4 |
| `a_spmv` | | `Demixer._update_superpixels` | 5 |
| `apply_pwrigid_shifts` | | `MotionCorrection._prepare_band`, `PiecewiseRigidMotionCorrector._correct_chunk_mean` | 3.2, 3.5 |
| `apply_rigid_shifts` | `shift_columns`, `shift_rows`, or with one line `shift_columns_forward`, `shift_columns_inverse`, `shift_rows_forward`, `shift_rows_inverse` | `MotionCorrection._prepare_band`, `RigidMotionCorrector._correct_chunk_mean` | 3.2, 3.5 |
| `assemble_columns` | | `CorrelationImages.update_residual` | 6.5 |
| `bitmask_overlaps` | | `CorrelationImages.get_merge_pairs` | 6.5 |
| `block_pca` | | `Compressor._encode_block_pca` | 4 |
| `block_products` | `block_sketch`, `sketch_split_sums`, `block_projection`, `noise_projection` | `Compressor._encode_block_products`, `tune_block_products` | 1.8, 4 |
| `block_qr` | `block_qr`, `tsqr_leaves`, `tsqr_nodes`, `tsqr_apply_nodes`, `tsqr_apply_leaves` | `Compressor._encode_block_qr`, `Compressor._encode_tsqr` | 4 |
| `block_svd` | | `Compressor._encode_block_svd` | 1.3, 4 |
| `cell_gram` | | `Compressor._encode_block_gram`, `CorrelationImages._encode_cell_gram` | 2.4, 4, 5, 6.5, 6.6 |
| `cell_quadratic_form` | | `CorrelationImages._encode_quadratic_form` | 2.4, 5, 6.5, 6.6 |
| `cell_spmm` | | `FluctuatingBaseline._encode_cell_spmm`, `CompressionFilters._encode_cell_spmm` | 2.4, 4, 6.2 |
| `cell_spmm_t`, `col_reduce` | | `FluctuatingBaseline._encode_projection`, `CompressionFilters._encode_projection` | 2.4, 4, 6.2 |
| `cell_spmm_t_unrolled` | `cell_spmm_t` | In place of `cell_spmm_t` if the kernel config gives it | 1.8 |
| `*_bounds`: `cell_gram_bounds`, `cell_quadratic_form_bounds`, `cell_spmm_bounds`, `cell_spmm_t_bounds`, `cell_spmm_t_unrolled_bounds`, `demixing_frames_bounds`, `neighbor_correlations_bounds`, `residual_image_values_bounds`, `residual_pixels_bounds`, `residual_traces_bounds`, `spatial_hals_bounds`, `standard_image_bitmasks_bounds`, `temporal_hals_w_bounds` | | The browser version's copies of the kernels of the cells, for its cells of 16 x 16 pixels, whose last row and column extend past the field of view (`js/docs/computation.md`); no Python code loads them | |
| `chunk_mean` | | `RigidMotionCorrector._correct_chunk_mean`, `PiecewiseRigidMotionCorrector._correct_chunk_mean` | 3.2 |
| `count_differences` | | `BitCheck` of the tuner | 1.8 |
| `cross_correlation_peaks` | | `RigidMotionCorrector._encode_peaks` | 3.3 |
| `demixing_frames`, `ring_frame` | | `DemixingFrames` | 8 |
| `fft_columns` | `fft_columns`, `ifft_columns` | `RigidMotionCorrector._encode_half_spectra`, `_encode_peaks`, `PiecewiseRigidMotionCorrector._estimate_patch_shifts` | 3.3, 3.4 |
| `frame_texture` | `frame_texture`, and `frame_mean_texture` for the rolling mean of the browser version (`RollingFrames`) | `MotionCorrectedFrames` | 8 |
| `gather_columns` | | `CorrelationImages.set_background_images`, `FluctuatingBaseline.reassign_background_to_signal`, `FluctuatingBaseline.apply_reassignment_background_term`, `CompressionFilters.filter_spatial_highpass` | 4, 6.2, 6.6 |
| `gemm_nn` | | `GEMMNN`, for the ring term of `HALS` | 1.5, 6.4 |
| `gemm_nt` | `gemm_nt`, `gemm_nt_reduce` | `GEMM`, and `Gram` for `gemm_nt_reduce` | Compute Shaders, 1.5 |
| `gram` | | `Gram`, for the Gram matrices of `FluctuatingBaseline` | 1.5, 6.2 |
| `gram_loop` | `gram` | `Gram`, where the tuner chooses it for `gram.wgsl` | 1.5, 1.8 |
| `hardware_probes` | `read_sweep`, `occupy` | `measure_hardware` of the tuner | 1.8 |
| `highpass` | `blur_rows`, `highpass` | `CompressionFilters.filter_spatial_highpass` | 4 |
| `highpass_frames` | | `RigidMotionCorrector._encode_highpass`, for masknmf's highpassed frames of the motion correction of the 1p pipeline | 3, 7 |
| `integer_shifts` | | `RigidMotionCorrector._estimate_shifts` | 3.3 |
| `jacobi_eigh` | `jacobi_init`, `jacobi_local`, `jacobi_update`, `jacobi_sort` | `BlockJacobiEigh` of `core/_linalg.py`, which no Python code calls; the browser version uses it in `FluctuatingBaseline` | 6.2 |
| `local_peaks` | | `Demixer._get_superpixels` | 5 |
| `maximin`, `subtract_trend` | | `SplineDetrender.encode` | 1.8, 4, 5 |
| `neighbor_average`, `neighbor_correlations`, `residual_traces`, `subtract_ring`, `trace_statistics` | | `LocalCorrelationImage.compute` | 5, 6.6 |
| `normal` | | `Compressor._encode_normal`, `FluctuatingBaseline._encode_omega`, `CompressionFilters._encode_omega` | 4, 6.2 |
| `oasis_ar1` | `select_counts`, `select_digit`, `select_next`, `initial_baseline`, `merge_frames`, `merge_pools`, `residual_sums`, `fit_sums`, `shift_sums`, `update_baseline`, `check_fit`, `update_shift`, `outputs` | `Deconvolver` of the browser version (`js/src/demix/deconvolution.js`), oasis's `constrained_oasisAR1`; no Python code loads it | |
| `patch_shifts` | `patch_peaks`, `patch_integer_shifts` | `PiecewiseRigidMotionCorrector._estimate_patch_shifts` | 3.4 |
| `pixel_median` | | `RigidMotionCorrector._encode_median` | 3.2 |
| `pixel_statistics` | | `Compressor._encode_pixel_statistics` | 4 |
| `qr` | | `QR` of `core/_linalg.py`, which no Python code calls; the browser version uses it in `FluctuatingBaseline` | 6.2 |
| `rank_1_nmf_fit` | | `SignalMerger.merge` | 6.5 |
| `real_fft_rows` | | `RigidMotionCorrector._encode_half_spectra` | 3.3, 3.4 |
| `region_traces` | `region_means`, `weighted_rows` | `RegionTraces` of the browser version (`js/src/compress/region_traces.js`), for the traces of a region in its compression tab and the lines of its signal plots; no Python code loads it | |
| `residual_image_values` | `residual_image_values_x`, `residual_image_values` | `CorrelationImages.expand_masks` | 6.5 |
| `residual_pixels` | `residual_pixels_x`, `residual_pixels` | `CorrelationImages.update_residual` | 6.5 |
| `residual_support_values` | | `CorrelationImages.update_residual` | 6.5 |
| `ring` | generated by `ring_wgsl` | `FluctuatingBaseline.update` | 6.2 |
| `ring_weights` | | `FluctuatingBaseline.update` | 6.2 |
| `row_roughness` | | `Compressor._encode_row_roughness` | 4 |
| `row_sums` | | `GPUComputation._encode_row_sums` | Compute Shaders, 4, 5, 6.4, 6.5, 6.6 |
| `rows_combination` | | `Compressor._encode_rows_combination`, `FluctuatingBaseline`, `CompressionFilters._encode_rows_subtraction` | 4, 6.2 |
| `scatter` | | `CorrelationImages.expand_masks` | 6.5 |
| `spatial_hals` | `spatial_hals_u_diff`, `spatial_hals` | `HALS.spatial_update` | 6.3 |
| `spatial_hals_diff`, `temporal_gram` | | `HALS.spatial_update` | 6.3 |
| `spline_coefficients` | `block_products`, `block_sums` | `SplineDetrender.encode` | 4 |
| `spline_solve` | `band_cholesky`, `band_solve_traces`, `band_solve_corrections` | `SplineDetrender.__init__`, `SplineDetrender.encode` | 4 |
| `standard_image_bitmasks` | | `CorrelationImages.get_merge_pairs` | 6.5 |
| `standardize` | | `CorrelationImages.get_merge_pairs`, `update_residual` | 6.5 |
| `subpixel_shifts` | `subpixel_sums`, `subpixel_step` | `RigidMotionCorrector._encode_subpixel` | 3.3, 3.4 |
| `subtract_trend_rows` | | `SplineDetrender.encode`, for traces in rows if the kernel config gives 4 traces per invocation | 1.8, 4 |
| `temporal_hals` | | `HALS.temporal_update` | 6.4 |
| `temporal_hals_partials`, `temporal_hals_w` | | `HALS.temporal_update` | 6.4 |
| `temporal_hals_projection` | `temporal_hals_ring_w`, `temporal_hals_projection` | `HALS.temporal_update` | 6.4 |
| `tile_frames` | | `Compressor._write_tiled_movie`, `MotionCorrection._prepare_tiles` | 2.1, 3.5, 4 |
| `trace_decay` | `frame_sums`, `lag_sums`, `decay_estimate` | `Deconvolver` of the browser version, oasis's `estimate_time_constant`; no Python code loads it | |
| `trace_noise` | `noise_segments`, `noise_totals` | `Deconvolver` of the browser version, oasis's `GetSn`; no Python code loads it | |
| `trace_products` | | `CorrelationImages.update_residual`, `expand_masks`, `Demixer._select_pure_superpixels` | 5, 6.5 |
| `trace_statistics_unrolled` | `trace_statistics` | In place of `trace_statistics` if the kernel config gives it | 1.8 |
| `trace_statistics_workgroup` | | `LocalCorrelationImage.compute` on GPUs without subgroups of 32 or more, and the browser version | 1.8, 5 |
| `trace_statistics_workgroup_unrolled` | `trace_statistics_workgroup` | In place of `trace_statistics_workgroup` if the kernel config gives it | 1.8 |
| `transpose` | | `GPUComputation._encode_transpose` | 4, 6.2 |
| `uv_frame` | | `UVImage` | 8 |
| `x_add_y` | | `FluctuatingBaseline.reassign_background_to_signal`, `FluctuatingBaseline.apply_reassignment_background_term` | 6.2 |
| `x_sub_y` | | `GPUComputation._encode_x_sub_y` | Compute Shaders, 6.5 |
| `reductions`, `random`, `fft` | included by other kernels | `load_shader(..., reductions=True)`, `random=True`, `fft=True` | 1.6, 3.3 |
| `spmv_csr_scalar`, `spmv_csr_vector` | `spmv_csr` | `SpMVImage`, the starting point | 1.1 |
| `matvec_coalesced` | `main` | `benchmark_matvec.py`, the starting point | 1.1 |
| `matvec` | `main` | no script loads it; the starting point | 1.1 |
| `signal_trace` | | not used: the viewer reads a trace with `SignalBuffers.get_trace` | |
| `temporal_hals_cumulator` | | not used: the rows of partial sums of superblocks replaced it | |

---

## 10. Kernel Tests

This section presents the tests of the kernels, in `python/tests/kernels/` and `js/tests/`. Each kernel has a file of
real data: the inputs of one of its dispatches in a run of the pipeline on a crop of a test movie, and the outputs of
that dispatch, the expected outputs. The demixing kernels, for example, get the compression of the crop. The tests run
each kernel alone on the inputs of its file and compare its outputs with the expected outputs. They also check that
numpy, scipy or masknmf compute the expected outputs from the same inputs, and that the variants of the kernel config
give the expected outputs, all within floating-point error, on any device. An end-to-end test runs the pipeline on the
raw crop and compares its final output with the expected final output. Two viewers show the inputs and the outputs of
each kernel, one with fastplotlib and one in the browser.

### 10.1 The Test Data

The tests use crops of a two-photon movie and of a one-photon movie, in two sets of frames: "ci", the first 1,000
frames, whose tests take a few minutes, and "full", all the frames, whose tests take about 8 minutes. Table 28 lists the
crops. `make_crops.py` cuts them from the movies in `data/` into `data/kernel_tests/crops/<movie>_<set>.tif`, as raw
movies, whose motion the pipeline corrects first:

```
PYTHONPATH=python python python/tests/kernels/make_crops.py
```

**Table 28** The crops of the test movies

| Movie | File | Rows | Columns | Frames of "full" | Values | Frame rate | Pipeline |
|---|---|---|---|---|---|---|---|
| 2p | `ek350_250610_00001.tif` | 0 to 300 | 100 to 500 | 11,796 | int16 | 19.6568 Hz | `TwoPhotonPipeline` |
| 1p | `concat_1p.tiff` | 200 to 552 | 150 to 550 | 23,711 | uint8 | 20 Hz | `OnePhotonPipeline` |

The 1p crop has 352 rows, not 350. The cells of $\mathbf{U}$ have the side of the greatest common divisor of the block
starts, the block sizes and the sides of the field of view, which must be a multiple of 4 (Section 2.2). With 352 rows,
the cells of the 1p crop have 16 × 16 pixels, as in the browser version. Those of the 2p crop have 4 × 4 pixels.

### 10.2 Kernel Files

`make_kernel_files.py` makes the test data of a movie in a set. It runs the pipeline on the raw crop, then the steps of
Section 10.3, and writes a file for each kernel: the values of its bindings just before and just after one of its
dispatches. It also writes the final output of the pipeline, for the end-to-end test.

```
PYTHONPATH=python python python/tests/kernels/make_kernel_files.py --set ci --movie 2p [--adapter 0]
```

The first run of the pipeline uses the kernel config of the adapter. It writes the final output, masknmf's
`DemixingResults`, into `data/kernel_tests/pipeline/<set>/<movie>.h5`. The next runs record the dispatches, with the
original kernel files instead of the variants of the tuning. They wrap `ComputeShader.encode` from outside the package.
Around the compute pass of the dispatch, they record copies of the bound buffers into the same command encoder, so the
copies hold exactly what the kernel read and wrote, and they read them back after the submit. A run only counts the
dispatches of each kernel and the bytes of their copies, and the next run records the middle one of the dispatches
whose copies hold at most 1 GiB. The first dispatch of a kernel can be a special case: at the first update of HALS,
each signal has one pixel. The kernels that also run on the simulated noise blocks of the compression (Section 4) are
recorded on movie data, except `noise_projection`, which runs only on the simulated blocks.

The recording changes nothing in the package: it adds `COPY_SRC` to the usage of the storage and uniform buffers,
records the arguments of `ring_wgsl`, and records `BlockJacobiEigh` with one compute pass per dispatch, in the same
order. The copies of a dispatch must fit in the GPU memory beside the pipeline. A kernel whose copies didn't fit is
recorded in a later run, in at most three runs.

All the runs, and the end-to-end test, give the compressor 3 GiB of free GPU memory (`pipeline_run.py`). The compressor
measures the free memory and lays out the movie in it (Section 4). Where a movie doesn't fit at once, as all the frames
of a crop on the RTX A1000, the free memory differs from run to run, and with it the layout and the dispatches.

The file of a kernel is `data/kernel_tests/kernels/<set>/<movie>/<file stem>.<entry point>.h5`. The kernel is a group
`kernels/<file stem>.<entry point>`, and each array is stored once, in `blobs/`:

```
kernels/subtract_ring.subtract_ring/    file "subtract_ring.wgsl", composition ["subtract_ring.wgsl"], wgsl_sha256,
                                        gpu "amd_radeon_780m_radv_phoenix", tolerance 0.0001
    dispatch_2/                         index 2, n_dispatches 4, grid [1, 350, 1],
                                        constants {"rank": 2797, "n4": 250, "ring_rank_padded": 108}
        binding_0/                      name "v", kind "read-only storage", before: a link to /blobs/<f4_4f78...
        binding_3/                      name "out", kind "storage", before, after, view {"layout": "lines", ...}
blobs/<f4_6791...                       the expected values of out after the dispatch, float32
```

`gpu` names the GPU of the expected outputs. `n_dispatches` is the number of dispatches of the kernel in the run that
counted them, and `index` the recorded one. `write_views.py` adds the attribute `view` to the bindings, and the
attribute `tolerance` to the kernels that have a reference, for the browser (Sections 10.6 and 10.7):

```
PYTHONPATH=python python python/tests/kernels/write_views.py [--set ci]
```

Table 29 gives the time of `make_kernel_files.py` on the Radeon 780M, and the files that it wrote. In the set "full" of
the 2p crop, the copies of `tile_frames` didn't fit in the GPU memory beside the pipeline in any run, so it has no file
there.

**Table 29** The kernel files of the crops

| Set | Crop | Time | Kernel files | Size | Largest file | Final output |
|---|---|---|---|---|---|---|
| ci | 2p | 187 s | 113 | 5.3 GB | 559 MB | 141 MB |
| ci | 1p | 150 s | 113 | 4.2 GB | 637 MB | 177 MB |
| full | 2p | 570 s | 112 | 12.3 GB | 1.36 GB | 535 MB |
| full | 1p | 553 s | 113 | 13.0 GB | 662 MB | 517 MB |

The composition lists the files of the module in order: `reductions.wgsl` or `random.wgsl` before the file of the
kernel, `fft.wgsl` after it (Section 1.6). `store.py` reads and writes the kernel files, and `replay.py` runs the
dispatch of a file again with the current files of `kernels/`.

### 10.3 Kernels Outside the Pipeline

Some kernels don't run in the pipeline of the crops. `extra_steps.py` runs them on data of the pipeline or of the crop:

- the kernels of the figures of Section 1.5 and `matvec` on rows of $\mathbf{V}$, `signal_trace` on the traces of the
  signals, and `temporal_hals_cumulator` on the inputs of a dispatch of `temporal_hals`;
- `qr` and `jacobi_eigh` on rows of $\mathbf{V}$ and their Gram matrix, `SpMVImage`, and the local correlation image
  without subgroups, which runs `trace_statistics_workgroup`;
- the bit check of the tuner (`count_differences`) and its hardware probes;
- three test kernels in `python/tests/kernels/wgsl/`, which call the functions of `reductions.wgsl`, `random.wgsl` and
  `fft.wgsl` on a frame of the crop;
- a compression of the first 1,000 frames of the raw crop with a motion corrector, with leaves of 64 frames in the TSQR
  and one line of the FFT per workgroup: it runs the entry points of `block_qr` and `apply_rigid_shifts` that the
  pipeline doesn't run on these crops.

### 10.4 The Tests

Table 30 lists the tests. pytest runs them on the adapter `KERNEL_TESTS_ADAPTER`, its index in the order of
`VK_ICD_FILENAMES`, 0 by default, with the files of the set that `--set` gives:

```
PYTHONPATH=python pytest python/tests/kernels [--set ci]
```

The tests of the set "ci" took 200 s on the Radeon 780M, 207 s on the RTX A1000 and 393 s on the RTX 3080. Those of
the set "full" took 486 s on the Radeon 780M and 492 s on the RTX A1000. The generation and the tests of the set "full"
run the pipeline on all the frames of a crop. Run them on one GPU at a time, with no other GPU work: two of these runs
at once, on the Radeon 780M and the RTX A1000, hung the laptop.

**Table 30** The kernel tests

| Test | What it checks |
|---|---|
| `test_kernels.py` | Each kernel, run alone on the inputs of its file, gives the expected outputs within floating-point error, on any device: integers equal, and at most 0.1% of the floats of a binding differ by more than 1e-4 of its largest magnitude, or by more than the tolerance of the reference where it's larger. 32-bit integers are also compared as float32, for the float32 values that kernels write into `array<u32>`. On another device than that of the expected outputs, the subgroup size probe and kernel configs that don't fit the device are skipped, and `gemm_nn` without subgroups of 64. |
| `test_reference.py` | The expected outputs equal the outputs of the reference of the kernel on the inputs of the file, within its tolerance. It runs on the CPU. |
| `test_variants.py` | Each variant that a tuning can choose gives the expected outputs of the default kernel, as `test_kernels.py` compares them (Section 1.8): `gram_loop.wgsl`, the unrolled kernels, `block_sketch` and `block_projection` without the loads of the next frames or rows, and `ring` with each tile of `RING_TILES`. |
| `test_pipeline.py` | The end-to-end test: the pipeline on the raw crop gives the expected final output, the `DemixingResults`, on any device. It compares measures that don't depend on the free choices of the pipeline, the signs of the components of the compression and the order of the signals. The relative Frobenius differences of $\mathbf{U}\mathbf{V}$, of the mean image and of the noise image must be at most 1e-3, and that of $\mathbf{A}\mathbf{C}^\top$ at most 5e-2. The number of signals must be equal. The signals are matched one to one by the cosine similarity of their footprints, and each pair must have a footprint similarity of at least 0.9 and a trace correlation of at least 0.95. |

The limits of `test_pipeline.py` are the differences between two GPUs on the set "ci", with a margin. Table 31 gives the
differences of the final output of the RTX A1000 from the expected final output of the Radeon 780M. On the A1000, 2 of
the 2,797 components of the compression of the 2p crop and 6 of the 3,632 components of the 1p crop have the other
sign. The 1p crop gives the same 97 signals in the same order. The 2p crop gives the same 208 signals, but 123 of them
have another index, and 2 of them differ more than the others.

**Table 31** The differences of the final output of the RTX A1000 from that of the Radeon 780M, set "ci"

| Measure | 2p | 1p | Limit |
|---|---|---|---|
| Relative Frobenius difference of $\mathbf{U}\mathbf{V}$ | 1.0e-4 | 2.5e-4 | 1e-3 |
| Relative Frobenius difference of the mean image | 3.3e-6 | 4.6e-6 | 1e-3 |
| Relative Frobenius difference of the noise image | 3.2e-6 | 5.2e-5 | 1e-3 |
| Relative Frobenius difference of $\mathbf{A}\mathbf{C}^\top$ | 2.7e-2 | 9.4e-5 | 5e-2 |
| Lowest footprint similarity of the matched signals | 0.941 | 1.000 | 0.9 |
| Lowest trace correlation of the matched signals | 0.969 | 1.000 | 0.95 |

The test doesn't compare the other arrays of the `DemixingResults`. Some of them differ by more than floating-point
error on the same GPU: in two runs on the full 1p crop on the Radeon 780M, the values of the mean of the standard
correlation image, near 1e-8, differed by up to 0.69 of the largest one. These values are sums that cancel.

### 10.5 References

The reference of a kernel computes its outputs from the inputs of its file with numpy, scipy or masknmf, in float64,
from the definition of the operation, not by repeating the steps of the kernel. `references/` has a module for each
module of the package, and each module maps the kernels to their references:

```python
def get_subtract_ring(inputs: KernelInputs) -> dict[str, np.ndarray]:
    """out = V - q0 q1"""
    constants, before = inputs.constants, inputs.before
    rank, n4, ring_rank_padded = constants["rank"], constants["n4"], constants["ring_rank_padded"]
    v = before["v"][: rank * 4 * n4].reshape(rank, 4 * n4).astype(np.float64)
    q0 = before["q0"][: rank * ring_rank_padded].reshape(rank, ring_rank_padded).astype(np.float64)
    q1 = before["q1"][: ring_rank_padded * 4 * n4].reshape(ring_rank_padded, 4 * n4).astype(np.float64)
    out = before["out"].astype(np.float64)  # the values that the kernel doesn't write stay as they were
    out[: rank * 4 * n4] = (v - q0 @ q1).ravel()
    return {"out": out}


REFERENCES = {"subtract_ring.subtract_ring": Reference(get_subtract_ring, 1e-6)}
```

`KernelInputs` holds the values of the bindings before the dispatch, by name, the override constants with the defaults
of the code, and the grid. With a tolerance of 1e-6, each value of a float binding may differ from the reference by at
most 1e-6 times the largest magnitude of the expected values of the binding. Integers must be equal. A binding whose
values have different magnitudes, such as the fields of a struct, gives a scale for each value. Where the kernel makes
a free choice, the reference takes it from the expected outputs: the sign of a column of a QR factorization at a zero
pivot, the position of a maximum among values within float32 rounding of it, and the int16 of a value within float32
rounding of a half integer. The references of the merges and of the updates of the deconvolution (`deconvolution.py`)
repeat the float32 steps of their kernels: a merge of two pools is a decision on float32 values, and an update takes
differences of sums that cancel.

### 10.6 Viewers

`view.py` shows the file of a kernel with fastplotlib and runs the kernel on the GPU. It shows a row of subplots for
each binding: its values before the dispatch and, for an output, its expected values, its values after the run, their
difference and the values of the reference. It also prints the comparison of each output, as `test_kernels.py` makes
it. The views of `references/` give the shape and the layout of each binding: images with a slider, an image, lines or
values. A binding without a view is a line of its values.

```
PYTHONPATH=python python python/tests/kernels/view.py --movie 2p --kernel maximin.maximin [--set ci] [--adapter 0]
```

`js/tests/kernels/viewer.html` shows the same views in the browser, with the colormaps, the colorbar and the line plots
of the page. It opens the kernel files that you choose, lists their kernels, and shows each binding before the dispatch
and its expected values. Then it runs the kernel in the browser and shows the values after the run and their difference
from the expected values. It has no reference. Serve the root of the repository, open
`http://localhost:8888/js/tests/kernels/viewer.html?power=low-power` in Firefox, and choose the files of a folder of
`data/kernel_tests/kernels/`. The parameter `power` chooses the adapter, `high-performance` by default. `build_site.py`
doesn't publish the folder `js/tests/`.

### 10.7 The Browser Version

`js/tests/kernel_test.mjs` runs the dispatch of each kernel file of a folder in a headed Firefox, each kernel alone on
the inputs of its file with the `ComputeShader` of `gpu.js`, as `test_kernels.py` runs them with wgpu-native. It
compares the outputs with the expected outputs as `test_kernels.py` does, with the tolerance of the attribute
`tolerance` of the kernel, or 1e-4 without one. Firefox gives no subgroups, so it skips `gemm_nn`, `trace_statistics`
and the subgroup size probe.

```
KERNELS=data/kernel_tests/kernels/ci/2p [POWER=low-power] node js/tests/kernel_test.mjs
```

36 kernels run only in the browser version: the `*_bounds` kernels of its cells of 16 × 16 pixels, `region_means` and
`weighted_rows` of `region_traces.wgsl`, `frame_mean_texture` of the rolling mean, and the 18 entry points of the
deconvolution in `trace_noise.wgsl`, `trace_decay.wgsl` and `oasis_ar1.wgsl`. `js/tests/kernel_capture.mjs` records
them as `make_kernel_files.py` does: it runs the page through its UI on a crop, from the motion correction to the
deconvolution, and appends the wrapper of `ComputeShader.encode` to the `gpu.js` that the page loads, so `js/src/`
stays as it is. It writes a kernel file for each of them into the folder of the movie, beside the files of the Python
version, and `test_kernels.py` and `test_reference.py` also run on these files. `GPU` gives the attribute `gpu` of the
files, because Firefox doesn't give the name of the device. Run `write_views.py` after it.

```
MOVIE=2p GPU=amd_radeon_780m_radv_phoenix [SET=ci] [POWER=low-power] node js/tests/kernel_capture.mjs
```

The AR(2) deconvolution of the browser version is no WGSL kernel: the WASM module `js/vendor/oasis.wasm`, built from
the Rust crate `js/oasis/`, runs it in float64. `make_oasis_files.py` writes the traces of the expected final output
of the pipeline on a crop, with oasis's `deconvolve` of each with AR(2) and the deviates of its random draws, into
`data/kernel_tests/oasis/<set>/<movie>.h5`, and `js/tests/oasis_test.mjs` runs the module on them in Node.

```
PYTHONPATH=python:python/tests/kernels python python/tests/kernels/make_oasis_files.py --set ci --movie 2p
OASIS=data/kernel_tests/oasis/ci node js/tests/oasis_test.mjs
```
