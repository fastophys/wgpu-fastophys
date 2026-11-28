# NVIDIA Features for CUDA Kernels of masknmf

masknmf runs its motion correction, compression and demixing as PyTorch operations, which run on any GPU that PyTorch
supports. CUDA kernels written for masknmf would run only on NVIDIA GPUs, but they could use features of these GPUs that
PyTorch's operations don't use. This document lists these features, where masknmf would use each one, and what NVIDIA
or the authors of a paper measured for it. Some of the features pay off only on the data-center GPUs of clusters, such
as the A100, the H100 and the B200.

I didn't measure any of these features. The numbers come from the sources in the [References](#references), each cited
where it's used. The statements about masknmf come from its code, in the version of 2026-11-10. The examples use the
large movie of `docs/optimizations_compression.md`: 11,796 frames of 512-by-512 pixels, 6.2 GB in int16.

The sections are in the order of the gain that I expect, largest first. I have no profile of masknmf on a data-center
GPU, so this order is an estimate. Section 11 describes the profile that would check it.

1. [Reading the Movie](#1-reading-the-movie)
2. [Streaming the Blocks](#2-streaming-the-blocks)
3. [Tensor Cores at FP32 Accuracy](#3-tensor-cores-at-fp32-accuracy)
4. [CUDA Graphs](#4-cuda-graphs)
5. [Fused FFTs](#5-fused-ffts)
6. [Batched Small Factorizations](#6-batched-small-factorizations)
7. [Block-Sparse Products](#7-block-sparse-products)
8. [Thread Block Clusters](#8-thread-block-clusters)
9. [Float64](#9-float64)
10. [Several GPUs](#10-several-gpus)
11. [A Profile First](#11-a-profile-first)

## The Steps of masknmf

Each step of masknmf reads the movie, or arrays of its size, many times:

- The motion correction computes the cross-correlation of each frame with the template from their 2D FFTs
  (`masknmf/motion_correction/registration_methods.py:131–137`). The piecewise rigid correction does the same for each
  patch (`registration_methods.py:565–571`).
- The compression decomposes the movie in blocks of 32-by-32 pixels that start every 16 pixels, one block at a time, in
  a Python loop. A block is a 1,024-by-$T$ float32 array, where $T$ is the number of frames: 48 MB for the large movie.
  For an earlier version of masknmf, Table 1 of `docs/optimizations_compression.md` counts 16 reads and 7 writes of a
  block. The version of 2026-11-10 also runs 4 power iterations, and each one reads the block twice more
  (`masknmf/compression/decomposition.py:35–36`, `57–59`). A block is then read about 24 times.
- The demixing runs 40 iterations by default (`masknmf/pipelines/configs/demixing_configs.py:26`). Each iteration
  updates the footprints and the traces of the signals with HALS, from products with the compressed movie.

The WGSL kernels of our port read each block 11 times in int16, with the same 4 power iterations (`docs/pipeline.md`).
In the browser version of our port, the read of the raw movie takes most of the time of the motion correction
(`js/docs/computation.md`).

---

## 1. Reading the Movie

GPUDirect Storage (GDS) reads a file from NVMe drives into the memory of the GPU, through the cuFile API. Without GDS,
the CPU reads the file into its own memory and then copies it to the GPU. With GDS, in NVIDIA's words, "a direct data
path has only one copy, from source to target" [2].

NVIDIA measured GDS with its gdsio benchmark on a DGX-2, with 2 NVMe drives in RAID 0, 8 threads and reads of 1 MiB
[1]. A GPU on the same PCIe switch as the drives read 6.5 GB/s, at an average latency of 1.2 ms. A GPU on another
switch read 3.9 GB/s, at 2 ms. The place of the GPU in the PCIe tree thus changes the rate by 40%.

GDS can't read faster than the drives. It removes the copy through the memory of the CPU and the work of the CPU. On
2026-11-28, I measured the reads of the raw large movie on the laptop of our Radeon 780M. A read from its NVMe drive
took 1.76 s with 4 threads (3.5 GB/s). A copy from the page cache into an array took 0.31 s (20 GB/s). There, the
drive is the limit, and GDS would gain little. I expect GDS to gain most on servers whose drives together read faster
than the CPU can copy.

The large movie is a TIFF file. nvTIFF decodes TIFF files on the GPU, in strips or in tiles, uncompressed or compressed
with LZW, PackBits, Deflate, Zstandard, JPEG or JPEG 2000 [3]. masknmf would use GDS and nvTIFF for the reads of the
raw movie by the motion correction.

---

## 2. Streaming the Blocks

Most of masknmf's work on a block does little arithmetic for each value that it reads. Examples are the mean, the
normalization and the products of Table 1 of `docs/optimizations_compression.md`. The bandwidth of the memory limits
such kernels: 3.35 TB/s on an H100 SXM [4]. A kernel reaches this rate only when it keeps many reads in flight while it
computes.

Since Ampere, a kernel can copy data from global memory to shared memory asynchronously with `cuda::memcpy_async`,
without registers in between [6]. Since Hopper, the Tensor Memory Accelerator (TMA) copies tensors of 1 to 5
dimensions between global memory and shared memory [5]. With these copies, a thread block loads the next tile of a
block while it computes with the current tile. An SM of the H100 has 228 KB of shared memory, and a thread block can
use 227 KB of it [5]. The tiles can thus be large. NVIDIA's blog on the asynchronous copies gives no measured speedup
[6], so the gain must be measured on masknmf's own kernels.

The L2 cache could keep a block between its reads. A block of the large movie is 24 MB in int16 and 48 MB in float32,
and the H100 has 50 MB of L2 cache [5]. If the kernels decompose one block at a time, as masknmf does, an int16 block
could stay in the L2 cache through all its reads. An access policy window marks a range of memory to persist in a part
of the L2 cache that CUDA sets aside [7]. That part is smaller than the whole cache. An int16 block thus fits in it only
in movies of fewer than about 24,000 frames. I found no measured gain of these windows on an A100 or an H100.

---

## 3. Tensor Cores at FP32 Accuracy

Tensor Cores multiply small matrices much faster than the FP32 units of the SMs. An H100 SXM does 67 TFLOPS with its
FP32 units [4], and 494.7 TFLOPS with its TF32 Tensor Cores without sparsity [13]. But TF32 keeps 10 of the 23 bits of
the mantissa of FP32, so TF32 products change the results, and FP16 products change them more. Two methods give the
accuracy of FP32 on Tensor Cores:

- 3xTF32 splits each FP32 value into a TF32 value and a TF32 remainder, and sums three of the four products of these
  parts. CUTLASS provides it as the `OpMultiplyAddFastF32` operator, with FP32 inputs and outputs [9]. On an A100,
  Ootomo and Yokota reached 33 TFLOPS with the accuracy of the FP32 units, whose peak is 19.5 TFLOPS [8]. NVIDIA
  measured matrix products 1.7–1.9 times faster than in FP32 on an A100, for the shapes of a machine-learning model of
  interatomic forces [9].
- BF16x9 sums nine BF16 products for each FP32 product, on the Tensor Cores of Blackwell GPUs. cuBLAS provides it
  [11]. On a B200 and for matrices of 32,768 by 32,768, it ran 3 times faster than FP32 on the same GPU [11]. It also
  ran 4 times faster than FP32 on an H200 [11]. In NVIDIA's test with a weather model, its accuracy was the same as
  with FP32, or better [12].

Ootomo and Yokota also ran a randomized SVD with FP32-by-FP16 products on Tensor Cores [10]. It ran 1.28 times faster
than in FP32, with the same accuracy. In masknmf, the FP16 matrix would be the random matrix of the sketch, and its
rounding changes the results.

Tensor Cores make a product faster only if it does many operations for each byte that it reads. An H100 SXM reaches its
FP32 peak only above 20 operations per byte (67 TFLOPS / 3.35 TB/s). Below that, the memory is the limit, and faster
arithmetic gains nothing:

- The sketches of the compression multiply each value of a block by the 25 values of a row of $\Omega$. These are the
  20 components and the 5 oversamples of masknmf's defaults (`masknmf/compression/compression_strategies.py:16`,
  `decomposition.py:47`). That is 50 operations per value: 12.5 per byte in float32, and 25 per byte in int16. In
  float32, as masknmf stores the blocks, the memory limits the sketches. In int16, the FP32 units limit them, and
  Tensor Cores could make them up to 25 / 20 = 1.25 times faster.
- In the demixing, $\mathbf{C}$ holds the traces of the $k$ signals. The products over the frames, such as
  $\mathbf{C} \mathbf{C}^\mathsf{T}$, use each value of $\mathbf{C}$ for each of the $k$ signals. That is about $k/2$
  operations per byte in float32, so Tensor Cores make these products faster when $k$ is above about 40. masknmf
  computes them for one subset of $s$ signals at a time (`masknmf/demixing/regression_update.py:71–76`), and so uses
  each value only $s$ times. A CUDA version would compute them for all signals at once.

GeForce GPUs gain nothing from 3xTF32. The RTX 3080 does 29.8 TFLOPS with its FP32 units, and also 29.8 TFLOPS with
its TF32 Tensor Cores without sparsity [14]. Three TF32 products thus take longer than one FP32 product.

The other modes of the Tensor Cores change the results: FP16 or TF32 inputs, and 2:4 sparsity, which needs two zeros in
every four values. The values of a movie have no such zeros.

---

## 4. CUDA Graphs

A CUDA graph records a sequence of kernels once, and then one call launches the whole sequence. NVIDIA measured 16–26%
shorter times on the parts of an application that became graphs, whose kernels took 2–8 µs each on an A100 [15].
PyTorch records graphs with `torch.cuda.CUDAGraph`.

The demixing suits graphs: it runs the same sequence of operations in each of its 40 iterations, and each operation
launches one or more kernels. A graph needs fixed shapes and addresses, so each iteration that deletes signals or
changes the supports of the footprints would need a new graph. A graph also can't contain a wait of the CPU. masknmf's
compression waits for the GPU at least 13 times for each block (`docs/optimizations_compression.md`, Section 1.3). It
would need batches of blocks, as in our port, before graphs could help it.

---

## 5. Fused FFTs

cuFFTDx computes FFTs inside a kernel. One kernel can then compute an FFT, a product and the inverse FFT, with no write
of the spectra to memory. NVIDIA compared such a kernel with two cuFFT calls and a separate kernel for the product, on
a B200 [16]. The fused kernel was 30% to 2 times faster, depending on the precision and the size of the FFT.

masknmf computes the cross-correlation of the frames with the template in three operations
(`masknmf/motion_correction/registration_methods.py:131–137`). These are `torch.fft.fft2` of the frames, the product
with the conjugate of the spectrum of the template, and `torch.fft.ifft2`. The piecewise rigid correction runs the same
three operations for each patch (`registration_methods.py:565–571`). A fused kernel would compute all three, and it
could also find the peak of the cross-correlation.

---

## 6. Batched Small Factorizations

The batched Jacobi solvers of cuSOLVER factorize many small matrices of the same size in one call. `gesvdjBatched`
computes the SVDs of matrices of at most 32 by 32 [17]. `syevjBatched` computes the eigendecompositions of symmetric
matrices [17]. On an H100, a user measured on the order of a million SVDs per second, for matrices of 16 by 16 and 32
by 32 [18].

For each block, masknmf runs a QR decomposition and four SVDs on the GPU. The CPU waits for the GPU at least 13 times
for each block (`docs/optimizations_compression.md`, Section 1.3). Our port replaces the SVDs of long matrices by the
eigendecompositions of 25-by-25 Gram matrices (Section 1.4 of the same document). It runs them on the CPU, for all
blocks of a batch at once. In CUDA, one call of `syevjBatched` could compute them on the GPU, with no wait of the CPU.

---

## 7. Block-Sparse Products

cuSPARSE's Blocked-ELL format stores a sparse matrix as dense blocks of the same size [19]. Its product with a dense
matrix runs the dense blocks on Tensor Cores. NVIDIA measured it with FP16 values and FP32 sums. With blocks of 32 by
32, it was faster than cuBLAS's dense product when less than 40% of the blocks held values on a V100 [19]. On an A100,
the limit was 50%. Chen et al. found it slow with blocks smaller than 8 by 8 [20].

masknmf's demixing multiplies sparse matrices, such as the spatial components $\mathbf{U}$ of the compressed movie, by
dense matrices with `torch.sparse.mm` (`masknmf/demixing/signal_demixer.py:2248`). Each column of $\mathbf{U}$ comes
from one block of the compression and is zero outside its 32-by-32 pixels. With its columns grouped by block,
$\mathbf{U}$ thus has dense blocks and blocks of zeros. Blocked-ELL also takes float and double values [19], but NVIDIA
measured it with FP16 values, which change the results. A CUDA version would need FP32 accuracy on the Tensor Cores
(Section 3).

---

## 8. Thread Block Clusters

On Hopper GPUs, the thread blocks of a cluster can read, write and do atomic operations in the shared memory of each
other [5]. In portable code, a cluster has at most 8 thread blocks [5]. A reduction over the frames can then combine
the partial results of 8 thread blocks in shared memory, without a round trip through global memory.

The power iterations of masknmf compute the QR decomposition of $X^\mathsf{T} Q$, a matrix of $T$ rows, where $X$ is a
block (`masknmf/compression/decomposition.py:57–59`). Our port computes this decomposition as a tall-skinny QR (TSQR),
which combines the R factors of groups of rows in a tree. In CUDA, the thread blocks of a cluster could combine their
R factors in shared memory. I found no measured gain for such a QR.

---

## 9. Float64

masknmf computes some steps in float64. It refines the shift of each frame below a pixel in complex128
(`masknmf/motion_correction/registration_methods.py:256–286`). It also computes two eigendecompositions in float64: at
the end of the compression (`masknmf/compression/decomposition.py:572`), and for the background of the demixing
(`masknmf/demixing/signal_demixer.py:2245–2253`).

For a frame of the large movie, the refinement multiplies a 12-by-512 matrix by the 512-by-512 spectrum of the
cross-correlation (`registration_methods.py:283–286`). That is about 25 million float64 operations per frame, and 300
billion for the 11,796 frames.

An H100 SXM runs float64 at half its FP32 rate: 34 TFLOPS in FP64, and 67 TFLOPS in FP64 on its Tensor Cores [4].
GeForce GPUs of the Ampere generation run FP64 at 1/64 of their FP32 rate [14]: 0.47 TFLOPS on the RTX 3080. At these
peak rates, the refinement of the large movie takes at least 0.64 s on an RTX 3080. On an H100, it takes at least 9 ms
with the FP64 units.

---

## 10. Several GPUs

The blocks of the compression don't depend on each other, and neither do the frames of the motion correction once
masknmf has the template. Several GPUs can therefore share them. On a cluster, a separate movie on each GPU is the
simplest way to use many GPUs.

---

## 11. A Profile First

Before writing any of these kernels, I would profile masknmf on an H100 with Nsight Systems, for the large movie. The
profile would give the times of the reads of the file, of each kernel and of each wait of the CPU. I expect the reads
of the file and the products of the compression to take most of the time, but I haven't measured it.

---

## References

1. NVIDIA. *GPUDirect Storage Benchmarking on Direct Attached Storage*. GPUDirect Storage Benchmarking and Configuration
   Guide. https://docs.nvidia.com/gpudirect-storage/configuration-guide/gpudirect-storage-benchmarking-on-direct-attached-storage.html
2. NVIDIA. *GPUDirect Storage Benefits*. GPUDirect Storage Design Guide.
   https://docs.nvidia.com/gpudirect-storage/design-guide/gpudirect-storage-benefits.html
3. NVIDIA. *nvTIFF*. https://docs.nvidia.com/cuda/nvtiff/index.html
4. NVIDIA. *NVIDIA H100 Tensor Core GPU*, specifications of the H100 SXM. https://www.nvidia.com/en-us/data-center/h100/
5. NVIDIA. *NVIDIA Hopper Tuning Guide*. https://docs.nvidia.com/cuda/hopper-tuning-guide/index.html
6. NVIDIA. *Controlling Data Movement to Boost Performance on the NVIDIA Ampere Architecture*. NVIDIA Technical Blog,
   2020. https://developer.nvidia.com/blog/controlling-data-movement-to-boost-performance-on-ampere-architecture/
7. NVIDIA. *L2 Cache Control*. CUDA Programming Guide.
   https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/l2-cache-control.html
8. H. Ootomo and R. Yokota. *Recovering single precision accuracy from Tensor Cores while surpassing the FP32
   theoretical peak performance*. arXiv:2203.03341, 2022. https://arxiv.org/abs/2203.03341
9. NVIDIA. *Unlocking Tensor Core Performance for Machine Learning Interatomic Potentials*. NVIDIA Technical Blog.
   https://developer.nvidia.com/blog/unlocking-tensor-core-performance-for-machine-learning-interatomic-potentials/
10. H. Ootomo and R. Yokota. *Mixed-Precision Random Projection for RandNLA on Tensor Cores*. arXiv:2304.04612, 2023.
    https://arxiv.org/abs/2304.04612
11. NVIDIA. *Boosting Matrix Multiplication Speed and Flexibility with NVIDIA cuBLAS 12.9*. NVIDIA Technical Blog.
    https://developer.nvidia.com/blog/boosting-matrix-multiplication-speed-and-flexibility-with-nvidia-cublas-12-9
12. NVIDIA. *Unlocking Tensor Core Performance with Floating Point Emulation in cuBLAS*. NVIDIA Technical Blog.
    https://developer.nvidia.com/blog/unlocking-tensor-core-performance-with-floating-point-emulation-in-cublas/
13. G. K. Lockwood. *H100*. https://glennklockwood.com/garden/processors/H100
14. NVIDIA. *NVIDIA Ampere GA102 GPU Architecture*, whitepaper V2.1.
    https://images.nvidia.com/aem-dam/en-zz/Solutions/geforce/ampere/pdf/NVIDIA-ampere-GA102-GPU-Architecture-Whitepaper-V1.pdf
15. R. Van der Wijngaart. *Employing CUDA Graphs in a Dynamic Environment*. NVIDIA Technical Blog, 2021.
    https://developer.nvidia.com/blog/employing-cuda-graphs-in-a-dynamic-environment/
16. NVIDIA. *cuFFTDx Examples*. https://docs.nvidia.com/cuda/cufftdx/examples.html
17. NVIDIA. *cuSOLVER Library*, release 13.5, sections 2.4.3.8 (`gesvdjBatched`) and 2.4.3.16 (`syevjBatched`).
    https://docs.nvidia.com/cuda/cusolver/index.html
18. NVIDIA Developer Forums. *cuSOLVER*, post of 2025-08-20. https://forums.developer.nvidia.com/t/cusolver/342683
19. T. Yamaguchi and F. Busato. *Accelerating Matrix Multiplication with Block Sparse Format and NVIDIA Tensor Cores*.
    NVIDIA Technical Blog, 2021.
    https://developer.nvidia.com/blog/accelerating-matrix-multiplication-with-block-sparse-format-and-nvidia-tensor-cores
20. Z. Chen, Z. Qu, L. Liu, Y. Ding and Y. Xie. *Efficient Tensor Core-Based GPU Kernels for Structured Sparsity under
    Reduced Precision*. SC '21, 2021. https://par.nsf.gov/servlets/purl/10300133
