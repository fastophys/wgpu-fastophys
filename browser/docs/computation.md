# The computations of the browser version

The computations repeat the Python version in `../project/` module by module. They run masknmf's pipeline of
`run_pipeline_2p.py`: the compression of the movie, then one pass of the demixing. They run on the WebGPU device of
`gpu.js`, with the WGSL kernels of `../project/`.

This file describes the objects that the UI uses, their data, the GPU helpers, the tests and the performance.
`../../docs/pipeline.md` describes the algorithms and the kernels, for both versions.

## Objects and their lifetime

| Object | Module | Created by | Holds | Lifetime |
|---|---|---|---|---|
| `KernelConfig` | `kernel_config.js` | `tuneKernelConfig()`, or `loadKernelConfig(key)` from the browser storage | The parameters of the kernels for the GPU, see "The kernel config and the tuner". | The page |
| `TiffMovie` | `tiff.js` | `TiffMovie.open(file)` | The `File`, the shape, the offset of the frames, the frame rate. | The page |
| `SplineDetrender` | `detrender.js` | `new SplineDetrender(nFrames, options)` | The Gaussian weights, the B-spline basis, the solve matrix. | Until `destroy()` |
| `Compressor` | `compressor.js` | `new Compressor(options)` | The shaders and buffers of the compression. | `compress` frees its buffers at its end. |
| Compression result | `compressor.js` | `await compressor.compress(movie)` | U, V and the images on the CPU. | The page |
| `CompressionBuffers` | `compression.js` | `new CompressionBuffers(compression)` | U in cell tiles, V and the images on the GPU. | The page |
| `DemixingFrames` | `frames.js` | `new DemixingFrames(compressionBuffers)` | The PMD, AC and residual textures. | The page |
| `Demixer` | `demixer.js` | `await Demixer.create(compressionBuffers, compression, options)` | The correlation images, the ring model, HALS, the current signals. | The page |
| `SignalBuffers` | `hals.js` | The `Demixer` | The footprints, traces, static baseline, ring term and index structures. | Until JavaScript collects the object |

The `Demixer` does not destroy the buffers of old `SignalBuffers`. So the UI can still read an old object after the
`Demixer` replaced it.

## `TiffMovie`: `tiff.js`

| Member | Description |
|---|---|
| `static async open(file)` | Reads the metadata of the first two pages with geotiff.js and checks the format. `../CLAUDE.md` lists the format. |
| `nFrames`, `height`, `width` | The shape of the movie. |
| `frameRate` | The frame rate from ImageJ's `finterval`, or `null`. |
| `async getFrame(t)` | Frame t as a `Float32Array` `[height * width]`, row-major, from one `File.slice`. |
| `getRows(start, stop, firstRow, lastRow)` | A promise of the rows `firstRow:lastRow` of the frames `start:stop`, one `Float32Array` per frame. `tiff_rows_worker.js` reads them. |

## `Compressor`: `compressor.js`

`new Compressor(options)` takes masknmf's parameters of `CompressStrategy`:

| Option | Default | Value in `main.js` | Meaning |
|---|---|---|---|
| `blockSizes` | `[32, 32]` | `[32, 32]` | Height and width of a block. The blocks overlap by half. |
| `maxComponents` | 20 | 20 | The largest number of components of a block. |
| `simConf` | 5 | 5 | The percentile of the roughness of blocks of simulated noise that sets the thresholds. |
| `maxConsecutiveFailures` | 1 | 1 | The rank selection of a block stops after this number of rejected components. |
| `computeNormalizer` | `true` | `true` | Divide each pixel by its noise. |
| `detrender` | `null` | The compression detrender | A `SplineDetrender` that subtracts the trend of each pixel first. |
| `deviceMemoryGb` | `null` | `null` | The GPU memory for the movie and a stage. With `null`, `compress` measures the memory and keeps 0.5 GiB free. |

`await compressor.compress(movie, seed = 0, { onProgress = null })` returns:

| Field | Content |
|---|---|
| `shape` | `[nFrames, height, width]` |
| `rank` | The number of columns of U. |
| `u` | `{ rows, cols, values }`: the entries of U, sorted by row, then column. A row is a pixel in row-major order. The values have masknmf's block weights. |
| `uLocalProjector` | The values of the local projector, at the same entries as `u`. |
| `v` | `Float32Array` `[rank * nFrames]`, row-major. |
| `meanImage` | `Float32Array` `[height * width]`. |
| `noiseStdImage` | `Float32Array` `[height * width]`. |
| `spatialTrendBasis`, `temporalTrendBasis` | With a detrender: the trend, `[n_pixels, spline_rank]` and `[spline_rank, n_frames]`. |

`compress` does these steps:

1. It measures the GPU memory, unless the caller gives `deviceMemoryGb`.
2. It puts consecutive rows of blocks into row groups. A row group holds as many rows of blocks as fit in the memory
   and in 2 GiB. Its columns are in parts, one storage binding each.
3. It submits the decompositions of 250 blocks of simulated noise. They give the roughness thresholds.
4. For each row group, `tiff_rows_worker.js` reads the rows of all frames. The main thread uploads them through
   `MAP_WRITE` buffers, at most `uploadBytes` of the kernel config (64 MiB without it), and tiles them on the GPU.
   While all these buffers wait for the GPU, the reads go on, and the frames wait in memory.
5. One GPU stage per row group detrends the rows, computes the pixel statistics and decomposes the blocks.
6. `compress` reads the results of a stage in one readback and keeps the components that pass the thresholds. While
   the GPU runs a stage, the worker reads the rows of the next row group.
7. It assembles U and V on the CPU.

`onProgress(step, nSteps, what)` runs at the start of each row group and of the assembly. `nSteps` is the number of row
groups plus one.

| Method | Result |
|---|---|
| `getTimings()` | Seconds of the last `compress`: `movie` (wait for rows), `gpu` (wait for stages), `reads` and `uploads`. |
| `getLayout()` | The layout of the last `compress`: `availableBytes`, `rowsOfBlocks`, `parts`, `partWidth`, `bytes`. |

## `SplineDetrender`: `detrender.js`

`new SplineDetrender(nFrames, { numKnots, knotPositions = null, degree = 3, window = 600, sigma = 10.0 })` takes the
parameters of masknmf's `MaximinSplineDetrend`, in frames. The detrended trace is the trace less a B-spline fit of its
lower envelope. The envelope is the rolling maximum of the rolling minimum of the trace, smoothed by a Gaussian.

`getSplineDetrender(nFrames, frameRate, windowSeconds, knotSeconds, sigmaSeconds)` in `main.js` converts seconds into
frames, as masknmf's pipelines do:

| Parameter | Value |
|---|---|
| `numKnots` | `max(4, trunc(nFrames / frameRate / knotSeconds))` |
| `window` | `trunc(windowSeconds * frameRate)` |
| `sigma` | `max(2, sigmaSeconds * frameRate)` |

The compression uses 40 s, 25 s and 0.3 s. The demixing uses 20 s, 20 s and 0.3 s. The kernels are:

| Step | Kernel |
|---|---|
| Smoothing, rolling minimum and maximum | `maximin.wgsl`, in segments of frames. The kernel config sets the segment length. |
| Coefficients of the B-spline fit | A GEMM, or `spline_coefficients.wgsl` if `splineTwoPasses` of the kernel config is `true`. |
| Subtraction of the trend | `subtract_trend.wgsl`. For traces in rows, `subtract_trend_rows.wgsl` if `subtractTrendTracesPerInvocation` of the kernel config is 4. |

The detrender reads the kernel config when it is created. `encodeMaximin(encoder, traces, nTraces, { tiledWidth })`
encodes the envelopes alone, for the tuner.

## `CompressionBuffers`: `compression.js`

`new CompressionBuffers(compression)` uploads the compression result to the GPU:

| Field | Content |
|---|---|
| `fovShape`, `nFrames`, `nFramesPadded`, `rank` | The shape. `nFramesPadded` is the smallest multiple of 4 that is at least `nFrames`. |
| `cellSize`, `nCells` | The cells: squares of `cellSize` pixels that tile the field of view. |
| `spatialCompressed` | U as one dense tile per cell: `{ cellColPtr, cellCols, tiles }`. |
| `spatialCompressedLocalProjector` | The local projector in the same tiles. |
| `maxCellCols` | The largest number of columns of U in a cell. |
| `temporalCompressed` | V `[rank, nFramesPadded]`. |
| `meanImage`, `noiseVarianceImage` | The mean image and the noise image. `noiseVarianceImage` is masknmf's name for the noise std image. |

## `DemixingFrames`: `frames.js`

| Member | Description |
|---|---|
| `new DemixingFrames(compressionBuffers)` | Creates the textures. Without signals, the AC frame is 0. |
| `pmd`, `ac`, `residual` | `r32float` textures `[height, width]` with `STORAGE_BINDING`, `TEXTURE_BINDING` and `COPY_SRC` usage. |
| `t` | The frame. A new value computes the three frames of `t` on the GPU. |
| `setSignals(signals)` | Uses the buffers of `signals` (`SignalBuffers` or `null`) and computes frame `t` again. Call it after each change of the signals. |
| `async computeVminVmax(nSamples = 10)` | The minimum and maximum of `nSamples` PMD frames spread over the movie. It sets `t` to 0 at its end. |
| `async getFrame()` | The PMD frame, a readback. |

The frames have the units of the compression, with no rescaling: `demixing_frames.wgsl` computes U V[:, t],
`a c[t]`, and U V[:, t] - U q0 q1[:, t] - `a c[t]` - `b`.

## `Demixer`: `demixer.js`

`await Demixer.create(compressionBuffers, compression, { frameBatchSize = 5000 })` creates the demixer. It computes the
parts of the correlation images that depend on the compression only, with one readback. `frameBatchSize` is masknmf's
`frame_batch_size`: the largest number of signals in a group of the HALS updates. `main.js` uses 300.

### `initializeSignals(options)`

masknmf's superpixel initialization. It computes the local correlation image of the residual, finds its peaks, and
keeps the pure superpixels. It returns a promise of `SignalBuffers`: the current signals of the demixer, followed by one
new signal per pure superpixel. Before the first pass, there are no current signals. It throws `NoSignalsDetectedError`
if it finds no peak or no pure superpixel.

| Option | Default | Value in `main.js` | Meaning |
|---|---|---|---|
| `madThreshold` | 1 | 1 | The local correlation image keeps the values of a trace above this number of median absolute deviations. |
| `madCorrelationThreshold` | 0.9 | 0.6 | The smallest value of a peak of the local correlation image. |
| `minPeakDistance` | 3 | 3 | The smallest distance between two peaks, in pixels. |
| `residualThreshold` | 0.3 | 0.3 | The threshold of the successive projection that selects the pure superpixels. |
| `patchSize` | `[100, 100]` | `[40, 40]` | The patches of the selection, in pixels. |
| `detrender` | `null` | The demixing detrender | Detrends the residual traces of the local correlation image. |
| `sign` | `"unconstrained"` | `"positive"` | The sign of the trace values that the local correlation image keeps. |
| `carryBackground` | `false` | `false` | Keep the ring term of the current signals. |

### `demix(signals, options)`

An async generator: one pass of masknmf's demixing loop from `signals`. It yields the index of each iteration, from 0
to `maxiter - 1`, after the iteration. Each iteration does these steps:

1. If the ring model runs, it updates the ring term. With `reassignBackground`, the last iteration first moves the part
   of the background that belongs to the signals into their traces.
2. A spatial HALS update. Then the demixer deletes the signals whose footprint sums to 0.
3. A temporal HALS update. Then the demixer deletes the signals whose trace sums to 0.
4. Every `updateFrequency` iterations, a support update: the merge test and the merges, the residual correlation
   images, the deletion test, and the mask expansion. After the reassignment, the support update does no merges.

After the last iteration, the generator despeckles the footprints. It updates the ring term and the traces once more
and deletes the signals with a trace of 0. Then it computes the outputs of the pass: the residual correlation images,
the background correlation images and the global residual correlation image. The generator then ends without a value.

| Option | Default | Value in `main.js` | Meaning |
|---|---|---|---|
| `maxiter` | 25 | 40 | The number of iterations. |
| `supportThreshold` | 0.9 | `[0.95, 0.4]` | The threshold of the mask expansion. Two values give a linear schedule over the iterations. |
| `deletionThreshold` | 0.2 | 0.2 | The deletion test deletes signals whose residual correlation stays below this value on their support. |
| `minBrightness` | 1.0 | 1 | The brightness test of the deletion. Its schedule rises from 0 to this value. `null` turns it off. |
| `ringModelStartPt` | 0 | 0 | The first iteration of the ring model. `null` turns the ring model off. |
| `backgroundDownsamplingFactor` | 20 | 30 | The spatial downsampling of the ring model. |
| `ringRadius` | 10 | 10 | The radius of the ring, in pixels. |
| `mergeThreshold` | 0.8 | 0.6 | The threshold of the correlation images in the merge test. |
| `mergeOverlapThreshold` | 0.4 | 0.6 | The overlap that the merge test needs. |
| `updateFrequency` | 4 | 4 | The iterations between two support updates. |
| `cNonneg` | `true` | `true` | Keep the traces nonnegative. |
| `reassignBackground` | `false` | `true` | Move background into the traces in the last iteration. |
| `detrender` | `null` | The demixing detrender | Detrends the traces of the global residual correlation image. |
| `sign` | `"unconstrained"` | `"positive"` | As in `initializeSignals`. |
| `seed` | 0 | 0 | The seed of the random matrices of the ring model. |
| `carryBackground` | `false` | `false` | Start from the ring term of `signals`. |
| `maxSpeckleSize` | 3 | 3 | Despeckle deletes the islands of a footprint up to this size, in pixels. `null` turns despeckle off. |
| `speckleConnectivity` | 8 | 8 | 4 or 8 neighbors for the islands. |
| `speckleRelThreshold` | 0.1 | 0.1 | Despeckle deletes the values below this fraction of the peak of a footprint. |

### Other members

| Member | Description |
|---|---|
| `signals` | The `SignalBuffers` of the current iteration. A new object after each change of the support or of the number of signals. |
| `backgroundRank` | The rank of the ring term, or `null` until the ring model estimates it. |
| `getSuperpixels()` | `[image, peaks, purePeaks]` of the last `initializeSignals`: the local correlation image `[height * width]`, and the pixels of the superpixels and of the pure superpixels, row-major. `null` before the first initialization. |

## `SignalBuffers`: `hals.js`

| Member | Description |
|---|---|
| `nSignals` | The number of signals. |
| `ringRank`, `ringRankPadded` | The rank of the ring term, and the rank rounded up to a multiple of 4. 0 without a ring term. |
| `structures` | The index structures of the footprints on the CPU. See the next table. |
| `buffers` | The GPU buffers. `aValues`: the values of the footprints. `temporalDemixed`: the traces `[nSignals, nFramesPadded]`. `b`: the static baseline. `ringLeft`, `ringRight`, `ringRightT`: q0, q1 and q1^T. Also each structure of the next table. |
| `async getA()` | Readback of the footprints: `{ pixels, signals, values }`, the entries sorted by signal, then pixel. |
| `async getC()` | Readback of the traces: `[n_frames, n_signals]`. |
| `getTrace(signal)` | A promise of the trace of one signal: `[n_frames]`. A readback. |
| `getB()` | A promise of the static baseline: `[n_pixels]`. A readback. |
| `indexSelect(indices)` | New `SignalBuffers` of the signals at the sorted `indices`, with the same baseline and ring term. |

The main index structures:

| Structure | Content |
|---|---|
| `aPtr`, `aPixels` | The entries of signal `s` are `aPtr[s]` to `aPtr[s + 1] - 1`. `aPixels[e]` is the pixel of entry `e`, row-major. `aValues[e]` is its value. |
| `pixelPtr`, `pixelEntries`, `pixelSignals` | The view by pixel: the entries at pixel `p` are `pixelEntries[pixelPtr[p]]` to `pixelEntries[pixelPtr[p + 1] - 1]`, of the signals at the same places of `pixelSignals`. |
| `neighborPtr`, `neighbors` | The overlap graph: the signals whose supports share a pixel with signal `i`. |
| `groupPtr`, `groupSignals` | The groups of signals that a HALS update updates together. |

`computeSignalStructures` in `hals.js` lists all structures.

## The GPU helpers: `gpu.js`

| Helper | Use |
|---|---|
| `setDevice(device)`, `getDevice()` | The device of all computations. |
| `preloadShaders(filenames)` | Fetches WGSL files of `../project/` once. After that, `loadShader` is synchronous, as in Python. |
| `loadShader(filename, { entryPoint, reductions, random })` | A `ComputeShader` of a WGSL file, or of the file that `shaders` of the kernel config gives for it, optionally with the helpers of `reductions.wgsl` and `random.wgsl`. The entry point keeps the name of `filename`. |
| `ComputeShader` | `setResource`, `setUniform`, `setConstant`, `encode`, `encodeInPass`. It creates the pipeline again only when a constant changes, and the bind group only when a resource changes. |
| `setConstantsAndResources(shader, constants, resources)` | Sets the override constants and the bindings of a shader in one call. |
| `createBuffer(typedArray)`, `createEmptyBuffer(nbytes)` | Storage buffers that can also be copied from and to. `createBuffer` writes the data in pieces of at most `MAX_WRITE_BYTES` (16 MiB), each submitted at once, see "WebGPU constraints". |
| `getFittingConstant(filename, constants, name, values)` | The first of `values` for the override constant `name` whose workgroup memory, with the other `constants`, fits the device. |
| `checkBufferSize(buffer, nbytes)` | The buffer if it has at least `nbytes`. Otherwise a new buffer: of `nbytes` for a first buffer, of 1.5 times `nbytes` after that, at most the binding size. |
| `readBuffer(buffer, ArrayType, length, { poll, offset })` | A readback. |
| `readBuffers(reads, { poll })` | Several readbacks through one buffer. |
| `pollUntil(promise)` | Waits for `promise` and submits an empty command buffer every 0.2 ms meanwhile. |
| `GPUComputation` | The base class of the computations: shaders, GEMMs and buffers by name, `destroy()`. |
| `GEMM`, `Gram` | `out = a b^T` and `out = x x^T` with `gemm_nt.wgsl` and `gram.wgsl`. |
| `dispatchGrid(n)` | A 2D grid for more than 65,535 workgroups. |

Each computation module exports the list of its WGSL files:

| List | Module | Content |
|---|---|---|
| `COMPRESSOR_SHADERS` | `compressor.js` | The kernels of the compression. |
| `DETRENDER_SHADERS` | `detrender.js` | `maximin.wgsl`, `subtract_trend.wgsl`, `subtract_trend_rows.wgsl`, `spline_coefficients.wgsl`, `gemm_nt.wgsl` |
| `FRAMES_SHADERS` | `frames.js` | `demixing_frames.wgsl`, `ring_frame.wgsl` |
| `DEMIXER_SHADERS` | `demixer.js` | The kernels of `background.js`, `correlation.js`, `hals.js`, `local_correlation.js`, `merge.js`, `linalg.js`, and some more. |
| `TUNING_SHADERS` | `tuning.js` | The kernels that the tuner times, and `count_differences.wgsl`, `hardware_probes.wgsl` and `normal.wgsl`. |

`main.js` preloads `TUNING_SHADERS` before the tuning, and the union of the other lists at the first drop. A list holds
the variants of its kernels too, because the kernel config can replace a kernel with its variant.

### Readbacks

A readback copies a buffer into a mapped buffer and waits for the map. The queue runs the copy after all work that was
submitted before it. So a readback also waits for that work.

Firefox resolves a map only when it polls the device: every 100 ms, or at a submit. `pollUntil` submits an empty
command buffer every 0.2 ms. With it, a readback takes about 1 ms more than the GPU work before it. Without it, a
readback can take 100 ms.

### WebGPU constraints

| Constraint | What the code does |
|---|---|
| Firefox has no subgroups. | The local correlation image uses `trace_statistics_workgroup.wgsl` or its variant. The Python version uses `trace_statistics.wgsl` with subgroups. |
| Firefox gave storage bindings of 1 GiB on the development machine. | The compression splits each row group into parts of one binding each. |
| A pipeline can exceed the workgroup memory of the device. | `ComputeShader` checks the workgroup memory of each pipeline and throws an error above the limit of the device. |
| Many GPUs give 32 KiB of workgroup memory. | `gemm_nt.wgsl`, `block_svd.wgsl` and `neighbor_correlations.wgsl` choose with `getFittingConstant` how much they stage in workgroup memory at once (`tile_k`, `pair_batch`, `chunk4`). The results are the same. The other kernels need at most 32 KiB. |
| Chrome gives a kernel at most 16 storage buffers (`maxStorageBuffersPerShaderStage`), Firefox 64. | No kernel binds more than 16. `spatial_hals.wgsl`, `temporal_hals_projection.wgsl`, `residual_pixels.wgsl` and `residual_image_values.wgsl` have two entry points each for this: the first one writes values that the second one reads. The results are the same. |
| Chrome's WGSL compiler (Tint) is stricter than Firefox's (naga). It rejects an f32 literal beyond the largest f32, which naga rounds to it, and a barrier after a test of a workgroup value that a plain load read. | The kernels write the largest f32 exactly, 3.4028234663852886e38, and `jacobi_eigh.wgsl` reads the values that its barriers depend on with `workgroupUniformLoad`. |
| Chrome shares the images of a WebGPU canvas between its compositor and the WebGPU device only on one GPU. With two GPUs, the device of the other GPU is lost at the first image: on RADV with "Requested allocation size ... is smaller than the image requires", on NVIDIA with `VK_ERROR_OUT_OF_DEVICE_MEMORY`. | Nothing. Start Chrome so that its compositor uses the GPU of the device, see `../CLAUDE.md`. |
| On some GPUs, Firefox puts `MAP_WRITE` buffers and the staging memory of writes into a small memory heap: 96 MiB on an RTX 3080. When they do not fit, Firefox loses the device. | `createBuffer` writes in pieces of 16 MiB. The compression uploads its movie through at most `uploadBytes` of `MAP_WRITE` buffers, which the tuner measures, see "The tuner". |
| On the Radeon 780M, a dispatch can read old values of a storage buffer that it writes. | No dispatch reads a storage buffer that it also writes. |
| WGSL has no float64. | The CPU computes some small steps in float64, as numpy does: the least squares of the reassignment and the successive projection. |

## The kernel config and the tuner: `kernel_config.js`, `tuning.js`

The fastest parameters of some kernels depend on the GPU. The `KernelConfig` of the device holds them. The tuner
measures them for each adapter, and `main.js` stores them in the browser. Each tuned value gives the same results, bit
for bit, as the default value.

### The parameters

| Parameter | Default | Candidates | Read by |
|---|---|---|---|
| `maximinSegments` | `[]`: segments of at most 1,536 frames | 1,024, 1,536, 2,048, 3,072 and 4,096 frames, at most what the workgroup memory holds | `SplineDetrender`, when it is created |
| `subtractTrendTracesPerInvocation` | 1: `subtract_trend.wgsl` | 1, or 4: `subtract_trend_rows.wgsl` | `SplineDetrender`, for traces in rows |
| `splineTwoPasses` | `false`: the GEMM | `false`, or `true`: `spline_coefficients.wgsl` | `SplineDetrender` |
| `gramMaxInvocations` | `null`: the device limit | The workgroup sizes of `gram.wgsl` for 128, 192, 256, 320 and 352 rows | `Gram.supports` |
| `shaders` | `{}` | `cell_spmm_t_unrolled.wgsl` for `cell_spmm_t.wgsl`, `trace_statistics_workgroup_unrolled.wgsl` for `trace_statistics_workgroup.wgsl` | `loadShader` |

The tuner measures the segment length of `maximin.wgsl` on a grid: traces in tiles, as the compression has them, with
windows of 40 s, and traces in rows, as the demixing has them, with windows of 20 s. Each layout has the windows of
10, 20 and 40 Hz, for 12,000 and 30,000 frames. `getSegmentFrames(tiled, window, nFrames, maxFrames)` gives the
length for a movie: the tuned length of the nearest window, then of the nearest number of frames, by ratio. Then it
takes the length of equal segments that is nearest to the tuned length.

The objects read the config when they are created. `setKernelConfig(config)` sets the config for the objects that are
created after it. `getKernelConfig()` returns it. Until the first `setKernelConfig`, it is the default config.

### The storage

| Function | Use |
|---|---|
| `getAdapterKey(powerPreference, adapter)` | The key of the config of an adapter: `TUNING_VERSION`, the power preference, the user agent, the information, the limits and the features of the adapter. |
| `loadKernelConfig(key)` | The config in `localStorage`, or the config that this page load saved, or `null`. |
| `saveKernelConfig(key, config)` | Stores the config in `localStorage` as JSON, and in memory for this page load. So a browser that blocks `localStorage` still uses the tuned config until the page is closed. |
| `removeKernelConfig(key)` | Removes the stored config. |

A new version of the browser changes the user agent, and so the key. The page then tunes again. Increase
`TUNING_VERSION` in `kernel_config.js` and `../project/_kernel_config.py` when a tuned kernel or a list of candidates
changes. The keys then change, and the old configs are not used.

### The tuner

`await tuneKernelConfig(onProgress)` measures the config of the device of `gpu.js` and returns it. It calls
`onProgress(part, nParts, description)` at the start of each part:

| Part | What it measures | Seconds in Firefox, Radeon 780M / RTX A1000 |
|---|---|---|
| `hardware` | The read bandwidth for sizes from 256 KiB to 64 MiB, the L2 size, the bandwidth of the memory, and the workgroups that run at the same time with the largest workgroup memory (`hardware_probes.wgsl`) | 0.2 / 0.3 |
| `maximin` | The segment length for each point of the grid, on a batch of 256 MiB of traces | 10.2 / 8.2 |
| `detrender` | The subtraction and the coefficients of the demixing detrender, for 12,000 frames | 1.5 / 1.4 |
| `gram` | `gram.wgsl` and the GEMM for each number of rows, with 12,000 columns | 0.3 / 1.1 |
| `shaders` | The variants, on a random compression of 256 x 256 pixels and 6,000 frames | 1.2 / 1.8 |

For each candidate, the tuner runs the kernels once, so that they compile, then times 2 runs and keeps the shorter
time. For the segment lengths, 2 rounds time each candidate once. The times are the GPU times of the compute passes,
from timestamp queries. Without the feature `timestamp-query`, they are the times until the queue is done.
`count_differences.wgsl` compares the output of each candidate with the output of the default value, on the GPU. The
tuner keeps the fastest candidate whose bits are equal.

The config also holds what the tuner measured: `hardware`, the hardware values, and `measurements`, the seconds of
each part and the times of each candidate, with the candidates whose bits differ. The "tuning" panel shows them.

After the tuning, `main.js` calls `measureUploadBytes(adapter)`. It measures how many bytes of `MAP_WRITE` buffers of
8 MiB a device allocates, in rounds of 64 MiB up to 2 GiB, and stops at the first round with an error or a lost device.
Firefox loses the device when these buffers do not fit, so the measurement uses a device of its own. The value is
`hardware.uploadBytes`: 64 MiB on an RTX 3080, 2 GiB on the Radeon 780M and the RTX A1000. The compression uploads its
movie through at most this memory, less 16 MiB for the writes of `createBuffer`.

The Python version tunes the same parameters, and also the kernel of the ring term of HALS, `gemm_nn.wgsl` or
`gemm_nt.wgsl`, with subgroups of 64. The browser version has no subgroups and uses `gemm_nt.wgsl`.

## Tests of the port

During the port, each step ran in both versions on the same data. The Python version wrote its inputs and outputs to
files. A test in a headed Firefox loaded them, ran the same step, and compared the results. Most steps gave equal
results, bit for bit. In the complete pass on the test movie, both versions gave 237 signals. The footprints differed in
1 or 2 of their entries. The differences come from rounding. For example, the ring model computes its factorizations
on the GPU, not with numpy.

These rules keep the results equal:

- `arrays.js` repeats numpy's functions with numpy's results, for example `linspace`, `quantile` and the stable sorts.
- Where torch computes in float32, the code rounds each step to float32 with `Math.fround`.
- The kernels sum in the same order as the Python version, because both versions run the same WGSL.
- Both versions draw the random matrices on the GPU from the same seeds.

The tests that compared the two versions are not in the repository. To test a change of a computation, run the same
step in the Python version (`../project/`) on the same data and compare the arrays. After a change of the compression,
compare the line that `logChecksums` writes to the console with the Python `Compressor`: the rank and the sums.

The folder `tests/` holds the tests of the UI, see `CLAUDE.md`. `ui_test.mjs` runs the compression and a pass, but it
does not compare their results with the Python version.

## Performance

Measured on a Radeon 780M in Firefox, with a movie of 11,796 frames of 512 x 512 pixels, a TIFF file of 12.4 GB:

| Step | Time |
|---|---|
| Compression | 11.7 to 12.0 s in the test container. The Firefox of the same laptop outside the container took 16.5 to 17.8 s, most of it to read the file. |
| From the demix click to "demixed" | 14.5 s |
| 40 iterations | About 7.3 s |
| Local correlation image with the detrender | 2.8 s of GPU time, 4.8 s on an RTX A1000. A pass computes it twice: in the initialization and in the outputs. |

These points keep the UI fast:

- A readback in the UI between two iterations stops the next iteration until the GPU finishes.
- CPU work of more than a few milliseconds between two iterations delays the next iteration. Move it into a worker, as
  `rois_worker.js` does for the contours.
- `render()` draws once. Call it only after a change.

## Differences from the Python version

| Item | Python version | Browser version |
|---|---|---|
| QR and eigendecompositions of the ring model | numpy on the CPU | WGSL on the GPU (`linalg.js`) |
| Statistics of the traces of the local correlation image | `trace_statistics.wgsl`, with subgroups | `trace_statistics_workgroup.wgsl` |
| Least squares of the reassignment | numpy | ml-matrix, one SVD per group of signals |
| Solve matrix of the detrender | numpy, float64 | ml-matrix, float64 |
| Gaussian weights of the detrender | torch, float32 | Computed in float64, then rounded to float32. Some weights differ by 1 float32 step. |
| Export of the results | `get_results`, masknmf's `DemixingResults` | None |
| Custom initialization | Yes | None |
| Storage of the kernel config | A YAML file per adapter in `project/configs/tuned/` | `localStorage`, one entry per adapter |
| Kernel of the ring term of HALS | Tuned with subgroups of 64: `gemm_nn.wgsl` or `gemm_nt.wgsl` | `gemm_nt.wgsl` |
