# The computations of the browser version

The computations repeat the Python version in `../project/` module by module. They run masknmf's pipeline of
`run_pipeline_2p.py`: the compression of the movie, then one pass of the demixing. They run on the WebGPU device of
`gpu.js`, with the WGSL kernels of `../project/`.

This file describes the objects that the UI uses, their data, the GPU helpers, the tests and the performance.
`../../docs/pipeline.md` describes the algorithms and the kernels, for both versions.

## Objects and their lifetime

| Object | Module | Created by | Holds | Lifetime |
|---|---|---|---|---|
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
4. For each row group, `tiff_rows_worker.js` reads the rows of all frames. The main thread uploads them and tiles them
   on the GPU.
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

The compression uses 40 s, 25 s and 0.3 s. The demixing uses 20 s, 20 s and 0.3 s. The kernels are `maximin.wgsl`
(smoothing, rolling minimum and maximum), a GEMM (the coefficients) and `subtract_trend.wgsl`.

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
| `loadShader(filename, { entryPoint, reductions, random })` | A `ComputeShader` of a WGSL file, optionally with the helpers of `reductions.wgsl` and `random.wgsl`. |
| `ComputeShader` | `setResource`, `setUniform`, `setConstant`, `encode`, `encodeInPass`. It creates the pipeline again only when a constant changes, and the bind group only when a resource changes. |
| `setConstantsAndResources(shader, constants, resources)` | Sets the override constants and the bindings of a shader in one call. |
| `createBuffer(typedArray)`, `createEmptyBuffer(nbytes)` | Storage buffers that can also be copied from and to. |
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
| `DETRENDER_SHADERS` | `detrender.js` | `maximin.wgsl`, `subtract_trend.wgsl`, `gemm_nt.wgsl` |
| `FRAMES_SHADERS` | `frames.js` | `demixing_frames.wgsl`, `ring_frame.wgsl` |
| `DEMIXER_SHADERS` | `demixer.js` | The kernels of `background.js`, `correlation.js`, `hals.js`, `local_correlation.js`, `merge.js`, `linalg.js`, and some more. |

`main.js` preloads the union of these lists at the first drop.

### Readbacks

A readback copies a buffer into a mapped buffer and waits for the map. The queue runs the copy after all work that was
submitted before it. So a readback also waits for that work.

Firefox resolves a map only when it polls the device: every 100 ms, or at a submit. `pollUntil` submits an empty
command buffer every 0.2 ms. With it, a readback takes about 1 ms more than the GPU work before it. Without it, a
readback can take 100 ms.

### WebGPU constraints

| Constraint | What the code does |
|---|---|
| Firefox has no subgroups. | The local correlation image uses `trace_statistics_workgroup.wgsl`. The Python version uses `trace_statistics.wgsl` with subgroups. |
| Firefox gave storage bindings of 1 GiB on the development machine. | The compression splits each row group into parts of one binding each. |
| A pipeline can exceed the workgroup memory of the device. | `ComputeShader` checks the workgroup memory of each pipeline and throws an error above the limit of the device. |
| On the Radeon 780M, a dispatch can read old values of a storage buffer that it writes. | No dispatch reads a storage buffer that it also writes. |
| WGSL has no float64. | The CPU computes some small steps in float64, as numpy does: the least squares of the reassignment and the successive projection. |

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
