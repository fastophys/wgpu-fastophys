# The computations of the browser version

The computations repeat the Python version in `../../python/w_fastophys/` module by module. They run masknmf's pipeline
of `run_pipeline_2p.py`: the compression of the movie, then one pass of the demixing. Then the deconvolution of the
traces of the signals repeats oasis's `deconvolve`, without a Python version (`Deconvolver`). They run on the WebGPU
device of `gpu.js`, with the WGSL kernels of `../../kernels/`.

This file describes the objects that the UI uses, their data, the GPU helpers, the tests and the performance.
`../../docs/pipeline.md` describes the algorithms and the kernels, for both versions.

## Objects and their lifetime

| Object | Module | Created by | Holds | Lifetime |
|---|---|---|---|---|
| `KernelConfig` | `kernel_config.js` | `tuneKernelConfig()`, or `loadKernelConfig(key)` from the browser storage | The parameters of the kernels for the GPU, see "The kernel config and the tuner". | The page |
| `TiffMovie` | `tiff.js` | `TiffMovie.open(file)` | The `File`, the shape, the dtype, the offset of the frames, the frame rate. | Until `destroy()` |
| `Hdf5Movie`, `ZarrMovie`, `AviMovie` | `array_movie.js` | `Hdf5Movie.open(file, path)`, `ZarrMovie.open(name, files, path)`, `AviMovie.open(name, files, path)` | The workers that read an array of an HDF5 file or a zarr folder, or the AVI files of a folder, the shape, the dtype, the frame rate. | Until `destroy()` |
| `ScanImageTiff` | `scanimage_tiff.js` | `await ScanImageTiff.open(file, { channel })` | The `File` of a raw movie, the shape, the dtype, the places of the pages, ScanImage's metadata. | The page |
| `RigidMotionCorrector` | `motion_correction.js` | `new RigidMotionCorrector(options)` | The template, and the shaders and buffers of the motion correction. | Until `destroy()` |
| `PiecewiseRigidMotionCorrector` | `motion_correction.js` | `new PiecewiseRigidMotionCorrector(options)` | The template, the patches, and the shaders and buffers of the piecewise rigid motion correction. | Until `destroy()` |
| `MotionCorrection` | `motion_correction.js` | `compress` with `motionCorrection`, `MotionCorrectedFrames`, `RegionTraces.getMovieTrace`, or `new MotionCorrection(movie, motionCorrection)` | The shifts of a raw movie, and the shaders and buffers that make its motion corrected frames. | Until `destroy()`. `compress` and `getMovieTrace` destroy their objects at their end. |
| `MotionCorrectionWithEstimation` | `motion_correction.js` | `compress` with `motionCorrector` | A `MotionCorrection` whose shifts a motion corrector estimates in its first motion correction read. | As `MotionCorrection` |
| `MotionCorrectionProjections` | `motion_correction.js` | `motionCorrect` of `main.js` | A `MotionCorrection` whose shifts a motion corrector estimates, and the sums and the largest values of the pixels of the raw and the motion corrected frames. | As `MotionCorrection` |
| `SplineDetrender` | `detrender.js` | `new SplineDetrender(nFrames, options)` | The Gaussian weights, the values of the B-spline basis at each frame, the Cholesky factor of the band of BᵀB. | Until `destroy()` |
| `Compressor` | `compressor.js` | `new Compressor(options)` | The shaders and buffers of the compression. | `compress` frees its buffers at its end. |
| Compression result | `compressor.js` | `await compressor.compress(movie)` | U, V and the images on the CPU. | The page |
| `OutOfCoreCompressor` | `out_of_core/compressor.js` | `new OutOfCoreCompressor(options)` | The options of the out-of-core compression. | `compress` frees its buffers at its end. |
| `OutOfCoreCompression` | `out_of_core/compressor.js` | `await compressor.compress(movie, vName, options)` | U, the images and the trend on the CPU, and the `VFile` of V. | The page |
| `OutOfCoreDetrender` | `out_of_core/trend.js` | `new OutOfCoreDetrender(nFrames, options)` | The window, the Gaussian weights, the B-spline basis and the band factors of masknmf's detrender, for the out-of-core compression. | The page |
| `VFile` | `out_of_core/v_file.js` | `await VFile.create(name, nFrames, nColumns)` | A file of V in the origin private file system, which `v_file_worker.js` writes and reads. | Until a new movie, a new compression, or for `v_highpassed.bin` a new run of the filters |
| `OutOfCoreFrames` | `out_of_core/frames.js` | `new OutOfCoreFrames(compression)` | U on the GPU with V, the traces and q1 of one frame, and the PMD, AC, residual and fluctuating background textures. | The page |
| `OutOfCoreFilters` | `out_of_core/filters.js` | `new OutOfCoreFilters()` | The shaders and buffers of the filters of an out-of-core compression. | One run of the filters |
| `OutOfCoreDemixer` | `out_of_core/demixer.js` | `new OutOfCoreDemixer(compression, options)` | The movie of a chunk of frames on the GPU, the chunks of V that stay on the GPU, the traces and q1 in the memory of the page. | One demixing step; `destroy()` frees its chunks of V |
| `OutOfCoreSignalBuffers` | `out_of_core/frames.js` | `OutOfCoreSignalBuffers.fromSignals(compression, signals)`, `demixer.getSignalBuffers()` | The signals of the out-of-core demixing for the page: the buffers of their footprints, and their traces from the memory of the page. | The page |
| `DownloadWriter` | `io/download.js` | `createDownloadWriter(name)` | A download that the page writes part by part through the service worker `download_worker.js`. | One export |
| `CompressionBuffers` | `compression.js` | `new CompressionBuffers(compression)` | U in cell tiles, V and the images on the GPU. | The page |
| `DemixingFrames` | `demix/frames.js` | `new DemixingFrames(compressionBuffers)` | The PMD, AC and residual textures. | The page |
| `MotionCorrectedFrames` | `motion_correct/frames.js` | `new MotionCorrectedFrames(movie, motionCorrection)` | A `MotionCorrection` of a raw movie and the texture of its motion corrected frame. | The page |
| `RegionTraces` | `region_traces.js` | `new RegionTraces(compression, compressionBuffers)` | The entries of U of each pixel, and the shaders and buffers of the traces of a region and of the lines of the signal plots. | The page |
| `RollingFrames` | `motion_correct/frames.js` | `new RollingFrames(movie, motionCorrection, window)` | The caches of the raw and the motion corrected frames of a rolling mean, and a `MotionCorrection`. | Until `destroy()` |
| `Demixer` | `demixer.js` | `await Demixer.create(compressionBuffers, compression, options)` | The correlation images, the ring model, HALS, the current signals. | The page |
| `SignalBuffers` | `hals.js` | The `Demixer` | The footprints, traces, static baseline, ring term and index structures. | Until JavaScript collects the object |
| `Deconvolver` | `deconvolution.js` | `new Deconvolver(nSignals, nFrames, nFramesPadded)` | The calcium and the spikes of the signals on the GPU, b, g, sn and lam of each signal also on the CPU. | Until `destroy()` |

The `Demixer` does not destroy the buffers of old `SignalBuffers`. So the UI can still read an old object after the
`Demixer` replaced it.

## `TiffMovie`: `tiff.js`

The frames of a TIFF file, stored one after another: the float32 frames of a movie, or the integer frames of a raw
movie.

| Member | Description |
|---|---|
| `static async open(file)` | Reads the metadata of the first two pages with geotiff.js and checks the format. `../CLAUDE.md` lists the formats. ImageJ writes only the first IFD into a file of more than 4 GiB. Then the description alone gives the number of frames. |
| `nFrames`, `height`, `width` | The shape of the movie. |
| `dtype` | `"float32"` for a movie. `"uint8"`, `"int8"`, `"uint16"` or `"int16"` for a raw movie. |
| `frameRate` | The frame rate from ImageJ's `finterval`, or `null`. |
| `async getFrame(t)` | Frame t as a `Float32Array` `[height * width]`, row-major, from one `File.slice`. |
| `async readRowsPerFrame(start, stop, firstRow, lastRow)` | The rows `firstRow:lastRow` of each frame `start:stop`, as a list of typed arrays of `dtype`, `[lastRow - firstRow, width]` each, row-major: one `File.slice` per frame, all in parallel, as `ScanImageTiff.readRowsPerFrame`. It swaps the two bytes of each value of a big-endian file of 16-bit integers. The motion correction reads a raw movie with this function. |
| `getRows(start, stop, firstRow, lastRow)` | A promise of the rows `firstRow:lastRow` of the frames `start:stop` in float32, one `Float32Array` per frame. `tiff_rows_worker.js` reads them, and converts the integers of a raw movie to float32 after it swaps the bytes of a big-endian file. The compression reads a movie with this function. |
| `destroy()` | Stops the worker of `getRows`. |

## `Hdf5Movie`, `ZarrMovie` and `AviMovie`: `array_movie.js`

A movie in an array of 3 dimensions, `[frames, height, width]`, of an HDF5 file or of a zarr folder, or in the AVI files
of a folder. At most 4 module workers read each movie (`MAX_WORKERS`), each with its own reader of the file or folder:
`hdf5_worker.js` with h5wasm, `zarr_worker.js` with zarrita, `avi_worker.js` with its own reader of AVI files. The
three classes have the members of `TiffMovie`, so the UI, the motion correction and the compression read them as TIFF
movies. A new format of this kind needs only a worker that answers the messages `list`, `open` and `read` of
`hdf5_worker.js`, and a class of three lines.

| Member | Description |
|---|---|
| `static async list(file)`, `static async list(files)` | The arrays of 3 dimensions of 8-bit or 16-bit integers or float32 values of the file or folder, `{ arrays, motionCorrection }`: `arrays` holds `{ path, shape, dtype }` of each. For an HDF5 file, `motionCorrection` tells if it holds masknmf's motion correction (`RigidRegistrationArray` or `PiecewiseRigidRegistrationArray`). `files` holds the Files of the folder by their paths in it, `[path, File]` each. Each folder with AVI files is an array, at the path `/<folder>`, `/` for the dropped folder. |
| `static async open(file, path)`, `static async open(name, files, path)` | The movie of the array at `path`. |
| `nFrames`, `height`, `width`, `dtype`, `frameRate` | As `TiffMovie`. `frameRate` is `null` for HDF5 and zarr, which give none. For AVI files, it is the `frameRate` of the `metaData.json` of their folder, or `null`. |
| `file`, `path` | `{ name }`, the name of the file or folder, and the path of the array in it. |
| `async getFrame(t)`, `async readRowsPerFrame(...)`, `getRows(...)` | As `TiffMovie`. A read splits its frames into consecutive parts, about one per worker. Each part is one request to a worker, which transfers the values back in one buffer. The arrays of a part are views of that buffer. `getRows` converts the integers of a raw movie to float32 on the main thread. |
| `destroy()` | Stops the workers. Their open requests fail. |

h5wasm in a worker mounts the dropped `File` with WORKERFS, so it reads only the bytes of a read. zarrita reads the
Files of the folder through a store with `get` and `getRange`. The page cannot give the import map of `index.html` to a
worker, and zarrita imports its packages by their names. So `zarr_worker.js` imports `vendor/zarrita.js`, the bundle of
`../build_vendor.mjs`.

h5wasm and zarrita decompress whole chunks. So the parts of a read end at the chunks of the frames. These are the
chunks of a chunked HDF5 dataset or of a zarr array. For a sharded zarr v3 array, they are its inner chunks, which its
`zarr.json` gives. Then no two workers decompress the same chunk. When the parts ignored the chunks, the reads of 300 whole
frames were 0.30 GiB/s for zarr v2 and 0.38 GiB/s for zarr v3.

Reads of 300 whole frames, and of 64 rows of 300 frames, of the raw test movie on the Radeon 780M in Firefox:

| File | 300 whole frames | 64 rows of 300 frames |
|---|---|---|
| HDF5, contiguous | 1.75 GiB/s | 1.32 GiB/s |
| HDF5, chunks of 1 frame, gzip | 0.66 GiB/s | 0.09 GiB/s |
| zarr v2, chunks of 100 frames, blosc with zstd | 0.51 GiB/s | 0.06 GiB/s |
| zarr v3, inner chunks of 100 frames, zstd | 0.69 GiB/s | 0.08 GiB/s |
| HDF5, float32, contiguous | 1.65 GiB/s | 1.16 GiB/s |

The values were equal to those of h5py and zarr in Python. The movies of the HDF5 and zarr files gave the ranks of the
same movies as TIFF files.

`avi_worker.js` reads the AVI files that a Miniscope writes, without a library: uncompressed 8-bit grayscale frames,
of the FourCC `GREY`, `Y800` or `Y8`. The AVI files of a folder are one movie, in the order of the numbers in their
names (`2.avi` before `10.avi`). For each file, the worker reads the chunk headers of the RIFF file, its `hdrl` list and
the `idx1` index of the frames, about 10 small reads. The index gives the byte offset of each frame in its file, so the
rows of a frame are one `File.slice`, with no decoding. The worker removes the padding of the rows to multiples of 4
bytes and keeps the rows in their order in the file. Entries of size 0 in the index, the frames that the writer
dropped, are not frames of the movie. The frame rate is the `frameRate` of the `metaData.json` of the folder
(`"20FPS"`), or of its only file whose name ends with `metaData.json`. The worker does not use the frame rate of the
AVI header: Miniscope files of 20 FPS declare 60.

The 24 AVI files of the Miniscope recording of `concat_1p.tiff` (23,711 frames of 600 x 600 pixels) gave the frames of
the TIFF file. With the files in the page cache, on the computer of the Radeon 780M in Firefox, `list` and `open` took
about 30 ms each. A random frame took about 1 ms, as from the TIFF file. Reads of 500 whole frames ran at 1.65 GiB/s,
and at 1.70 GiB/s from the TIFF file.

## `ScanImageTiff`: `scanimage_tiff.js`

The raw movie of a ScanImage BigTIFF file, for the motion correction. It repeats
`../../python/w_fastophys/io/_scanimage_tiff.py`.

| Member | Description |
|---|---|
| `static async open(file, { channel })` | Reads ScanImage's header and the IFDs of the first, the second and the last page, and checks the format. `channel` is an index into the saved channels, `SI.hChannels.channelSave`. The default is 0. |
| `nFrames`, `height`, `width` | The shape of the frames of the channel. |
| `dtype` | `"uint8"`, `"int8"`, `"uint16"` or `"int16"`. |
| `frameRate` | `SI.hRoiManager.scanFrameRate` divided by `SI.hScan2D.logAverageFactor`, or `null`. |
| `nChannels`, `metadata`, `roiGroup` | The number of saved channels, ScanImage's metadata as text values by key, and ScanImage's ROI group. |
| `async getFrame(t)` | Frame t as a `Float32Array` `[height * width]`, row-major, as `TiffMovie.getFrame`. |
| `async readFrames(start, stop)` | The frames `start:stop` as a typed array of `dtype`, `[stop - start, height, width]`, row-major: `readRows` of all rows. |
| `async readRows(start, stop, firstRow, lastRow)` | The rows `firstRow:lastRow` of the frames `start:stop` as a typed array of `dtype`, `[stop - start, lastRow - firstRow, width]`, row-major: the arrays of `readRowsPerFrame`, copied into one array. |
| `async readRowsPerFrame(start, stop, firstRow, lastRow)` | The rows `firstRow:lastRow` of each frame `start:stop`, as a list of typed arrays of `dtype`, `[lastRow - firstRow, width]` each, row-major. For all rows, it reads the IFD and the data of each page with one `File.slice`. Else it reads the rows and the IFD of each page with one `File.slice` each. It reads all pages in parallel and checks each IFD. In Firefox, one slice of many pages read at about 0.9 GB/s, and one slice per page in parallel at about 1.4 GB/s. Each array is a view of the bytes of its slice, or a copy if the offset of the rows in the slice is not a multiple of the bytes of a value. The motion correction reads the raw movie with this function and uploads the arrays with no copy into one array. |
| `async getRows(start, stop, firstRow, lastRow)` | The arrays of `readRowsPerFrame`, converted to float32 on the main thread, as `TiffMovie.getRows`: for the compression without a motion correction. |

The file must have this format:

- A little-endian BigTIFF file with ScanImage's header after the TIFF header.
- Uncompressed pages, one sample per pixel, 8-bit or 16-bit integers.
- One strip per page. The pages follow each other at the stride of the first two pages, because ScanImage writes each
  IFD and its description with the same size.
- One plane and one scan field. The pages of several saved channels alternate.

The Python version checks the IFD of each page when it opens the file. The browser version checks each IFD when it
reads the page, because one `File.slice` per page costs too much time at the opening.

`isScanImageTiff(file)` reads the first 20 bytes of a `File`. It returns `true` for a little-endian BigTIFF file with
ScanImage's header. The UI opens such a file as a `ScanImageTiff`, and other files as a `TiffMovie`.

## `MovieView`: `movie_view.js`

`new MovieView(movie, { first, stop, top, left, height, width })` gives the frames first:stop of a movie of a file,
each cropped to its rows top:top + height and its columns left:left + width: the spatial crop and the temporal subset
of the buttons "Spatial crop" and "Temporal subset" of the card of the motion correction (`main.js`). It has the fields
of the movie classes for these frames and pixels (`nFrames`, `height`, `width`, `dtype`, `frameRate`, `path`, `file`)
and their readers, `getFrame`, `readRowsPerFrame` and `getRows`, which read the frames and rows of the file and copy
the columns of the crop into new typed arrays, or give the arrays of the file without a crop of the columns. The
motion correction, the compression, the out-of-core compression, the region traces and the frames of the page read it
as a movie of a file. On the raw movie of the tests, with a crop of 300 x 400 pixels and a subset of 2,500 frames, the
exports of the motion correction and of the results of all steps were equal, bit for bit, to those of a TIFF file of
the same pixels and frames, on the Radeon 780M and the RTX A1000. The Python version has no such class: its scripts
slice their arrays.

## `RigidMotionCorrector`: `motion_correction.js`

masknmf's rigid motion correction of a raw movie: the template, and the shift of each frame onto the template. It
repeats `RigidMotionCorrector` of `../../python/w_fastophys/motion_correct/_correctors.py`.

| Option | Default | Meaning |
|---|---|---|
| `maxShifts` | `[15, 15]` | The largest shifts in rows and in columns. |
| `template` | `null` | A template `[height * width]`, or `null`. With `null`, `computeTemplate` computes it. |
| `batchSize` | 300 | The frames whose shifts the GPU estimates together. masknmf's `TwoPhotonCalciumPipeline` uses its `frame_batch_size`, 300. The kernels set the invalid shifts of a frame below the largest cross-correlation of its batch. |

| Method | Result |
|---|---|
| `async computeTemplate(movie, options)` | masknmf's `compute_template`. The first template is the median of the first 500 frames. Then `numIterations` (3) times, the template becomes the median of the means of `numSplitsPerIteration` (10) chunks of `numFramesPerSplit` (200) frames, each motion corrected with the template. `PythonRandom(seed)` selects the chunks as masknmf's `random.sample` does after `random.seed(seed)`. The default seed is 0. `onProgress(step, nSteps)` comes after each chunk. |
| `async motionCorrect(movie, { onProgress, onBatch, metrics })` | masknmf's `motion_correct`. It works on `batchSize` frames at a time. It computes the template first if there is none. It returns `{ shifts, template, height, width, maxShifts, batchSize, metrics }`, the content of masknmf's HDF5 file of the motion correction, with `metrics` the metrics of the motion correction if `metrics` is true (see `MotionCorrectionMetrics`), else `null`. `shifts` is a `Float32Array` `[nFrames * 2]`: the shift of each frame in rows, then in columns. `onBatch(raw, start, n, shifts)`, if given, runs for each batch once the GPU work of the next batch is submitted. `raw` is the GPU buffer of the raw frames of the batch, and `shifts` a promise of their shifts. `MotionCorrectionWithEstimation` uses it. |
| `getEstimationBytes(movie)` | The bytes of the GPU buffers of `motionCorrect` with `onBatch`: the template, the shifts, the raw frames of two batches, the buffers of the estimation of a batch, and the `MAP_WRITE` buffers of the uploads. `null` if the raw frames of a batch do not fit one part: `onBatch` needs them in one buffer. |

| Function | Result |
|---|---|
| `async exportMotionCorrection(result)` | The bytes of masknmf's HDF5 file of the motion correction, as the `export` of masknmf's `RigidRegistrationArray` writes it, or of its `PiecewiseRigidRegistrationArray` for a result with `patchGrid`. h5wasm writes the file in its memory file system. masknmf's `from_hdf5` reads it. A result with `metrics` also gets the group `metrics`, with the names of the Python version, which masknmf does not read. |
| `async loadMotionCorrection(bytes)` | The result of `motionCorrect` from the bytes of masknmf's HDF5 file of a rigid or piecewise rigid motion correction, as `from_hdf5` reads it. `template` is `null` if the file has no group of the strategy, and `metrics` `null` if it has no group `metrics`. |

The page loads h5wasm only in these two functions, through the import map of `index.html`.

`movie` is a raw movie: a `ScanImageTiff`, or a `TiffMovie` of integers. `RigidMotionCorrector` uses its `nFrames`,
`height`, `width`, `dtype` and `readRowsPerFrame`.

The FFTs of `fft.wgsl` have the radices 2, 3, 4, 5 and 7. The kernels pad a height or a width with another prime factor
to masknmf's `next_fast_len` (`nextFastLen`). They repeat the last row or column. masknmf does not pad the frames, so
the shifts of such frames differ a little from masknmf's. A test cropped a raw movie of 11,796 frames to 509 x 510
pixels. Its shifts differed by 0.011 pixels on average and by 0.05 pixels at most. On the same padded frames, masknmf
gave the same shifts as the kernels.

Each buffer of a part of a batch has at most 512 MiB (`MAX_PART_BYTES`). These buffers hold the raw frames, the spectra
and the inverse column FFTs, up to 1.5 GiB in all. `_estimateShifts` sends a batch to the GPU in parts whose raw frames
and spectra fit in such a buffer. With more than one part, it uploads and transforms the frames of each part twice.
The first time gives the integer shifts of the batch. The second time gives the subpixel rounds. `_correctChunkMean`
corrects a chunk in parts of at most 64 frames, with buffers of at most 64 MiB (`MAX_CORRECTION_BYTES`). The first
template is the median of bands of rows, which `readRowsPerFrame` reads.

The `UploadPool` of the raw frames holds at most 512 MiB, one part. On the A1000, the pool grew to 2 GiB without this
limit, in `MAP_WRITE` buffers that take GPU memory. The limit did not change the times of the motion correction. The
test used fields of view of 128, 512, 1,024 and 2,048 pixels on the Radeon 780M, the RTX A1000 and the RTX 3080. The
times stayed within 2% of those without a limit. A limit of 128 MiB made the fields of view of 1,024 and 2,048 pixels
up to 12% slower. The Python version stages at most 512 MiB too.

`fft_columns.wgsl` and `apply_rigid_shifts.wgsl` hold two columns or two rows in workgroup memory, or one where two do
not fit (`getFittingConstant`). Both give the same results. With 32 KiB of workgroup memory, a padded side can have
2,048 pixels at most.

| Step | Kernels |
|---|---|
| The spectra of the frames times the conjugate spectrum of the template | `real_fft_rows.wgsl`, then `fft_columns.wgsl` |
| The integer shifts | `ifft_columns` of `fft_columns.wgsl`, `cross_correlation_peaks.wgsl`, `integer_shifts.wgsl` |
| The three subpixel rounds of precision 0.1, 0.01 and 0.001 | `subpixel_shifts.wgsl` |
| The first template, and the median of the means of the chunks | `pixel_median.wgsl` |
| The motion corrected frames of a chunk and their mean | `apply_rigid_shifts.wgsl`, then `chunk_mean.wgsl` |
| The metrics, with the metrics switch | `apply_rigid_shifts.wgsl`, `motion_metrics.wgsl` and `farneback.wgsl`, see `MotionCorrectionMetrics` |

masknmf computes the subpixel rounds in complex128. The kernels compute them in float32 as the differences of the
cross-correlation to the center of each grid. These differences have the same maximum, and float32 gives them with
enough precision. Section 3 of `../../docs/pipeline.md` describes the math and the kernels of the motion correction.

## `PiecewiseRigidMotionCorrector`: `motion_correction.js`

masknmf's piecewise rigid motion correction of a raw movie: the template, and the shift of each patch of each frame onto
the template. It repeats `PiecewiseRigidMotionCorrector` of `../../python/w_fastophys/motion_correct/_correctors.py`,
and extends `RigidMotionCorrector`.

| Option | Default | Meaning |
|---|---|---|
| `minimumPatchSizes` | `[50, 50]` | The smallest height and width of a patch. |
| `overlaps` | `[5, 5]` | The rows and the columns that adjacent patches share at least. |
| `maxRigidShifts` | `[15, 15]` | The largest rigid shifts of the frames, in rows and in columns. |
| `maxDeviationRigid` | `[2, 2]` | The largest difference of the shift of a patch from the rigid shift of its frame. |
| `template` | `null` | A template `[height * width]`, or `null`. With `null`, `computeTemplate` computes it. |
| `batchSize` | 300 | The frames whose shifts the GPU estimates together. masknmf's pipelines use their `frame_batch_size`, 300. The kernels set the invalid shifts of a frame and of its patches below the largest cross-correlation of their batch. |

| Method | Result |
|---|---|
| `async computeTemplate(movie, options)` | masknmf's `compute_template` of a `PiecewiseRigidMotionCorrector`. First it computes the template of `RigidMotionCorrector` with its defaults. Then `numIterations` (1) times, the template becomes the median of the means of `numSplitsPerIteration` (10) chunks of `numFramesPerSplit` (200) frames, each motion corrected with the patch shifts. One `PythonRandom(seed)` selects the chunks of all iterations. |
| `async motionCorrect(movie, { onProgress, onBatch })` | masknmf's `motion_correct`. It returns `{ shifts, patchGrid, template, height, width, minimumPatchSizes, overlaps, maxRigidShifts, maxDeviationRigid, batchSize }`. `shifts` is a `Float32Array` `[nFrames * patch rows * patch columns * 2]`: the shift of each patch in rows, then in columns. `patchGrid` is `[patch rows, patch columns]`. `onBatch` as in `RigidMotionCorrector`, with the shifts of the patches. |
| `getPatchGrid(movie)` | `[patch rows, patch columns]` of the frames of `movie`. |
| `getEstimationBytes(movie)` | As in `RigidMotionCorrector`, with the buffers of the patches. The spectra and the inverse column FFTs of a batch use the buffers of the rigid stage, which grow to 1.5 times the bytes of the patches if these need more. |

The kernels first estimate the rigid shifts of the frames of a batch. Then they compute the cross-correlation of each
patch of each frame with the same patch of the template. The argmax of a patch must be in a window: the rigid shift of
its frame, plus or minus `maxDeviationRigid`. Three subpixel rounds follow. The shifts of the patches have no clip.

`getPatchStarts` gives the patches. It repeats masknmf's `compute_stride_routine` with two changes:

- The kernels need patch sizes whose prime factors are 2, 3, 5 and 7. So `getPatchStarts` rounds masknmf's patch size
  up to `nextFastLen`. A patch that then crosses the edge of the frame moves back into the frame.
- The starts of the patches come from exact integer arithmetic. masknmf's float32 `linspace` gives one pixel less for
  some starts: for 141 of 16,140 sides from 51 to 4,096 pixels with 4 sets of parameters.

On frames of 512 x 512 pixels, masknmf's default patches have 52 x 52 pixels, and these patches have 54 x 54 pixels. On
the raw test movie, masknmf gave other patch shifts with 54 x 54 patches than with 52 x 52 patches. They differed by
0.25 pixels on average, by 0.084 pixels in the median and by 5.3 pixels at most.

| Step | Kernels |
|---|---|
| The rigid shifts of the frames of a batch | The kernels of `RigidMotionCorrector` |
| The spectra of the patches times the conjugate spectra of the patches of the template | `real_fft_rows.wgsl` with one window for each patch, then `fft_columns.wgsl` |
| The integer shifts of the patches | `ifft_columns` of `fft_columns.wgsl`, then `patch_peaks` and `patch_integer_shifts` of `patch_shifts.wgsl` |
| The three subpixel rounds | `subpixel_shifts.wgsl`, each patch of each frame as one frame |
| The motion corrected frames of a chunk and their mean | `apply_pwrigid_shifts.wgsl`, then `chunk_mean.wgsl` without `interpolate_to_border` |

The patches of a batch go to the GPU in parts whose spectra fit in 512 MiB, and whose patches fit in one dispatch. The
patch stage uses the buffers of the spectra and of the inverse column FFTs of the rigid stage.

The table compares the Python version with masknmf on CUDA, with the same patches. The test used the raw test movie and
batches of 100 frames, because masknmf ran out of memory with 300 frames on the RTX A1000. The browser version gives
the same values as the Python version, bit for bit.

| GPU | Template, largest difference from masknmf | Patch shifts equal to masknmf's | Mean difference |
|---|---|---|---|
| Radeon 780M | 7.7e-4 of the largest value | 87.3% | 2.8e-4 pixels |
| RTX A1000 | 7.7e-4 of the largest value | 82.7% | 6.2e-4 pixels |

With masknmf's final template, 99.94% of the patch shifts were equal to masknmf's. The template of the piecewise rigid
iteration is sensitive. A small difference of the template can move the argmax of a weak patch to another local
maximum. On the same movie cropped to 405 x 405 pixels, the template differed by 6.6e-6 of its largest value. 97.8% of
the patch shifts were equal.

## `MotionCorrection`: `motion_correction.js`

The motion corrected frames of a raw movie on the GPU, for the compression. It repeats `MotionCorrection` of
`../../python/w_fastophys/motion_correct/_correction.py`. `new MotionCorrection(movie, motionCorrection)` takes a raw
movie and the result of `motionCorrect` or `loadMotionCorrection`. It uses `shifts`, and `patchGrid` for the piecewise
rigid motion correction.

| Member | Description |
|---|---|
| `async correct(groups, partFirstColumns, partWidth)` | Reads the raw movie once, and writes the motion corrected rows of all frames of each row group into its parts. `groups` holds `[firstRow, nRows, parts]` for each row group. A part holds `partWidth` columns from its column of `partFirstColumns`, as int16 values in tiles, two in each u32. |
| `async correctFrames(out, frames = null)` | The motion corrected whole frames `[start, stop)` of `frames`, all frames by default, float32 in tiles, into the buffer `out`. |
| `async correctRawFrame(rawFrame, t, out)` | The motion corrected whole frame t into the buffer `out`, float32 in tiles as `correctFrames` gives one frame, from `rawFrame`, its raw values as `readRowsPerFrame` gives them, which the caller read already. `RollingFrames` corrects its cached frames with it. |
| `async correctRows(firstRow, lastRow, encodeRows)` | Reads the raw movie once, only the rows that the band `firstRow:lastRow` needs, and corrects the rows of the band in chunks of frames, as int16 values, two in each u32. `encodeRows(encoder, rows, start, stop)` encodes the work on the rows of the frames `start:stop` of each chunk, see `RegionTraces`. |
| `offset` | 32,768 for a uint16 raw movie, else 0. `correct` and `correctRows` subtract it from the values before they round them to int16. |
| `destroy()` | Frees the buffers. |

`correct` gives the rows of a band, the rows of its row groups, as masknmf's registration arrays give
`registration[frames, first_row:last_row, :]`:

- Rigid shifts: the FFT shift works on masknmf's window of the band (`_window_bounds`). The window holds the rows of
  the band and at least `ceil(largest row shift) + 12` more rows on each side. It holds all columns and at least
  `ceil(largest column shift) + 12` more columns on each side. Its sides are `nextFastLen` lengths. Its rows and
  columns beyond the frame are copies of the edge rows and columns of the frame. masknmf's pipeline compresses the
  movie from the same windows.
- Piecewise rigid shifts: the bicubic interpolation of a pixel reads 4 rows. So the band reads its rows and
  `ceil(largest row shift) + 2` more rows on each side. The values are equal to those of whole frames.

The window cuts the tails of the sinc interpolation of the FFT shift. So the rigid values of a band differ from those
of whole frames, most near the edges of the band. On 1,000 frames of the raw test movie, one band of all rows gave a
rank of 3,241, and 5 bands a rank of 3,249.

`correct` reads and corrects the raw frames in chunks. Each buffer of a chunk has at most 64 MiB
(`MAX_CORRECTION_BYTES`) and one storage binding. The `UploadPool` of the raw frames holds one chunk at most. The reads
of the next 4 chunks are in flight while the GPU corrects one (`READS_IN_FLIGHT`). With 4 reads in flight instead of
1, the compression of the raw test movie took 9 to 14% less time on the three GPUs. `readRowsPerFrame` gives the raw
frames of a chunk as one array per frame, and the `UploadPool` copies these arrays into its `MAP_WRITE` buffers. With no
copy of the frames into one array, the compression of the raw test movie took 1.6 to 3.7% less time on the three GPUs.
The values of a raw movie go to the GPU as they are (`getRawBytes`): 8-bit integers four in each u32, 16-bit integers
two in each u32. The kernels read them with `raw_bits` (`RAW_FORMATS`). Before, the main thread converted 8-bit values
to int16: 63 s of the 124 s of the compression of concat_1p (23,711 frames of 600 x 600 pixels) on the RTX A1000.

The shift kernels write the corrected rows of a chunk as int16 values, two in each u32 (`int16_rows`), and
`tile_frames.wgsl` copies these values into the tiles of the parts. These rows have half the bytes of float32 rows. With
them, the compression of the raw test movie took 2.1% less time on the Radeon 780M. On the RTX A1000 and the RTX 3080,
the time changed by less than 1.5%.

| Step | Kernels |
|---|---|
| Rigid shifts | `apply_rigid_shifts.wgsl` on the window of the band, with two lines or one in workgroup memory (`getFittingConstant`). With `int16_rows`, it writes the rows of the band as int16 values, rounded, less `offset`, two in each u32. |
| Piecewise rigid shifts | `apply_pwrigid_shifts.wgsl` on the rows of the band, with `int16_rows` |
| int16 values in the tiles of the parts | `tile_frames.wgsl` with `int16_values` and `int16_rows` |

### `MotionCorrectionWithEstimation`

`new MotionCorrectionWithEstimation(movie, motionCorrector)` takes a raw movie and a `RigidMotionCorrector` or a
`PiecewiseRigidMotionCorrector` with its template. Its first `correct` runs `motionCorrector.motionCorrect` with
`onBatch`, and corrects the frames of each batch from the GPU buffer of the shift estimation. So the raw movie is read
once for the shifts and for the motion corrected frames. The first motion correction read must hold all rows. After
it, `motionCorrection` holds the result of `motionCorrect`, and the GPU buffers of `motionCorrector` are free. The
other reads are those of `MotionCorrection`.

- The shifts of each batch come back to the CPU, because `getPhaseRamps` computes the phase ramps in float64, as
  masknmf does. The GPU estimates the next batch during this readback. The raw frames of a batch stay in a second
  buffer until their correction is submitted.
- masknmf's rigid window depends on the largest shift of all frames. So each batch uses the window of the largest
  shifts so far. The values depend on the largest shift only through the lengths of the window, which are `nextFastLen`
  lengths. After the last batch, the frames that a window of other lengths corrected are read and corrected again. For
  the raw test movie, the window has 560 x 560 pixels from the first batch on. For its first 500 rows and 4,000 frames,
  the window grows from 540 to 560 rows at batch 12, so the first 3,600 frames are read twice.
- The piecewise rigid values of a band do not depend on the largest shift. So no frame is read twice.

On the Radeon 780M, the whole raw test movie needs one motion correction read. Its shifts and its compression took 22%
less time than `motionCorrect` and then `compress`: 9.96 s instead of 12.74 s with rigid shifts. With piecewise rigid
shifts, they took 15% less: 16.18 s instead of 19.13 s. The template takes 4.7 s and 6.9 s before. The RTX A1000 and
the RTX 3080 need 4 and 2 reads for this movie, so they estimate the shifts first. On 2,000 frames, which need one
read, the time of the shifts and the compression with rigid shifts fell by 36% on the RTX A1000 and by 49% on the RTX
3080.

### `MotionCorrectionProjections`

`new MotionCorrectionProjections(movie, motionCorrector)` takes a raw movie and a `RigidMotionCorrector` or a
`PiecewiseRigidMotionCorrector` with its template. `motionCorrect({ onProgress })` runs `motionCorrector.motionCorrect`
with `onBatch` and returns `{ result, projections }`: the result of `motionCorrect`, and `{ raw, corrected }`, each
`{ mean, max }`, `Float32Array`s `[height * width]`. The raw movie is read once for the shifts and the projections, as
in `MotionCorrectionWithEstimation`:

- `frame_projections.wgsl` adds the raw frames of each batch to the sum and the largest value of each pixel.
- Each batch is corrected from the GPU buffer of the shift estimation, in int16 values as `correctRows` gives them to
  the compression. `frame_projections.wgsl` adds these values to the sums and the largest values of the motion
  corrected movie.
- Each batch uses masknmf's window of the largest shifts so far, and the values depend on the lengths of the window. A
  new window starts the sums and the largest values of the motion corrected movie again. After the last batch, the
  frames before the last change of the window are read and corrected again in the last window. So the projections are
  those of the frames of a `MotionCorrection` with all shifts, rounded to int16. On the 2p crop of the kernel tests
  (1,000 frames, the window grew at frame 600), the max equals at each pixel the max of the int16 values of
  `correctFrames`, and the mean differs from their mean by 2.4e-4 at most. From the float32 values of `correctFrames`,
  the max differs by 0.5 at most.
- The motion corrector needs the raw frames of a batch in one part (`getEstimationBytes`). Else `main.js` runs
  `motionCorrect` without the projections.

`motionCorrect({ onProgress, metrics })` passes `metrics` to `motionCorrector.motionCorrect`.

## `MotionCorrectionMetrics`: `metrics.js`

The metrics of a motion correction of the NoRMCorre paper (section 2.2), computed in the read of the shifts. It repeats
`MotionCorrectionMetrics` of `../../python/w_fastophys/motion_correct/_metrics.py`. `motionCorrect(movie, { metrics:
true })` of a motion corrector creates it with `MotionCorrectionMetrics.create(template, height, width, border,
nFrames, rawUnsigned, rawBits, rawFloat)`. The border is the largest shift of a pixel (`maxPixelShifts`): rows and
columns that the metrics leave out at each edge. The frames are the reference frames of the
corrector: the raw frames, or the highpassed frames of a one-photon movie (`rawFloat`). After the shifts of each
batch, `_encodeMetrics` corrects the reference frames of the batch on masknmf's window of the whole frame
(`_prepareCorrection`), and `prepareBatch` and `encodePart` add the raw and the corrected frames of each part:

- `frame_statistics` of `motion_metrics.wgsl`: the sums of each frame for its correlation with the template, the sums
  of each pixel for the correlation image, and each frame times its weights into the frames averaged over time
  (`getAreaWeights`: OpenCV's INTER_AREA from `nFrames` to `floor(0.2 nFrames)` frames).
- `correlation_image` at the end of each chunk of the correlation image (chunks of 1,500 frames above 3,000 frames).
- When the last frame of a group of averaged frames is in, `_encodeFlows`: `FarnebackFlow` from the template to each
  averaged frame of the group, then `flow_statistics` and `frame_statistics_reduce`, the squared norm and the summed
  magnitude of each flow and the summed magnitude of each pixel, in the order of the flows. The groups alternate
  between two buffers of averaged frames. A group has as many averaged frames as the buffers of the flows hold in 64
  MiB (`FLOW_GROUP_BYTES`, 256 MiB in the Python version; the results do not depend on the groups). The flows of a
  group go in submissions of their own, of `getSubmissionUnits` flows: in Safari a group can take several. The last
  group, if smaller, comes in `finish`.

`await finish()` returns the results and frees the buffers: `{ nFrames, nFlow, rows, cols, border, correlations,
meanImages, correlationImages, crispness, flowNorms, flowMagnitudes, flowMagnitudeImages }`, `rows` and `cols` those
of the crop, each array with the raw frames first and the motion corrected frames second. `correlations` has one value
per frame, `crispness` the crispness of the mean image and of the correlation image, `flowNorms` the Frobenius norm of
each flow, `flowMagnitudes` the mean
magnitude of the displacements of each flow, and `flowMagnitudeImages` the mean over the flows of the magnitude at each
pixel. `motionCorrect` returns them as `metrics`.

`FarnebackFlow` (`flow.js`) repeats `FarnebackFlow` of `_flow.py`: OpenCV's `calcOpticalFlowFarneback` with the
arguments of the residual optical flow (pyr_scale 0.5, 3 levels, winsize 100, 15 iterations, poly_n 5, poly_sigma
0.24), in float32, see `farneback.wgsl`. `await FarnebackFlow.create(template, [rows, cols], nImages)` computes the
levels and the polynomial expansions of the template. `encode(encoder, images, n, firstImage)` encodes the flows from
the template to the `n` images from image `firstImage` on, and returns the buffer of the flows `[n, 2, rows, cols]`.

On the ci crops of the kernel tests (1,000 frames, 200 averaged frames) in Firefox, on the RTX A1000 and the Radeon
780M, the exported metrics agreed with the formulas of the metrics in NumPy and with the flow path in OpenCV
(`cv2.resize` with INTER_AREA, then `cv2.calcOpticalFlowFarneback`) on the CPU, masknmf correcting the frames with the
exported shifts. The larger value of the two GPUs:

| | 2p, raw | 2p, motion corrected | 1p, raw | 1p, motion corrected |
|---|---|---|---|---|
| correlations, largest difference | 2.6e-8 | 6.0e-4 | 4.6e-8 | 9.4e-8 |
| crispness of the mean image, relative | 1.1e-9 | 7.6e-6 | 6.8e-10 | 2.2e-9 |
| flow norms, largest relative difference | 7.5e-7 | 1.6e-5 | 9.7e-7 | 2.9e-6 |

The motion corrected frames of the 2p crop differ from masknmf's by the guard band of the window. An 8-bit copy of the
2p crop agreed as well. With the submissions of Safari, the metrics were the same, bit for bit. On the highpassed
frames of the one-photon pipeline, OpenCV's constant 1e-3 in the solve keeps the flow near 0 (0.02 px).

## `Compressor`: `compressor.js`

`new Compressor(options)` takes masknmf's parameters of `CompressStrategy`:

| Option | Default | Default of the card | Meaning |
|---|---|---|---|
| `blockSizes` | `[32, 32]` | `[32, 32]` | Height and width of a block. The blocks overlap by half. Even sizes, at most 64 columns, and at most 1,024 pixels (`QR_MAX_ROWS`). |
| `maxComponents` | 20 | 20 | The largest number of components of a block, at most 23 (`MAX_COMPONENTS`): `block_products.wgsl` takes at most 28 columns, the components and the 5 oversamples of the sketch. `compress` checks it. |
| `simConf` | 5 | 5 | The percentile of the roughness of blocks of simulated noise that sets the thresholds. |
| `maxConsecutiveFailures` | 1 | 1 | The rank selection of a block stops after this number of rejected components. |
| `computeNormalizer` | `true` | `true` | Divide each pixel by its noise. |
| `pixelWeighting` | `null` | With shifts: masknmf's shift mask of them | masknmf's `pixel_weighting`, `[height * width]` row-major: the weight of each pixel in the spatial basis of each block. The final projection uses the pixels without weights. With `motionCorrector`, `compress` multiplies it by the shift mask of the shifts that it estimates. |
| `detrender` | `null` | The compression detrender | A `SplineDetrender` that subtracts the trend of each pixel first. |
| `deviceMemoryGb` | `null` | `null` | The GPU memory for the movie and a stage. With `null`, `compress` measures the memory and keeps 0.5 GiB free. |

`await compressor.compress(movie, seed = 0, { onProgress = null, motionCorrection = null, motionCorrector = null })`
returns:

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
| `motionCorrection` | With `motionCorrector`, the result of its `motionCorrect`. With `motionCorrection`, that object. Else `null`. |

With `motionCorrection`, the result of `motionCorrect` or `loadMotionCorrection`, `movie` is the raw movie, a
`ScanImageTiff` or a `TiffMovie` of integers. `compress` then makes the motion corrected movie on the GPU with
`MotionCorrection`. The movie on the GPU holds int16 values: the motion corrected values, rounded, less `offset`. They
take half the GPU memory of float32 values. With one motion correction read, the results are equal, bit for bit, to
those of the rounded whole frames as a float32 movie. A raw movie without `motionCorrection` or `motionCorrector` is
compressed as it is: `getRows` gives its values in float32, as the Python version reads them. On the small raw test
movie, the results were equal, bit for bit, to those of a float32 copy of it, on the Radeon 780M and the RTX A1000.

With `motionCorrector`, a `RigidMotionCorrector` or a `PiecewiseRigidMotionCorrector`, `movie` is a raw movie whose
shifts `compress` estimates. First it computes the template of `motionCorrector` if it has none, with reads of its
own, and frees the GPU buffers of `motionCorrector`. If the movie has one motion correction read and the buffers of the
estimation (`getEstimationBytes`) fit beside it, the read of the raw movie also estimates the shifts
(`MotionCorrectionWithEstimation`). For this, `compress` measures the GPU memory a second time, up to what the read and
the estimation need. Else `compress` runs `motionCorrect` first, and frees its buffers before the reads. The layout of
the compression does not depend on this choice.

masknmf's pipelines weight the compression after their motion correction with the shift mask of the shifts
(`construct_moco_template`, `constructMocoTemplate` in `motion_correction.js`): 0 on the rows and the columns at the
edges of the frame into which the shifts move pixels from outside the frame, 1 on the other pixels. `main.js` gives it
as `pixelWeighting` with `motionCorrection`. With `motionCorrector`, `compress` makes it from the estimated shifts after
the first motion correction read, before the first decompositions.

`compress` does these steps:

1. It measures the GPU memory that the device can allocate, up to what the largest layout needs, and keeps 0.5 GiB
   free (`measureDeviceMemory`). `deviceMemoryGb` can give less memory. With the GPU memory limit of the user
   (`setMemoryLimit` of `gpu.js`), the memory is that limit less the GPU buffers of the computations, without a
   measurement. If one row of blocks of all frames and the buffers of a stage do not fit, `compress` stops with a
   `GpuMemoryError`.
2. It puts consecutive rows of blocks into row groups. A row group holds as many rows of blocks as fit in the memory
   and in 2 GiB. Its columns are in parts, one storage binding each. With the motion correction, it puts consecutive
   row groups into motion correction reads. A read holds as many row groups as fit in the memory together
   (`getMotionCorrectionReads`).
3. It submits the decompositions of 250 blocks of simulated noise. They give the roughness thresholds.
4. For each row group, `tiff_rows_worker.js` reads the rows of all frames. The main thread uploads them through
   `MAP_WRITE` buffers, at most `uploadBytes` of the kernel config (64 MiB without it), and tiles them on the GPU.
   While all these buffers wait for the GPU, the reads go on, and the frames wait in memory. With the motion
   correction, `MotionCorrection.correct` reads the raw movie once for each motion correction read, at its first row
   group, and writes the rows of all row groups of the read. With `motionCorrector` and one read, this read also gives
   the shifts (`MotionCorrectionWithEstimation`).
5. One GPU stage per row group detrends the rows, computes the pixel statistics and decomposes the blocks. The stage
   detrends in submissions of whole rows (`getSubmissionTraces`). It decomposes the blocks in batches of 16
   (`DECOMPOSITION_BLOCKS`), one submission each, which use the same buffers. Thus the stages take less memory, and the
   motion correction reads hold more rows: 12 reads of concat_1p on the RTX A1000, not 19. The simulated blocks of the
   thresholds go in such batches too. In Safari, these submissions have the rows and blocks that take about 1 s from
   submit to completion at most (`nextSubmissionTraces`, `getSubmissionUnits`), and each waits while two are in
   flight (`_submitAndWait`), see "WebGPU constraints".
6. `compress` reads the results of a stage in one readback and keeps the components that pass the thresholds. While
   the GPU runs a stage, the worker reads the rows of the next row group.
7. It assembles U and V on the CPU.

`onProgress(step, nSteps, what)` runs at the start of each row group and of the assembly. `nSteps` is the number of row
groups plus one.

| Method | Result |
|---|---|
| `fitsGpuMemory(movie, { corrected, weighted })` | Whether `compress` holds `movie` in the GPU memory, with the measurement of step 1 and without other work: `false` where `compress` would stop with a `GpuMemoryError`. `corrected`: a raw movie that `compress` motion corrects, with `motionCorrection` or `motionCorrector`; `weighted`: blocks with a pixel weighting or the shift mask of `motionCorrector`. `main.js` runs the out-of-core compression when it gives `false`. The Python version has no such method. |
| `getTimings()` | Seconds of the last `compress`: `movie` (wait for rows), `gpu` (wait for stages), `reads` and `uploads`. |
| `getLayout()` | The layout of the last `compress`: `availableBytes`, `rowsOfBlocks`, `parts`, `partWidth`, `bytes`, `reads`, the number of motion correction reads, else `null`, and `estimationInRead`: with `motionCorrector`, whether the read estimated the shifts, else `null`. |

## `OutOfCoreCompressor`: `out_of_core/compressor.js`

The compression of a movie whose blocks of all frames do not fit in the GPU memory, as `OutOfCoreCompressor` of the
Python version (`../../python/w_fastophys/out_of_core/`, `../../docs/out_of_core/out_of_core_svd.pdf`). It reads the
movie twice, in chunks of frames, so the GPU memory does not depend on the number of frames. V is exact: the second
read projects the frames onto the spatial basis of each block. Its kernels are in `../../kernels/out_of_core/`, apart
from those of `Compressor`.

`new OutOfCoreCompressor(options)` takes `blockSizes`, `maxComponents`, `simConf`, `maxConsecutiveFailures` and
`pixelWeighting` as `Compressor`, and `streamingChunkFrames`, the frames of the movie and of V that the GPU holds at
once. With `null`, `getStreamingLayout` gives a chunk half of the free GPU memory, for which a band of the rows of a
block of the ring buffer fits in one storage binding. A given chunk that does not fit the bindings stops the
compression with an error that gives the largest chunk. The width of a
block must be a multiple of 4, because `block_gram.wgsl` reads 4 pixels of a row at once. Each pixel is always divided
by its noise, as with `computeNormalizer`.

`await compressor.compress(movie, vWriter, { seed, detrender, motionCorrection, motionCorrector, onProgress })` does
these steps:

1. The decompositions of 250 blocks of simulated noise give the roughness thresholds (`getRoughnessStatistics` of
   `thresholds.js`).
2. The first read (`FirstRead` of `first_read.js`) adds each chunk to these sums: the Gram matrix of each block, the
   start sketch of each block, the sums of each pixel, and with `detrender`, an `OutOfCoreDetrender`, the sums of the
   trend. The frames go into a ring buffer, less an offset: the template of the motion correction, else the median of
   the first 500 frames. Frame t goes into slot t modulo the slots of the ring buffer, over the oldest frame. The ring
   buffer holds the chunk and, with a detrender, the frames before and after it that the envelope of the detrender
   needs. The Gram matrices stay on the GPU if they fit beside a chunk, else their parts go in turn through one buffer
   of 256 MiB (`CYCLED_GRAM_BYTES`). The CPU adds them in float64.
3. `GramDecomposition` (`gram_decomposition.js`) runs masknmf's decomposition of each block from its Gram matrix, on
   the GPU.
4. The second read (`SecondRead` of `second_read.js`) computes the temporal components of all candidate components of
   each block, chunk by chunk, and gives them to `vWriter.write`. `TemporalSums` adds their roughness sums.
5. masknmf's rank selection keeps the components below the thresholds, and `compress` assembles U and its local
   projector on the CPU.

The ring buffer of the first read and the frames of a chunk of the second read are in bands of rows (`FrameBands` of
`bands.js`). A band holds some rows of all slots, `[slots, rows of the band, width]`, in a storage buffer of its own:

```
frame of 300 rows, blocks of 32 rows, bands of 150 rows:

rows   0 to 149: band 0, storage buffer 0, [slots, 150, width]
rows 150 to 299: band 1, storage buffer 1, [slots, 150, width]
```

A band has as many rows as fit in one storage binding, and at least the rows of a block, so a block lies in at most 2
bands. The kernels per block (`block_gram.wgsl`, `block_sketch.wgsl` and `block_projection.wgsl`) run one dispatch for
each band, for the blocks whose first row is in it, with the buffers of the band and of the next band. The kernels per
pixel run one dispatch for each band. So the frames need no more than the GPU memory: only a band of the rows of a
block of all slots must fit in one binding.

With `motionCorrection`, both reads correct the raw movie on the GPU. With `motionCorrector`, the first read estimates
piecewise rigid shifts (`OutOfCoreMotionCorrection` of `motion_correction.js`), and a read of its own estimates rigid
shifts before the first read, because masknmf's window of rigid shifts depends on the largest shift of all frames.

Without `motionCorrection` and `motionCorrector`, both reads take the float32 rows of the frames from `movie.getRows`,
in batches of at most 300 frames that end at the end of their chunk (`getReadBatches`). While the GPU works on a batch,
the reads of the next batches are in flight, also across the chunks: as many as 512 MiB of their rows hold
(`READ_AHEAD_BYTES` of `readBatches`), none if one batch needs more, as for frames of 1,024 x 1,024 pixels. The frames
go to the GPU through an `UploadPool` of at most 64 MiB (`FRAME_UPLOAD_BYTES`), which the layout counts, in place of
`writeBuffer` (`FrameBands.write`). Firefox's `writeBuffer` uploaded about 1.5 GB/s, and the reads of the two-photon
crop upload 5.7 GB of float32 frames each, for which the GPU waited. The same values go into the same buffers in the
same order, so the results do not change.

`compress` returns an `OutOfCoreCompression`:

| Field or method | Content |
|---|---|
| `shape`, `rank`, `u`, `uLocalProjector`, `meanImage`, `noiseStdImage`, `motionCorrection` | As in the result of `Compressor.compress`. |
| `vFile`, `vFileColumns`, `vColumns`, `vOffsets` | The `VFile` of V, the values of each of its rows, the columns of V in a row, and the offsets that `readV` subtracts, or `null`. After the compression the file holds only the columns of the kept components (`compact`). |
| `trendCoefficients`, `detrender` | With a detrender: the coefficients of the trend of each pixel, and the `OutOfCoreDetrender`. |
| `spatialTrendBasis`, `temporalTrendBasis` | `null`, except after `fromCompression`: masknmf's trend bases of the compression in the GPU memory, in place of `trendCoefficients` and `detrender`. |
| `streamingChunkFrames` | The frames of a chunk of the compression. |
| `readV(first, last)` | The frames `first` to `last` of V, `[last - first, rank]` float32, from `vFile`. |
| `toCompression()` | The result of `Compressor.compress`, with V read from `vFile`, for the steps after the compression in the GPU memory. |
| `OutOfCoreCompression.fromCompression(result, name, streamingChunkFrames)` | The opposite of `toCompression`: an `OutOfCoreCompression` of `result`, a result of `Compressor.compress`, for the steps after the compression out of core. V goes into the file `name` of the folder of the page, a frame per row, in chunks of `streamingChunkFrames` frames, by default chunks of 64 MiB of V, which the later steps read. The Python version has no such conversion. |
| `getTemporalChunks()`, `getTrendBases()` | V `[rank, nFrames]` in chunks of frames of at most 16 MiB for the HDF5 file of the results, and the trend bases of masknmf's results. |

`compress(movie, vName, options)` writes V into the file `vName` of the folder of the page in the origin private file
system (OPFS), as numpy's memmap of the Python version: `VFile.create` makes the file with all its bytes before the
second read, so that a lack of space stops the compression before that read, with the space left. The second read
writes the rows of all candidate components of all blocks, then `VFile.compact` keeps the columns of the kept
components in place, chunk by chunk, as `compact_v_file` of the Python version.

| `v_file.js` | Role |
|---|---|
| `VFile.create(name, nFrames, nColumns)`, `write(first, rows)`, `flush()`, `read(first, last)`, `compact(columns, chunkFrames)`, `remove()` | A file of float32 rows in the folder of the page. The worker `v_file_worker.js` holds a `FileSystemSyncAccessHandle` of each open file, which only a worker can open, and runs the messages of the page in their order. `write` returns once at most 2 writes wait in the worker. |
| `checkVFolder()` | The folder of the page, `fastophys-v-` and a random UUID, held by a Web Lock of the same name while the page lives. An error in a window without OPFS, as a private window. |
| `removeStaleFolders()` | Removes the folders whose Web Lock no page holds: those of pages that are gone. `main.js` calls it at the load of the page, and `checkVFolder` at the first use. |
| `removeVFiles()` | Removes the files of the page: `prepareRun` before a compression and `clearMovie` call it. |
| `requestPersistentStorage()` | `navigator.storage.persist()`, in the click of a run that writes a file of V: Firefox then asks the user, and keeps up to half of the disk once the user allows it, else 10 GiB for the site. Nothing waits for the answer. |

`OutOfCoreFrames` (`out_of_core/frames.js`) shows the frames of an `OutOfCoreCompression` whose later steps run out of
core: `show(t)` reads the row of V of frame t from the file and computes the frames with the kernels of
`DemixingFrames`, with the signals of `setSignals` from their traces and q1 of frame t in the memory of the page. Its
`computeMaxImages` puts V on the GPU in chunks of at most 64 MiB (`OutOfCoreVChunks`).
`RegionTraces.getFileCompressedTrace` computes the trace of a region after the compression from V read in chunks, and
`getFileCompressedMeans` the means of the signal plots.

## `OutOfCoreFilters`: `out_of_core/filters.js`

The filters of an out-of-core compression, as `OutOfCoreFilters` of the Python version, with the kernels of
`CompressionFilters` (its `_encodeHighpass`, `_encodeCellSpmm`, `_encodeProjection`, GEMMs) on U and its local
projector without V (`getSpatialBuffers`), and V on the GPU one chunk of `streamingChunkFrames` frames at a time:

| Method | Result |
|---|---|
| `filterGlobalSignal(compression, { rank, numOversamples, seed })` | The `OutOfCoreCompression` without masknmf's global signal: two reads of V, V Omega with the sums of V, then B = Qᵀ U V, a GEMM on the GPU in float32 for each chunk, as `CompressionFilters` computes them, added over the chunks in float64. Its V is `GlobalRemovedV`: V − P R − means where it is read, as the Python version writes it into a file of its own. |
| `filterSpatialHighpass(compression, vName, filterSigma)` | The highpassed `OutOfCoreCompression`: one read of V, the frames of each batch gathered from V of the chunk on the GPU, their projections transposed into the rows of the file `vName` on the GPU, the means of its columns subtracted where V is read (`vOffsets`), the noise image ones. |

`OutOfCoreVChunks.encodeV(encoder, compression, first, n, v, nCols)` puts V of the frames `first:first + n` of an
`OutOfCoreCompression` into `v [rank, nCols]` on the GPU: the rows of its file, whose columns and offsets
`v_columns.wgsl` selects and subtracts, and for a `GlobalRemovedV` V of the compression before the filter less P R and
the means, in float32 with `rows_combination.wgsl`, as `CompressionFilters` subtracts them. The highpass and
`OutOfCoreFrames.computeMaxImages` read V through it. A frame alone, for `OutOfCoreFrames.show`, comes from
`GlobalRemovedV.read` on the CPU, in float64 rounded to float32.

## `OutOfCoreDemixer`: `out_of_core/demixer.js`

The demixing of an out-of-core compression, as `OutOfCoreDemixer` of the Python version: V read from its file in
chunks of 64 MiB of V, the traces c `[2 n_signals, nFrames]`, a signal per row, and q1 of the ring term
`[nFrames, ring rank padded]` in the memory of the page. The Python version holds c as `[nFrames, 2 n_signals]`. A
read writes c of each chunk to the GPU with one copy per signal into an array of the chunk that the reads reuse, then
through the mapped buffers of the `UploadPool` of the rows of V (`_writeC`), and q1 and q1ᵀ of the chunk in the same
way (`_writeQ1`). In Firefox, `writeBuffer` took about 6 times as long as the copy of the same bytes into a mapped
buffer. The first chunks of V stay on the GPU after their first read, as many as fit. The others go to the GPU as the
rows of the file, through the mapped buffers of this `UploadPool`, and `v_columns.wgsl` selects, offsets and transposes
them. The pool holds at most two chunks of rows, also for the uploads of c, q1 and q1ᵀ: its buffers take GPU memory on
the RTX A1000, and the demixing of the movie of 100,000 frames ran out of it there with 48 MiB more of them. The worker
reads the rows of a chunk in pieces of one mapped buffer, 8 MiB, into buffers that come back to it after their upload
(`_readPieces`), and the page copies each piece into a mapped buffer as soon as it is read. The reads of the next chunk
queue behind those of a chunk (`_uploadRows`, `_prefetchV`), so that the reads, the uploads and the GPU work of the
chunk before run at the same time. Its HALS,
correlation images, merges and ring model are those of the demixing in the GPU memory on a movie of a chunk of frames,
with the sums over all frames from the reads (`OutOfCoreCorrelationImages`, `OutOfCoreMerger`,
`OutOfCoreFluctuatingBaseline` of `background.js`). Its windows of the local correlation images, with V of a window,
the robust noise of each window and the largest value of each pixel over the windows, are those of
`WindowedCorrelationImage` (`demix/windows.js`), which the `Demixer` in the GPU memory uses too. The local correlation
images of its windows use the kernels of `OutOfCoreLocalCorrelationImage` (`local_correlation.js`), the browser
versions of the kernels of the Python version:
`out_of_core/residual_traces_bounds.wgsl` with the sums of each pixel in named vec4s,
`out_of_core/trace_statistics_workgroup.wgsl` with the medians from three passes of a histogram in workgroup memory, its
prefix sums from a scan in workgroup memory instead of subgroups, and `out_of_core/neighbor_correlations_bounds.wgsl`
with the values staged by vec4 of frames. The page detrends their traces with an `OutOfCoreSplineDetrender`
(`detrender.js`), whose right-hand sides come from `out_of_core/spline_products.wgsl`. They give the values of
`LocalCorrelationImage` and `SplineDetrender`, bit for bit. The products of
the ring model with these sums run on the GPU in float32: phi = V v_bkgdᵀ and psi = c v_bkgdᵀ of each SVD, and
q1 = A Qᵀ M, V q1ᵀ and c q1ᵀ of `writeRingRight`, q1 in chunks of the rows of Qᵀ M of at most 16 MiB. The Python
version computes them on the CPU in float64.

The read of V and c of each iteration for the temporal update of HALS (`_readTraces`), the second read of each SVD of
the ring model and the read of q1 after a deletion of signals (`_readRingRight`) add the sums of their chunks on the
GPU in float32 (`GpuSums` of `sums.js`, `out_of_core/add_into.wgsl`): the spatial sums of HALS, V cᵀ, c cᵀ, c q1ᵀ, Y
and c Ω, the Gram matrix, V (Qᵀ M)ᵀ and c (Qᵀ M)ᵀ of the right term, and V q1ᵀ, q1 q1ᵀ and q1 1. A read downloads them
once, and for each chunk only c, Qᵀ M or q1; the ring model uses its sums on the GPU. The Python version adds the
downloaded sums of each chunk in float64.
The buffers of the readbacks of a read go back to a pool for its next chunks (`_takeStaging`), and the read adds the
values of a chunk in place in the mapped buffer, with no copy, after it has submitted the next two chunks, so that the
page does not wait for the readback. The other reads, less frequent, still add their downloads in float64.

| Member | Role |
|---|---|
| `initializeSignals(options)` | masknmf's superpixel initialization, as `Demixer.initializeSignals`: before the first pass from the largest value of each pixel over the local correlation images of windows of `windowFrames` frames (`getWindowFrames`: by default 10,000 for a movie of more than 20,000 frames, else all frames) that overlap by half (`getCorrelationImage`), after a pass from those of the residual. Returns the signals `{ aPixels, aSignals, aValues, nSignals, c }`, c the trace of each signal, a `Float32Array` of `nFrames` values. |
| `initializeSignalsCustom(signals, { cNonneg })` | masknmf's custom initialization of such signals, as `Demixer.initializeSignalsCustom`. |
| `async *demix(signals, options)` | A pass, as `Demixer.demix`, without a ring term at its start: one read of V and c per iteration, the ring model in two reads per SVD. |
| `signals`, `getSignalBuffers()`, `getSignals()` | The `SignalBuffers` of the current iteration on the movie of a chunk, its `OutOfCoreSignalBuffers` for the page, and the signals with their traces for a custom initialization. |
| `getResults(detrender)` | masknmf's `DemixingResults` of the pass, its V in chunks of frames from its file, its global residual correlation image computed at the first call with `detrender`, a `SplineDetrender` of `windowFrames` frames. |
| `destroy()` | Frees its GPU memory: the chunks of V, the buffers by name, U and the images of its movies, V of the movie of a window, its local correlation image, correlation images and merger. The signals and the ring term stay, for the frames of the page that show them. |

## The HDF5 file of the results: `io/hdf5_writer.js`, `io/download.js`

`writeHdf5(root, write)` writes an HDF5 file from its start to its end, each part through `await write(bytes)`, in the
format of h5py's `libver="latest"`: a superblock of version 3, object headers of version 2 whose groups hold their
links in the header, the strings of the attributes as variable-length UTF-8 strings in one global heap collection,
then the data of the datasets. A dataset is contiguous, or chunked by columns with the implicit chunk index, its chunks
one after the other, so that the page writes V of an out-of-core demixing block by block of frames. The checksums are
Jenkins' lookup3 (`lookup3`). `writeDemixingResults(results, deconvolution, write)` of `demix/results.js` writes the
groups and datasets of masknmf's `DemixingResults`, which h5wasm wrote before. `createDownloadWriter(name)` of
`io/download.js` gives a `DownloadWriter`, which streams the parts as a download through the service worker
`download_worker.js`: the page sends the next part each time the stream needs more data, and sends the worker a message
every 10 s, because the browser stops a worker without events after about 30 s. Without service workers, as in a
private window, a `MemoryDownloadWriter` keeps the parts in the memory of the page until the end.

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
| Cholesky factor of BᵀB, when the detrender is created | `band_cholesky` of `spline_solve.wgsl`, in float32, from the band of BᵀB, which the CPU computes in float64 (`getGramBand`). A B-spline basis of degree 3 gives a band of 3 subdiagonals. |
| Smoothing, rolling minimum and maximum | `maximin.wgsl`, in segments of frames. The kernel config sets the segment length. |
| Coefficients of the B-spline fit, (BᵀB)⁻¹Bᵀy | `block_products` of `spline_coefficients.wgsl` sums the products of y and the 4 functions of the basis that can be nonzero at each frame over each block of 64 frames, and `block_sums` adds the blocks of each function into Bᵀy. `band_solve_traces` of `spline_solve.wgsl` solves with the factor. Then one step of iterative refinement: `subtract_trend.wgsl` replaces y with y − Bc, `block_products` and `block_sums` compute Bᵀ(y − Bc), and `band_solve_corrections` solves and adds the correction. masknmf multiplies y by the solve matrix (BᵀB)⁻¹Bᵀ instead. |
| Subtraction of the trend | `subtract_trend.wgsl`. For traces in rows, `subtract_trend_rows.wgsl` if `subtractTrendTracesPerInvocation` of the kernel config is 4. |

With the motion correction, the movie of the compression holds int16 values. Then `maximin.wgsl` and
`subtract_trend.wgsl` read them plus the `offset` of `MotionCorrection` (`int16Values` and `offset` of `encode`).
`subtract_trend.wgsl` writes the detrended values rounded to int16.

The detrender reads the kernel config when it is created. `encodeMaximin(encoder, traces, nTraces, { tiledWidth })`
encodes the envelopes alone, for the tuner. `_setRightSides` gives the kernels of the right-hand sides, Bᵀy and
Bᵀ(y − Bc), which `OutOfCoreSplineDetrender` (`out_of_core/detrender.js`) replaces with those of
`out_of_core/spline_products.wgsl`, as `_set_right_sides` of the Python version.

## `CompressionBuffers`: `compression.js`

`new CompressionBuffers(compression)` uploads the compression result to the GPU:

| Field | Content |
|---|---|
| `fovShape`, `nFrames`, `nFramesPadded`, `rank` | The shape. `nFramesPadded` is the smallest multiple of 4 that is at least `nFrames`. |
| `cellSize`, `nCells` | The cells: squares of 16 x 16 pixels (`CELL_SIZE`) from the top left pixel, `nCells` = `[ceil(height / 16), ceil(width / 16)]`. The last row and column of cells extend past the field of view. |
| `spatialCompressed` | U as one dense tile per cell: `{ cellColPtr, cellCols, tiles }`. The columns of a cell are the columns of all blocks that touch it. A tile column is 0 outside its block and outside the field of view. |
| `spatialCompressedLocalProjector` | The local projector in the same tiles. |
| `maxCellCols` | The largest number of columns of U in a cell. A cell at the edge of the field of view can touch more blocks than a cell inside it, up to 9 blocks of 32 x 32 pixels. |
| `maxBlockCells` | The largest number of cells that a block touches. |
| `nPixelsPadded` | `height * width` rounded up to a multiple of 4: the length of the rows of pixels that `gemm_nt.wgsl` reads as vec4s, in the ring model. The values past the pixels are 0. |
| `temporalCompressed` | V `[rank, nFramesPadded]`. |
| `meanImage`, `noiseVarianceImage` | The mean image and the noise image. `noiseVarianceImage` is masknmf's name for the noise std image. |

The Python version's cells have the side of the gcd of the block starts, the block sizes and the field of view, so that
every cell lies in the same blocks. Its kernels need a side that is a multiple of 4, which many fields of view do not
give. The browser version's cells have 16 x 16 pixels on any field of view. Its kernels of the cells are browser-only
copies of the Python kernels, the `*_bounds.wgsl` kernels, also those of the out-of-core demixing in
`../../kernels/out_of_core/`: the same sums, the pixels outside the field of view skipped, and 2D grids of cells.
`cell_gram_bounds.wgsl` and `standard_image_bitmasks_bounds.wgsl` stage the columns of a cell
in parts that fit the workgroup memory, for the cells at the edge. On a field of view whose Python cells have 16 x 16
pixels, such as the raw test movie, the cells and the results are those of the Python version, bit for bit. On other
fields of view, the sums over the pixels of a cell differ, and the results differ by rounding.

## `DemixingFrames`: `demix/frames.js`

| Member | Description |
|---|---|
| `new DemixingFrames(compressionBuffers)` | Creates the textures. Without signals, the AC frame is 0. |
| `pmd`, `ac`, `residual` | `r32float` textures `[height, width]` with `STORAGE_BINDING`, `TEXTURE_BINDING` and `COPY_SRC` usage. |
| `t` | The frame. A new value computes the three frames of `t` on the GPU. |
| `setSignals(signals)` | Uses the buffers of `signals` (`SignalBuffers` or `null`) and computes frame `t` again. Call it after each change of the signals. |
| `async computeVminVmax(nSamples = 10)` | The minimum and maximum of `nSamples` PMD frames spread over the movie. It sets `t` to 0 at its end. |
| `async computeMaxImages(onProgress = null)` | The max projections, the largest value of each pixel over all frames, `Float32Array`s `[height * width]`. Without signals, of the PMD frames: `{ pmd }`. With signals, of the AC, residual and fluctuating background frames: `{ ac, residual, background }`. The entry points `pmd_frames_max` and `demixing_frames_max` of `demixing_frames_bounds.wgsl` compute the values with the operations of `demixing_frames_bounds` in the same order, so the maxima are those of the frames of the viewer, bit for bit. A dispatch computes 64 frames (`FRAMES_PER_DISPATCH`) in groups, 16 frames of the PMD or 8 of the others for each read of U, and keeps the largest values in registers until its end. Before each dispatch of `demixing_frames_max`, `ring_frames` computes the ring term of its frames on each column of U, as `ring_frame.wgsl` computes it. The dispatches go in submissions of at most 16, `onProgress(frames, nFrames)` after each. |
| `async getFrame()` | The PMD frame, a readback. |

The frames have the units of the compression, with no rescaling: `demixing_frames.wgsl` computes U V[:, t],
`a c[t]`, and U V[:, t] - U q0 q1[:, t] - `a c[t]` - `b`.

## `MotionCorrectedFrames`: `motion_correct/frames.js`

Frame t of a raw movie with masknmf's motion correction, for the UI. It repeats `MotionCorrectedFrames` of
`../../python/w_fastophys/motion_correct/_viz.py`.

| Member | Description |
|---|---|
| `new MotionCorrectedFrames(movie, motionCorrection)` | Creates a `MotionCorrection` of the raw movie with the result of `motionCorrect` or `loadMotionCorrection`, and the texture. |
| `frame` | A `r32float` texture `[height, width]` with `STORAGE_BINDING`, `TEXTURE_BINDING` and `COPY_SRC` usage. |
| `t` | The frame in the texture. |
| `async computeFrame(t)` | Reads raw frame t, corrects it with `MotionCorrection.correctFrames` into a buffer, and copies the buffer into `frame` with `frame_texture.wgsl`. |
| `async computeVminVmax(nSamples = 10)` | The minimum and maximum of `nSamples` motion corrected frames spread over the movie. It computes frame 0 at its end. |
| `async getFrame()` | The motion corrected frame, a readback. |

The values are masknmf's motion corrected values in float32, not rounded to int16. Do not call `computeFrame` again
before the last call ends: the calls share the buffers of the `MotionCorrection`.

## `RollingFrames`: `motion_correct/frames.js`

The rolling mean of the tab of the motion correction: the mean of the frames t - (w - 1) / 2 to t + (w - 1) / 2 of a
raw movie and of its motion corrected frames, clipped to the frames of the movie, for an odd window w. The Python
version has no such class.

| Member | Description |
|---|---|
| `new RollingFrames(movie, motionCorrection, window)` | The caches of `window` slots: the raw frames as float32 values, `window` x height x width, and with `motionCorrection` (the result of `motionCorrect` or `loadMotionCorrection`) the motion corrected frames, `window` x height x `getTiledWidth(width)`, with a `MotionCorrection`. Without `motionCorrection`, the raw frames only. |
| `window`, `motionCorrection` | The values of the constructor. |
| `async show(t, rawTexture, correctedTexture)` | The means of the window of frame t into the two `r32float` textures, which need `STORAGE_BINDING`. |
| `destroy()` | Frees the caches and the `MotionCorrection`. |

Frame f has the slot f mod `window`, so the frames of a window always have different slots, and a window that moves
by one frame changes one slot. `show` reads the frames of the window that no slot holds, in runs of consecutive frames
(`readRowsPerFrame`). Each frame goes into its slot as float32 values, and `MotionCorrection.correctRawFrame` corrects
it from the same values into one corrected frame, which a copy puts into its slot. Then `frame_mean_texture` of
`frame_texture.wgsl` writes the mean of the slots of the window into each texture, one invocation per pixel, with the
slots in a storage buffer.

A check against references on small_movie.tif, on the Radeon 780M, with a window of 5 frames (scratch
`rolling_probe.mjs`): the means at frame 1000, at frame 1001 after a move of one frame, and at frames 0 and 1999 with
clipped windows of 3 frames differ from the mean of the frames of `getFrame` and of `MotionCorrectedFrames` by at most
0.0013, for values up to 12,000, with rigid and with piecewise rigid shifts.

## `RegionTraces`: `region_traces.js`

The traces of a region of the field of view for the compression tab of the UI: the mean over the pixels of the region
in each frame, before and after the compression. A region is the indices of its pixels, sorted. The Python version has
no such class. `new RegionTraces(compression, compressionBuffers)` takes the compression result and its
`CompressionBuffers`.

| Member | Description |
|---|---|
| `getCompressedTrace(pixels)` | The trace of the compressed movie in the units of the movie: `{ buffer, getValue }`. `buffer` holds one value per frame on the GPU until the next call; `getValue(t)` gives the value at frame t from V on the CPU. |
| `async getMovieTrace(movie, motionCorrection, pixels, onProgress)` | The trace of the movie that the compression read, a `Float32Array`. `onProgress(nDone, nFrames)` runs after each read. |
| `writeScaledTraces(traces, signals, scales, out, row)` | For the signal plots: row `row + i` of `out` is row `signals[i]` of `traces` (the traces of the signals, `temporalDemixed`) times `scales[i]`. |
| `writeCompressedMeans(regions, out, row)` | For the signal plots: row `row + i` of `out` is the mean of U V without rescaling over `regions[i]`, masknmf's `compression_array_roi_averages`. |

All three traces of the GPU come from `weighted_rows`, one dispatch per trace, each with its terms (a row of the matrix
and its weight), its first term and the first value of its trace in a uniform row. `writeScaledTraces` gives each trace
one term, a row of `temporalDemixed`. `writeCompressedMeans` gives each trace the weights of the columns of U with
entries in its region: the mean of U over the region, without the noise std image, the mean image and the trend.

The compressed movie in the units of the movie is masknmf's `CompressionArray` with `rescale` and its trend: U V times
the noise std image, plus the mean image, plus the spatial trend basis times the temporal trend basis. Its mean over
the set $\mathcal{P}$ of the n pixels of a region at frame t is

```math
\frac{1}{n} \sum_{i \in \mathcal{P}} \Big( \sigma_i \sum_{j=1}^{r} U_{ij} V_{jt} + \mu_i + \sum_m S_{im} \Theta_{mt} \Big)
= \sum_{j=1}^{r} w_j V_{jt} + \bar\mu + \sum_m \bar S_m \Theta_{mt}, \qquad w_j = \frac{1}{n} \sum_{i \in \mathcal{P}} \sigma_i U_{ij}
```

with $\sigma$ the noise std image, $\mu$ the mean image, $S$ the spatial trend basis, $\Theta$ the temporal trend basis,
r the rank, and $\bar\mu$, $\bar S_m$ the means over $\mathcal{P}$. `getCompressedTrace` computes the weights $w_j$ of
the columns of U with entries in $\mathcal{P}$, $\bar\mu$ and $\bar S_m$ on the CPU. `weighted_rows` of
`region_traces.wgsl` computes the sum over j for each frame, one invocation per frame, plus the mean and the trend of
each frame from the CPU.

`getMovieTrace` reads the rows `[firstRow, lastRow)` of the region, from its first to its last row:

- Without `motionCorrection`: the rows of the file (`readRowsPerFrame`), in reads of at most 64 MiB as float32 values,
  and the mean of each frame on the CPU. These are the values that the compression read: a float32 movie, or a raw
  movie as it is.
- With `motionCorrection`, for a raw movie: a `MotionCorrection` corrects the rows of the region (`correctRows`) from
  the rows of the raw frames that they need, as `correct` corrects a row group of the compression. `region_means` of
  `region_traces.wgsl` takes the mean of each frame of each chunk, one invocation per frame, from the int16 values plus
  `offset`, summed as i32 in blocks of at most 32,768 pixels. One readback at the end gives the trace.

A check against references on small_movie.tif, on the Radeon 780M and the RTX A1000 (scratch `region_probe.mjs`):

| Trace | Reference | Largest difference |
|---|---|---|
| Before the compression, from the file | The mean of the frames of `getFrame` | 5e-5 |
| Before the compression, piecewise rigid shifts | The mean of the whole frames of `correctFrames`, rounded to int16 | 1e-4 |
| Before the compression, rigid shifts, a band of all rows | As above | 0 |
| Before the compression, rigid shifts, smaller bands | As above | 5 for one pixel, 0.06 for 96 pixels in 8 rows, 1.2 for 40 pixels in 40 rows near the edge; values near 1,000 |
| After the compression, the GPU trace | `getValue` | 2e-7 relative |
| After the compression, `getValue` | The formula above in float64 from the COO entries of U | 6e-5 |

The rigid values of a band come from masknmf's window of the band, see `MotionCorrection`. So a region of a few rows
differs from the whole motion corrected frames that the image shows, as masknmf's registration array differs for the
same rows.

## `Demixer`: `demixer.js`

`await Demixer.create(compressionBuffers, compression, { frameBatchSize = 5000, windowFrames = null })` creates the
demixer. It computes the parts of the correlation images that depend on the compression only, with one readback.
`frameBatchSize` is masknmf's `frame_batch_size`: the largest number of signals in a group of the HALS updates.
`main.js` uses 300. `windowFrames` are the frames of a window of the local correlation images, at most the frames of
the movie (`windowFrames` of the demixer, `getWindowFrames` of `demix/windows.js`). With `null`, a movie of more than
20,000 frames (`WINDOW_THRESHOLD_FRAMES`) gets windows of 10,000 frames (`WINDOW_FRAMES`), and a shorter movie the
image of all its frames: windows cost 1.5 to 2 times that image, and help only for neurons that are active in a small
part of a long movie. `main.js` gives the value "correlation window frames" of the card of the initialization, `null`
with its switch off. The Python version has the same rule (`get_window_frames`). A movie with more frames gets the
local correlation image of windows that overlap by half, the last one at the end of the movie, as the Python version:
the largest value of each pixel over the images of the windows (`WindowedCorrelationImage`), each window with its V
gathered from V of the movie (`gather_columns.wgsl`) and its own robust noise. So the frames of a window must fit in a
workgroup of `trace_statistics_workgroup.wgsl` (`LocalCorrelationImage.getMaxFrames`: 32 frames per invocation),
not the frames of the movie. `destroy()` frees the buffers of the windows and of the image.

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
| `onProgress` | `null` | Writes the progress into the card | `onProgress(what, done, total)`. For the local correlation image: `what` is "local correlation image, window i of n" (`getWindowReport` in `windows.js`), and `done` of `total` windows are done. The call comes at the start of each window and once the GPU has run each band of its image (`LocalCorrelationImage.compute` with `onBand`, through `queue.onSubmittedWorkDone`), so the reports add no wait. The report of a band that comes after the image is read does nothing. Then `what` is "pure superpixels", once the peaks are found, without `done` and `total`. The `OutOfCoreDemixer` also calls it at the start of each chunk of the read of V after the peaks, with `done` of `total` frames read. An exception of `onProgress` stops the initialization, except in the report of a band: there the next report stops it. |

### `demix(signals, options)`

An async generator: one pass of masknmf's demixing loop from `signals`. It yields the index of each iteration, from 0
to `maxiter - 1`, after the iteration. Each iteration does these steps:

1. If the ring model runs, it updates the ring term.
2. A spatial HALS update. Then the demixer deletes the signals whose footprint sums to 0.
3. A temporal HALS update. Then the demixer deletes the signals whose trace sums to 0. In the last iteration, the update
   is unconstrained, as in masknmf, and the demixer deletes the signals whose trace is 0 in every frame.
4. Every `updateFrequency` iterations, a support update: the merge test and the merges, the residual correlation
   images, the deletion test, and the mask expansion.

After the last iteration, the generator despeckles the footprints. It updates the ring term and the traces once more
and deletes the signals with a trace of 0. With `reassignBackground` and a ring term, it then moves the part of the
background that belongs to the signals into their traces, unconstrained, and out of the ring term
(`reassignBackgroundToSignal` and `applyReassignmentBackgroundTerm` of `FluctuatingBaseline`). Then it computes the
outputs of the pass: the residual correlation images, the background correlation images and the global residual
correlation image. The generator then ends without a value.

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
| `reassignBackground` | `false` | `true` | Move background into the traces after the last iteration. |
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
| `async getResults()` | masknmf's `DemixingResults` of the last pass of `demix`, read back from the GPU: `getDemixingResults` of `results.js`. An error before the end of a pass. |
| `Demixer.getMemoryBytes(compression, downsamplingFactor, { windowFrames, nDemixings })` | An estimate of the GPU memory of `nDemixings` demixings of a compression in the GPU memory, from its shape, rank and U on the CPU: V and U and its local projector in tiles once, and for each demixing the buffers of the local correlation image of a window, the three buffers of the Gram matrices of the cells of `CorrelationImages`, the work buffers of the ring model for its largest rank, and the buffers of the signals for a signal per 200 pixels, at least 1,000, as the estimate of `OutOfCoreDemixer`. |
| `await Demixer.fitsGpuMemory(compression, bytes, windowFrames)` | Whether the steps after the compression run in the GPU memory with an estimate of `bytes`: V `[rank, nFrames]` in one storage binding, a window of the local correlation images (`getWindowFrames` with `windowFrames`, `null` by default) within `LocalCorrelationImage.getMaxFrames`, and `bytes` within 80% of the GPU memory that the device can allocate less 512 MiB (`measureDeviceMemory`). `main.js` runs these steps out of core when it gives `false`. The Python version has no such check. |

`CompressionFilters.getMemoryBytes(compression)` estimates the GPU memory of the filters of a compression in the GPU
memory besides it, `{ during, after }`: during the filters, V of each filtered compression, and V and the new V of the
spatial highpass in rows; after them, V of the two filtered compressions, as `destroy` frees the other buffers.

On the crops of the tests of the port, on the RTX A1000 with 6 GiB, the estimate of the demixing of the two-photon
crop was 2.59 GB (with the Gram matrices counted six times), and the largest `memory.used` of nvidia-smi during the
demixing in the GPU memory 2,449 MiB. For the one-photon crop, the estimate of the filters and the two demixings was
larger than the GPU memory, and the demixing in the GPU memory, forced, ran out of GPU memory at its second demixing.

`results.js` repeats `demix/_results.py`:

| Function | Result |
|---|---|
| `async getDemixingResults(compressionResults, signals, correlation, localCorrelation)` | The arguments of masknmf's `DemixingResults` constructor by their names, as `get_demixing_results` gives them: a tensor as `{ values, shape }`, a sparse tensor as `{ rows, cols, values, shape }` with its entries sorted by row, then column. Without a ring term, the factorized ring term is zeros of rank 1. Without a detrender of the compression, there is no trend basis. |
| `async writeDemixingResults(results, deconvolution, write)` | masknmf's HDF5 file of the results, as the `export` of masknmf's `DemixingResults` writes it, part by part through `await write(bytes)` (`writeHdf5`): each tensor with the attribute `layout` "strided", each sparse tensor as a group with the attribute `layout` "sparse_coo" and its `indices` (int64), `values` and `size`. With `deconvolution`, the results of `Deconvolver.getResults`, also the group `Deconvolution` with `c`, `s`, `b`, `g`, `sn` and `lam`, each with the attribute `layout` "strided". masknmf's `from_hdf5` reads it. |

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
| `async getFactorizedRingTerm()` | Readback of the ring term: `[q0 [rank, ring_rank], q1 [ring_rank, n_frames]]`, or `null` without a ring term. |
| `indexSelect(indices)` | New `SignalBuffers` of the signals at the sorted `indices`, with the same baseline and ring term. |

The main index structures:

| Structure | Content |
|---|---|
| `aPtr`, `aPixels` | The entries of signal `s` are `aPtr[s]` to `aPtr[s + 1] - 1`. `aPixels[e]` is the pixel of entry `e`, row-major. `aValues[e]` is its value. |
| `pixelPtr`, `pixelEntries`, `pixelSignals` | The view by pixel: the entries at pixel `p` are `pixelEntries[pixelPtr[p]]` to `pixelEntries[pixelPtr[p + 1] - 1]`, of the signals at the same places of `pixelSignals`. |
| `neighborPtr`, `neighbors` | The overlap graph: the signals whose supports share a pixel with signal `i`. |
| `groupPtr`, `groupSignals` | The groups of signals that a HALS update updates together. |

`computeSignalStructures` in `hals.js` lists all structures.

## `Deconvolver`: `deconvolution.js`

The deconvolution repeats `deconvolve` of oasis 0.3.2 with its defaults, for the trace y of each signal of the last
pass (`temporalDemixed`). It gives the spikes s >= 0 and the calcium c of an AR(1) process, c[t] = g c[t - 1] + s[t],
or of an AR(2) process, c[t] = g0 c[t - 1] + g1 c[t - 2] + s[t], and the baseline b >= 0. The Python version has no
deconvolution. AR(1) runs on the GPU in float32 with these steps of oasis, so that |y - b - c|^2 = sn^2 n_frames with
the smallest sum of s:

| Value | oasis | Kernels |
|---|---|---|
| sn, the noise | `GetSn`: the power spectral density of scipy's `welch`, its mean over the frequencies above 0.25 and below 0.5 of the frame rate | `trace_noise.wgsl` |
| g | `estimate_time_constant` for p = 1: the least squares fit to 11 lags of the autocovariance, times 0.98. A g above 1 becomes 0.95, a g below 0 becomes 0.15, each plus a normal deviate of standard deviation 0.01 without a seed, as in oasis: the results of such a trace change from run to run. With a decay time: g = exp(-1 / (decay time x frame rate)) (`tau_to_ar1`). | `trace_decay.wgsl` |
| b, c, s, lam | `constrained_oasisAR1` with `optimize_b`, `b_nonneg` and `max_iter` 5: b starts at the 15th percentile of y (`nanpercentile`, a radix select), then at most 5 updates of b and of the Lagrange multiplier lam | `oasis_ar1.wgsl` |

| Member | Description |
|---|---|
| `nSignals` | The number of signals. |
| `async deconvolve(traces, { order, decayTime, riseTime, frameRate, onProgress })` | The deconvolution of `traces` `[nSignals, nFramesPadded]`, a storage buffer, with an AR process of `order` 1 or 2: with g of `decayTime` in s at `frameRate`, for order 2 with `riseTime` too (oasis's `tau_d` and `tau_r`), or with g of each trace estimated for a `decayTime` of `null`. `onProgress(done, total)` after each wait for the GPU, or for a batch of AR(2). An exception of `onProgress` stops the deconvolution. |
| `calcium`, `spikes` | The buffers of c and s `[nSignals, nFramesPadded]`, 0 at the padded frames. |
| `parameters` | `{ b, g, sn, lam }` after `deconvolve`, `Float32Array`s of `nSignals` values, g of `2 * nSignals` values for AR(2), g0 and g1 of each signal. |
| `async getResults()` | Readback for the HDF5 file: `{ c, s, b, g, sn, lam }`, each `{ values, shape }`: c and s `[n_frames, n_signals]`, g `[n_signals]` or `[n_signals, 2]` for AR(2), b, sn and lam `[n_signals]`. |
| `destroy()` | Frees the GPU buffers at once. |

The signals run in groups whose pools fit 256 MiB (`MAX_POOL_BYTES`), 16 bytes per frame of each signal: for example
512 signals of 32,768 frames. One invocation per signal merges its pools, frame by frame, on a stack in a storage
buffer. The merges run in chunks of frames or pools, one chunk per submission, sized by `getSubmissionUnits`. The
state of each signal stays in a buffer between the chunks, so the chunks do not change the results. After the sums of
each update, a readback of the states gives the most pools of the signals whose updates go on, and stops the updates
when none goes on.

The deconvolution ran on traces of `temporalDemixed` of the kernel tests (`../../docs/pipeline.md`, Section 10):
208 and 97 traces of 1,000 frames of the 2p and 1p crops, the 2p traces with a positive baseline added, 326 traces of
11,796 frames, and 8 copies of 133 traces of 23,711 frames (two groups). The results were compared with oasis's
`deconvolve` in float64, with the g of the GPU for a trace whose g oasis draws at random:

| Value | RTX A1000 vs oasis (float64), at most | oasis's float32 version (`constrained_oasisAR1_f32`) vs float64, at most |
|---|---|---|
| sn, g | 1.7e-7, 3.3e-7 of the value | |
| b | 3.8e-5 of the value | 8.4e-6 |
| lam | 2.2e-4 of the value | 1.9e-4 |
| c | 4.7e-6 of the largest value of the trace | 3.3e-6 |
| s | 4.0e-5 of the largest value of the trace | 3.1e-5 |

Both put the spikes on the same share of the frames: 5.5% for the 2p crop, 8.5% for the 1p crop. The Radeon 780M
differed from the RTX A1000 by 6.4e-7 of the largest value of c at most. Merges in chunks of 97
frames or pools, and the sizes of the submissions in Safari, gave the results of one chunk, bit for bit. On the
RTX A1000, the deconvolution took 0.04 s for 208 traces of 1,000 frames and 0.46 s for 1,064 traces of 23,711 frames.

### AR(2)

With AR(2), `deconvolve` runs oasis's `constrained_onnlsAR2` with `max_iter` 1, so the updates of its loop do not run:

1. sn by `GetSn`, and g by `estimate_time_constant` for p = 2 or by `tau_to_ar2`. The estimate fits 2 coefficients to
   13 lags of the autocovariance by least squares, takes the real parts of the roots of z^2 - g0 z - g1, replaces a
   root above 1 by 0.95 and one below 0 by 0.15, each plus a normal deviate of standard deviation 0.01, and multiplies
   the roots by 0.98.
2. `constrained_oasisAR1` on the trace decimated by 5 frames, then `oasisAR1` on the trace with its lam.
3. The mask: the frames from 2 before to 1 after each spike of step 2 above a tenth of the largest.
4. `onnls`: Lawson and Hanson's NNLS of the masked frames in windows of max(200, -5 / log(d)) frames, at most the
   trace, each 100 frames after the one before, then one update of b and lam.

Its NNLS needs float64. A port in float32 differed from oasis by 15% of the largest spike of the median trace of the 1p
crop, and by 91% at most, and the float32 estimate of g by up to 11%. WGSL has no float64. So the Rust crate `oasis/`
repeats oasis's code in float64, compiled to WebAssembly (`vendor/oasis.wasm`, `build_oasis.mjs`), and
`oasis_worker.js` runs it in Web Workers: up to 8 workers, in batches of 16 traces, on the traces read back in parts of
at most 64 MiB. The calcium and the spikes of each batch go into their buffers on the GPU. JavaScript draws the 2
deviates of each trace with `Math.random`, and the module takes them as arguments, so that `oasis_test.mjs` gives it
numpy's draws.

The module keeps oasis's order of operations: numpy's pairwise sums for `np.sum` and `np.mean`, Python's slices in the
last window of `onnls`, and the partial pivoting of LAPACK for the inverses of `_nnls`. oasis raises an error for traces
of 51 to 99 frames, and the module returns the same error. On the traces of the AR(1) tests, also with given times
(0.5 s and 0.05 s) and on crops of 20 to 201 frames, it differed from oasis by 5.9e-8 of the largest value of c and s
of a trace at most, the rounding of its float32 outputs, with the same spike frames and the errors for the same traces.
g differed by 1.8e-9, sn by 5.1e-16, b by 1.8e-12 and lam by 4.2e-11 of their values at most. On 133 traces of 23,711
frames, oasis took 8.6 s, the module in Node 4.0 s on one core, and the page in Firefox 0.75 s with 8 workers.

## The GPU helpers: `gpu.js`

| Helper | Use |
|---|---|
| `setDevice(device)`, `getDevice()` | The device of all computations. |
| `preloadShaders(filenames)` | Fetches WGSL files of `../../kernels/` once. After that, `loadShader` is synchronous, as in Python. |
| `loadShader(filename, { entryPoint, reductions, random, fft })` | A `ComputeShader` of a WGSL file, or of the file that `shaders` of the kernel config gives for it. The options add the helpers of `reductions.wgsl` and `random.wgsl` before the kernel, and the FFTs of `fft.wgsl` after it. The entry point keeps the name of `filename`. |
| `ComputeShader` | `setResource`, `setUniform`, `setConstant`, `encode`, `encodeInPass`. It creates the pipeline again only when a constant changes, and the bind group only when a resource changes. |
| `setConstantsAndResources(shader, constants, resources)` | Sets the override constants and the bindings of a shader in one call. |
| `createBuffer(typedArray)`, `createEmptyBuffer(nbytes)` | Storage buffers that can also be copied from and to. `createBuffer` writes the data in pieces of at most `MAX_WRITE_BYTES` (16 MiB), each submitted at once, see "WebGPU constraints". |
| `createTexture(descriptor)`, `createUploadBuffer(nbytes)` | A texture. A `MAP_WRITE` buffer for uploads, with `mappedAtCreation`. |
| `destroyComputations()` | Destroys the buffers and textures of `createBuffer`, `createEmptyBuffer`, `createTexture` and `createUploadBuffer`, and the uniform buffers of `ComputeShader`. The UI calls it when a drop clears the movie. Firefox frees the GPU memory of a buffer without references only when it collects the buffer. The helpers keep a `WeakRef` of each buffer and texture, so they keep none alive. three.js creates its own buffers and textures, which `destroyComputations` does not destroy. |
| `setMemoryLimit(bytes)`, `getMemoryLimit()`, `getComputationBytes()` | The GPU memory limit of the user, in bytes, or `null`, and the bytes of the buffers of these helpers that are not destroyed: the helpers wrap `destroy` of each buffer. With a limit, `measureDeviceMemory` of `compressor.js` gives the limit less these bytes, at most the bytes that it measures for, and allocates nothing. Textures do not count. The Python version has no limit. |
| `writeBuffer(buffer, typedArray, offset)` | Writes the data into an existing buffer in pieces of at most `MAX_WRITE_BYTES`, each submitted at once, as `createBuffer` does. |
| `UploadPool` | `await write(buffer, data, offset)` uploads `data`, a typed array or a list of typed arrays whose bytes follow each other, through a pool of `MAP_WRITE` buffers of 8 MiB, at most `uploadBytes` of the kernel config and at most the `maxBytes` of `new UploadPool(maxBytes)`. The motion correction uploads its raw frames with it. `MotionCorrection` gives 128 MiB, which the compression counts in its GPU memory: on the RTX A1000, `MAP_WRITE` buffers take GPU memory. `RigidMotionCorrector` gives 512 MiB, see "`RigidMotionCorrector`". The compression has its own pool in `_writeTiledMovie`. |
| `getFittingConstant(filename, constants, name, values)` | The first of `values` for the override constant `name` whose workgroup memory, with the other `constants`, fits the device. |
| `checkBufferSize(buffer, nbytes)` | The buffer if it has at least `nbytes`. Otherwise a new buffer: of `nbytes` for a first buffer, of 1.5 times `nbytes` after that, at most the binding size. |
| `readBuffer(buffer, ArrayType, length, { poll, offset })` | A readback. |
| `readBuffers(reads, { poll })` | Several readbacks through one buffer. |
| `pollUntil(promise)` | Waits for `promise` and submits an empty command buffer every 0.2 ms meanwhile. |
| `submitCommands(commandBuffers, measure)`, `waitForQueue({ poll })` | `submitCommands` submits at once and keeps the submission in flight until it completes; with `measure`, `[kind, units]`, it records the time per unit of work from its submit to its completion. `waitForQueue` waits until at most `MAX_SUBMISSIONS_IN_FLIGHT` are in flight: 2 in Safari, no limit in the other browsers, see "WebGPU constraints". |
| `getSubmissionUnits(kind, maxUnits, minUnits)` | The units of work (traces, blocks, frames) of the next submission of a kind. In Safari, as many as take `SUBMISSION_BUDGET_MS` (1 s) from submit to completion at the measured time per unit, an eighth of `maxUnits` before a measurement. In the other browsers, `maxUnits`. Only for work whose results do not depend on the split. |
| `GPUComputation` | The base class of the computations: shaders, GEMMs and buffers by name, `destroy()`. `_submit(encoder, measure)` submits with `submitCommands`. `_submitAndWait(encoder, measure)` also returns a promise to await while more than 2 submissions are in flight in Safari, or null, so that a loop that need not wait does not yield. In the other browsers it returns null. |
| `GEMM`, `Gram` | `out = a b^T` and `out = x x^T` with `gemm_nt.wgsl` and `gram.wgsl`, or its variant `gram_loop.wgsl` that the tuner chooses. |
| `dispatchGrid(n)` | A 2D grid for more than 65,535 workgroups. |

Each computation module exports the list of its WGSL files:

| List | Module | Content |
|---|---|---|
| `COMPRESSOR_SHADERS` | `compressor.js` | The kernels of the compression. |
| `DETRENDER_SHADERS` | `detrender.js` | `maximin.wgsl`, `subtract_trend.wgsl`, `subtract_trend_rows.wgsl`, `spline_coefficients.wgsl`, `spline_solve.wgsl` |
| `DEMIXING_FRAMES_SHADERS` | `demix/frames.js` | `demixing_frames.wgsl`, `ring_frame.wgsl` |
| `MOTION_CORRECTED_FRAMES_SHADERS` | `motion_correct/frames.js` | `frame_texture.wgsl` and `MOTION_CORRECTION_SHADERS` |
| `DEMIXER_SHADERS` | `demixer.js` | The kernels of `background.js`, `correlation.js`, `hals.js`, `local_correlation.js`, `merge.js`, `linalg.js`, and some more. |
| `TUNING_SHADERS` | `tuning.js` | The kernels that the tuner times, and `count_differences.wgsl`, `hardware_probes.wgsl` and `normal.wgsl`. |
| `MOTION_CORRECTION_SHADERS` | `motion_correction.js` | The kernels of `RigidMotionCorrector` and `PiecewiseRigidMotionCorrector`, and `fft.wgsl`. |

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
| Firefox has no subgroups. | The local correlation image uses `trace_statistics_workgroup.wgsl` or its variant, and out of core `out_of_core/trace_statistics_workgroup.wgsl`, whose prefix sums of the counts of its histograms go through a scan in workgroup memory. The Python version uses `trace_statistics.wgsl` and `out_of_core/trace_statistics.wgsl` with subgroups. |
| Firefox gave storage bindings of 1 GiB on the development machine. | The compression splits each row group into parts of one binding each. |
| A pipeline can exceed the workgroup memory of the device. | `ComputeShader` checks the workgroup memory of each pipeline and throws an error above the limit of the device. |
| Many GPUs give 32 KiB of workgroup memory. | `gemm_nt.wgsl`, `block_svd.wgsl` and `neighbor_correlations.wgsl` choose with `getFittingConstant` how much they stage in workgroup memory at once (`tile_k`, `pair_batch`, `chunk4`). The results are the same. The other kernels need at most 32 KiB. |
| Chrome gives a kernel at most 16 storage buffers (`maxStorageBuffersPerShaderStage`), Firefox 64. On an Apple M4 with macOS 26, Chrome 158 gave 10, Firefox 159 gave 9, and WebKit 27.2, the engine of Safari, gave 44. | No kernel binds more than 16. `spatial_hals.wgsl`, `temporal_hals_projection.wgsl`, `residual_pixels.wgsl` and `residual_image_values.wgsl` have two entry points each for this: the first one writes values that the second one reads. The results are the same. On macOS, only Safari runs the demixing: in Chrome and Firefox, the pipelines of the HALS updates and of the residual are invalid. |
| A write to a component of a vector may write all of the vector (WGSL 8.5.1.3). Apple GPUs do so for a dynamic component index, `v[i] = x`, in workgroup and storage memory: when invocations wrote different components of the same vec4 at once, all but one write was lost. On an Apple M4, this made the Q of `block_qr.wgsl` and the Gram matrices of `cell_gram_bounds.wgsl` wrong, and with them the compression, the normalizers of the correlation images, the deletion test and the mask expansion. | Each vector in memory is written whole by one invocation. `cell_gram.wgsl` and `cell_gram_bounds.wgsl` load blocks of 4 rows and 4 columns and write them as 4 vec4s, one per column. `block_qr.wgsl` keeps its sums as scalars. The results are the same, bit for bit, on GPUs where no write was lost. |
| On an Apple M4, `gram.wgsl` gave wrong sums with naga, Tint and WebKit's compiler alike, and `gemm_nt.wgsl` gave the right ones. With the 32 steps of a chunk as a loop, the sums were right. | `gram_loop.wgsl` is `gram.wgsl` with the steps of a chunk as a loop, the same FMAs in the same order. The tuner chooses it where the bits of `gram.wgsl` differ from those of the GEMM, as on the M4, where its bits were equal and it was 1.4 to 2.2 times faster than the GEMM in Chrome. Without a tuning, `gramMaxInvocations` is 0, the GEMM only, see "The parameters". |
| Chrome's WGSL compiler (Tint) is stricter than Firefox's (naga). It rejects an f32 literal beyond the largest f32, which naga rounds to it, and a barrier after a test of a workgroup value that a plain load read. | The kernels write the largest f32 exactly, 3.4028234663852886e38, and `jacobi_eigh.wgsl` reads the values that its barriers depend on with `workgroupUniformLoad`. |
| Chrome shares the images of a WebGPU canvas between its compositor and the WebGPU device only on one GPU. With two GPUs, the device of the other GPU is lost at the first image: on RADV with "Requested allocation size ... is smaller than the image requires", on NVIDIA with `VK_ERROR_OUT_OF_DEVICE_MEMORY`. | Nothing. Start Chrome so that its compositor uses the GPU of the device, see `../CLAUDE.md`. |
| On some GPUs, Firefox puts `MAP_WRITE` buffers and the staging memory of writes into a small memory heap: 96 MiB on an RTX 3080. When they do not fit, Firefox loses the device. | `createBuffer` writes in pieces of 16 MiB. The compression uploads its movie through at most `uploadBytes` of `MAP_WRITE` buffers, which the tuner measures, see "The tuner". The motion correction uploads its raw frames through an `UploadPool` with the same limit. |
| On the Radeon 780M, a dispatch can read old values of a storage buffer that it writes. | No dispatch reads a storage buffer that it also writes. |
| The driver resets the GPU when one submission runs for seconds: amdgpu after about 10 s on the Radeon 780M, Windows after 2 s. Firefox then loses the device or crashes. | The loops that submit much work keep each submission small: at most `getSubmissionTraces()` traces of `SplineDetrender.encode`, at 23,711 frames about 13 ms on an RTX A1000 and 18 ms on a Radeon 780M in the Python version, in the local correlation image and the stages of the compression, at most 16 decomposed or simulated blocks of the compression, and at most the frames of a chunk of the motion correction. The local correlation image submits each band on its own. In Safari, the submissions are sized by measured time, about 1 s from submit to completion at most (`getSubmissionUnits`, `SUBMISSION_BUDGET_MS`, `nextSubmissionTraces`). The results are the same, since the traces, blocks and frames are independent. |
| Safari 27.2 loses the device when a submission waits about 3 s from its submit to its completion, also when the GPU time of each submission is short (measured on an Apple M4: 8 submissions of 0.5 s at once lost the device at 3.05 s; with at most 2 in flight, 12 ran). Chrome and Firefox do not. The local correlation image, which submitted all its bands at once, and the compression lost the device. | Backpressure, in Safari only (`navigator.vendor`): those loops wait after each submission until at most `MAX_SUBMISSIONS_IN_FLIGHT` (2) are in flight (`_submitAndWait`, `waitForQueue`), so the GPU runs one while the next waits, and no submission waits behind more than one. With the submissions of the row above, of about 1 s at most from submit to completion, the longest wait measured in Safari's engine on an Apple M4, over the motion correction, the compression, the initialization and a pass of the raw test movie, was 1.1 s. In Firefox, which sees the completion of a submission only when it polls the device, the waits and the sizing made the compression of the 2p test crop 15% slower on an RTX 3080, so the other browsers neither wait nor size by time. |
| WebKit 27.2 zeroes each workgroup variable at the start of each workgroup with a loop over its bytes (`__wgslZeroWorkgroupVar`, in the strings of its `WebGPU.framework`). On an Apple M4 its time depends on the byte size: for two arrays of n floats in 49,152 workgroups, n = 1,801 took 88 ms and 1,832 took 11 ms, 3,767 took 449 ms and 3,768 took 37 ms; multiples of 32 bytes were the fastest, other multiples of 16 bytes took about twice as long, other sizes 4 to 12 times. | The two arrays of `maximin.wgsl` have a multiple of 8 floats (`CAPACITY_MULTIPLE`, `SplineDetrender._getSegments`): before, some segment lengths made it up to 7 times as slow (164 ms instead of 29 ms), and the jumps differed between the tuner's grid points and a movie. The workgroup variables of the kernels of the local correlation images and of the detrender of the out-of-core demixing (`out_of_core/*_bounds.wgsl`, `out_of_core/trace_statistics_workgroup.wgsl`, `out_of_core/spline_products.wgsl`) have multiples of 32 bytes too. The workgroup variables of the other kernels are not checked. |
| A submission too small to fill the GPU takes more time per unit of work. With a budget of 100 ms, the decompositions of the compression had one block per submission on an Apple M4, since one block took 0.14 to 0.22 s from submit to completion: `block_sketch`, before its splits of 1,024 frames, ran in 2 workgroups on its 10 GPU cores, and the compression of the raw test movie took 84 s instead of 31 s. | `SUBMISSION_BUDGET_MS` is 1 s: far below the 3 s of Safari and the 2 s of Windows, and above the time of the batches of 16 blocks, which fill the M4 (batches of 32 were not faster). |
| naga 29 panics when a function uses an override constant that the module declares after the function. | `loadShader` puts `fft.wgsl` after the kernel whose `line`, `twiddles` and `max_length` it uses. |
| The NVIDIA compiler simplifies some float expressions, for example `(h + a) - (h + b)` to `a - b`. The result then has a different rounding. | `subpixel_shifts.wgsl` reads the points of its grids from workgroup memory, so that the compiler cannot combine them. |
| The NVIDIA driver computed the remainder `%` of a negative i32 as the remainder of the u32 with the same bits, for example `(-1) % 54` as 21. The result is correct only when the divisor divides 2^32. | `subpixel_shifts.wgsl` takes remainders of non-negative values only. |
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
| `gramMaxInvocations` | 0: the GEMM only, since `gram.wgsl` gave wrong sums on an Apple M4. `null` is the device limit, which the tuner tries | The workgroup sizes of the kernel of the Gram matrices, `gram.wgsl` or `gram_loop.wgsl` (see `shaders`), for 128, 192, 256, 320 and 352 rows | `Gram.supports` |
| `blockSketchPrefetch` | `true`: `block_sketch` loads its two pixels in the next 16 frames while it multiplies the current 16 | `true`, `false` | `Compressor._encodeBlockProducts` |
| `blockProjectionPrefetch` | `true`: `block_projection` loads the next row of the block in its two frames while it multiplies the current row | `true`, `false` | `Compressor._encodeBlockProducts` |
| `ringTile` | `[64, 16]`, a single wave of an AMD GPU | `[64, 16]`, `[64, 8]`, `[64, 4]`, `[64, 2]`, `[32, 8]`, `[32, 4]`, `[32, 2]`, `[32, 1]`, `[128, 2]`: the columns and rows of a tile of the ring kernel of the background | `FluctuatingBaseline`, `ringWgsl` |
| `motionCorrection` | `{}`: the values of `MOTION_CORRECTION_DEFAULTS` | The workgroup sizes and the chunk of the motion correction kernels for each FFT length, see "The parameters of the motion correction" | The motion correction, when it encodes its kernels (`getMotionCorrectionValue`) |
| `shaders` | `{}` | `cell_spmm_t_unrolled_bounds.wgsl` for `cell_spmm_t_bounds.wgsl`, `trace_statistics_workgroup_unrolled.wgsl` for `trace_statistics_workgroup.wgsl`, `gram_loop.wgsl` for `gram.wgsl` where the bits of `gram.wgsl` differ from those of the GEMM | `loadShader` |

The tuner measures the segment length of `maximin.wgsl` on a grid: traces in tiles, as the compression has them, with
windows of 40 s, and traces in rows, as the demixing has them, with windows of 20 s. Each layout has the windows of
10, 20 and 40 Hz, for 12,000 and 30,000 frames. `getSegmentFrames(tiled, window, nFrames, maxFrames)` gives the
length for a movie: the tuned length of the nearest window, then of the nearest number of frames, by ratio. Then it
takes the length of equal segments that is nearest to the tuned length.

The objects read the config when they are created, and the motion correction when it encodes its kernels.
`setKernelConfig(config)` sets the config for the objects that are created after it. `getKernelConfig()` returns it.
Until the first `setKernelConfig`, it is the default config.

### The parameters of the motion correction

| Parameter | Default | Candidates | Kernels | FFT length |
|---|---|---|---|---|
| `realFftRowsWorkgroup` | 128 | 64, 128, 256 | `real_fft_rows.wgsl` | The width of the windows |
| `fftColumnsWorkgroup` | 256 | 64, 128, 256, 512 | `fft_columns` and `ifft_columns` of `fft_columns.wgsl` | The height of the windows |
| `subpixelSumsWorkgroup` | 64 | 64, 128, 256 | `subpixel_sums` of `subpixel_shifts.wgsl` | The height of the windows |
| `subpixelChunk` | 64 | 32, 64, and 128 if the workgroup memory holds it | `subpixel_sums` and `subpixel_step` of `subpixel_shifts.wgsl` | The height of the windows |
| `shiftRowsWorkgroup` | 256 | 128, 256, 512 | `shift_rows`, `shift_rows_forward` and `shift_rows_inverse` of `apply_rigid_shifts.wgsl` | The columns of the rigid window |
| `patchPeaksWorkgroup` | 64 | 32, 64, 128 | `patch_peaks` of `patch_shifts.wgsl` | The width of the patches |

A window is a frame padded to `nextFastLen` lengths, or a patch. The tuner measures the parameters for FFT lengths of
64, 128, 256, 512, 1,024 and 2,048 pixels, and `patchPeaksWorkgroup` for patches of 64, 128 and 256 pixels. For each
length, it runs the code of the motion correction on generated raw frames of about 4 million pixels in all:

- the shift estimation of a batch of `RigidMotionCorrector`, on frames of this length per side;
- `MotionCorrection` of all rows, on frames whose rigid window has this length per side;
- the patch shifts of `PiecewiseRigidMotionCorrector`, on patches of this length.

Each candidate changes one parameter. 3 rounds time each candidate once, so that a change of the GPU clocks affects all
of them, and the median of its times is the time of a candidate. The bit check compares the spectra, the peaks and the
shifts of the estimation, the int16 rows of `MotionCorrection`, and the shifts and the peaks of the patches.
`getMotionCorrectionValue(parameter, length)` gives the value of the tuned length nearest to the FFT length of a kernel,
by ratio. These kernels give the same values for each workgroup size and chunk: each FFT does the same butterflies,
`patch_peaks` keeps the smaller position of equal maxima, and each invocation of `subpixel_shifts.wgsl` sums its values
in a fixed order.

With the tuned values, the results stayed equal, bit for bit, in both versions on the three GPUs. On the raw test movie,
the piecewise rigid shifts took 15% less time on the Radeon 780M and 18% less on the RTX A1000, and their template 5 to
6% less. The rigid motion correction and the compression took the same time. On 1,000 frames of 2,048 x 2,048 pixels,
the template and the shifts took 9% less time with rigid shifts and 11% less with piecewise rigid shifts on the Radeon
780M, and 2.5% and 9% less on the RTX A1000. The RTX 3080 took the same time in all these cases. The first tuning of an
adapter compiles about 190 pipelines for these parameters. With empty shader caches, this took 8.8 s on the Radeon
780M and 10.6 s on the RTX A1000.

### The storage

| Function | Use |
|---|---|
| `getAdapterKey(powerPreference, adapter)` | The key of the config of an adapter: `TUNING_VERSION`, the power preference, the user agent, the information, the limits and the features of the adapter. |
| `loadKernelConfig(key)` | The config in `localStorage`, or the config that this page load saved, or `null`. |
| `saveKernelConfig(key, config)` | Stores the config in `localStorage` as JSON, and in memory for this page load. So a browser that blocks `localStorage` still uses the tuned config until the page is closed. |
| `removeKernelConfig(key)` | Removes the stored config. |

A new version of the browser changes the user agent, and so the key. The page then tunes again. Increase
`TUNING_VERSION` in `kernel_config.js` and `../../python/w_fastophys/core/_kernel_config.py` when a tuned kernel or a
list of candidates changes. The keys then change, and the old configs are not used.

### The tuner

`await tuneKernelConfig(onProgress)` measures the config of the device of `gpu.js` and returns it. It calls
`onProgress(part, nParts, description)` at the start of each part:

| Part | What it measures | Seconds in Firefox, Radeon 780M / RTX A1000 |
|---|---|---|
| `hardware` | The read bandwidth for sizes from 256 KiB to 64 MiB, the L2 size, the bandwidth of the memory, and the workgroups that run at the same time with the largest workgroup memory (`hardware_probes.wgsl`) | 0.3 / 0.3 |
| `maximin` | The segment length for each point of the grid, on a batch of 256 MiB of traces | 13.7 / 6.1 |
| `detrender` | The subtraction of the demixing detrender of a long one-photon movie, 23,711 frames at rank 248, on the traces of one submission | 0.2 / 0.2 |
| `gram` | `gram.wgsl`, `gram_loop.wgsl` and the GEMM for each number of rows, with 12,000 columns. The kernel is the first of `gram.wgsl` and `gram_loop.wgsl` whose bits equal those of the GEMM for all of them | 0.3 / 0.4 |
| `blockProducts` | `block_sketch` with and without the loads of the next 16 frames, and `block_projection` with and without the loads of the next row, on a row of 16 blocks of a movie of random int16 values of 12,000 frames, with 28 columns | 0.2 / 0.2 |
| `ring` | The tiles of the ring kernel, on 32 images of 512 x 512 pixels with a ring of radius 10; the fastest whose output has the bits of the default | 0.3 / 0.2 |
| `shaders` | The variants, on a random compression of 256 x 256 pixels and 6,000 frames | 1.6 / 1.9 |
| `motionCorrection` | The workgroup sizes and the chunk of the motion correction kernels for each FFT length, see "The parameters of the motion correction" | 5.3 / 2.8, and 10.8 / 10.8 with empty shader caches |

For each candidate, the tuner runs the kernels once, so that they compile, then times 3 runs and keeps the median time.
For the segment lengths and for the motion correction, 3 rounds time each candidate once, and the median is its time.
The times are the GPU times of the compute passes, from timestamp queries. A timing whose passes take less than half of
the time from its submit to its readback, less 1 ms, is timed again, 4 times at most: WebKit 27.2 on an Apple M4
sometimes read passes far shorter than they ran (2 to 7 ms for passes of 23 to 164 ms, whose time from submit to
completion stayed that of the pass), and with the shorter of 2 times the tuner chose slow candidates. Without the
feature `timestamp-query`, the times are the times until the queue is done. With 3 timings and their median instead of
the least of 2, and the parts of the ring tile and of `gram_loop.wgsl`, the whole tuning took 22 s instead of 16 s on
the Radeon 780M, 12 s instead of 8.5 s on the RTX A1000 and 6.5 s instead of 4.5 s on the RTX 3080 in Firefox, with the
shader caches of the drivers, and 15 s instead of 13 s in WebKit on an Apple M4.
`count_differences.wgsl` compares the output of each candidate with the output of the default value, on the GPU. The
tuner keeps the fastest candidate whose bits are equal.

The config also holds what the tuner measured: `hardware`, the hardware values, and `measurements`, the seconds of
each part and the times of each candidate, with the candidates whose bits differ. The "tuning" panel shows them.

After the tuning, `main.js` calls `measureUploadBytes(powerPreference)`. It measures how many bytes of `MAP_WRITE`
buffers of 8 MiB a device allocates, in rounds of 64 MiB up to 2 GiB, and stops at the first round with an error or a
lost device. Firefox loses the device when these buffers do not fit, so the measurement uses a device of its own. The
value is `hardware.uploadBytes`: 64 MiB on an RTX 3080, 2 GiB on the Radeon 780M and the RTX A1000. The compression
uploads its movie through at most this memory, less 16 MiB for the writes of `createBuffer`. Without WebGPU in workers,
the value is not measured, and the uploads use 64 MiB (`DEFAULT_UPLOAD_BYTES`).

The measurement runs in a module worker, `upload_bytes_worker.js`, which `measureUploadBytes` terminates after it.
In a page, Firefox keeps the GPU memory of a destroyed device until it collects the objects of the page. On the RTX
3080, 33 MiB of the small `MAP_WRITE` heap stayed after the measurement in the page, with or without a lost device.
`nvidia-smi` showed them in BAR1. The first motion correction after the tuning then started with 47 MiB of BAR1 and
reached 115 MiB, and lost the device in 3 of 6 runs of `ui_test.mjs` with the raw 512 x 512 dataset. After a
terminated worker, BAR1 went back to 1 MiB at once. With the measurement in the worker, BAR1 was 10 MiB after the
tuning, the motion correction started at 15 MiB and reached 83 MiB, and 6 of 6 runs passed. The measured values did
not change. The worker also destroys each of its buffers before its device:
before this, on the RTX 3080, a device requested right after the measurement failed with "OperationError: Not enough
memory left.", and a device requested 0.3 s later did not.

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

The compression with the motion correction ran in both versions on 1,000 frames of the raw test movie. The tests used
rigid and piecewise rigid shifts, storage bindings of 256 MiB, and one or 5 motion correction reads (`deviceMemoryGb`
0.9). U, V and the images were equal, bit for bit, on the Radeon 780M and the RTX A1000. With the detrender, they were
equal when the browser version used the Gaussian weights and the solve matrix of the Python version. With its own, the
ranks and the supports of U were equal. The images differed by 5.2e-6 of their largest value at most, and by 4.5e-7
for the same frames as a float32 movie, because the detrended int16 values are rounded. With rigid shifts, 2 of 3,293
columns of U and V had the other sign. After the sign, U and V differed by 1.1e-3 of the largest value of a column at
most.

`compress` with `motionCorrector` ran against `motionCorrect` and then `compress` with `motionCorrection`, in both
versions, on the Radeon 780M, the RTX A1000 and the RTX 3080. The cases were rigid and piecewise rigid shifts on 2,000
frames, rigid shifts on the first 500 rows of 4,000 frames (whose window grows during the read), and rigid shifts with
several reads. The shifts, U, V and the images were equal, bit for bit, and equal to those of the Python version.

The compression with a pixel weighting ran in both versions on the small raw test movie, as float32 with the three
pixel weightings of `sanity_check_compression.py`, and as a raw movie with a `RigidMotionCorrector`, whose shift mask
weights the pixels. On the Radeon 780M, the RTX A1000 and the RTX 3080, U, the local projector, V, the images and the
shifts were equal, bit for bit.

The cells of 16 x 16 pixels ran on crops of 1,000 frames of the raw test movie, on the Radeon 780M, the RTX A1000 and
the RTX 3080: the compression, the superpixel initialization and a pass of 10 iterations. On 256 x 256 pixels, the
local correlation image, the footprints and the traces were equal, bit for bit, to those of the code before them. On
250 x 243 pixels, whose cells the code before could not make, the local correlation image differed from masknmf's by
6.4e-4 at most, and by 1.2e-5 at most at its last row and column. On 256 x 256 pixels, it differed from masknmf's by
1.0e-3 at most.

The out-of-core compression ran in both versions on a crop of the two-photon test movie, 11,796 frames of 300 x 400
pixels, with the detrender of the two-photon pipeline and chunks of 1,000 frames. Both versions gave rank 7,155 and
8,640 columns of V, with the same kept columns and the same entries of U. The browser version differed from the Python
version on the same GPU by these parts of the largest value, about as much as the Python version on the Radeon 780M
differed from the Python version on the RTX A1000:

| Array | RTX A1000 | Radeon 780M | Python, RTX A1000 against Radeon 780M |
|---|---|---|---|
| U | 1.9e-4 | 1.9e-4 | 2.2e-4 |
| Local projector | 1.7e-4 | 1.8e-4 | 2.0e-4 |
| V, all candidates | 5.0e-5 | 7.1e-5 | 8.8e-5 |

The mean images were equal, the noise images differed by 3.8e-8 and the trend coefficients by 7.7e-7. The file of V in
OPFS, with the columns of the kept components, differed from those of the Python version by 3.1e-5 on the RTX A1000
and by 3.2e-5 on the Radeon 780M.

On a crop of the one-photon test movie, 23,711 frames of 352 x 400 pixels, with the detrender of the one-photon
pipeline (a window of 15 s, knots every 10 s, "line" edges) at 20 Hz, both versions gave rank 8,557 and 10,080 columns
of V, with the same kept columns and the same entries of U:

| Array | RTX A1000 | Radeon 780M | Python, RTX A1000 against Radeon 780M |
|---|---|---|---|
| U | 2.0e-4 | 1.6e-4 | 6.4e-5 |
| Local projector | 1.8e-4 | 1.4e-4 | 5.2e-5 |
| V, all candidates | 1.1e-5 | 7.7e-6 | 7.8e-6 |

The trend coefficients differed by 6.9e-7 and the noise images by 8.7e-8 on both GPUs, where the two GPUs gave equal
values in the Python version. The probable cause is the Gaussian weights of the detrender, of which some differ by 1
float32 step (see "Differences from the Python version"); the test did not use the weights of the Python version.

The bands of rows (`FrameBands`) gave the same results, bit for bit, as the 4 storage buffers of frames before them, on
the two-photon crop on the RTX A1000. With chunks of 3,000 frames, fixed thresholds and bindings of 2 GiB, 1 GiB and
400 MB, the ring buffer of the first read was in 2, 3 and 7 bands, and the frames of the second read in 1, 2 and 4
bands. U, V, the images and the trend coefficients were equal, bit for bit, on the RTX A1000 and on the Radeon 780M.
The compression took 24.7 to 25.3 s on the RTX A1000 and 34.2 s on the Radeon 780M, with each of the 3 bindings.

`OutOfCoreFrames` gave the PMD frames and the max projection of the compression in memory (`toCompression`), bit for
bit, on a crop of 1,000 frames of the two-photon test movie, on both GPUs. The trace of a region from the file differed
from `getCompressedTrace` by 1.3e-7 of its largest value at most.

The filters and the demixing out of core ran against the same steps in the GPU memory, on the same compression, in
Firefox on the RTX A1000 and the Radeon 780M. The steps in the GPU memory gave the same results as before the changes
for the out-of-core steps, bit for bit.

| Step | Data | Differences, by the largest value |
|---|---|---|
| Filters | One-photon crop, rank 8,557 | V without the global signal: 8.4e-7 on both GPUs. V of the highpass: 5.9e-7 on the RTX A1000, 6.3e-7 on the Radeon 780M, its means 3.0e-7 and 2.5e-7. |
| Initialization and a pass of 12 iterations with the ring model, the updates of the supports and the reassignment | Two-photon crop, one window of 11,796 frames, chunks of 3,000 frames | The local correlation image equal, bit for bit, with the same 467 superpixels and 447 pure superpixels. The same signals in each iteration. On the Radeon 780M the same supports, footprints 1.7e-5, traces 4.0e-5. On the RTX A1000 one entry of 8,158 in one support only, of 26% of the largest value of the footprints, and traces 7.5e-3; with the sums of the reads in float64 on the CPU, the same supports there, footprints 1.7e-5 and traces 9.8e-5. |

The demixing in the GPU memory on the RTX A1000 differed from that on the Radeon 780M by 1.3e-3 in the footprints and
6.3e-4 in the traces.

The products with V and with the sums of the reads run on the GPU in float32, where the Python version runs them on
the CPU in float64 (see "Differences from the Python version"). The full pipelines of the UI with them differed from
the same pipelines with float64 products on the CPU about as much as the RTX A1000 differed from the Radeon 780M with
the float64 products:

| Measure | Two-photon crop: float32 against float64, RTX A1000 | Two-photon crop: RTX A1000 against Radeon 780M, float64 | One-photon crop: float32 against float64, RTX A1000 | One-photon crop: RTX A1000 against Radeon 780M, float64 |
|---|---|---|---|---|
| Signals | 163 and 163 | 163 and 163 | 323 and 323 | 323 and 323 |
| Support entries of one result only | 1 of 36,757 | 1 | 9 of 33,374 | 8 |
| Footprints, relative difference (Frobenius) | 3.2e-3 | 3.2e-3 | 1.0e-2 | 1.0e-2 |
| Traces, relative difference | 1.8e-4 | 1.9e-4 | 9.2e-4 | 7.0e-4 |
| Lowest correlation of the traces of a signal | 0.99999 | 0.99999 | 0.99992 | 0.99998 |
| Ring term q0 q1, relative difference | 3.0e-4 | 3.0e-4 | 2.2e-4 | 2.6e-4 |

With the float32 products, the two GPUs gave the same supports on both crops. The sums over the chunks of the reads
on the GPU in float32 (`GpuSums`) changed the results of the UI on the RTX A1000 by: on the two-photon crop no support
entry, 2.5e-6 in the footprints, 1.0e-5 in the traces and 4.5e-5 in the ring term; on the one-photon crop 7 support
entries, 9.4e-3 in the footprints, 6.9e-4 in the traces and a lowest correlation of the traces of a signal of
0.999978, as much as the two GPUs differ there. The changes that keep the arithmetic
(one function for each type of typed array, the loop of `GlobalRemovedV.read` in a function of its own, `pairwiseSum`
without arrays) gave the same results, bit for bit. The out-of-core compression takes its chunk from the free GPU
memory, and its results then change by rounding: set "streaming chunk frames" to compare two runs.

The HDF5 file of `writeDemixingResults` was equal to the file of h5wasm before it, bit for bit in each of its 34
objects. masknmf's `from_hdf5` read the files of both pipelines from the UI, after the out-of-core compression and the
steps after it out of core. V of the out-of-core file, in chunks of 586 frames, was equal to the V of the compression,
bit for bit.

The tests that compared the two versions are not in the repository. To test a change of a computation, run the same
step in the Python version (`../../python/w_fastophys/`) on the same data and compare the arrays. After a change of the
compression, compare the line that `logChecksums` writes to the console with the Python `Compressor`: the rank and the
sums.

The folder `tests/` holds the tests of the UI, see `CLAUDE.md`. `ui_test.mjs` runs the compression, a pass and the
deconvolution, but it does not compare their results with the Python version or with oasis. With a raw movie, it
compares the shifts canvas in three cases. The cases are the run of the motion correction, the drop of the exported
HDF5 file, and the compression without a run of the motion correction.

## Performance

Measured on a Radeon 780M in Firefox, with a movie of 11,796 frames of 512 x 512 pixels, a TIFF file of 12.4 GB:

| Step | Time |
|---|---|
| Compression | 18.7 to 19.5 s in the test container, 13.6 to 14.1 s of it to read the file. The version before masknmf's 4 power iterations of each block, which take 8 more products with the block on the GPU (see `../../docs/pipeline.md`), took 12.8 to 13.5 s in the same runs. |
| From the start of the initialization to "demixed", measured as one step before the cards | 15.0 to 15.7 s: about 4 s for the initialization and the first iteration, and 4 s for the end of the pass |
| 40 iterations | About 7.2 s |
| Local correlation image with the detrender | 2.8 s of GPU time, 4.8 s on an RTX A1000. A pass computes it twice: in the initialization and in the outputs. |
| Projections | On the raw movie below, 2 runs of each step with and without the projections, in Firefox. The mean and the max of the raw and the motion corrected movie added 2.0 s to the motion correction on the Radeon 780M, and 0.2 s on the RTX A1000, whose reads of the file hide them. The max projections took 0.27 s after the compression and 0.77 s after the demixing on the Radeon 780M, and 0.17 to 0.21 s and 0.46 to 0.54 s on the RTX A1000. The version before, 4 frames per dispatch, took 2.7 s and 4.2 s on the Radeon 780M, and 3.9 s and 4.1 s on the RTX A1000. On the first 6,000 frames, its loop over the 4 pixels of an invocation, which read the accumulator variables with the index of the loop, took the PMD max from 0.66 s to 1.87 s on the RTX A1000. The ring term, which each cell computed again for its columns, took 0.34 s of the 1.84 s of the demixing max on the Radeon 780M. With one dispatch per frame, which read all of U for each frame, the max projections took 14.8 s and 18.0 s on the Radeon 780M, and 4.7 s and 6.6 s on the RTX A1000. |
| Motion correction | The raw movie: 11,796 frames of 512 x 512 int16 pixels, a file of 6.2 GB. The template took 7.2 s and the shifts 8.0 s on the Radeon 780M. The RTX A1000 took 4.9 s and 6.4 s, the RTX 3080 5.0 s and 8.4 s. The read of the file takes most of this time: Firefox read it at 1.2 GB/s in the test container. The Python version takes 3.9 s and 4.3 s on the Radeon 780M. A movie of 1,000 frames of 2,048 x 2,048 pixels took 75 s and 12 s on the Radeon 780M. The RTX A1000 took 44 s and 8.4 s, the RTX 3080 31 s and 5.8 s. The piecewise rigid motion correction of the raw movie took 8.6 s and 12.2 s on the Radeon 780M. The RTX A1000 took 6.5 s and 10.3 s. The Python version takes 5.5 s and 11.3 s on the Radeon 780M. For 1,000 frames of 2,048 x 2,048 pixels, the piecewise rigid motion correction took 96 s and 29 s on the Radeon 780M. The RTX A1000 took 67 s and 26 s. |

The out-of-core steps on the crops of the tests of the port, in Firefox, with the values of the cards by default and
the steps after the compression forced out of core (`fitsGpuBinding` false then, `Demixer.fitsGpuMemory` false now),
so that V stays in its file. The
two-photon crop has 11,796 frames of 300 x 400 pixels, the one-photon crop 23,711 frames of 352 x 400 pixels:

| Step | Two-photon crop, RTX A1000 | Two-photon crop, Radeon 780M | One-photon crop, RTX A1000 | One-photon crop, Radeon 780M |
|---|---|---|---|---|
| Compression | 32.3 s | 37.4 to 48.0 s | 67.4 s | 96.0 s |
| Filters | none | none | 13.4 s | 17.3 s |
| Initialization | 6.1 s | 5.7 s | 15.8 s | 16.4 s |
| Filtered demixing | none | none | 22.8 s | 29.8 s |
| Demixing | 11.6 s | 15.3 s | 52.4 s | 73.9 s |
| Deconvolution | 0.3 s | 0.2 s | 0.4 s | 0.3 s |
| Export of the HDF5 file | About 8 s | About 7 s | About 16 s | About 17 s |

In these runs, all chunks of V stayed on the GPU during the demixing (`_getResidentChunks`). Each chunk that does not
stay is read from the file again at each read of V: on the one-photon crop on the RTX A1000, about 29 ms per chunk and
read, 6 s per pass of 40 iterations for each such chunk. Before `destroy` freed the copy of U, the movie of a window and
the correlation images of the out-of-core demixer, the demixer of the filtered demixing held them on the GPU during the
one-photon demixing, which then kept 9 to 12 of its 13 chunks, and took 93 to 104 s on the RTX A1000.

Of the 11.6 s of the two-photon demixing on the RTX A1000, the reads of V took 5.1 s (the reads of V and c of the
temporal updates, `_readTraces`, 3.1 s, those of the SVDs of the ring model 2.2 s), the updates of the supports 1.7 s,
`writeRingRight` 1.3 s, and the copies of c of each chunk from c of all frames in the memory of the page (`_writeC`)
1.1 s. Before the products of the ring model ran
on the GPU, a float64 loop of `writeRingRight` in JavaScript took 32 s of the 56 s of the two-photon demixing, and the
subtraction of the global signal on the CPU 31 s of the 63 s of the one-photon filters. Before the sums of the reads
were added on the GPU, their downloads, the new staging buffer of each readback and their float64 additions took 3.7 s
more of the two-photon demixing, and 15 s more of the one-photon demixing.

On the two-photon crop, a pass of 12 iterations took 13.6 s out of core and 9.8 s in the GPU memory on the RTX A1000,
18.5 s and 12.2 s on the Radeon 780M.

The upload of the frames of the out-of-core compression through an `UploadPool` and the read-ahead of its batches
(`OutOfCoreCompressor`) made the compression faster, with the same results bit for bit at the same chunk and Gram
layout. On the RTX A1000, the two-photon crop with chunks of 3,139 frames took 32.5 to 33.4 s before and 25.5 to
26.0 s after, the one-photon crop with chunks of 2,700 frames 66.6 s and 49.9 s. On the Radeon 780M, the two-photon
crop with chunks of 4,064 frames took 37.6 to 38.4 s before and 30.0 s after in the fast state of the GPU, and 49.6 to
49.7 s and 42.1 to 42.3 s in its slow state. In the slow state, the mean busy percent of the GPU (`gpu_busy_percent` of
amdgpu) went from 64% to 77% in the first read, and from 29% to 38% to 41% in the second read.

Before the splits of `block_sketch` and the sums of `noise_projection` in registers, on an Apple M4 (10 GPU cores) in WebKit 27.2, the engine of Safari 27.2, with the raw test movie and its rigid motion
correction, measured with timestamp queries on each compute pass (scratch `ui_profile.mjs`): the motion correction took
11 to 14 s, the compression 26.8 to 28.4 s, of it 25 s of GPU time: `block_sketch` 9.6 s, `block_projection` 5.2 s,
`shift_rows` and `shift_columns` 3.5 s, `maximin` 2.8 s. `block_sketch` and `block_projection` reach about a tenth of
the M4's float32 peak, and 12% and 19% of its memory bandwidth of 120 GB/s. The initialization took 5.1 s and a pass
17.8 s, mostly the GEMMs `phi`, `left_gram` and `psi` (4.9 s), `trace_statistics_workgroup` (1.9 s), `maximin` (1.4 s)
and `ring` (1.0 s with the tuned tile of 32 x 2; with 64 x 16 it took 4.1 s and the pass 20.7 s). Before the arrays of
`maximin.wgsl` had a multiple of 8 floats (see "WebGPU constraints"), its time changed up to 7 times between nearby
segment lengths, differently for each window and frame count: the compression took 30.4 to 30.8 s (`maximin` 4.7 to 6
s), and with the segment lengths that a tuning chose, `maximin` took 1.4 s, 6.5 s or 10.5 s in the initialization and in
a pass, which then took up to 14.3 s and 29.7 s. Wrong timestamps made the tuner choose some of these lengths, see "The
tuner".

These points keep the UI fast:

- A readback in the UI between two iterations stops the next iteration until the GPU finishes.
- CPU work of more than a few milliseconds between two iterations delays the next iteration. Move it into a worker, as
  `rois_worker.js` does for the contours.
- `render()` draws once. Call it only after a change.

## Differences from the Python version

| Item | Python version | Browser version |
|---|---|---|
| QR and eigendecompositions of the ring model | numpy on the CPU | WGSL on the GPU (`linalg.js`) |
| Statistics of the traces of the local correlation image | `trace_statistics.wgsl`, with subgroups; out of core `out_of_core/trace_statistics.wgsl`, with subgroups | `trace_statistics_workgroup.wgsl`; out of core `out_of_core/trace_statistics_workgroup.wgsl` |
| Least squares of the reassignment | numpy | ml-matrix, one SVD per group of signals |
| Gaussian weights of the detrender | torch, float32 | Computed in float64, then rounded to float32. Some weights differ by 1 float32 step. |
| Export of the results | `get_results`, then the `export` of masknmf's `DemixingResults`, with h5py | `getResults`, then `writeDemixingResults`, streamed as a download (`writeHdf5`, `DownloadWriter`). The file has the same groups, datasets, types and attributes, without the three ROI averages, which masknmf's constructor computes when `from_hdf5` reads the file. V of an out-of-core demixing is a chunked dataset of blocks of frames, as the page writes it from its file. |
| Custom initialization | Yes | None |
| Storage of the kernel config | A YAML file per adapter in `python/configs/tuned/` | `localStorage`, one entry per adapter |
| Kernel of the ring term of HALS | Tuned with subgroups of 64: `gemm_nn.wgsl` or `gemm_nt.wgsl` | `gemm_nt.wgsl` |
| Timestamps of the tuner | Used as they are | A timing whose passes take less than half of the time from its submit to its readback, less 1 ms, is timed again (WebKit 27.2 on an Apple M4 read some passes far shorter than they ran) |
| Phase ramps of the motion correction | torch, complex128 | Computed in float64 in JavaScript, then rounded to float32. They gave the same float32 values. |
| Random selection of the chunks of the template | Python's `random.Random(seed).sample` | `PythonRandom`, which repeats CPython's Mersenne Twister and its `sample`. It gives the same chunks. |
| Export of the motion correction | The `export` of masknmf's `RigidRegistrationArray` or `PiecewiseRigidRegistrationArray`, with h5py | `exportMotionCorrection`, with h5wasm. The files have the same groups, datasets, types and attributes. |
| File of V of the out-of-core compression | A path, which the scripts give (`v_folder`), read with numpy's `memmap` | A file of the origin private file system of the site (`VFile`), which a worker writes and reads. |
| Steps after the out-of-core compression | The filters out of core (`OutOfCoreFilters`), and the demixing in the GPU memory (`get_gpu_compression`) or out of core (`OutOfCoreDemixer`), as the scripts choose. | Each step with its switch "out-of-core": out of core with the switch on or when it does not fit in the GPU memory (`isOutOfCore` of `main.js`, `Demixer.fitsGpuMemory`), else in the GPU memory. The page moves V of the compression that a step reads into a file (`OutOfCoreCompression.fromCompression`) or into the GPU memory (`toCompression`) before the step. |
| Choice of the out-of-core compression | The scripts choose. | Automatic for a movie that the compression in the GPU memory does not hold (`Compressor.fitsGpuMemory`), or with the switch "out-of-core". |
| GPU memory | Measured (`measure_device_memory`). | Measured, or the GPU memory limit of the user less the buffers of the computations (`setMemoryLimit`). |
| Global signal filter out of core | V' = V − P R − means into a file, which the highpass reads. The products with V on the CPU in float64. | V' computed where V is read, no file: on the GPU in float32 for the highpass and the max projections (`OutOfCoreVChunks`), on the CPU in float64 for a frame alone (`GlobalRemovedV`). The products with V on the GPU in float32 for each chunk of frames, added over the chunks in float64. |
| Ring model out of core | The QR of Y, the eigendecomposition of the Gram matrix of Qᵀ M, and the products of the sums of the reads (phi, psi, q1, V q1ᵀ, c q1ᵀ) on the CPU in float64 | On the GPU, as the ring model in the GPU memory computes them, from the sums of the reads in float32. |
| Sums over the chunks of the reads of the out-of-core demixing | The downloaded sums of each chunk added on the CPU in float64 (`add_to_sums`) | For the reads of V and c of the temporal updates (`_readTraces`) and the reads of the ring model, added on the GPU in float32 (`GpuSums`) and downloaded once; for the other reads as the Python version. |
