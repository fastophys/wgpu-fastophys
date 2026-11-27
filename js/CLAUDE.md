# The browser version

This folder holds the browser version of `run_pipeline_2p.py`. It is one web page. The page compresses and demixes a
two-photon calcium imaging movie on the GPU of the user, with WebGPU. It reads the movie from the disk of the user and
sends nothing to a server.

This file gives the terms, the rules and the structure. Two more files give the details:

- `docs/ui.md`: the page, the rendering, the interactions, and how to extend the UI.
- `docs/computation.md`: the compression, the demixing, their API, the GPU helpers, the tests of the port and the
  performance.

Read `docs/ui.md` before you change the UI. Read `docs/computation.md` before you call or change a computation.

## Terms

Each term has one meaning in this file and in `docs/`.

| Term | Meaning |
|---|---|
| movie | The motion corrected recording: `n_frames` frames of `height` x `width` pixels, float32, in a TIFF file, in an HDF5 file or in a zarr folder. `compress` can also make it from a raw movie on the GPU, as int16 values. |
| raw movie | The recording as the microscope saved it: 8-bit or 16-bit integers. It is in a ScanImage BigTIFF file, in a TIFF file whose frames follow each other, in an HDF5 file or in a zarr folder. The motion correction makes the movie from it. |
| template | The reference image of the motion correction. Each frame moves onto it. |
| shift | The displacement of a frame onto the template, in rows and columns, in pixels. |
| patch | One of the overlapping regions of a frame in the piecewise rigid motion correction. Each patch has its own shift. |
| field of view | The `height` x `width` pixels of a frame. |
| compression | masknmf's PMD decomposition of the movie: U `[n_pixels, rank]`, sparse, and V `[rank, n_frames]`, with a mean image and a noise image. |
| PMD frame | Frame t of U V. Its values are in the units of the compression: the movie less its mean and trend, divided by the noise of each pixel. |
| signal | One source that the demixing finds, usually a neuron. masknmf calls it a component. |
| footprint | The spatial part `a` of a signal: values on the pixels of its support. |
| support | The pixels where the footprint of a signal has entries. |
| trace | The temporal part `c` of a signal: one value per frame. |
| static baseline | `b`, one value per pixel. The demixing loop keeps it at 0. |
| ring term | The model of the fluctuating background: U q0 q1. |
| AC frame | Frame t of `a c^T`, the sum of all signals. |
| residual frame | Frame t of U V - U q0 q1 - `a c^T` - `b`. |
| pass | One run of the demixing loop: its iterations, 40 in `main.js`, then despeckle and the outputs. |
| motion correction read | One read of the raw movie by `MotionCorrection.correct` in `compress`. It applies the shifts on the fly to the rows of consecutive row groups: as many row groups as fit in the GPU memory together. The template passes of masknmf's motion correction are another thing. |
| superpixel | A peak of the local correlation image, the seed of a new signal. A pure superpixel is a superpixel that the initialization keeps. |
| readback | A copy of a GPU buffer or texture to the CPU. |
| adapter | WebGPU's object for one GPU. `navigator.gpu.requestAdapter` gives it. |
| kernel config | The parameters of the kernels for one adapter, for example the segment length of `maximin.wgsl`. The tuner measures them at the first visit, see `kernel_config.js` and `tuning.js`. |
| view | The region of the field of view that all images show. Pan and zoom change it. |

## How to run it

1. In `js/`, run `npm install`. It installs three.js, geotiff.js, ml-matrix, h5wasm, zarrita, numcodecs, live-server
   and, for the tests and the bundle of zarrita, Playwright and esbuild.
2. In `js/`, run `npx live-server .. --no-browser --port=8888 --ignore=node_modules,../data`. It serves the root of the
   repository, because the page loads the kernels from `kernels/`.
3. Open `http://localhost:8888/js/` in a browser with WebGPU. The tests of the port used Firefox only. At the
   first visit, the page tunes the kernels of each adapter: about 25 s each in Firefox with empty shader caches, and
   10 to 18 s when the caches hold the compiled kernels. A box at the bottom right shows the progress. "tuning" shows
   the results.
4. Choose the device. The menu has one entry for each adapter that the browser gives. With two GPUs, "low power"
   usually selects the integrated GPU and "high performance" the discrete GPU.
5. Drop a movie or a raw movie onto the page: a TIFF or HDF5 file, or a zarr folder. If the file or folder holds
   several arrays, choose one in the dataset menu. A later drop of another movie clears the page and opens it.
6. Type the frame rate if the file does not give it.
7. For a raw movie, choose "rigid" or "piecewise rigid", and the template passes if masknmf's default does not suit.
   Click "motion correct" to examine the shifts before the compression. Without it, "compress" estimates the shifts.
8. Click "compress", then "demix".

Any static web server can serve the page from the root of the repository, for example `python3 -m http.server`. The
page needs the folders `js/`, `js/node_modules/` and `kernels/` at their places in the repository.

Chrome on Linux needs `--enable-unsafe-webgpu --enable-features=Vulkan`. It draws a WebGPU canvas only with a device on
the GPU of its compositor, and loses the device of another GPU at the first image. On a computer with two GPUs, choose
the device of the compositor's GPU, usually the GPU of the display with Chrome's default ANGLE backend. To use an
NVIDIA GPU that does not drive the display, start Chrome with `__NV_PRIME_RENDER_OFFLOAD=1
__GLX_VENDOR_LIBRARY_NAME=nvidia __VK_LAYER_NV_optimus=NVIDIA_only` in its environment and `--use-angle=vulkan`, so
that the compositor runs on the NVIDIA GPU too.

## How to publish it

Each push to `main` publishes the site: the workflow `../.github/workflows/site-deploy.yml` installs the npm packages
in `js/` (`npm ci --omit=dev`), runs `python js/build_site.py site`, and copies the contents of `site/` with SCP to
`/home/<DOCS_USERNAME>/public_html_fast-ophys/` on the web server. It needs the repository secrets `DOCS_SERVER`,
`DOCS_USERNAME`, `DOCS_PORT`, `DOCS_KEY` and `DOCS_PASS`, as fastplotlib's docs workflow. SCP does not delete files
that a later version no longer has.

To publish by hand:

1. In the root of the repository, run `python js/build_site.py web_upload`.
2. Upload the contents of `web_upload/` to a static web server with HTTPS.

`build_site.py` copies the page of `js/` (`index.html`, `src/` and `vendor/`), the `.wgsl` files of `kernels/`, and
the library files that `index.html` loads, with their license files. It writes an `index.html` that opens `js/` into
every other folder. So no web server shows a list of the files of a folder. The files that the page loads stay public,
because the browser of each visitor must download them.

## Tests

The folder `tests/` holds three tests of the UI. Each test opens the page in Firefox with WebGPU, with Playwright. Each
test writes one line for each check, and exits with code 1 if a check fails.

| Test | What it checks |
|---|---|
| `ui_test.mjs` | The UI on a movie. First it checks the tuning at the first visit: the overlay, a stored config for each adapter, the tuning panel, and no tuning after a reload. Then it drops the movie, compresses it and runs a pass. It checks the steps of the compression, the progress bar, the colorbars, the selection of a signal, and pan and zoom. Then it drops the movie again and checks that the page clears the movie before. With a raw movie, it first checks "motion correct": the motion corrected image, the shifts, and the vectors of piecewise rigid shifts. It also checks the save of the HDF5 file. After the pass, it checks the drop of that file, and "compress" without "motion correct", each in a new Firefox with the stored kernel configs. It also checks that the page shows no errors. |
| `no_webgpu_test.mjs` | The WebGPU notice. Without WebGPU, the notice shows its four guides and a drop shows an error. With WebGPU, the notice is hidden. |
| `site_test.mjs` | The site of `build_site.py`: no `*.md`, `docs/`, `tests/` or npm files, an `index.html` in every folder, and every folder opens the page. It also checks that the site holds the files that the workers of the HDF5 and zarr readers load. |

`helpers.mjs` holds the functions that the tests share: the web server, the Firefox, the page, the drop of a file and
the checks.

To run the tests:

1. In `js/`, run `npm install`, then `npx playwright install firefox`. The second command downloads the Firefox of
   Playwright.
2. In the root of the repository, run `node js/tests/no_webgpu_test.mjs`.
3. Run `node js/tests/site_test.mjs`.
4. Run `MOVIE=movie.tif FRAME_RATE=20 node js/tests/ui_test.mjs`, and once more with `WORKGROUP_KIB=32`. This
   test compresses and demixes the movie. The comment at the top of `ui_test.mjs` gives all its variables.
5. Run `ui_test.mjs` with a raw movie as `MOVIE`, once with `MOTION_CORRECTION=rigid` and once with
   `MOTION_CORRECTION="piecewise rigid"`.
6. Run `ui_test.mjs` with an HDF5 file and a zarr folder as `MOVIE`. For a file or folder with several arrays, `DATASET`
   gives the path of the array.

The tests use `python3` for the web server and for `build_site.py`. They use a headed Firefox, because a headless
Firefox reports WebGPU as blocked. On Linux without an X server, start each test with
`xvfb-run -a -s "-screen 0 1920x1080x24"`. `ui_test.mjs` limits the storage bindings and the buffers of the device to
1 GiB, as Firefox gave them on the development machine, and the storage buffers of a kernel to 16, as Chrome gives
them. `ui_test.mjs` does not compare the results with the Python version.

## Requirements and limits

| Item | Requirement |
|---|---|
| Browser | WebGPU. A browser without WebGPU shows a notice with guides to turn it on (`index.html`). |
| Address | HTTPS or `localhost`. Browsers give WebGPU only to secure pages. |
| Browser storage | `localStorage` holds the kernel configs. Without it, the page tunes the kernels at each visit. |
| Reloads | Firefox frees the GPU memory of a page only when it collects the objects of the page, some time after a reload. On a GPU with a small MAP_WRITE heap, such as the RTX 3080 (about 96 MiB), fast reloads can lose the device. On the RTX 3080, it occurred after five pages that only opened a movie, or after two pages with "motion correct". A wait of one minute between reloads prevents it. A drop of a new movie needs no reload: it frees the GPU memory of the movie before at once. |
| Workgroup memory | At least 32 KiB, which many GPUs give. `jacobi_eigh.wgsl` needs 32,768 bytes. |
| Storage buffers of a kernel | At least 16 (`maxStorageBuffersPerShaderStage`). Chrome gives 16, Firefox 64. |
| Movie file | TIFF, little-endian, uncompressed, one float32 sample per pixel, the frames one after another (`TiffMovie` in `tiff.js`). ImageJ writes the IFD of the first page only into a file of more than 4 GiB. `TiffMovie` reads such files. |
| Raw movie file | A TIFF file as a movie file, but with 8-bit or 16-bit integers, little-endian or big-endian. Or a ScanImage BigTIFF file: little-endian, uncompressed, 8-bit or 16-bit integers, one plane and one scan field. The pages must have a constant stride (`ScanImageTiff` in `scanimage_tiff.js`). The UI reads the first saved channel. |
| HDF5 file | A dataset of 3 dimensions, `[frames, height, width]` (`Hdf5Movie` in `array_movie.js`). Its values are uint8, int8, uint16, int16 or float32. Contiguous, or chunked with the filters that h5wasm has, such as gzip. |
| Zarr folder | An array of zarr v2 or v3, also sharded, with the shape and the values of an HDF5 dataset (`ZarrMovie` in `array_movie.js`). Its codecs are those of numcodecs: blosc, zstd, gzip and lz4. Drop the folder of the array, or of a group with it. |
| Reads of HDF5 and zarr | Speeds on the Radeon 780M in Firefox, for reads of 300 whole frames of the raw test movie. A contiguous HDF5 dataset: 1.75 GiB/s. With gzip: 0.66 GiB/s. Zarr v2 with blosc: 0.51 GiB/s. Zarr v3 with zstd: 0.69 GiB/s. A read of some rows decompresses whole chunks, so bands of rows of chunked arrays are slow. |
| Frames of the motion correction | Sides of at most 2,048 pixels after the padding, with 32 KiB of workgroup memory. The kernels pad a side with a prime factor above 7 to masknmf's `next_fast_len` (`nextFastLen` in `motion_correction.js`). |
| GPU memory of the motion correction | 3 buffers of at most 512 MiB for the parts of a batch (`MAX_PART_BYTES` in `motion_correction.js`), and at most 512 MiB of uploads of the raw frames. The correction of the parts of a chunk adds buffers of at most 128 MiB (`MAX_CORRECTION_BYTES`). |
| Patches of the piecewise rigid motion correction | Sizes whose prime factors are 2, 3, 5 and 7: `getPatchStarts` in `motion_correction.js` rounds masknmf's sizes up to `nextFastLen`. At most 65,535 patches in a frame (`maxComputeWorkgroupsPerDimension`). |
| Number of frames | In the description of the first page of a TIFF file: tifffile's `{"shape": [n_frames, height, width]}` or ImageJ's `images=`, with one channel. In a ScanImage file, the pages. In an HDF5 or zarr array, its first dimension. |
| Frame rate | ImageJ's `finterval` in the description, ScanImage's metadata, or typed in by the user. HDF5 and zarr give none. |
| Field of view | At least 10 pixels in each dimension (`checkFovSize` in `compressor.js`). |
| GPU memory of the compression | Two row groups of one row of blocks and the buffers of one stage. A row of blocks of all frames has 32 x `width` x `n_frames` x 4 bytes. With the motion correction: one row group of one row of blocks in int16 values (32 x `width` x `n_frames` x 2 bytes), the buffers of one stage, and 640 MiB for the motion correction and its uploads (`CORRECTION_BYTES` in `compressor.js`). `compress` stops with an error if they do not fit. With `motionCorrector` and one motion correction read, the read also holds the buffers of the shift estimation if they fit (`getEstimationBytes` in `motion_correction.js`): about 0.7 GiB for rigid shifts and 2.1 GiB for piecewise rigid shifts of 512 x 512 frames. Else `compress` estimates the shifts first. |
| Storage bindings of the compression | A row of blocks of all frames must fit in 8 bindings (`MAX_MOVIE_PARTS` in `compressor.js`). |
| Frames of the demixing | At most 32,768 (`LocalCorrelationImage` in `local_correlation.js`). |
| Columns of U per cell | At most 192 (`CorrelationImages` in `correlation.js`). |

## Files

All JavaScript files of `src/` are ES modules. Each module of the computations repeats one or more modules of the Python
package in `../python/w_uphoria/`. The table gives their paths in that folder.

| File | Role | Python counterpart |
|---|---|---|
| `index.html` | The page: top bar, WebGPU notice, drop zone, image canvas, shifts canvas, trace canvas, slider. It loads the libraries. | UI of `run_pipeline_2p.py` |
| `src/main.js` | The UI: device, rendering, layout, interactions, and the calls of the motion correction, the compression and the demixing. | UI of `run_pipeline_2p.py`, masknmf's `MotionCorrectionVis` |
| `src/ui/colorbar.js` | The colorbar of the contrast limits of one image. | fastplotlib's `ImguiColorbar` |
| `src/ui/rois.js` | The contours and centers of the signals, and the signal at a pixel. | masknmf's `compute_contours`, `component_at_pixel` |
| `src/ui/rois_worker.js` | Runs the contours and centers of `rois.js` in a Web Worker. | none |
| `src/ui/tuning_panel.js` | The tuning panel: the stored kernel config of each adapter. | none |
| `src/ui/plasma.js` | The plasma colormap, 256 RGBA colors. | matplotlib's plasma |
| `src/io/tiff.js` | Opens a TIFF file of a movie or a raw movie from a `File`, and reads frames and rows of frames. | tifffile |
| `src/io/tiff_rows_worker.js` | Reads rows of frames for the compression in a Web Worker. | none |
| `src/io/scanimage_tiff.js` | Opens a ScanImage BigTIFF file of a raw movie from a `File`, and reads its frames. | `io/_scanimage_tiff.py` |
| `src/io/array_movie.js` | Opens an array of an HDF5 file or of a zarr folder as a movie, and reads it with a pool of Web Workers. | h5py, zarr |
| `src/io/hdf5_worker.js` | Reads an HDF5 file with h5wasm in a Web Worker, for `array_movie.js`. | none |
| `src/io/zarr_worker.js` | Reads a zarr folder with zarrita in a Web Worker, for `array_movie.js`. | none |
| `vendor/` | `zarrita.js`: zarrita, @zarrita/storage and numcodecs in one ES module, which `build_vendor.mjs` makes, with their licenses. | none |
| `src/motion_correct/motion_correction.js` | The template and the shifts of the rigid and the piecewise rigid motion correction of a raw movie, and its motion corrected frames for the compression. | `motion_correct/_correctors.py`, `motion_correct/_correction.py` |
| `src/motion_correct/frames.js` | The motion corrected frames of a raw movie, as a texture. | `motion_correct/_viz.py` |
| `src/compress/compressor.js` | The compression. | `compress/_compressor.py` |
| `src/core/detrender.js` | masknmf's spline detrender. | `core/_detrend.py` |
| `src/compress/compression.js` | The compression on the GPU for the demixing and the frames: U in tiles, V, the images. | `compress/_buffers.py` |
| `src/demix/frames.js` | The PMD, AC and residual frames, as textures. | `demix/_viz.py` |
| `src/demix/demixer.js` | The superpixel initialization and the demixing pass. | `demix/_demixer.py` |
| `src/demix/hals.js` | The buffers of the signals, their index structures, and the HALS updates. | `demix/_buffers.py`, `demix/_hals.py` |
| `src/demix/correlation.js` | The correlation images, the merge test, the deletion test, the mask expansion. | `demix/_correlation.py` |
| `src/demix/local_correlation.js` | The local correlation image. | `demix/_local_correlation.py` |
| `src/demix/background.js` | The ring model of the background. | `demix/_background.py` |
| `src/core/linalg.js` | The QR and the eigendecomposition on the GPU. | `core/_linalg.py` |
| `src/demix/merge.js` | The merge of signals. | `demix/_merge.py` |
| `src/demix/superpixels.js` | The pure superpixels. | `demix/_superpixels.py` |
| `src/core/arrays.js` | numpy's integer, sorting and statistics functions on typed arrays. | numpy |
| `src/core/kernel_config.js` | The kernel config of the device, its key and its storage in `localStorage`. | `core/_kernel_config.py` |
| `src/tuning.js` | The tuner: the kernel config of the device, measured on generated data, and the hardware values. | `tuning.py` |
| `src/core/gpu.js` | The device, the buffers, the shaders, the readbacks, GEMM. | `core/_gpu.py`, `core/_shader.py`, `core/_computation.py`, `core/_gemm.py`, `core/_tiles.py` |
| `tests/` | The tests of the UI, see "Tests". | none |

The WGSL kernels are in `../kernels/`, not in this folder. `build_site.py` builds the public site. `npm run vendor`
runs `build_vendor.mjs`, which makes `vendor/zarrita.js` again: run it after an update of zarrita, @zarrita/storage
or numcodecs. A Web Worker does not get the import map of `index.html`, and zarrita imports these packages by their
names, so the workers need this bundle.

## Architecture

The code has three layers:

1. The UI: `index.html`, `src/main.js` and the modules of `src/ui/`.
2. The computations: the motion correctors, `Compressor`, `CompressionBuffers`, `DemixingFrames`,
   `MotionCorrectedFrames`, `Demixer` and the modules that they use.
3. The GPU helpers of `src/core/gpu.js`, which run the WGSL kernels of `../kernels/`.

One WebGPU device runs the computations and draws the images. `main.js` creates the device and gives it to `gpu.js` with
`setDevice`. The three.js renderer uses the same device. So the UI shows the textures that the kernels write, with no
copy (`THREE.ExternalTexture`).

The data moves in this order:

1. At the load of the page, `listAdapters` lists the adapters. `tuneAdapters` tunes the kernels of each adapter that
   has no stored kernel config, on a device of its own, and stores the config. The first drop waits for it, then
   `setKernelConfig` sets the config of the chosen adapter.
2. A drop of a file opens it as a `ScanImageTiff` if it has ScanImage's header, as an `Hdf5Movie` if it is an HDF5
   file, else as a `TiffMovie`. A drop of a folder opens it as a `ZarrMovie`. The UI shows its frames. A movie of
   integers is a raw movie. If a movie is open, `clearMovie` in `main.js` frees all its GPU memory first
   (`destroyComputations` in `gpu.js`).
3. For a raw movie, "motion correct" runs a `RigidMotionCorrector` or a `PiecewiseRigidMotionCorrector`: the template,
   then the shifts. `MotionCorrectedFrames` computes the motion corrected frames from the shifts.
4. "compress" runs `Compressor.compress`, for a raw movie with the shifts or with a motion corrector. The result holds
   U, V and the images on the CPU.
5. `CompressionBuffers` uploads the compression to the GPU. `DemixingFrames` computes the PMD, AC and residual frames
   from it. `Demixer.create` prepares the demixing.
6. "demix" runs `Demixer.initializeSignals`, then the async generator `Demixer.demix`. The generator yields after each
   iteration. The UI updates the frames, the contours and the progress after each yield.
7. After the last iteration, the generator despeckles the footprints and computes the outputs of the pass.

Web Workers keep the main thread free:

- `tiff_rows_worker.js` reads the rows of frames for the compression while the GPU works.
- `rois_worker.js` computes the contours while the next iteration runs.
- `hdf5_worker.js` and `zarr_worker.js` read and decompress the frames of HDF5 files and zarr folders, 4 workers for
  each movie.

## Rules for changes

- Keep the WGSL kernels in `../kernels/`. The Python version runs the same files. A change of a kernel changes both
  versions. Test both.
- Keep each JavaScript module of the computations in the folder of its Python modules: `src/core/`, `src/io/`,
  `src/motion_correct/`, `src/compress/` or `src/demix/`. Use the Python names in camelCase.
- Keep the results equal to those of the Python version. Compare a changed computation with the Python version on the
  same data, see `docs/computation.md`.
- Add each new WGSL file to the `*_SHADERS` list of its module. `preloadShaders` fetches only the files of these
  lists.
- A tuned value must give the same results, bit for bit, as the default value. Add a new variant of a kernel to the
  tuners of both versions (`tuning.js`, `../python/w_uphoria/tuning.py`), with a bit check against the default.
- After a change of a kernel that the tuner times, or of a list of candidates, increase `TUNING_VERSION` in
  `kernel_config.js` and `../python/w_uphoria/core/_kernel_config.py`. The stored configs are then tuned again.
- Avoid readbacks in the UI between two iterations of `demix`. A readback waits for all GPU work that came before it.
- After each yield of `demix`, read `demixer.signals`. If it is a new object, call `frames.setSignals` with it and
  compute its contours again, as `showSignals` in `main.js` does.
- In a kernel, do not read a storage buffer that the same dispatch writes. On the Radeon 780M, other workgroups can
  read old values.
- Test with storage bindings of 1 GiB. Firefox gave 1 GiB on the development machine, and the compression adapts its
  layout to this size.
- Test with 32 KiB of workgroup memory: `WORKGROUP_KIB=32` in `ui_test.mjs`. A kernel that needs more must stage less
  data at once on such a device, with the same results, as `gemm_nt.wgsl` does with `tile_k` (`getFittingConstant`).
- Bind at most 16 storage buffers in a kernel, the number that Chrome gives. Divide a kernel that needs more into two
  entry points of its file, the first one writing values that the second one reads, as `spatial_hals.wgsl` does.
- Write WGSL that Chrome's compiler accepts. Firefox accepts these two mistakes: an f32 literal above the largest f32
  (write it exactly, 3.4028234663852886e38), and a barrier after a test of a workgroup value from a plain load (read
  it with `workgroupUniformLoad`).
- A kernel that uses the FFTs of `fft.wgsl` declares `line`, `twiddles` and `max_length`. `loadShader` with `fft` puts
  `fft.wgsl` after the kernel, because naga 29 panics on an override that a function uses before its declaration.
- Do not write float arithmetic that a compiler can simplify when its rounding must stay, for example
  `(h + a) - (h + b)`. The NVIDIA compiler changed it to `a - b`. Read such values from workgroup memory, as
  `subpixel_shifts.wgsl` does.
- Do not take the remainder `%` of a negative i32. The NVIDIA driver computed it as the remainder of the u32 with the
  same bits. Make the values non-negative first, as `exp_frequency` of `subpixel_shifts.wgsl` does.
- Create GPU buffers and textures with the helpers of `gpu.js`: `createEmptyBuffer`, `createBuffer`,
  `createUploadBuffer` and `createTexture`. `destroyComputations` destroys only what these helpers created, when a new
  movie opens.
- Write large data with `createBuffer`, not with one `queue.writeBuffer`. On some GPUs, Firefox stages the writes and
  the `MAP_WRITE` buffers in a small memory heap (96 MiB on an RTX 3080) and loses the device when they do not fit.
- Do not use `SharedArrayBuffer`. The site has no cross-origin isolation headers.
- Do not put private files into `src/` or `vendor/`. `build_site.py` publishes `index.html` and all files of `src/` and
  `vendor/`.
- After a change of the UI, run the tests of `tests/`. For a new feature of the UI, add a check to `ui_test.mjs`.
- Format the code as the existing code: 4 spaces, double quotes, semicolons, lines of at most 120 characters.
- Write a comment above each function and class. Say what it computes, and name the masknmf function that it repeats.
- Update this file and `docs/` when a change makes them wrong.
