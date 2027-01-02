# The browser version

This folder holds the browser version of `run_pipeline_2p.py`. It is one web page. The page compresses and demixes a
two-photon calcium imaging movie on the GPU of the user, with WebGPU, and deconvolves the traces of its signals. It
reads the movie from the disk of the user and sends no part of it to a server. The published site sends anonymous
usage counts to Umami Cloud (`src/analytics.js`).

This file gives the terms, the rules and the structure. Three more files give the details:

- `docs/ui.md`: the page, the rendering, the interactions, and how to extend the UI.
- `docs/computation.md`: the compression, the demixing, their API, the GPU helpers, the tests of the port and the
  performance.
- `docs/umami.md`: how to turn on the usage counts of the published site with Umami Cloud.

Read `docs/ui.md` before you change the UI. Read `docs/computation.md` before you call or change a computation.

## Terms

Each term has one meaning in this file and in `docs/`.

| Term | Meaning |
|---|---|
| movie | The motion corrected recording: `n_frames` frames of `height` x `width` pixels, float32, in a TIFF file, in an HDF5 file or in a zarr folder. `compress` can also make it from a raw movie on the GPU, as int16 values. |
| raw movie | The recording as the microscope saved it: 8-bit or 16-bit integers. It is in a ScanImage BigTIFF file, in a TIFF file whose frames follow each other, in an HDF5 file, in a zarr folder or in the AVI files of a Miniscope folder. The motion correction makes the movie from it. |
| template | The reference image of the motion correction. Each frame moves onto it. |
| shift | The displacement of a frame onto the template, in rows and columns, in pixels. |
| patch | One of the overlapping regions of a frame in the piecewise rigid motion correction. Each patch has its own shift. |
| field of view | The `height` x `width` pixels of a frame. |
| spatial crop | A rectangle of the frames of the file of a raw movie that all steps read, which the button "Spatial crop" of the card of the motion correction chooses (`MovieView` in `io/movie_view.js`, `CropSelector` in `ui/crop_selector.js`). |
| temporal subset | The frames start:stop of the file of a raw movie that all steps read, stop excluded, which the button "Temporal subset" of the card of the motion correction chooses (`MovieView`, `SubsetSelector` in `ui/subset_selector.js`). |
| cell | A square of 16 x 16 pixels of the field of view, from its top left pixel. The last row and column of cells extend past the field of view. The kernels of the demixing read U one cell at a time (`CompressionBuffers` in `compression.js`). |
| compression | masknmf's PMD decomposition of the movie: U `[n_pixels, rank]`, sparse, and V `[rank, n_frames]`, with a mean image and a noise image. |
| out-of-core compression | The compression of a movie too large for the GPU memory: two reads of the movie in chunks of frames, with V written to a file (`OutOfCoreCompressor` in `out_of_core/compressor.js`). The page runs it for a movie that the compression in the GPU memory does not hold (`Compressor.fitsGpuMemory`), and always with the switch "out-of-core" of the card of the compression on. |
| out-of-core demixing | The filters and the demixing of an out-of-core compression whose V stays in its file: V read in chunks of frames, the traces of the signals in the memory of the page (`OutOfCoreFilters`, `OutOfCoreDemixer` in `out_of_core/`). Each step after the compression with an out-of-core version (the filters, the initialization, the filtered demixing, the demixing) runs out of core with the switch "out-of-core" of its card on, or when it does not fit in the GPU memory (`isOutOfCore` in `main.js`); V of a compression in the GPU memory then goes into a file first (`OutOfCoreCompression.fromCompression`). |
| GPU memory limit | The field of the top bar, in GiB for each adapter: the computations take it, less their buffers, as the GPU memory, in place of a measurement (`setMemoryLimit` in `gpu.js`). |
| file of V | The float32 values of V of an out-of-core compression, one row for each frame, for its kept components. The page writes it into the origin private file system (OPFS) of the site, in a folder of the page (`VFile` in `out_of_core/v_file.js`). The spatial highpass of an out-of-core compression writes its V into a file of the same kind. |
| PMD frame | Frame t of U V. Its values are in the units of the compression: the movie less its mean and trend, divided by the noise of each pixel. |
| signal | One source that the demixing finds, usually a neuron. masknmf calls it a component. |
| footprint | The spatial part `a` of a signal: values on the pixels of its support. |
| support | The pixels where the footprint of a signal has entries. |
| trace | The temporal part `c` of a signal: one value per frame. |
| static baseline | `b`, one value per pixel. The demixing loop keeps it at 0. |
| ring term | The model of the fluctuating background: U q0 q1. |
| AC frame | Frame t of `a c^T`, the sum of all signals. |
| residual frame | Frame t of U V - U q0 q1 - `a c^T` - `b`. |
| pass | One run of the demixing loop: its iterations, 40 by default, then despeckle and the outputs. |
| step | One of the parts of the pipeline in the UI: the motion correction, the compression, the initialization, the demixing and the deconvolution, and in the one-photon pipeline also the filters and the filtered demixing. |
| deconvolution | oasis's `deconvolve` of the trace of each signal of the last pass: its spikes s and its calcium c of an AR(1) or AR(2) process, with a baseline b (`deconvolution.js`). |
| card | The panel of a step in the UI: the values of its parameters, its status and its run button (`steps.js`). |
| tab | The view of one step in the main area: its images and plots. One tab shows at a time. |
| motion correction read | One read of the raw movie by `MotionCorrection.correct` in `compress`. It applies the shifts on the fly to the rows of consecutive row groups: as many row groups as fit in the GPU memory together. The template passes of masknmf's motion correction are another thing. |
| metrics | The metrics of a motion correction of the NoRMCorre paper, for the raw and the motion corrected reference frames, without the largest shift of a pixel at each edge: the correlation of each frame with the template, the crispness of the mean image and of the correlation image, and the residual optical flow (Farnebäck's flow from the template to the frames averaged over time to a fifth of their number). The metrics switch of the card computes them in the read of the shifts (`metrics.js`, `flow.js`). |
| superpixel | A peak of the local correlation image, the seed of a new signal. A pure superpixel is a superpixel that the initialization keeps. |
| readback | A copy of a GPU buffer or texture to the CPU. |
| adapter | WebGPU's object for one GPU. `navigator.gpu.requestAdapter` gives it. |
| kernel config | The parameters of the kernels for one adapter, for example the segment length of `maximin.wgsl`. The tuner measures them at the first visit, see `kernel_config.js` and `tuning.js`. |
| view | The region of the field of view that all images show. Pan and zoom change it. |

## How to run it

1. In `js/`, run `npm install`. It installs three.js, geotiff.js, ml-matrix, h5wasm, zarrita, numcodecs, live-server
   and, for the tests and the bundle of zarrita, Playwright and esbuild.
2. In `js/`, run `npm run serve` (`serve.mjs`), or `npm run serve -- --port=8889` for another port. It serves the root
   of the repository with live-server, because the page loads the kernels from `kernels/`, and reloads the page at
   each change of a file. Each response has the header `Cache-Control: no-store`, so each visit loads the current
   files: with live-server's own header, `public, max-age=0`, Firefox kept an old `theme.css` with a new `main.js`.
3. Open `http://localhost:8888/js/` in a browser with WebGPU. The tests of the port used Firefox only. At the
   first visit, the page tunes the kernels of each adapter: about 30 s each in Firefox with empty shader caches, and
   7 to 22 s when the caches hold the compiled kernels. A box at the bottom right shows the progress. "tuning" shows
   the results.
4. Choose the device. The menu has one entry for each adapter that the browser gives. With two GPUs, "low power"
   usually selects the integrated GPU and "high performance" the discrete GPU.
5. Drop a movie or a raw movie onto the page: a TIFF or HDF5 file, a zarr folder, or a Miniscope folder of AVI files.
   If the file or folder holds several arrays, choose one in the start dialog. A later drop of another movie clears the
   page and opens it.
6. In the start dialog, type the frame rate if the file does not give it, and choose the first step: the motion
   correction of a raw movie, or the compression.
7. In the card of each step at the left, set the values of its parameters, then click "Run": the motion correction,
   the compression, the initialization, the demixing, then the deconvolution. Without a run of the motion
   correction, the compression of a raw movie that starts with the motion correction estimates the shifts. A raw
   movie that starts with the compression is compressed as it is.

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

The usage counts need the repository variable `UMAMI_WEBSITE_ID`, the ID of a website of Umami Cloud. On a push to
`main`, the workflow gives it to `build_site.py`, which adds the script of Umami to `index.html` (`src/analytics.js`).
The previews of pull requests and the sites of the tests load no script of Umami and count nothing. `docs/umami.md`
gives the steps to turn the counts on and off.

To publish by hand:

1. In the root of the repository, run `python js/build_site.py web_upload`.
2. Upload the contents of `web_upload/` to a static web server with HTTPS.

`build_site.py` copies the page of `js/` (`index.html`, `src/` and `vendor/`), the `.wgsl` files of `kernels/` and
`kernels/out_of_core/`, and the library files that `index.html` loads, with their license files. It writes an `index.html` that opens `js/` into
every other folder. So no web server shows a list of the files of a folder. The files that the page loads stay public,
because the browser of each visitor must download them.

At the top of the site, `build_site.py` writes `LICENSE.txt`, to which the footer of the page links: the
`../NOTICE` of the licenses, with the files of the deconvolution under the GPL-3.0, then the PolyForm Noncommercial
License of `../LICENSE`. `serve.mjs` serves the same text at `/LICENSE.txt`.

There it also writes an `.htaccess` file: on an Apache web server with mod_headers, every
file gets the header `Cache-Control: no-store`. So browsers keep no copy, and each visit loads the current files, also
just after a deploy. The stored choices of `localStorage` stay. Without mod_headers, Apache skips the header, and other
web servers ignore the file: give them the header in their configuration. Apache uses the file only with an
`AllowOverride` that includes `FileInfo` for the folder of the site. With `AllowOverride None` it ignores the file, and
with an `AllowOverride` without `FileInfo` it answers each request with an error 500. A preview of a pull request in
`ver/<branch>/` has its own `.htaccess`, so it shows the effect before a push to `main`.

## Tests

The folder `tests/` holds three tests of the UI, two scripts of the kernel tests (`../docs/pipeline.md`, Section 10) and
the test of the WASM module of the AR(2) deconvolution. Each but the last opens a page in Firefox with WebGPU, with
Playwright. Each test writes one line for each check, and exits with code 1 if a check fails.

| Test | What it checks |
|---|---|
| `ui_test.mjs` | The UI on a movie. First it checks the first visit: the dialog with its warning, the time of the tuning and the choice of the default adapter, the overlay of the tuning, a stored config for each adapter, the tuning panel, and no dialog and no tuning after a reload, whose device menu shows the default adapter. It checks the About and Tutorial buttons above the cards: the About dialog with its links, and the first steps of the tutorial, its Previous button and its end. It checks the error dialog: an exception that the page does not catch shows its stack trace, the copy button copies it, and "Close" closes the dialog. Then it drops the movie, starts it in the start dialog, checks its collapsed section "Usage analytics", checks the playback (the frame rate of the movie, a frame back and forward, play and pause), and checks the cards: their statuses, and a value beyond its limit, which disables the run. With the two-photon pipeline, it aborts a pass, after "Keep running" once, and a compression of the raw movie. Before the compression in the GPU memory, it checks the out-of-core switch with its help text, the out-of-core switch in the first row of the card of each step after the compression with an out-of-core version, the GPU memory limit of the top bar (stored for the adapter, taken in place of the measurement of `measureDeviceMemory`, and removed by an empty field), and the out-of-core compression of a movie that the GPU memory does not hold, with the switch off (`Compressor.fitsGpuMemory` of the page patched): its file of V in OPFS with the size of the kept components, the compressed frames, and the step after it enabled. The compression in the GPU memory then removes the file. It compresses the movie, whose tab stays blank while the compression runs, initializes without signals, then twice with signals, then with the correlation window frames of the card on at half the frames (windows that overlap by half) and off again (the windows by default, the same signals), runs a pass, whose tab shows its frames while it runs, without interactions, and exports the HDF5 file of its results. After the pass it checks the switch of the max projection of the residual, and for a raw movie after the motion correction the switches of the mean and the max projections of the raw and the motion corrected movie, one switch of an image on at a time. It checks the steps of the compression, the region of the compression (a click, Shift+Click and the lasso) with its traces before and after the compression, which stay for a new run of a later step, the error of the initialization without signals, the progress bars of the cards (for the initialization the windows of the local correlation image with a value, then the pure superpixels), a status "out of date", the colorbars, the choice of signals (a double click, Shift+double click, the highlight of a signal and its subplot, the overlay switch and its legend, the compressed switch, and no choice by a click), pan and zoom, and a new run of the pass, which must give the same signals. It deconvolves the signals and checks the card of the deconvolution, the fit and the spikes of a chosen signal in its subplot, the group of the deconvolution in the HDF5 file of the results, a new deconvolution with a given decay time, which keeps the demixing and the chosen signal, and one with AR(2) and its times estimated. Then it drops the movie again and checks that the page clears the movie before and sets the window of the rolling mean back to 1. It checks the events of the usage counts of the page (`src/analytics.js`): the two drops with the kind and the rounded size of the movie, their starts, an end for each click on a run button, and no name of the movie. It checks the tab of each step, the titles of the images, the colormap menu of a colorbar, the sliders of the superpixels and the contour switch. With a raw movie, it first checks the buttons "Spatial crop" and "Temporal subset" of the card of the motion correction: a drag over the full frame in the canvas of the crop and "Set spatial crop", beside "Clear spatial crop", and the spinboxes of the subset give the movie of their pixels and frames, with no run while a selector is on; a drag of the handle of a corner moves that corner; "Clear spatial crop" and all frames give the movie of the file again. Then it runs the motion correction and checks its tab: the movie alone before the run, then the motion corrected image, the template switch, the rolling mean, the shift plots and the vectors. For piecewise rigid shifts, it checks the patch switch, and with at least 2 patches the choice of patches with a click and Shift+Click and the highlight of a patch and its subplot. It also checks the export of the HDF5 file, then a run with the metrics switch: the summary of the metrics in the message of the card, their subplots below the shifts and their group in the exported file. After the pass, it checks the drop of the first file, the compression without a run of the motion correction, and the compression of the raw movie as it is with the traces of a pixel, each in a new Firefox with the stored kernel configs. In one more new Firefox, with the out-of-core switches of the steps after the compression on, it runs the out-of-core compression with V in its file and checks the compressed frames from the file and the traces of a pixel. Then it runs the steps after the compression out of core and checks their statuses, the files of V after the filters of the one-photon pipeline, and the HDF5 file of the export. Then, with the switch of the compression off, a compression in the GPU memory, whose next step runs out of core by its switch, writes its V into the file of V (`OutOfCoreCompression.fromCompression`), from which a pixel has its traces. It also checks the footer, the year of its copyright and its links to the license and the source code, and that the page shows no errors. With `SMALL_MOVIE`, a raw movie too small for the one-photon pipeline from the motion correction but not for the two-photon pipeline, such as `../data/small_movie.tif`, it checks the error dialog and the disabled start of the start dialog for the one-photon pipeline. |
| `no_webgpu_test.mjs` | The notices at the load of the page. Without WebGPU, the WebGPU notice opens with its four guides and the settings of Firefox on Linux, "Close" closes it, and a drop shows an error. Without an adapter, the WebGPU notice opens too. With WebGPU, it stays closed. With the user agent and the vendor of Firefox on a Mac, the Safari notice opens, also without WebGPU or without an adapter, where the WebGPU notice stays closed. The first-visit dialog opens after its close, without the recommendation of Firefox. With those of Safari on a Mac, no notice opens. |
| `site_test.mjs` | The site of `build_site.py`: no `*.md`, `docs/`, `tests/` or npm files, an `index.html` in every folder, `LICENSE.txt` with the `NOTICE` and the `LICENSE` of the repository, the `.htaccess` with the header `Cache-Control: no-store`, and every folder opens the page. It also checks that the site holds the files that the workers of the HDF5 and zarr readers and of the AR(2) deconvolution load, with their license files, the kernels of `kernels/` and `kernels/out_of_core/` and the service worker of the downloads of the HDF5 files of the results, and that only a site built with `UMAMI_WEBSITE_ID` loads the script of Umami. |
| `kernel_test.mjs` | The dispatch of each kernel file of a folder of the kernel tests runs alone with the `ComputeShader` of `gpu.js` (`kernels/replay.js`) and gives the expected outputs of the file within float error, as `test_kernels.py`: integers equal, floats within 1e-4 of the largest magnitude or the tolerance of the reference of the kernel, except at most 0.1% of the values. `KERNELS=data/kernel_tests/kernels/ci/2p [POWER=low-power] node js/tests/kernel_test.mjs`. |
| `kernel_capture.mjs` | Not a test: it records the kernels that only the browser version runs, the `*_bounds` kernels, `region_traces.wgsl`, the rolling mean and the kernels of the deconvolution, in a run of the page on a crop of a test movie, into a kernel file for each kernel (`kernels/gpu_capture.js`). `MOVIE=2p GPU=<gpu> [POWER=low-power] node js/tests/kernel_capture.mjs`. |
| `oasis_test.mjs` | In Node, without a browser: `vendor/oasis.wasm` deconvolves the traces of each file of a folder of `../python/tests/kernels/make_oasis_files.py` with AR(2), its times estimated with oasis's draws and given, and must give the outputs of oasis's `deconvolve` within 1e-6: an error for the same traces, c and s of each trace by its largest magnitude, b, g, sn and lam each by its magnitude. `OASIS=data/kernel_tests/oasis/ci node js/tests/oasis_test.mjs`. |

`helpers.mjs` holds the functions that the tests share: the web server, the Firefox, the page, the drop of a file and
the checks.

To run the tests:

1. In `js/`, run `npm install`, then `npx playwright install firefox`. The second command downloads the Firefox of
   Playwright.
2. In the root of the repository, run `node js/tests/no_webgpu_test.mjs`.
3. Run `node js/tests/site_test.mjs`.
4. Run `MOVIE=movie.tif FRAME_RATE=20 SMALL_MOVIE=data/small_movie.tif node js/tests/ui_test.mjs`, and once more
   with `WORKGROUP_KIB=32`. This test compresses and demixes the movie. The comment at the top of `ui_test.mjs` gives
   all its variables.
5. Run `ui_test.mjs` with a raw movie as `MOVIE`, once with `MOTION_CORRECTION=rigid` and once with
   `MOTION_CORRECTION="piecewise rigid"`.
6. Run `ui_test.mjs` with an HDF5 file and a zarr folder as `MOVIE`. For a file or folder with several arrays, `DATASET`
   gives the path of the array.
7. After a change of `oasis/`, run `npm run oasis` in `js/`, then `OASIS=data/kernel_tests/oasis/ci node
   js/tests/oasis_test.mjs` in the root. `make_oasis_files.py` makes its files with the package oasis-deconv.

The tests use `python3` for the web server and for `build_site.py`. They use a headed Firefox, because a headless
Firefox reports WebGPU as blocked. On Linux without an X server, start each test with
`xvfb-run -a -s "-screen 0 1920x1080x24"`. `ui_test.mjs` limits the storage bindings and the buffers of the device to
1 GiB, as Firefox gave them on the development machine, and the storage buffers of a kernel to 16, as Chrome gives
them. `ui_test.mjs` does not compare the results with the Python version.

## Requirements and limits

| Item | Requirement |
|---|---|
| Browser | WebGPU. In a browser without a WebGPU adapter, the WebGPU notice of `index.html` opens: Firefox is recommended on Linux and Windows, and only Safari runs the page on Mac. In Firefox on Linux, set `dom.webgpu.enabled` and `gfx.webgpu.ignore-blocklist` to `true` in `about:config`. On a Mac, a browser other than Safari opens the Safari notice of `index.html` at each load of the page. |
| Address | HTTPS or `localhost`. Browsers give WebGPU only to secure pages. |
| Browser storage | `localStorage` holds the kernel configs, the default adapter, the GPU memory limit of each adapter, the values of the cards and the colormap of each image. Without it, the page shows the first-visit dialog and tunes the kernels at each visit, and the device menu, the GPU memory limit, the cards and the images show the defaults. The files of V of the out-of-core compression and of its filters go into the origin private file system (OPFS) of the site. Firefox allows 10 GiB for a site, and up to half of the disk once the user allows persistent storage, which the click of the run of a step with its switch "out-of-core" on, and of the filters of an out-of-core compression, asks for (`requestPersistentStorage` in `out_of_core/v_file.js`). Without the switch, the automatic out-of-core compression and the files of V that the page writes for a step ask for it outside the click. A private window has no OPFS, and the out-of-core compression stops with an error there. The files of a page go when a new movie opens or the compression runs again, and at the next visit after a reload, a close or a crash. |
| Out-of-core compression | Blocks with a multiple of 4 columns, and "compute normalizer" on. The ring buffer of the first read holds the chunk and the frames that the detrender needs before and after it, in bands of rows, one storage buffer for each band (`FrameBands` in `out_of_core/bands.js`, `getStreamingLayout` in `out_of_core/compressor.js`). A band of the 32 rows of a block of all its frames must fit in one storage binding, and all frames in the GPU memory. With the detrender of the two-photon pipeline (a window of 40 s), the detrender needs 2,136 frames at 20 Hz and 3,204 frames at 30 Hz. These frames alone take 8.3 GiB at 20 Hz and 12.5 GiB at 30 Hz for frames of 1,024 x 1,024 pixels, and 7.8 GiB and 11.7 GiB for frames of 768 rows of 1,280 pixels. With bindings of 1 GiB, the bands allow chunks of up to 6,056 frames at 20 Hz and 4,988 frames at 30 Hz for rows of 1,024 pixels, and 4,417 and 3,349 frames for rows of 1,280 pixels. With the motion correction, a chunk has at least the frames of a batch of it. The page writes V of all candidate components into a file of OPFS, then keeps the columns of the kept components in place (`VFile.compact`, as `compact_v_file` of the Python version). The page runs the out-of-core compression when the compression in the GPU memory does not fit there (`Compressor.fitsGpuMemory`), or with its switch on; without the switch, these blocks and "compute normalizer" are checked at the run. Each step after it has its own switch, see "GPU memory of the steps after the compression". Without a motion correction, the frames go to the GPU through an `UploadPool` of at most 64 MiB, which the layout counts, and the reads of the next batches take at most 512 MiB of the memory of the page (`readBatches` in `out_of_core/compressor.js`). |
| Out-of-core demixing | The traces of the signals of a pass, with room for twice the signals of its start for the merges, and q1 of the ring term, float32 in the memory of the page: 8 bytes per frame and signal. The deconvolution uploads the traces into one buffer, so it needs them in one storage binding. |
| GPU memory of the steps after the compression | Each step after the compression with an out-of-core version runs in the GPU memory if its switch "out-of-core" is off and it fits: V `[rank, nFrames]` in one storage binding, a window of the local correlation images within the frames of the demixing, and an estimate of its buffers within 80% of the GPU memory that the device can allocate less 512 MiB (`isOutOfCore` in `main.js`, `Demixer.fitsGpuMemory`, `Demixer.getMemoryBytes`). The estimate of the filters counts their buffers during their run (`CompressionFilters.getMemoryBytes`), that of a demixing one demixing beside V of the filtered compressions, and that of the demixing of the one-photon pipeline also the demixer of the filtered demixing if it is in the GPU memory, as the page keeps it. The initialization and the pass after it share one demixer: the initialization also runs out of core with the switch of the pass on. On the RTX A1000 with 6 GiB, the demixings of the one-photon crop of the tests of the port do not fit: its demixing in the GPU memory, forced, ran out of GPU memory at the second demixing. Before each step, the page moves V of the compression that it reads (`moveCompressions`), a compression in the GPU memory into a file in chunks of the streaming chunk frames of the compression, or of 64 MiB of V (`OutOfCoreCompression.fromCompression`). |
| GPU memory limit | A number of GiB for each adapter in the field of the top bar, empty by default. The computations take it, less the GPU buffers that they hold, in place of the measurement of `measureDeviceMemory` (`setMemoryLimit` and `getComputationBytes` in `gpu.js`), for the choice of the out-of-core steps and for the layouts. Safari on a Mac reloads a page that takes too much memory, also when memory is free, since the GPU and the CPU share it: there the user sets a limit. The tuner measures the memory of its uploads without the limit, in `upload_bytes_worker.js` at the first visit. |
| HDF5 file of the results | Written from its start to its end (`writeHdf5` in `io/hdf5_writer.js`) and streamed as a download through the service worker `io/download_worker.js`, which needs HTTPS or `localhost`. Without service workers, as in a private window, the parts stay in the memory of the page until the end. V of an out-of-core demixing is a chunked dataset of blocks of frames, which HDF5 1.10 and later read. |
| Reloads | Firefox frees the GPU memory of a page only when it collects the objects of the page, some time after a reload. On a GPU with a small MAP_WRITE heap, such as the RTX 3080 (about 96 MiB), fast reloads can lose the device. On the RTX 3080, it occurred after five pages that only opened a movie, or after two pages with a run of the motion correction. A wait of one minute between reloads prevents it. A drop of a new movie needs no reload: it frees the GPU memory of the movie before at once. Firefox 153 on Linux crashed at a reload, in its parent process, when it dropped the queue of the device before the textures that the WebGPU canvases share with the compositor (`Queue[...] does not exist`): Firefox 153.5.1esr on a Wayland compositor on the Radeon 780M crashed within 6 reloads with a movie open. So when the page goes away (`pagehide`), `main.js` unconfigures the WebGPU context of each canvas first. |
| Workgroup memory | At least 32 KiB, which many GPUs give. `jacobi_eigh.wgsl` needs 32,768 bytes. |
| Storage buffers of a kernel | At least 16 (`maxStorageBuffersPerShaderStage`). Chrome gives 16, Firefox 64. On an Apple M4 with macOS 26, Chrome 158 gave 10 and Firefox 159 gave 9, so that only Safari (WebKit: 44) runs the demixing there. |
| Movie file | TIFF, little-endian, uncompressed, one float32 sample per pixel, the frames one after another (`TiffMovie` in `tiff.js`). ImageJ writes the IFD of the first page only into a file of more than 4 GiB. `TiffMovie` reads such files. |
| Raw movie file | A TIFF file as a movie file, but with 8-bit or 16-bit integers, little-endian or big-endian. Or a ScanImage BigTIFF file: little-endian, uncompressed, 8-bit or 16-bit integers, one plane and one scan field. The pages must have a constant stride (`ScanImageTiff` in `scanimage_tiff.js`). The UI reads the first saved channel. |
| HDF5 file | A dataset of 3 dimensions, `[frames, height, width]` (`Hdf5Movie` in `array_movie.js`). Its values are uint8, int8, uint16, int16 or float32. Contiguous, or chunked with the filters that h5wasm has, such as gzip. |
| Zarr folder | An array of zarr v2 or v3, also sharded, with the shape and the values of an HDF5 dataset (`ZarrMovie` in `array_movie.js`). Its codecs are those of numcodecs: blosc, zstd, gzip and lz4. Drop the folder of the array, or of a group with it. |
| Miniscope folder | The AVI files of a folder, as a Miniscope writes them (`0.avi`, `1.avi`, ... or `msCam1.avi`, ...): one movie, the files in the order of the numbers in their names (`AviMovie` in `array_movie.js`). Uncompressed 8-bit grayscale frames (the FourCC `GREY`, `Y800` or `Y8`), with the `idx1` index of the frames, in files of at most 1 GB. Other codecs, such as FFV1 or MJPEG, and files of more than 1 GB (OpenDML) give an error. The rows keep their order in the files. Each subfolder with AVI files is another array. |
| Reads of HDF5 and zarr | Speeds on the Radeon 780M in Firefox, for reads of 300 whole frames of the raw test movie. A contiguous HDF5 dataset: 1.75 GiB/s. With gzip: 0.66 GiB/s. Zarr v2 with blosc: 0.51 GiB/s. Zarr v3 with zstd: 0.69 GiB/s. A read of some rows decompresses whole chunks, so bands of rows of chunked arrays are slow. |
| Frames of the motion correction | Sides of at most 2,048 pixels after the padding, with 32 KiB of workgroup memory. The kernels pad a side with a prime factor above 7 to masknmf's `next_fast_len` (`nextFastLen` in `motion_correction.js`). |
| GPU memory of the motion correction | 3 buffers of at most 512 MiB for the parts of a batch (`MAX_PART_BYTES` in `motion_correction.js`), and at most 512 MiB of uploads of the raw frames. The correction of the parts of a chunk adds buffers of at most 64 MiB (`MAX_CORRECTION_BYTES`). The metrics add at most 64 MiB for the flows of a group of averaged frames (`FLOW_GROUP_BYTES` in `metrics.js`), the averaged frames of two groups, and 4 values per frame and 40 bytes per pixel of the crop for each of the raw and the motion corrected frames. The projections of the run (`MotionCorrectionProjections`) add a second buffer of the raw frames of a batch, the buffers of the correction of a batch, at most 64 MiB each, and 16 bytes per pixel. |
| Patches of the piecewise rigid motion correction | Sizes whose prime factors are 2, 3, 5 and 7: `getPatchStarts` in `motion_correction.js` rounds masknmf's sizes up to `nextFastLen`. At most 65,535 patches in a frame (`maxComputeWorkgroupsPerDimension`). |
| Number of frames | In the description of the first page of a TIFF file: tifffile's `{"shape": [n_frames, height, width]}` or ImageJ's `images=`, with one channel. In a ScanImage file, the pages. In an HDF5 or zarr array, its first dimension. |
| Frame rate | ImageJ's `finterval` in the description, ScanImage's metadata, the `frameRate` of the `metaData.json` of a Miniscope folder (or of its only `*metaData.json`, such as `neural_metaData.json`), or typed in by the user in the start dialog. HDF5 and zarr give none. The AVI header is never used: Miniscope files of 20 FPS declare 60. |
| Field of view and frames | At least the smallest movie of the chosen pipeline and first step with the values of the cards (`getMovieLimits` in `parameters.js`), at least 10 frames. With the defaults: 40 x 40 pixels for the two-photon pipeline, 101 x 101 pixels and 25 frames for the one-photon pipeline from the motion correction, 50 x 50 pixels and 25 frames from the compression. The start dialog shows the error dialog for a smaller movie, and cannot start. The compression also needs at least 10 pixels in each dimension (`checkFovSize` in `compressor.js`). |
| Blocks of the compression | Even sizes, at most 64 columns and 1,024 pixels (`QR_MAX_ROWS` in `compressor.js`), and at most 23 components (`MAX_COMPONENTS`): `block_products.wgsl` takes 28 columns of the sketch, with 5 oversamples. The card of the compression checks them. |
| GPU memory of the compression | Two row groups of one row of blocks and the buffers of one stage. A row of blocks of all frames has 32 x `width` x `n_frames` x 4 bytes. With the motion correction: one row group of one row of blocks in int16 values (32 x `width` x `n_frames` x 2 bytes), the buffers of one stage, and 320 MiB for the motion correction and its uploads (`CORRECTION_BYTES` in `compressor.js`). `compress` stops with an error if they do not fit. With `motionCorrector` and one motion correction read, the read also holds the buffers of the shift estimation if they fit (`getEstimationBytes` in `motion_correction.js`): about 0.7 GiB for rigid shifts and 2.1 GiB for piecewise rigid shifts of 512 x 512 frames. Else `compress` estimates the shifts first. |
| Storage bindings of the compression | A row of blocks of all frames must fit in 8 bindings (`MAX_MOVIE_PARTS` in `compressor.js`). |
| Frames of the demixing | The local correlation images of the initializations and of the outputs of the passes come from windows of 10,000 frames that overlap by half for a movie of more than 20,000 frames, else from all frames, as in the Python version, in the GPU memory and out of core (`getWindowFrames`, `WINDOW_FRAMES`, `WINDOW_THRESHOLD_FRAMES` and `WindowedCorrelationImage` in `demix/windows.js`). The optional value "correlation window frames" of the card of the initialization gives the frames of the windows for all demixers of a run in place of this rule: a movie of at most these frames gets the image of all its frames. Windows cost 1.5 to 2 times the image of all frames. In the GPU memory, a window has at most 32 frames per invocation of a workgroup (`LocalCorrelationImage.getMaxFrames` in `local_correlation.js`): 32,768 on the Radeon 780M and the RTX A1000, which give 1,024 invocations, the most of Direct3D 12 and Metal. A device with the WebGPU minimum of 256 invocations gives 8,192: there the steps after the compression of a movie of more than 8,192 frames run out of core. |
| Signals of the deconvolution | In groups whose pools fit 256 MiB (`MAX_POOL_BYTES` in `deconvolution.js`), 16 bytes per frame of each signal: for example 512 signals of 32,768 frames in a group. The calcium and the spikes stay on the GPU: two buffers of the size of the traces. AR(2) runs on the CPU, in up to 8 Web Workers with WebAssembly (`oasis_worker.js`), on the traces read back in parts of at most 64 MiB. oasis cannot deconvolve a trace of 51 to 99 frames with AR(2), and the page shows its error. |
| Columns of U per cell | At most 256 with 32 KiB of workgroup memory (`residual_traces_bounds.wgsl`), and at most 768 (`cell_gram_bounds.wgsl`). A cell at the edge of the field of view touches up to 9 blocks of 32 x 32 pixels: 207 columns with 23 components. |

## Files

All JavaScript files of `src/` are ES modules. Each module of the computations repeats one or more modules of the Python
package in `../python/w_fastophys/`. The table gives their paths in that folder.

| File | Role | Python counterpart |
|---|---|---|
| `index.html` | The page: top bar, Safari and WebGPU notices, the About and Tutorial buttons above the panel of the steps, the About dialog, drop zone, tab bar, image canvas, the canvas of the spatial crop over it, slider, the bar of the temporal subset below it, the boxes of the plots, start dialog, footer with the copyright and the links to the license and the source code. It loads the libraries. | UI of `run_pipeline_2p.py` |
| `src/main.js` | The UI: device, rendering, layout, interactions, the runs of the steps, and the calls of the motion correction, the compression and the demixing. | UI of `run_pipeline_2p.py`, masknmf's `MotionCorrectionVis` |
| `src/ui/theme.css` | The dark theme and the layout of the page, the cards and the dialogs. | none |
| `src/ui/parameters.js` | The parameters of each step: type, default, limits and help text of each value, and the checks of a step against the movie. | masknmf's `launcher.py` |
| `src/ui/form.js` | The form of the values of a step, one control for each type of value, and their errors. | none |
| `src/ui/steps.js` | The card of a step: its status, form, messages, progress bar and run button. | none |
| `src/ui/start_dialog.js` | The start dialog: the dataset of a file with several arrays, the frame rate and the first step, and the collapsed section "Usage analytics" with what the published site counts. | none |
| `src/ui/first_visit_dialog.js` | The first-visit dialog before the tuning of GPUs without stored parameters: the warning that the app can crash the browser, the advice to close the other programs that use the GPU, the time of the tuning, Firefox in other browsers except on a Mac, and the default GPU of the device menu. | none |
| `src/ui/tutorial.js` | The tutorial of the Tutorial button: a walk through the two-photon pipeline on the example movie, a step at a time, with a ring around an element of the page and a box with the text of the step. A step goes on with Next, or when the page reaches its state, read from the DOM: the start dialog opens, a card is done, a signal is chosen. Previous shows the step that showed before. | none |
| `src/ui/abort_dialog.js` | The confirmation of the abort of a running step: "Keep running" or "Abort". | none |
| `src/ui/error_dialog.js` | The error dialog: for each error of the page, what failed and the error with its stack trace, and a button that copies them. | none |
| `src/ui/colorbar.js` | The colorbar of the contrast limits of one image, and its range, which a projection changes. | fastplotlib's `ImguiColorbar` |
| `src/ui/colormaps.js` | The colormaps of the images: plasma, viridis, magma, inferno, gnuplot2 and gray, 256 RGBA colors each. The colors of the chosen signals, colorcet's glasbey_light. | matplotlib's colormaps, colorcet |
| `src/ui/colormap_menu.js` | The colormap menu of a right click on a colorbar. | none |
| `src/ui/line_plots.js` | Line plots of series over the frames, which three.js draws on the device of the computations: the shifts of the motion correction, the traces of a region and the traces of the chosen signals. A series holds its values on the CPU or in a storage buffer of the computations, which the lines read without a copy back. | masknmf's `MotionCorrectionVis` |
| `src/ui/rois.js` | The contours and centers of the signals, and the signal at a pixel. | masknmf's `compute_contours`, `component_at_pixel` |
| `src/ui/rois_worker.js` | Runs the contours and centers of `rois.js` in a Web Worker. | none |
| `src/ui/tuning_panel.js` | The tuning panel: the stored kernel config of each adapter. | none |
| `src/ui/plasma.js` | The plasma colormap, 256 RGBA colors. | matplotlib's plasma |
| `src/io/tiff.js` | Opens a TIFF file of a movie or a raw movie from a `File`, and reads frames and rows of frames. | tifffile |
| `src/io/tiff_rows_worker.js` | Reads rows of frames for the compression in a Web Worker. | none |
| `src/io/scanimage_tiff.js` | Opens a ScanImage BigTIFF file of a raw movie from a `File`, and reads its frames. | `io/_scanimage_tiff.py` |
| `src/io/array_movie.js` | Opens an array of an HDF5 file or of a zarr folder, or the AVI files of a folder, as a movie, and reads it with a pool of Web Workers. | h5py, zarr |
| `src/io/movie_view.js` | The spatial crop and the temporal subset of a movie as a movie (`MovieView`): the readers of the movie classes for its pixels and frames. | numpy's slices of the arrays of the scripts |
| `src/ui/crop_selector.js` | The rectangle of the spatial crop over the full frames of the file, in a canvas over the images (`CropSelector`). | none |
| `src/ui/subset_selector.js` | The range selector and the spinboxes of the temporal subset below the slider (`SubsetSelector`). | none |
| `src/io/hdf5_worker.js` | Reads an HDF5 file with h5wasm in a Web Worker, for `array_movie.js`. | none |
| `src/io/zarr_worker.js` | Reads a zarr folder with zarrita in a Web Worker, for `array_movie.js`. | none |
| `src/io/avi_worker.js` | Reads the AVI files of a folder in a Web Worker, for `array_movie.js`: each frame by its position in the `idx1` index of its file, and the frame rate of the `metaData.json` of the folder. | none |
| `vendor/` | `zarrita.js`: zarrita, @zarrita/storage and numcodecs in one ES module, which `build_vendor.mjs` makes, with their licenses. `oasis.wasm`: the WASM module of `oasis/`, which `build_oasis.mjs` makes. `oasis.LICENSE`: the license file of oasis 0.3.2 (GPL-3.0), whose code `oasis/`, `oasis.wasm` and the kernels of the deconvolution port. | none |
| `oasis/` | A Rust crate, a port of oasis 0.3.2's `deconvolve` with an AR(2) process in float64: `GetSn`, `estimate_time_constant`, `tau_to_ar2`, `constrained_onnlsAR2` with `constrained_oasisAR1`, `oasisAR1`, `onnls` and `_nnls`, with the same steps in the same order, also oasis's errors on short traces. `src/lib.rs` exports the functions of the WASM module. | No Python version: oasis's `functions.py` and `oasis_methods.pyx` |
| `src/motion_correct/motion_correction.js` | The template and the shifts of the rigid and the piecewise rigid motion correction of a raw movie, and its motion corrected frames for the compression. In the read of the shifts, the mean and the max projections of the raw and the motion corrected movie (`MotionCorrectionProjections`, `frame_projections.wgsl`), which the Python version does not have. | `motion_correct/_correctors.py`, `motion_correct/_correction.py` |
| `src/motion_correct/metrics.js` | The metrics of a motion correction (`MotionCorrectionMetrics`), batch by batch in the read of the shifts: the statistics of the reference frames and of the motion corrected frames (`motion_metrics.wgsl`), their frames averaged with OpenCV's INTER_AREA weights (`getAreaWeights`), and in groups of these the flows and their norms. | `motion_correct/_metrics.py` |
| `src/motion_correct/flow.js` | Farnebäck's optical flow from a template to groups of images (`FarnebackFlow`), OpenCV's `calcOpticalFlowFarneback` with the arguments of the residual optical flow (`farneback.wgsl`). | `motion_correct/_flow.py` |
| `src/motion_correct/frames.js` | The motion corrected frames of a raw movie, as a texture. The rolling mean of the raw and the motion corrected frames of the tab of the motion correction, from caches of the frames of the window on the GPU (`RollingFrames`). | `motion_correct/_viz.py`; the rolling mean has no Python version |
| `src/compress/compressor.js` | The compression. | `compress/_compressor.py` |
| `src/out_of_core/compressor.js` | The out-of-core compression (`OutOfCoreCompressor`) and its result (`OutOfCoreCompression`), with V in a file. | `out_of_core/_compressor.py` |
| `src/out_of_core/first_read.js` | The first read of the out-of-core compression: the Gram matrices and start sketches of the blocks, the sums of each pixel and of its trend, chunk by chunk. | `out_of_core/_first_read.py` |
| `src/out_of_core/bands.js` | The frames of the ring buffer of the first read and of a chunk of the second read in bands of rows, one storage buffer for each band (`FrameBands`), and the dispatches of the kernels per block over the bands. | `out_of_core/_bands.py` |
| `src/out_of_core/gram_decomposition.js` | masknmf's decomposition of each block from its Gram matrix, on the GPU. | `out_of_core/_gram_decomposition.py` |
| `src/out_of_core/second_read.js` | The second read: the temporal components of the blocks for each chunk, and their roughness sums. | `out_of_core/_second_read.py` |
| `src/out_of_core/decomposition.js` | The mean and the noise of each pixel from the sums of the first read. | `out_of_core/_decomposition.py` |
| `src/out_of_core/thresholds.js` | The roughness thresholds from masknmf's simulated noise blocks, with the kernels of the out-of-core compression. | `out_of_core/_thresholds.py` |
| `src/out_of_core/motion_correction.js` | The piecewise rigid shifts estimated batch by batch in the first read. | `out_of_core/_motion_correction.py` |
| `src/out_of_core/trend.js` | masknmf's spline detrender for the out-of-core compression (`OutOfCoreDetrender`) and the sums of the trend. | `out_of_core/_trend.py` |
| `src/out_of_core/filters.js` | The filters of an out-of-core compression (`OutOfCoreFilters`): the global signal filter, which subtracts the global signal where V is read, and the spatial highpass, which writes its V into a file. Their products with V run on the GPU in float32, a chunk of frames at a time. V of chunks of frames of an out-of-core compression on the GPU (`OutOfCoreVChunks`). | `out_of_core/_filters.py` |
| `src/out_of_core/demixer.js` | The demixing of an out-of-core compression (`OutOfCoreDemixer`), with its correlation images and merges over all frames (`OutOfCoreCorrelationImages`, `OutOfCoreMerger`). | `out_of_core/_demixer.py` |
| `src/out_of_core/local_correlation.js` | The local correlation images of the windows of the out-of-core demixing (`OutOfCoreLocalCorrelationImage`), with the browser versions of the out-of-core kernels of the Python version, for the cells of 16 x 16 pixels and without subgroups: the values of `LocalCorrelationImage`. | `out_of_core/_local_correlation.py` |
| `src/out_of_core/detrender.js` | The detrender of the traces of these images (`OutOfCoreSplineDetrender`), with the right-hand sides of its solves from `out_of_core/spline_products.wgsl`: the values of `SplineDetrender`. | `out_of_core/_detrend.py` |
| `src/out_of_core/background.js` | The ring model of the out-of-core demixing (`OutOfCoreFluctuatingBaseline`), whose products of the sums over all frames run on the GPU in float32. | `out_of_core/_background.py` |
| `src/out_of_core/sums.js` | The sums over the chunks of the reads of the out-of-core demixing: of the values that a read downloads, in float64, or on the GPU in float32 (`GpuSums`, `out_of_core/add_into.wgsl`), which a read downloads once. | `out_of_core/_sums.py` |
| `src/out_of_core/frames.js` | The frames and the max projections of an out-of-core compression and of its out-of-core demixing from the file of V (`OutOfCoreFrames`), and the signals of the out-of-core demixing for the frames, the contours and the plots (`OutOfCoreSignalBuffers`). | No Python version |
| `src/out_of_core/v_file.js` | The files of V in OPFS (`VFile`), the folder of the page and its removal, and the request for persistent storage. | numpy's `memmap` |
| `src/out_of_core/v_file_worker.js` | The worker that writes and reads the files of V with the sync access handles of OPFS, which only a worker can open. | none |
| `src/io/hdf5_writer.js` | An HDF5 file written from its start to its end, for files larger than the memory of WebAssembly. | h5py |
| `src/io/download.js` | The downloads that the page writes part by part (`DownloadWriter`), through the service worker, or in the memory of the page without one. | none |
| `src/io/download_worker.js` | The service worker that streams a download. | none |
| `src/core/detrender.js` | masknmf's spline detrender. | `core/_detrend.py` |
| `src/compress/compression.js` | The compression on the GPU for the demixing and the frames: U in tiles, V, the images. | `compress/_buffers.py` |
| `src/compress/region_traces.js` | The traces of a region of the compression tab, the mean over its pixels in each frame. Before the compression: the rows of the region from the file, or for a raw movie with a motion correction its motion corrected rows (`MotionCorrection.correctRows` and `region_means` of `region_traces.wgsl`). After the compression: masknmf's `CompressionArray` with rescale and its trend, the sum of w_j V[j, t] on the GPU (`weighted_rows`) plus the mean and the trend of the region. Also the lines of the signal plots: the traces of the chosen signals scaled to the units of the compressed movie, and masknmf's `compression_array_roi_averages`. | No Python version |
| `src/demix/frames.js` | The PMD, AC, residual and fluctuating background frames, as textures, and their max projections over all frames (`computeMaxImages`). The Python version has no fluctuating background frame and no projections. | `demix/_viz.py` |
| `src/demix/demixer.js` | The superpixel initialization and the demixing pass. | `demix/_demixer.py` |
| `src/demix/hals.js` | The buffers of the signals, their index structures, and the HALS updates. | `demix/_buffers.py`, `demix/_hals.py` |
| `src/demix/correlation.js` | The correlation images, the merge test, the deletion test, the mask expansion. | `demix/_correlation.py` |
| `src/demix/local_correlation.js` | The local correlation image. | `demix/_local_correlation.py` |
| `src/demix/windows.js` | The local correlation image of windows of the frames (`WindowedCorrelationImage`): the largest value of each pixel over the images of the windows, for `Demixer` and `OutOfCoreDemixer`. | `demix/_windows.py` |
| `src/demix/background.js` | The ring model of the background. | `demix/_background.py` |
| `src/core/linalg.js` | The QR and the eigendecomposition on the GPU. | `core/_linalg.py` |
| `src/demix/merge.js` | The merge of signals. | `demix/_merge.py` |
| `src/demix/results.js` | masknmf's `DemixingResults` of a pass, read back from the GPU, and its HDF5 file, with the group of the deconvolution after its run. | `demix/_results.py` |
| `src/demix/deconvolution.js` | The deconvolution of the traces of the signals of the last pass: oasis's `deconvolve` with its defaults, AR(1) on the GPU (`trace_noise.wgsl`, `trace_decay.wgsl`, `oasis_ar1.wgsl`), AR(2) in Web Workers (`oasis_worker.js`). | No Python version: oasis's `deconvolve`, `GetSn`, `estimate_time_constant`, `constrained_oasisAR1` |
| `src/demix/oasis_worker.js` | Runs `vendor/oasis.wasm` on batches of traces for the AR(2) deconvolution, in a Web Worker. | none |
| `src/demix/superpixels.js` | The pure superpixels. | `demix/_superpixels.py` |
| `src/core/arrays.js` | numpy's integer, sorting and statistics functions on typed arrays. | numpy |
| `src/core/kernel_config.js` | The kernel config of the device, its key and its storage in `localStorage`. | `core/_kernel_config.py` |
| `src/tuning.js` | The tuner: the kernel config of the device, measured on generated data, and the hardware values. | `tuning.py` |
| `src/analytics.js` | The usage counts of the published site, events of Umami Cloud: each click on a run button and the outcome of its run, each movie that opens with its kind and rounded size, each drop that opens no movie, and the pipeline of each start. | none |
| `src/upload_bytes_worker.js` | Measures the memory of the `MAP_WRITE` buffers of the uploads, for the tuner, in a Web Worker that the page terminates after it. | none |
| `src/core/gpu.js` | The device, the buffers, the shaders, the readbacks, GEMM. | `core/_gpu.py`, `core/_shader.py`, `core/_computation.py`, `core/_gemm.py`, `core/_tiles.py` |
| `tests/` | The tests of the UI and the scripts of the kernel tests, see "Tests". `tests/kernels/viewer.html` shows the inputs and the outputs of each kernel of the kernel files. | `../python/tests/kernels/` |

The WGSL kernels are in `../kernels/`, not in this folder. `serve.mjs` serves the page for development (`npm run
serve`). `build_site.py` builds the public site. `npm run vendor`
runs `build_vendor.mjs`, which makes `vendor/zarrita.js` again: run it after an update of zarrita, @zarrita/storage
or numcodecs. A Web Worker does not get the import map of `index.html`, and zarrita imports these packages by their
names, so the workers need this bundle. `npm run oasis` runs `build_oasis.mjs`, which builds `vendor/oasis.wasm` from
the Rust crate `oasis/` (`cargo build --release --target wasm32-unknown-unknown`): run it after a change of `oasis/`.
It needs cargo with the target wasm32-unknown-unknown and wasm-ld, on Debian the packages rustc, cargo,
libstd-rust-dev-wasm32 and lld. The page needs only the built `vendor/oasis.wasm`, not Rust.

## Architecture

The code has three layers:

1. The UI: `index.html`, `src/main.js` and the modules of `src/ui/`.
2. The computations: the motion correctors, `Compressor`, `OutOfCoreCompressor`, `CompressionBuffers`,
   `DemixingFrames`, `MotionCorrectedFrames`, `Demixer` and the modules that they use.
3. The GPU helpers of `src/core/gpu.js`, which run the WGSL kernels of `../kernels/`.

One WebGPU device runs the computations and draws the images. `main.js` creates the device and gives it to `gpu.js` with
`setDevice`. The three.js renderer uses the same device. So the UI shows the textures that the kernels write, with no
copy (`THREE.ExternalTexture`).

The data moves in this order:

1. At the load of the page, `listAdapters` lists the adapters. `tuneAdapters` tunes the kernels of each adapter that
   has no stored kernel config, on a device of its own, and stores the config. The first drop waits for it, then
   `setKernelConfig` sets the config of the chosen adapter.
2. A drop of a file opens it as a `ScanImageTiff` if it has ScanImage's header, as an `Hdf5Movie` if it is an HDF5
   file, else as a `TiffMovie`. A drop of a folder opens it as an `AviMovie` if it holds AVI files, else as a
   `ZarrMovie`. The UI shows its frames. A movie of integers is a raw movie. If a movie is open, `clearMovie` in
   `main.js` frees all its GPU memory first (`destroyComputations` in `gpu.js`).
3. The start dialog gives the frame rate and the first step. For a raw movie that starts with the motion correction,
   the buttons "Spatial crop" and "Temporal subset" of its card make the movie of all steps a `MovieView` of the
   pixels and the frames that they choose, and clear the results before. For a raw movie, a run of the motion
   correction runs a
   `RigidMotionCorrector` or a `PiecewiseRigidMotionCorrector`: the template, then the shifts. With the metrics switch,
   `MotionCorrectionMetrics` adds the frames of each batch after its shifts. `MotionCorrectedFrames` computes the
   motion corrected frames from the shifts.
4. A run of the compression runs `Compressor.compress`, for a raw movie with the shifts, with a motion corrector, or
   as it is. The result holds U, V and the images on the CPU. For a movie that `Compressor.compress` cannot hold in
   the GPU memory (`Compressor.fitsGpuMemory`), or with the switch "out-of-core", it runs
   `OutOfCoreCompressor.compress`, which writes V into a file of OPFS. Each later step with an out-of-core version
   runs out of core with its switch "out-of-core" on, or when it does not fit in the GPU memory (`isOutOfCore` in
   `main.js`). Before it runs, and after the compression for the step after it, the page moves V of the compression
   that it reads (`moveCompressions`): into the GPU memory (`toCompression`), or into a file of OPFS
   (`OutOfCoreCompression.fromCompression`). From a file, the tabs show the frames of the compression
   (`OutOfCoreFrames`), and the steps run with `OutOfCoreFilters` and `OutOfCoreDemixer` in place of
   `CompressionFilters` and `Demixer`, their signals for the page as `OutOfCoreSignalBuffers`.
5. `CompressionBuffers` uploads the compression to the GPU. `DemixingFrames` computes the PMD, AC and residual frames
   from it.
6. A run of the initialization prepares the demixing with `Demixer.create` at its first run, then runs
   `Demixer.initializeSignals`.
7. A run of the demixing runs the async generator `Demixer.demix`. The generator yields after each iteration. The UI
   updates the frames, the contours and the progress after each yield. After the last iteration, the generator
   despeckles the footprints and computes the outputs of the pass.
8. A run of the deconvolution runs `Deconvolver.deconvolve` on the traces of the signals of the last pass: AR(1) on
   the GPU, AR(2) in Web Workers. Its outputs are on the GPU, for the signal plots and the HDF5 file of the results.
9. A new run of a step frees all GPU memory (`destroyComputations`) and shows the results of the steps before it again
   from their copies on the CPU (`prepareRun` in `main.js`). A new initialization before a pass, and a new
   deconvolution, only remove the last one.

Web Workers keep the main thread free:

- `tiff_rows_worker.js` reads the rows of frames for the compression while the GPU works.
- `rois_worker.js` computes the contours while the next iteration runs.
- `hdf5_worker.js`, `zarr_worker.js` and `avi_worker.js` read the frames of HDF5 files, zarr folders and AVI files,
  and decompress those of HDF5 files and zarr folders, 4 workers for each movie.
- `oasis_worker.js` runs the AR(2) deconvolution of batches of traces, up to 8 workers, one fewer than the logical
  processors of the computer.

`v_file_worker.js` writes and reads the files of V of OPFS, and the page reads the rows of the next chunk of V through
it while the GPU works on a chunk.

The service worker `io/download_worker.js` streams the HDF5 file of the results as a download: the page sends it each
part when the download needs more data.

`upload_bytes_worker.js` keeps GPU memory away from the page: the tuner measures the upload memory in it and
terminates it after the measurement. Firefox frees the GPU memory of a terminated worker at once, but that of a page
only when it collects the objects of the page.

## Rules for changes

- Keep the WGSL kernels in `../kernels/`. The Python version runs the same files. A change of a kernel changes both
  versions. Test both.
- The `*_bounds.wgsl` kernels are browser-only copies of the Python kernels of the cells, for the cells of 16 x 16
  pixels of the browser version. Keep their sums those of the Python kernels: then a field of view whose Python cells
  have 16 x 16 pixels gives the results of the Python version, bit for bit. A change of a Python kernel of the cells
  needs the same change in its copy.
- Keep each JavaScript module of the computations in the folder of its Python modules: `src/core/`, `src/io/`,
  `src/motion_correct/`, `src/compress/`, `src/out_of_core/` or `src/demix/`. Use the Python names in camelCase.
- Keep the kernels of the out-of-core compression in `../kernels/out_of_core/`, apart from the kernels of the
  compression in the GPU memory. Do not change the kernels of the compression in the GPU memory for it.
- Keep the results equal to those of the Python version. Compare a changed computation with the Python version on the
  same data, see `docs/computation.md`.
- Keep the deconvolution the port of oasis 0.3.2: its steps in their order, its random draws, and its errors.
  Its files are under the GPL-3.0, the rest of the repository under the PolyForm Noncommercial License: keep the line
  `SPDX-License-Identifier: GPL-3.0-only` at the top of each, and add a new file of the deconvolution to
  `../NOTICE`. Port a change from oasis's code, and test it against oasis: `oasis_test.mjs` for `oasis/`.
- Add each new WGSL file to the `*_SHADERS` list of its module. `preloadShaders` fetches only the files of these
  lists.
- A tuned value must give the same results, bit for bit, as the default value. Add a new variant of a kernel to the
  tuners of both versions (`tuning.js`, `../python/w_fastophys/tuning.py`), with a bit check against the default.
- After a change of a kernel that the tuner times, or of a list of candidates, increase `TUNING_VERSION` in
  `kernel_config.js` and `../python/w_fastophys/core/_kernel_config.py`. The stored configs are then tuned again.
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
- Do not index a vector variable with the index of a loop, as `vec4(uv0[i], uv1[i], uv2[i], uv3[i])` in a loop over
  `i`. Write out the components (`.x` to `.w`), as `demixing_frames_max` does. With the loop, the max projection of the
  PMD took 2.8 times as long on the RTX A1000, probably because the NVIDIA driver kept the 8 accumulators in local
  memory. The frame kernels of the viewer, `demixing_frames.wgsl` and `uv_frame.wgsl`, still do so with 2 accumulators.
- In a loop that submits much GPU work, submit with `_submitAndWait` and await its promise when it is not null, and
  size the submissions with `getSubmissionUnits` when the results do not depend on the split (`gpu.js`). Safari 27.2
  loses the device when a submission waits about 3 s from its submit to its completion, and Windows resets the GPU
  when one runs for 2 s. Do not lower `SUBMISSION_BUDGET_MS` (1 s) much: smaller submissions leave the GPU idle, and
  with 100 ms the compression took 2.7 times as long on an Apple M4. Both wait and size only in Safari: in the other
  browsers `_submitAndWait` returns null and `getSubmissionUnits` the most units, since there the waits and the
  sizing made the compression up to 15% slower.
- Do not let invocations write different components of the same vector in workgroup or storage memory at once, as
  `lds[i][lid % 4u] = x` does. A write to a component may write all of the vector (WGSL 8.5.1.3), and Apple GPUs do
  so: the other writes are lost. Write whole vectors from one invocation, as `store_block` of `cell_gram.wgsl` does, or
  keep the values in an array of scalars, as `sums` of `block_qr.wgsl` does.
- Give workgroup variables byte sizes that are multiples of 32, also those whose size is an override: round the
  override up, as `CAPACITY_MULTIPLE` of `detrender.js` does. WebKit 27.2 zeroes each workgroup variable at the start of
  each workgroup with a loop over its bytes, which took up to 12 times as long on an Apple M4 for other sizes.
- Create GPU buffers and textures with the helpers of `gpu.js`: `createEmptyBuffer`, `createBuffer`,
  `createUploadBuffer` and `createTexture`. `destroyComputations` destroys only what these helpers created, when a new
  movie opens.
- Write large data with `createBuffer`, not with one `queue.writeBuffer`. On some GPUs, Firefox stages the writes and
  the `MAP_WRITE` buffers in a small memory heap (96 MiB on an RTX 3080) and loses the device when they do not fit.
- Do not use `SharedArrayBuffer`. The site has no cross-origin isolation headers.
- Do not put private files into `src/` or `vendor/`. `build_site.py` publishes `index.html` and all files of `src/` and
  `vendor/`.
- Send the usage counts only through `analytics.js`, and send no file names, no paths, no error messages and no values
  of a movie. Add a new event to the table "Usage counts" of `docs/ui.md`, and to the section "Usage analytics" of the
  start dialog (`start_dialog.js`) if it counts a new kind of thing.
- Give each value of a step a field in `STEP_FIELDS` of `parameters.js`, with its limits. Put a limit across values,
  or against the movie, into `checkStep`. Pass the value to the computation in the function of the step in `main.js`.
- Make each listener of an input or change event of a field work without a movie. At the load of the page, Firefox's
  session restore, for example after a crash, puts the values of the last session into the fields and sends these
  events. Without a movie, the events of the fields of the viewer stop at the viewer (`main.js`).
- After a change of the UI, run the tests of `tests/`. For a new feature of the UI, add a check to `ui_test.mjs`.
- Format the code as the existing code: 4 spaces, double quotes, semicolons, lines of at most 120 characters.
- Write a comment above each function and class. Say what it computes, and name the masknmf function that it repeats.
- Update this file and `docs/` when a change makes them wrong.
