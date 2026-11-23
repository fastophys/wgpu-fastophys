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
| movie | The motion corrected recording: `n_frames` frames of `height` x `width` pixels, float32. |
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
| superpixel | A peak of the local correlation image, the seed of a new signal. A pure superpixel is a superpixel that the initialization keeps. |
| readback | A copy of a GPU buffer or texture to the CPU. |
| adapter | WebGPU's object for one GPU. `navigator.gpu.requestAdapter` gives it. |
| kernel config | The parameters of the kernels for one adapter, for example the segment length of `maximin.wgsl`. The tuner measures them at the first visit, see `kernel_config.js` and `tuning.js`. |
| view | The region of the field of view that all images show. Pan and zoom change it. |

## How to run it

1. In the root of the repository, run `npm install`. It installs three.js, geotiff.js, ml-matrix, live-server and, for
   the tests, Playwright.
2. In the root of the repository, run `npx live-server --no-browser --port=8888 --ignore=node_modules,data`.
3. Open `http://localhost:8888/browser/` in a browser with WebGPU. The tests of the port used Firefox only. At the
   first visit, the page tunes the kernels of each adapter, about 13 s each. A box at the bottom right shows the
   progress. "tuning" shows the results.
4. Choose the device. The menu has one entry for each adapter that the browser gives. With two GPUs, "low power"
   usually selects the integrated GPU and "high performance" the discrete GPU.
5. Drop a movie onto the page.
6. Type the frame rate if the file does not give it.
7. Click "compress", then "demix".

Any static web server can serve the page, for example `python3 -m http.server`. The page needs the folders `browser/`,
`project/` and `node_modules/` at their places in the repository.

Chrome on Linux needs `--enable-unsafe-webgpu --enable-features=Vulkan`. It draws a WebGPU canvas only with a device on
the GPU of its compositor, and loses the device of another GPU at the first image. On a computer with two GPUs, choose
the device of the compositor's GPU, usually the GPU of the display with Chrome's default ANGLE backend. To use an
NVIDIA GPU that does not drive the display, start Chrome with `__NV_PRIME_RENDER_OFFLOAD=1
__GLX_VENDOR_LIBRARY_NAME=nvidia __VK_LAYER_NV_optimus=NVIDIA_only` in its environment and `--use-angle=vulkan`, so
that the compositor runs on the NVIDIA GPU too.

## How to publish it

Each push to `main` publishes the site: the workflow `../.github/workflows/site-deploy.yml` installs the npm packages
(`npm ci --omit=dev`), runs `python build_site.py site`, and copies the contents of `site/` with SCP to
`/home/<DOCS_USERNAME>/public_html_fast-ophys/` on the web server. It needs the repository secrets `DOCS_SERVER`,
`DOCS_USERNAME`, `DOCS_PORT`, `DOCS_KEY` and `DOCS_PASS`, as fastplotlib's docs workflow. SCP does not delete files
that a later version no longer has.

To publish by hand:

1. In the root of the repository, run `python build_site.py web_upload`.
2. Upload the contents of `web_upload/` to a static web server with HTTPS.

`build_site.py` copies `browser/` without `*.md`, `docs/` and `tests/`, the `.wgsl` files of `project/`, and the
library files that `index.html` loads, with their license files. It writes an `index.html` that opens `browser/` into
every other folder. So no web server shows a list of the files of a folder. The files that the page loads stay public,
because the browser of each visitor must download them.

## Tests

The folder `tests/` holds three tests of the UI. Each test opens the page in Firefox with WebGPU, with Playwright. Each
test writes one line for each check, and exits with code 1 if a check fails.

| Test | What it checks |
|---|---|
| `ui_test.mjs` | The UI on a movie. First it checks the tuning at the first visit: the overlay, a stored config for each adapter, the tuning panel, and no tuning after a reload. Then it drops the movie, compresses it and runs a pass. It checks the steps of the compression, the progress bar, the colorbars, the selection of a signal, and pan and zoom. It also checks that the page shows no errors. |
| `no_webgpu_test.mjs` | The WebGPU notice. Without WebGPU, the notice shows its four guides and a drop shows an error. With WebGPU, the notice is hidden. |
| `site_test.mjs` | The site of `build_site.py`: no `*.md`, `docs/` or `tests/`, an `index.html` in every folder, and every folder opens the page. |

`helpers.mjs` holds the functions that the tests share: the web server, the Firefox, the page, the drop of a file and
the checks.

To run the tests, in the root of the repository:

1. Run `npm install`, then `npx playwright install firefox`. The second command downloads the Firefox of Playwright.
2. Run `node browser/tests/no_webgpu_test.mjs`.
3. Run `node browser/tests/site_test.mjs`.
4. Run `MOVIE=movie.tif FRAME_RATE=20 node browser/tests/ui_test.mjs`, and once more with `WORKGROUP_KIB=32`. This
   test compresses and demixes the movie. The comment at the top of `ui_test.mjs` gives all its variables.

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
| Workgroup memory | At least 32 KiB, which many GPUs give. `block_qr.wgsl` needs 32,768 bytes. |
| Storage buffers of a kernel | At least 16 (`maxStorageBuffersPerShaderStage`). Chrome gives 16, Firefox 64. |
| Movie file | TIFF, little-endian, uncompressed, one float32 sample per pixel, the frames one after another. |
| Number of frames | In the description of the first page: tifffile's `{"shape": [n_frames, height, width]}` or ImageJ's `images=`. |
| Frame rate | ImageJ's `finterval` in the description, or typed in by the user. |
| Field of view | At least 10 pixels in each dimension (`checkFovSize` in `compressor.js`). |
| GPU memory of the compression | Two row groups of one row of blocks and the buffers of one stage. A row of blocks of all frames has 32 x `width` x `n_frames` x 4 bytes. `compress` stops with an error if they do not fit. |
| Storage bindings of the compression | A row of blocks of all frames must fit in 8 bindings (`MAX_MOVIE_PARTS` in `compressor.js`). |
| Frames of the demixing | At most 32,768 (`LocalCorrelationImage` in `local_correlation.js`). |
| Columns of U per cell | At most 192 (`CorrelationImages` in `correlation.js`). |

## Files

All JavaScript files in this folder are ES modules. Each module of the computations repeats one module of the Python
version in `../project/`.

| File | Role | Python counterpart |
|---|---|---|
| `index.html` | The page: top bar, WebGPU notice, drop zone, image canvas, trace canvas, slider. It loads the libraries. | UI of `run_pipeline_2p.py` |
| `main.js` | The UI: device, rendering, layout, interactions, and the calls of the compression and the demixing. | UI of `run_pipeline_2p.py` |
| `colorbar.js` | The colorbar of the contrast limits of one image. | fastplotlib's `ImguiColorbar` |
| `rois.js` | The contours and centers of the signals, and the signal at a pixel. | masknmf's `compute_contours`, `component_at_pixel` |
| `rois_worker.js` | Runs the contours and centers of `rois.js` in a Web Worker. | none |
| `tuning_panel.js` | The tuning panel: the stored kernel config of each adapter. | none |
| `plasma.js` | The plasma colormap, 256 RGBA colors. | matplotlib's plasma |
| `tiff.js` | Opens a TIFF movie from a `File`, and reads frames and rows of frames. | tifffile |
| `tiff_rows_worker.js` | Reads rows of frames for the compression in a Web Worker. | none |
| `compressor.js` | The compression. | `_compressor.py` |
| `detrender.js` | masknmf's spline detrender. | `_detrend.py` |
| `compression.js` | The compression on the GPU for the demixing and the frames: U in tiles, V, the images. | `_compression.py` |
| `frames.js` | The PMD, AC and residual frames as textures. | `_viewer.py` |
| `demixer.js` | The superpixel initialization and the demixing pass. | `_demixer.py` |
| `hals.js` | The buffers of the signals, their index structures, and the HALS updates. | `_hals.py` |
| `correlation.js` | The correlation images, the merge test, the deletion test, the mask expansion. | `_correlation.py` |
| `local_correlation.js` | The local correlation image. | `_local_correlation.py` |
| `background.js` | The ring model of the background. | `_background.py` |
| `linalg.js` | The QR and the eigendecomposition on the GPU. | `_linalg.py` |
| `merge.js` | The merge of signals. | `_merge.py` |
| `superpixels.js` | The pure superpixels. | `_superpixels.py` |
| `arrays.js` | numpy's integer, sorting and statistics functions on typed arrays. | numpy |
| `kernel_config.js` | The kernel config of the device, its key and its storage in `localStorage`. | `_kernel_config.py` |
| `tuning.js` | The tuner: the kernel config of the device, measured on generated data, and the hardware values. | `_tuning.py` |
| `gpu.js` | The device, the buffers, the shaders, the readbacks, GEMM. | helpers of `_hals.py` and `_spmv.py` |
| `tests/` | The tests of the UI, see "Tests". | none |

The WGSL kernels are in `../project/`, not in this folder. `../build_site.py` builds the public site.

## Architecture

The code has three layers:

1. The UI: `index.html`, `main.js`, `colorbar.js`, `rois.js`, `rois_worker.js` and `tuning_panel.js`.
2. The computations: `Compressor`, `CompressionBuffers`, `DemixingFrames`, `Demixer` and the modules that they use.
3. The GPU helpers of `gpu.js`, which run the WGSL kernels of `../project/`.

One WebGPU device runs the computations and draws the images. `main.js` creates the device and gives it to `gpu.js` with
`setDevice`. The three.js renderer uses the same device. So the UI shows the textures that the kernels write, with no
copy (`THREE.ExternalTexture`).

The data moves in this order:

1. At the load of the page, `listAdapters` lists the adapters. `tuneAdapters` tunes the kernels of each adapter that
   has no stored kernel config, on a device of its own, and stores the config. The first drop waits for it, then
   `setKernelConfig` sets the config of the chosen adapter.
2. A drop of a file opens it as a `TiffMovie`. The UI shows its frames.
3. "compress" runs `Compressor.compress`. The result holds U, V and the images on the CPU.
4. `CompressionBuffers` uploads the compression to the GPU. `DemixingFrames` computes the PMD, AC and residual frames
   from it. `Demixer.create` prepares the demixing.
5. "demix" runs `Demixer.initializeSignals`, then the async generator `Demixer.demix`. The generator yields after each
   iteration. The UI updates the frames, the contours and the progress after each yield.
6. After the last iteration, the generator despeckles the footprints and computes the outputs of the pass.

Two Web Workers keep the main thread free:

- `tiff_rows_worker.js` reads the rows of frames for the compression while the GPU works.
- `rois_worker.js` computes the contours while the next iteration runs.

## Rules for changes

- Keep the WGSL kernels in `../project/`. The Python version runs the same files. A change of a kernel changes both
  versions. Test both.
- Keep one JavaScript module per Python module. Use the Python names in camelCase.
- Keep the results equal to those of the Python version. Compare a changed computation with the Python version on the
  same data, see `docs/computation.md`.
- Add each new WGSL file to the `*_SHADERS` list of its module. `preloadShaders` fetches only the files of these
  lists.
- A tuned value must give the same results, bit for bit, as the default value. Add a new variant of a kernel to the
  tuners of both versions (`tuning.js`, `../project/_tuning.py`), with a bit check against the default.
- After a change of a kernel that the tuner times, or of a list of candidates, increase `TUNING_VERSION` in
  `kernel_config.js` and `../project/_kernel_config.py`. The stored configs are then tuned again.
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
- Write large data with `createBuffer`, not with one `queue.writeBuffer`. On some GPUs, Firefox stages the writes and
  the `MAP_WRITE` buffers in a small memory heap (96 MiB on an RTX 3080) and loses the device when they do not fit.
- Do not use `SharedArrayBuffer`. The site has no cross-origin isolation headers.
- Do not put private files into `browser/`. `build_site.py` publishes all files of `browser/`, except `*.md`, `docs/`
  and `tests/`.
- After a change of the UI, run the tests of `tests/`. For a new feature of the UI, add a check to `ui_test.mjs`.
- Format the code as the existing code: 4 spaces, double quotes, semicolons, lines of at most 120 characters.
- Write a comment above each function and class. Say what it computes, and name the masknmf function that it repeats.
- Update this file and `docs/` when a change makes them wrong.
