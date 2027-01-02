# The UI of the browser version

The UI repeats the UI of `run_pipeline_2p.py`, which uses fastplotlib. For a raw movie, it also shows the motion
correction as masknmf's `MotionCorrectionVis` does. A card for each step of the pipeline holds the values of its
parameters, as masknmf's launcher shows the fields of its configs. The UI consists of `index.html`, `src/main.js` and
the modules of `src/ui/`: `theme.css`, `parameters.js`, `form.js`, `steps.js`, `start_dialog.js`, `colorbar.js`,
`colormaps.js`, `colormap_menu.js`, `line_plots.js`, `rois.js`, `rois_worker.js`, `plasma.js` and `tuning_panel.js`.
`src/compress/region_traces.js` computes the traces of a region of the compression tab. `main.js` holds all state of
the UI in module variables. It has no framework: plain DOM with a dark theme of CSS custom properties, three.js for the
images and the plots, and 2D canvases for the colorbars.

## The page

`index.html` defines these elements:

| Element | `id` or class | Role |
|---|---|---|
| Device menu | `power` | One entry for each adapter that the browser gives, see `listAdapters`. The value of an entry is a power preference: `high-performance` or `low-power`. `main.js` reads it at the first drop only. |
| GPU memory limit | `memory-limit` | A number of GiB for the adapter of the device menu, empty by default (placeholder "auto"). The computations take it as their GPU memory, less the GPU buffers that they hold (`setMemoryLimit`, `getComputationBytes` in `gpu.js`), in place of the measurement of `measureDeviceMemory`: for the choice of the out-of-core compression and of the out-of-core steps, the layout of the compression, the chunks of the out-of-core compression and the chunks of V that the out-of-core demixing keeps on the GPU. Safari on a Mac reloads a page that takes too much memory, also when memory is free, as the GPU and the CPU share it; the title of the field says so. `localStorage` keeps one limit for each adapter, by the key of its config (`MEMORY_LIMITS_KEY`), and the field shows the limit of the adapter of the device menu (`showMemoryLimit`). A change applies to the open device at once, also between two runs (`storeMemoryLimit`). An empty field, or a value not above 0, removes the limit. |
| Tuning button | `tuning` | Opens the tuning panel. Disabled until the tuning ends. |
| Tuning overlay | `tuning-overlay`, with `tuning-step` and `tuning-progress` | A box at the bottom right, visible while the page tunes the kernels: the adapter, the part of the tuning, and a progress bar of all parts of all adapters. |
| Tuning panel | `tuning-panel`, with `tune-again` | A modal `dialog` with the stored config of each adapter, see `tuning_panel.js`. "tune again" removes the stored configs and reloads the page. It is disabled after the first drop. |
| Movie | `movie-info` | In the top bar: the name of the movie, its frames, frame size and dtype, and the frame rate of the card of the compression. |
| Status | `status` | In the top bar: the state, the step, the iteration, or an error. |
| WebGPU notice | `no-webgpu` | A modal `dialog` for a browser without a WebGPU adapter. It recommends Firefox on Linux and Windows, where the web app runs faster than in Chrome, and Safari on Mac, the only browser that runs it there. It gives the settings of `about:config` that turn on WebGPU in Firefox on Linux, and links to guides for Firefox, Chrome, Safari and Edge. An inline script opens it when the browser has no `navigator.gpu`. `listAdapters` opens it when the browser gives no adapter. Neither opens it while the Safari notice is open. |
| Safari notice | `use-safari` | A modal `dialog` on a Mac in a browser other than Safari: "On Mac, this web app only works in Safari. Open this page in the latest version of Safari." An inline script opens it at each load of the page: the user agent has `Macintosh`, and `navigator.vendor` is not Safari's `Apple Computer, Inc.`, the test of `IS_SAFARI` in `gpu.js`. The tuning and its first-visit dialog wait for its close. |
| Panel of the steps | `steps` | The cards of the steps at the left, see "The cards of the steps". |
| About and Tutorial buttons | `about-button`, `tutorial-button`, in a row of class `help-buttons` | At the top of the panel of the steps, above the cards, side by side. "About" opens the About dialog. "Tutorial" starts the tutorial, see "The tutorial". |
| About dialog | `about` | A modal `dialog`: the web app as a WGPU implementation of the masknmf demixing pipeline, the link to its source code, its current limitations (voltage and glutamate imaging, movies of more than about 32,000 frames, multi-session registration) with the PyTorch implementation, and where to ask: the issues on GitHub and an email address. Its links open in a new tab, so that a run goes on. |
| Main area | `main` | The drop zone, or the viewer of the movie. |
| Drop zone | `drop` | Visible while no movie is open. A drop anywhere on the page opens a file or a folder, see `openDrop`. The class `over` highlights it while a drag is over the page. |
| Viewer | `viewer` | The tab bar, the image box, the slider and the plots. Visible while a movie is open. |
| Tab bar | class `viewer-bar`, with `tabs` (`tab-motion-correction`, `tab-compression`, `tab-initialization`, `tab-demixing`) | One tab for each step, see "The tabs". |
| Options row | class `view-options`, below the tab bar and above the titles, with the options of each tab, class `tab-options`: `show-template`, `rolling-window`, `lasso`, `superpixel-radius`, `superpixel-alpha`, `show-contours`, `overlay-signals`, `show-compressed` | The options of the view of the active tab, see "The tabs". It keeps its height in every tab, so the images keep their size. |
| Image titles | `image-titles` | The title of each image of the active tab, above it, class `image-title` in a heading of class `image-heading`, see `placeImages`. Once a run computed the projections of a movie image, its heading also has a switch for each projection, `projection-<kind>-<name>` in a label of class `projection-switch`: "mean" and "max" in the tab of the motion correction, "max" in the other tabs, see "Projections". |
| First-visit dialog | `first-visit`, with the choices of the adapters (class `choice`, `data-power`) and `begin-tuning` | A modal `dialog` before the tuning of adapters without a stored config, see "The first-visit dialog". |
| Start dialog | `start-dialog`, with `dataset`, `start-frame-rate`, `start-motion-correction`, `start-compression`, `usage-analytics` and `start` | A modal `dialog` after a drop, see `start_dialog.js`: the dataset menu of a file or folder with several arrays, then the frame rate and the first step. Below them, the collapsed section "Usage analytics" says what the published site counts, see "Usage counts". |
| Error dialog | `error-dialog`, with `copy-error` and `close-error` | A modal `dialog` with the errors of the page and their stack traces, see "An error: the error dialog". |
| Image box | `images` | Holds the image canvas, the colorbar canvases, the polygon of a drag with the lasso (`lasso-path`, an SVG element) and the label of the crosshair (`crosshair-pixel`). Its CSS position is `relative`. With the class `lasso`, the cursor over the images is a crosshair. |
| Image canvas | `canvas` | The WebGPU canvas of three.js. It shows the images of the active tab in one row. Its attribute `data-vectors` holds the number of vectors that it shows, for the tests. |
| Colorbar canvases | class `colorbar` | One 2D canvas per image, at the right of the image, in absolute position. `addImage` creates them. |
| Shift plots | `shift-plots` | The plots of the shifts of the motion correction (`LinePlots` of `line_plots.js`), in the tab of the motion correction after a run. At most 3 subplots in view, more in a scroll. |
| Region plot | `region-plots` | The traces of the region before and after the compression (`LinePlots`), in the tab of the compression after a run. |
| Signal plots | `signal-plots` | The traces of the chosen signals (`LinePlots`), in the tab of the demixing. At most 3 subplots in view, more in a scroll. |
| Slider | `slider` | The frame that the images show. As wide as the viewer. |
| Crop selector | `crop-canvas` | Over the images and their colorbars while the button "Spatial crop" is on: the full frames of the file with the rectangle of the spatial crop, see "The spatial crop and the temporal subset". |
| Subset selector | `subset-bar`, with `subset-start-handle`, `subset-stop-handle`, `subset-start`, `subset-stop` | Below the slider while the button "Temporal subset" is on: a range selector of two handles and the spinboxes "start" and "stop" of the temporal subset. |
| Region progress | `region-progress` | Above the plot of the region, in the tab of the compression, while `computeMovieTraces` reads the traces of a region: the frames read. |
| Playback | `step-back`, `play`, `step-forward`, `fps` | Above the slider, for all tabs: a frame back, play or pause, a frame forward, and the frame rate of the playback, an integer from 1 to 1000 with a minus and a plus button. The start dialog sets the frame rate to that of the movie, rounded. The playback shows each frame before the next one, at most at that rate, and the first frame after the last one (`setPlaying`). A step pauses it, and so does a run, which makes the textures of the frames again. |
| Frame label | `frame` | "frame t", above the slider, after the playback. |
| Colormap menu | class `colormap-menu`, with class `colormap-item` | The menu of a right click on a colorbar, see `colormap_menu.js`. |
| Footer | class `footer`, with `copyright-year` | At the bottom of the page: "© year Kushal Kolar, Amol Pasarkar · Free for noncommercial use, including academic research · License · Source code". An inline script writes the current year of the computer of the user into `copyright-year`. "License" links to `../LICENSE.txt`, the `NOTICE` and the `LICENSE` of the repository, which `build_site.py` writes at the top of the site and `serve.mjs` serves in development. "Source code" links to `https://github.com/fastophys/wgpu-fastophys`, also the source of the deconvolution under the GPL-3.0. Both open in a new tab, so that a run goes on. |

`index.html` loads geotiff.js and ml-matrix as UMD scripts, with the globals `GeoTIFF` and `mlMatrix`. An import map
gives three.js to the modules as `three/webgpu` and `three/tsl`.

The inline scripts of the Safari and WebGPU notices and of the copyright notice are not in `main.js` on purpose. A
browser that cannot load the modules of the page also shows the notices and the year.

## The cards of the steps

At the load of the page, `createSteps` puts a card (`StepCard` of `steps.js`) for each step into the panel of the
steps, in the order of `STEPS`:

| Step | Title | Run button | Function of the run |
|---|---|---|---|
| `motionCorrection` | Motion correction | `motion-correct`, the export button `export-motion-correction`, and the buttons `spatial-crop` and `temporal-subset` | `motionCorrect` |
| `compression` | Compression | `compress` | `compress` |
| `initialization` | Initialization | `initialize` | `initialize` |
| `demixing` | Demixing | `demix`, and the export button `export-demixing` | `demix` |
| `deconvolution` | Deconvolution | `deconvolve` | `deconvolve` |

A card has a header with its number, title and status, a form with the basic fields and an advanced section, a line
for messages, a progress bar, its run button, and "defaults", which sets the defaults of the step.

While a step runs, its run button is a red "Abort" button. A click asks for a confirmation (`abort_dialog.js`): "Keep
running", the default, or "Abort". After "Abort", the button shows a spinner and "Aborting..." until the run stops:
`showStepProgress`, which every step calls with its progress, throws an `AbortedRunError` at the next report. WebGPU
cannot stop GPU work that the run submitted before, so the run stops after its current chunk, batch, row group or
iteration:

| Step | Stops after |
|---|---|
| Motion correction | the current chunk of the template, or batch of the shifts |
| Compression | the current row group, once the write of the next row group and the stages that run end: a new run destroys their buffers |
| Filters | the global signal filter, or the highpass, which submits all its batches at once |
| Initialization | the local correlation image and its peaks, or the pure superpixels |
| Demixing passes | the current iteration; the loop closes the generator of the pass |
| Deconvolution | the current wait for the GPU of a group of signals: the estimates, the merges, or the sums of an update |

The card then shows "aborted", without a result, as after an error: the next run of any step frees the GPU memory
first. A run whose last progress report came before the abort ends normally.

`STEP_FIELDS` of
`parameters.js` gives the fields of each step: masknmf's name, default, limits and help text of each value. The help
text shows over the label. `form.js` makes a control for each type of value:

| Type | Control | Error |
|---|---|---|
| `integer` | A number with a minus and a plus button | Not a whole number, beyond `min` or `max`, or odd for `even` |
| `number` | A number | Beyond `min` or `max` |
| `fraction` | A slider and its number | Not from 0 to 1 |
| `pair` | Two numbers: rows and columns, or a first and a last value. "=" keeps two whole numbers equal. | An error of one of the numbers |
| `toggle` | A switch | None |
| `choice` | A segmented control, one button for each choice | None |

An optional value has a switch before its control. Off, its value is `null`: the ring model and despeckle of the
demixing are optional, and so are the streaming chunk frames of the compression and the correlation window frames of
the initialization, whose defaults come from the GPU memory and from the frames of the movie. The frame rate has no
default: its empty input shows "required". `checkStep` checks the limits
across the values of a step and against the movie, for example shifts of less than half the frame, patches of more
than twice the overlaps, blocks of at most 64 columns and 1,024 pixels, and a support threshold that does not grow. A
value with an error shows the error under it, and the run button of its card stays disabled. A locked field
(`setLock` of a card) shows its locked value with its control disabled and a note under it. No field uses it now: the
out-of-core switch was locked on for movies with more frames than the local correlation image held, before the
windows of the local correlation images and the automatic out-of-core steps.

The status of a card is in its header:

| Status | Meaning |
|---|---|
| not run | The step has no result. |
| running | The step runs. Its form is disabled, and its progress bar and its message show the progress. |
| done | The result of the values of the last run. The seconds of the run follow, or "loaded" for a loaded motion correction, or "in the compression" for the shifts that the compression estimated. |
| out of date | A value changed after the run. The result is of the values before. |
| skipped | The pipeline starts with the compression, so the motion correction does not run. |

`canRun(step)` enables the run button of a step when a movie is open, the start dialog chose the first step, no step
runs, and the values of the card have no errors. The motion correction also needs a raw movie that starts with it.
The compression of a raw movie without a run of the motion correction needs valid values in the card of the motion
correction, because it estimates the shifts with them. The initialization needs the result of the compression, the
demixing the result of the initialization, and the deconvolution the result of the demixing.

After each change of a value, `storeValues` writes the values of the cards into `localStorage` (`VALUES_KEY`), as the
user set them (`userValues`): without the frame rate, and with the value of the user of a locked field. `createSteps`
reads them at the next load (`loadStoredValues`). A new kind of motion correction sets
the template passes of masknmf for that kind (`TEMPLATE_PASSES`): 3 for rigid, 1 for piecewise rigid.

## The tabs

The tab bar at the top of the viewer has one tab for each step but the deconvolution, whose results show in the tab of
the demixing (`tab` of `STEP_CARDS`). The main area shows the images and plots of the active tab only (`layoutTab`):

| Tab | Images (`getTabImages`) | Below the images |
|---|---|---|
| Motion correction | The raw movie. After a run also the motion corrected frames, and the template with the template switch. The patches of the motion correction over the raw and the motion corrected movie. | The shift plots, after a run |
| Compression | The movie that the compression read: the motion corrected frames, or the movie. Then the compressed frames. The region over both. | The plot of the region, after a run |
| Initialization | The local correlation image with its superpixels. Before it, the compressed frames. | None |
| Demixing | The compressed, AC, residual and fluctuating background frames that the movie options choose, with the contours of the signals. | The signal plots, with the fit and the spikes of each signal after the deconvolution |

- The tab of the motion correction shows only for a raw movie that does not start with the compression
  (`getFirstTab`). Else the first tab is the compression.
- `updateTabs` enables the first tab, the tabs of the steps with a result, and the tab of the running step. If the
  active tab is disabled, the first tab becomes active.
- A run activates the tab of its step (`runStep`), the tab of the demixing for the deconvolution. A click on a tab
  activates it (`setActiveTab`).
- All tabs share the view, the slider and the frame.
- The template switch creates the image of the template at its first use (`addTemplateImage`): the template of the
  motion correction, with the colormap of the movie over the range of the template. A loaded file without a template
  disables the switch.

The row below the tab bar shows the options of the view of the active tab, once the tab shows its result
(`updateTabs`):

| Tab | Options |
|---|---|
| Motion correction | The template switch (`show-template`). The window of the rolling mean (`rolling-window`), an odd number of frames, 1 by default and again at each new movie (`loadMovie`): the raw and the motion corrected movie show the mean of the frames around the frame, see "The rolling mean". An even number becomes the odd number after it. These options show also before the first run. |
| Compression | The lasso switch (`lasso`): a drag on an image draws a polygon around the pixels of the region, in place of a pan. |
| Initialization | The radius r of the squares of the superpixels, 0 to 10 pixels, 2 by default: squares of 2 r + 1 pixels. The alpha of their colors, 0 to 1. `drawSuperpixels` draws the squares again at each change. |
| Demixing | The "movie options" button (`movie-options-button`): it opens a menu with a switch for each image of the demixing tabs (`changeMovieOptions`): compressed, demixed reconstruction, residual and fluctuating background (U q0 q1[:, t], the ring term of the frame, 0 without a ring term). The first three are on by default. The last switch that is on cannot be turned off. Both demixing tabs use the same switches. Escape or a press outside the menu closes it. The contour switch (`show-contours`): the contours of the signals over the images of the tab, on by default. The overlay switch (`overlay-signals`): the traces of the chosen signals in one subplot with a legend, in place of one subplot each. The compressed switch (`show-compressed`): under each trace, the mean of the compressed movie over the support of the footprint, see "The signal plots". |

The crosshair switch (`crosshair`) is at the end of the row in every tab. With it, the pointer over an image draws a
crosshair in every image of the tab: a horizontal and a vertical line through the center of the pixel under the
pointer, across the whole image (`drawCrosshair`, three.js line segments). At the top right of the image under the
pointer, the label `crosshair-pixel` gives the row and the column of that pixel, from 0: "row 12, col 34". `render`
draws both again, so they follow a pan or a zoom. They go when the pointer leaves the images. The image box holds the
pixel in its `data-crosshair` attribute, "col,row", for the tests.

Each overlay shows in the tab of its step only (`placeImages`): the patches in the tab of the motion correction, the
region in the tab of the compression, and the contours in the tab of the demixing.

Each image has a title above it (`IMAGE_TITLES`): "Raw" ("Movie" for a float32 movie), "Motion corrected", "Template",
"Compressed", "Initialization", "Demixed reconstruction" for the AC frames, "Residual", and "Fluctuating background".

## The state of `main.js`

| Variable | Holds | Set by |
|---|---|---|
| `adaptersListed` | A promise of the entries of the device menu: `{ powerPreference, label, configKey }` each. | `listAdapters`, at the load of the page |
| `adaptersTuned` | A promise that resolves when the tuning ends, after the close of the Safari notice and the first-visit dialog if they show. | `prepareTuning`, at the load of the page |
| `device` | The `GPUDevice` of the computations and of three.js. | `loadMovie`, at the first drop |
| `renderer` | The `THREE.WebGPURenderer` of the image canvas, on `device`. | `loadMovie`, at the first drop |
| `scene`, `camera` | The three.js scene and its `OrthographicCamera`. | `loadMovie`. `resize` sets the left and right of the camera. |
| `movie`, `movieName` | The movie of the steps: `sourceMovie`, or a `MovieView` of its spatial crop and its temporal subset. Its name, with the path of the array in an HDF5 file or a folder. | `loadMovie`, `applySelection` |
| `sourceMovie`, `spatialCrop`, `temporalSubset` | The movie of the file or folder: the `TiffMovie`, the `ScanImageTiff` of a ScanImage file, the `Hdf5Movie` or `ZarrMovie` of an array of an HDF5 file or a zarr folder, or the `AviMovie` of the AVI files of a folder. The spatial crop `{ top, left, height, width }` and the temporal subset `[first, stop]` of `movie`, each `null` for all of it. | `loadMovie`, `applySelection`, `clearMovie` |
| `cropSelector`, `subsetSelector`, `subsetMovie`, `cropButton`, `subsetButton` | The `CropSelector` and the `SubsetSelector` while their buttons are on, else `null`, and the movie with the spatial crop and all frames of the file, which the image of the movie shows while the subset selector is on. The buttons "Spatial crop" and "Temporal subset" of the card of the motion correction. | `toggleSpatialCrop`, `toggleTemporalSubset`, `closeSelectors`; the buttons `createSteps` |
| `opening`, `exporting` | `true` while `loadMovie` opens a movie, and while `downloadDemixingResults` writes the HDF5 file of the results. | `loadMovie`, `downloadDemixingResults` |
| `raw`, `imageNames` | Whether the movie is a raw movie, of 8-bit or 16-bit integers. The names of the images of the row: `RAW_IMAGE_NAMES` for a raw movie, else `IMAGE_NAMES`. | `loadMovie` |
| `movieTexture`, `movieRange` | The `r32float` texture of the movie frame that the movie image shows, and the contrast range of the movie image. | `addMovieImage`, `loadMovie`. `showFrame` writes the texture. |
| `cards`, `exportButton`, `exportResultsButton` | The `StepCard` of each step by step, the export button of the card of the motion correction, and the export button of the card of the demixing. | `createSteps` |
| `firstStep` | The first step of the start dialog: `"motionCorrection"` or `"compression"`, or `null` before the dialog. | `chooseStart` |
| `running` | The step that runs, or `null`. | `runStep` |
| `runs` | The last run of each step by step: `{ values, detail }`, the values of the card at the run and the text after the status. `null` without a result. | `runStep`, `prepareRun`, and `compress` for the shifts that it estimates |
| `gpuStep` | The index in `STEP_ORDER` of the last step that ran on the GPU since `clearImages`, -1 after it. | `prepareRun`, `clearImages` |
| `motionCorrection` | The motion correction of the raw movie: the result of `motionCorrect`, of `compress` or of `loadMotionCorrection`, on the CPU, or `null`. | `showMotionCorrection`, `prepareRun` |
| `compression`, `compressionBuffers` | The result of `compress` on the CPU, and its `CompressionBuffers` on the GPU, if the later steps run in the GPU memory: after an out-of-core compression the result of `toCompression`. If they run out of core, the `OutOfCoreCompression`, also that of `writeCompressionFile`. | `showCompression`, `prepareRun` |
| `outOfCoreCompression`, `outOfCoreFrames`, `fileTrace` | The `OutOfCoreCompression` of the last out-of-core compression or of `writeCompressionFile`, or `null`. While V stays in its file: the `OutOfCoreFrames` of the compressed image, those of the demixing tab, and the trace of the region after the compression, `{ pixels, buffer, getValue }`. | `compressOutOfCore`, `writeCompressionFile`, `showFileCompression`, `computeMovieTraces`; `prepareRun`, `clearImages` and `clearMovie` remove them |
| `region`, `movieTrace` | The region of the compression tab, the indices of its pixels in the field of view as a sorted `Uint32Array`, or `null`, and the last trace of the movie before the compression, `{ pixels, values }`. Both stay for a new run of a later step. | `setRegion`, `computeMovieTraces`, `prepareRun`, `clearMovie` |
| `regionOverlay`, `regionTraces` | The overlay of the region over the images of the compression, and the `RegionTraces` of the compression. | `showCompression` |
| `requestedTrace`, `tracing` | The region whose trace before the compression `setRegion` asked for during the computation of another one, and the promise of those computations. | `setRegion`, `computeMovieTraces` |
| `lasso` | A drag with the lasso: the index of its image in the row, its points in the field of view and on the page, or `null`. | `startPan`, `pan`, `endPress` |
| `corrected` | The `MotionCorrectedFrames` of the motion correction. | `showMotionCorrection` |
| `projectionImages` | The projections of the movie images, by the step whose run computed them, then by the name of the image: `{ mean, max }` of the raw and the motion corrected movie, `{ max }` of the others, `Float32Array`s on the CPU. See "Projections". | `motionCorrect`, `compress`, `filterCompression`, `computeDemixingMaxImages`; `prepareRun` and `clearMovie` remove them |
| `projectionSwitches` | The switches of the projections that are on, `"kind name"` each, see "Projections". | The switches of `placeImages`, `clearMovie` |
| `rolling` | The `RollingFrames` of the tab of the motion correction with a window of more than one frame, or `null`. | `showMovieFrames`, `clearImages` |
| `shiftTraces` | `[rows, columns]`, two `Float32Array`s: the row and the column shift of each frame. For piecewise rigid shifts, the mean over the patches. | `showMotionCorrection` |
| `vectors` | `{ lines, centers }` of piecewise rigid shifts: the `LineSegments` of the vectors, and the center `[row, column]` of each patch. Else `null`. | `showMotionCorrection` |
| `activeTab`, `imageNames` | The step whose tab is active, and the names of the images of that tab in their row. | `setActiveTab`, `updateTabs`, `layoutTab` |
| `shiftPlots`, `regionPlots`, `signalPlots` | The `LinePlots` of the shifts of the motion correction, of the traces of the region and of the traces of the chosen signals, on the device of the computations. | `loadMovie`, at the first drop |
| `chosenPatches`, `hoveredPatch` | The patches with a subplot, in the order of their subplots, and the chosen patch under the pointer, or `null`. A patch is its index in the patch grid. | `choosePatch`, `hoverPatch` |
| `patchOverlay`, `patchOption` | The overlay of the patches over the raw and the motion corrected movie, and the "show patches" switch of the card of the motion correction (`addOption` of `steps.js`). | `addMovieImage`, `createSteps` |
| `templateTexture` | The texture of the template of the motion correction. | `addTemplateImage` |
| `colormapTextures`, `colormapChoices`, `colormapMenu` | The colormap textures by name, the colormap that the user chose for each image by its name, and the colormap menu. The choices come from `localStorage` (`COLORMAPS_KEY`) at the load of the page. | `getColormapTexture`, `setImageColormap` |
| `images` | Per image name: `{ mesh, vmin, vmax, colormap, overlays, colorbar }`. | `addImage` |
| `colorbarSpan` | The width of a colorbar in the units of the scene, pixels of the movie. | `resize` |
| `view` | A vec4 uniform: first column, first row, width and height of the view, in pixels. | `loadMovie`, `zoomImages`, `pan` |
| `frames` | The `DemixingFrames`. | `showCompression` |
| `demixer` | The `Demixer`, or the `OutOfCoreDemixer` of a compression whose later steps run out of core, after the first initialization. | `computeInitialization`, `createDemixer` |
| `signals` | The `SignalBuffers` that the AC and residual images show, or the `OutOfCoreSignalBuffers` of an `OutOfCoreDemixer`. | `showSignals` |
| `deconvolution` | `{ deconvolver, signals }` of the last deconvolution: its `Deconvolver`, whose outputs stay on the GPU, and the `SignalBuffers` that it deconvolved, or `null`. | `deconvolve`, `removeDeconvolution`, `clearImages` |
| `rois` | `{ signals, contours, centers, values }` of the signals of the last contours. | `updateRois` |
| `chosenSignals`, `hoveredSignal` | The chosen signals in the order of their choice, `{ signal, color }` each, `color` the index of its color in `GLASBEY_LIGHT`, and the chosen signal under the pointer, or `null`. | `chooseSignal`, `hoverSignal`, `showSignals`, `clearImages` |
| `signalLines` | The buffer of the lines of the signal plots, see "The signal plots", or `null`. | `updateSignalPlots`, `clearImages` |
| `contourOverlay`, `superpixelOverlay` | The overlays `{ data, texture }`. | `showCompression`, `showSuperpixels` |
| `localCorrelationTexture` | The texture of the local correlation image of the last initialization. | `showSuperpixels` |
| `t`, `requestedFrame`, `showing` | The frame that the images show, the last frame that `showFrame` got during the read of a frame, and the promise of the frames that `showFrame` reads. | `showFrame` |
| `clearCount` | The number of calls of `clearImages`. An async step that started before a clear stops when it sees another number. | `clearImages` |

`clearMovie` sets the state of the movie to its first values. The device, the renderer, the colormaps, the kernel
configs and the values of the cards stay, except the frame rate.

## What each action does

### The load of the page: `listAdapters()`

WebGPU gives no list of the adapters. It gives one adapter for each power preference. `listAdapters` requests the
adapter of `high-performance`, then the adapter of `low-power`. If the information, the limits and the features of the
two adapters are equal, the menu shows one entry for them. Firefox gives no names of adapters, but the limits of two
different GPUs differ.

| Adapters | Entries of the device menu |
|---|---|
| None, or no WebGPU | None. `listAdapters` disables the menu, and the status says that the browser has no WebGPU or no adapter. Without an adapter, `listAdapters` opens the WebGPU notice, unless the Safari notice is open. Without WebGPU, the inline script of the notices opened one of them before. |
| One | One entry: the name of the adapter, or "the only adapter" if the browser gives no name. |
| Two | "high performance" and "low power", each with the name of its adapter if the browser gives one. |

The name of an adapter is its `description`. If the description is empty, the name is the `vendor` and the
`architecture` or `device`. Firefox gives none of them. The value of each entry is its power preference.

`listAdapters` returns the entries. Each entry holds the text of the menu as `label`, and the key of the stored config
of its adapter as `configKey`, see `getAdapterKey` in `docs/computation.md`. The menu shows the default adapter, the
power preference in `localStorage` (`DEFAULT_ADAPTER_KEY`), if one of its entries has it; else its first entry. Each
change of the menu stores its value as the new default adapter.

### The first-visit dialog: `prepareTuning(adapters)`

`prepareTuning` starts after the close of the Safari notice, if it shows. If one or more adapters have no stored config,
`prepareTuning` first shows the first-visit dialog (`first_visit_dialog.js`, `first-visit`). The tuning waits for its
begin button:

| Part | Content |
|---|---|
| Warning | At the top, in an orange box (class `dialog-warning`, the colors `--warning` and `--warning-soft` of `theme.css`): "Note: This app is unpolished and might crash your browser. If you have important unsaved work open in other browser windows/tabs you might lose it." |
| Text | "GPU kernel parameters must be tuned the first time you use this web app. This determines the optimal performance parameters for your specific hardware. This takes about 30 seconds per GPU." and "Please close any programs or browser tabs that are currently using the GPU before you begin tuning." |
| Default GPU | One choice for each entry of the device menu, the entry of the menu chosen first. Its title is the text of the entry: the name of the GPU where the browser gives one, as Chrome does, else the power preference, as in Firefox. Its text: "usually the integrated GPU" for low power, "often the dedicated GPU" for high performance, "the only GPU that this browser gives" for one entry. |
| Firefox | In other browsers, except on a Mac: "We recommend Firefox: it reads movie files about 2.5 times faster than Chrome." |
| Begin (`begin-tuning`) | Closes the dialog. Its choice becomes the entry of the device menu and the default adapter in `localStorage`. Then `tuneAdapters` tunes. |

Escape does not close the dialog. A visit with a stored config for each adapter shows no dialog, also without a default
adapter. "tune again" removes the stored configs, so the reload shows the dialog again, with the default adapter chosen
first.

### The tuning at the first visit: `tuneAdapters(adapters)`

After the first-visit dialog, `tuneAdapters` tunes the kernels of each adapter that has no stored config. For each
adapter, it does these steps:

1. It shows the tuning overlay.
2. `createDevice` creates a device of the adapter for the tuning. `setDevice` gives it to the computations.
3. `preloadShaders(TUNING_SHADERS)` fetches the kernels of the tuner.
4. `tuneKernelConfig` measures the config. Its `onProgress` writes the adapter and the part into the overlay and sets
   the progress bar.
5. Two error scopes catch the validation errors and the out-of-memory errors of the tuning. If there is an error, the
   tuning of the adapter failed.
6. `saveKernelConfig` stores the config.
7. `tuningDevice.destroy()` frees the device and all its buffers.

A failed tuning writes an error into the status and stores no config. The kernels of the adapter then use the default
config, and the next load of the page tunes the adapter again. At the end, `tuneAdapters` hides the overlay and enables
the tuning button.

The tuning of the Radeon 780M and the RTX A1000 together took 27 to 29 s in Firefox. A second load of the page finds the
stored configs and does not tune.

### A drop: `openDrop(entry, files)`

The drop listener gives `openDrop` the entry of the first dropped item and the dropped Files. The browser gives them
only during the event.

| Dropped item | What `openDrop` does |
|---|---|
| A folder | `getDroppedFolder` reads the Files of the folder and of its subfolders. A folder with AVI files opens as the AVI files of a Miniscope: `AviMovie.list` gives each folder with AVI files as an array. Another folder opens as a zarr folder: `ZarrMovie.list` gives its arrays. |
| A `.h5` or `.hdf5` file | `Hdf5Movie.list(file)` gives its datasets. If the file holds masknmf's motion correction, `openMotionCorrection(file)` loads it for the open raw movie that starts with the motion correction. |
| Another file | `loadMovie` opens the file as a `ScanImageTiff` if `isScanImageTiff(file)` is `true`, else as a `TiffMovie`. |

For a folder or an HDF5 file of a movie, `chooseArray` opens its array of 3 dimensions of 8-bit or 16-bit integers or
float32 values. If there are several such arrays, the status shows "name holds N arrays: choose the
dataset", and the start dialog shows the dataset menu (`startDialog.chooseArray`). An entry shows the path, the shape
and the dtype of an array. A choice opens that array with `loadMovie`. If there is no such array, the status shows an
error.

`isBusy()` is `true` while a movie opens, while a step runs and while the page writes the HDF5 file of the results. A
drop during this time shows "wait for the end of the running step, then drop the file again".

A test cannot give the entry of a folder. So `dropFile` of `tests/helpers.mjs` drops the Files of an input with
`webkitdirectory`. `getDroppedFolder` reads the paths of these Files in the folder from `webkitRelativePath`.

### A new movie: `loadMovie(name, openMovie)`

1. At the first drop only, `loadMovie` waits until `listAdapters` and `tuneAdapters` end. While the tuning runs, the
   status shows "waiting for the kernel parameters...". Then `createDevice` requests the adapter of the chosen power
   preference. It requests a device with all limits and all features of the adapter. `main.js` disables the device
   menu and "tune again".
2. `createDevice` shows each uncaptured WebGPU error and the loss of the device in the status and in the error dialog.
   It does not show the loss of a device that the page destroyed.
3. `setKernelConfig` sets the stored config of the adapter, or the default config if there is none. Then
   `setDevice(device)` gives the device to the computations.
4. `preloadShaders` fetches all WGSL files of the computations from `../../kernels/`.
5. `main.js` creates the renderer on the image canvas and the device, and the two colormaps.
6. If a movie is open, `clearMovie()` clears it, see "A drop of a new movie: `clearImages()` and `clearMovie()`".
7. `openMovie()` gives the movie: a `TiffMovie`, a `ScanImageTiff`, an `Hdf5Movie`, a `ZarrMovie` or an `AviMovie`, the
   movie of the steps and `sourceMovie`. A movie whose `dtype` is not `"float32"` is a raw movie.
8. The frame rate of the movie, or `null`, goes into the card of the compression. `main.js` hides the drop zone and
   shows the viewer.
9. `showMovie()` creates the scene and the camera, and sets the view to the whole field of view. The contrast range of
   the movie image, `movieRange`, is the minimum and maximum of 10 frames spread over the movie. `addMovieImage()`
   creates the movie texture with `createTexture`, and adds the movie image and its colorbar. The cards check their
   values against the movie, and `main.js` calls `resize()` and shows frame 0. A new spatial crop or temporal subset
   shows its movie with `showMovie()` too.
10. The status shows "name: N dtype frames of H x W pixels". For an HDF5 file or a folder, the path of the array
    follows the name.
11. `chooseStart(name)` opens the start dialog, see the next section.

Steps 1 to 5 occur at the first drop only. A drop closes an open start dialog first.

### The start dialog: `chooseStart(name)`

`startDialog.chooseStart(name, movie, raw, pipeline)` shows the name of the movie, its frames, frame size, dtype and
size. The frame rate input shows the frame rate of the file, if it gives one. "Start" stays disabled until the frame
rate is above 0. The dialog offers the two pipelines, first the pipeline of the last movie, and two first steps:

| First step | For | Effect |
|---|---|---|
| Motion correction | A raw movie only, its default | The motion correction can run. Without a run of it, the compression estimates the shifts with the values of its card. |
| Compression | Both kinds of movies, the default of a float32 movie | The card of the motion correction shows "skipped". The compression compresses a raw movie as it is. |

When the dialog opens, and at each choice of a pipeline or a first step, the dialog compares the movie with the
smallest movie of the pipeline and the first step (`getMovieLimits` of `parameters.js`). That is the smallest height,
width and number of frames for which the checks of the cards (`checkStep`) find no errors with the values of the cards
(`getStepValues` of `main.js`), and at least 10 frames. A smaller movie opens the error dialog with these limits and
the size of the movie, and the note of the start dialog repeats them. "Start" stays disabled until the choices fit the
movie. With the defaults:

| Pipeline | First step | Smallest movie | Set by |
|---|---|---|---|
| Two-photon | Motion correction or compression | 40 x 40 pixels, 10 frames | The patch size of the initialization and of the demixing, 40 x 40 pixels |
| One-photon | Motion correction | 101 x 101 pixels, 25 frames | The minimum patch size of the piecewise rigid motion correction, 100 x 100 pixels, and the global filter: rank 20 with 5 oversamples |
| One-photon | Compression | 50 x 50 pixels, 25 frames | The patch size of the initialization, 50 x 50 pixels, and the global filter |

With fewer than 10 frames, the two-photon compression found no components, or the demixing found no signals.

"Start" closes the dialog. `chooseStart` sets `firstStep` and the frame rate of the card of the compression. Escape
does not close the dialog. A drop of a new movie closes it.

### A drop of a new movie: `clearImages()` and `clearMovie()`

`loadMovie` clears the open movie before it opens a new one, so a new movie needs no reload of the page. `clearMovie`
first turns the selectors of the spatial crop and the temporal subset off without their selections
(`closeSelectors`), then clears the results of all steps (`clearResults`), which first calls `clearImages`.
`clearImages` does these steps:

1. It waits for the frame that `showFrame` reads.
2. It increments `clearCount` and `roisRequests`, so that the UI does not show the contours of `updateRois` of the
   signals before.
3. `removeImage` removes each image: its meshes leave the scene, three.js disposes of their geometries and materials,
   and its colorbar canvas leaves the page. `clearImages` also disposes of the overlays and of the vectors.
4. The plots remove their subplots (`setSubplots([])`), before the next step destroys the buffers that their lines
   read. The chosen patches and signals go too.
5. `destroyComputations()` destroys the GPU buffers and textures of the computations. Firefox frees the GPU memory of
   a buffer without references only when it collects the buffer.
6. It sets the state on the GPU to `null`, and `gpuStep` to -1. The movie, the region and the results on the CPU stay.

Then `clearResults` removes the files of V and sets the results, the runs, the messages of the cards, the projections
and the frame to their first values. `clearMovie` stops the workers of the movie (`sourceMovie.destroy()`), sets the
movie, the spatial crop and the temporal subset to `null`, clears the frame rate of the card of the compression, and
shows the drop zone.

### The spatial crop and the temporal subset: `toggleSpatialCrop()`, `toggleTemporalSubset()`

The card of the motion correction has the buttons "Spatial crop" and "Temporal subset" (`spatial-crop`,
`temporal-subset`). They choose the pixels and the frames of the file that all steps read. Each button turns its
selector on, and shows `aria-pressed="true"` while it is on. While the selector of the crop is on, its button reads
"Set spatial crop", which sets the crop of the rectangle, beside the button "Clear spatial crop"
(`clear-spatial-crop`, `clearSpatialCrop`), which turns the selector off and clears the crop. A second click on
"Temporal subset" sets the subset. `updateSteps` enables them for a movie that
starts with the motion correction, while no step runs, one at a time. A movie that starts with the compression skips
the card, so it gets no crop or subset. While a selector is on, no step can run (`canRun`), only the first tab is
enabled, the tab shows only the image of the movie, without its rolling mean and its plots.

- "Spatial crop" on: the canvas `crop-canvas` covers the images and their colorbars (`CropSelector` of
  `crop_selector.js`). It shows the full frame of the file at the frame of the slider, with the colormap and the
  contrast limits of the image of the movie, fitted to the box of the images, which `resize` sizes for the frames of
  the file. The pixels outside the rectangle of the crop are darker, and its outline is white, with a white square
  handle at each corner. The rectangle starts as the crop of the movie; without one, there is no rectangle. A drag of a
  handle moves its corner, the opposite corner fixed. A drag outside the rectangle, without one, or over a rectangle of
  the whole frame draws a new one from the pixel where it starts, and a drag inside a smaller rectangle moves it, in
  whole pixels within the frame. The cursor shows a resize over a handle and a move inside the rectangle. The rectangle
  has at least the height and the width of the smallest movie of the pipeline with the values of the cards
  (`getSelectionLimits`, `getMovieLimits`), for example 40 x 40 pixels in the two-photon pipeline.
- "Temporal subset" on: the bar `subset-bar` below the slider (`SubsetSelector` of `subset_selector.js`): a range
  selector of two handles, the range inputs `subset-start-handle` and `subset-stop-handle` over each other, and the
  spinboxes "start" and "stop" (`subset-start`, `subset-stop`). The frames start:stop are the subset, stop excluded, as
  in a Python slice, at least the frames of the smallest movie of the pipeline, at least 10. A handle stops at that
  distance from the other one, and a spinbox takes the nearest value that fits. The handles and the spinboxes always
  show the same values. The slider spans all frames of the file, and the image of the movie shows them with the
  spatial crop (`subsetMovie`).
- "Set spatial crop", "Clear spatial crop" or a second click on "Temporal subset": `applySelection(crop, subset)`
  applies the selection: no rectangle, the whole frame, a clear or all frames give `null`.
  If the crop or the subset changed, it clears the results of all steps (`clearResults`), as a drop of a new movie
  does, makes the movie of the steps a `MovieView` of the file (`io/movie_view.js`), or the movie of the file without
  a crop and a subset, and shows it from its first frame (`showMovie`). The values of the cards, the pipeline and the
  frame rate stay. Without a change, the page shows the movie again as before the selector.

The crop and the subset belong to the movie: a new movie starts without them (`clearMovie`), and the page does not
store them for the next visit. The exported files describe the movie of the steps, without the crop or the subset. A
dropped motion correction must have the frame size (`openMotionCorrection`) and the frames (`MotionCorrection`) of the
movie of the steps, else its drop shows an error.

### A run of a step: `runStep(step, run)`

The run button of a card calls `runStep` with the function of its step. `runStep` does these steps:

1. It sets `running`, which disables all run buttons and the form of the card, and makes the tab of the step active.
   The tab stays blank until the end of the run: no images, titles, options and plots (`isBlankTab`). The tab of a
   pass of the demixing shows its frames while it runs, without interactions: the class `locked` of the viewer takes
   the pointer away from the images, their colorbars, the options of the view and the plots (`theme.css`), and
   `updateTabs` disables the slider and the playback. After the run, `layoutTab` shows the results of the step.
2. `prepareRun(step, card)` drops the results of the step and of the steps after it, see below.
3. `run(values, card)` runs the step with the values of its card. It shows its progress in the card and in the
   status (`showStepProgress`). It returns the status, the text after the status of the card, and the message of the
   card.
4. `runs[step]` keeps the values of the card after the run. A later change of a value marks the step "out of date".
5. An error shows in red in the message of the card, and in the status: "no signals: ..." for a
   `NoSignalsDetectedError`, else "error: ...". The console gets a `NoSignalsDetectedError` as a warning, because the
   values of the step cause it, and other errors as errors, which `ui_test.mjs` counts. Other errors also open the error
   dialog with their stack traces. The step then has no result.
   A failed step can leave a part of its results, so `gpuStep` becomes the number of steps: the next run of any step
   frees the GPU memory first.
6. It returns the outcome of the run for the usage counts: `done`, `error`, `aborted` or `no signals`.

If the step or a step after it ran on the GPU since the last `clearImages` (`gpuStep`), `prepareRun` frees the GPU
memory of their results before the new run:

1. `clearImages()` frees all GPU memory, and `addMovieImage()` shows the movie again.
2. `showMotionCorrection(motionCorrection)` and `showCompression(compression)` show the results of the steps before
   the step again, from their copies on the CPU.
3. Before the demixing, `computeInitialization` runs the initialization again with the values of its last run. So the
   pass starts from the same signals.
4. It shows frame `t`.

A new initialization before a pass does less. `removeInitialization` removes the signals of the last initialization
from the frames and from the contours, and its local correlation image and superpixels. `initializeSignals` does not
change the demixer, which keeps the local correlation image of the last `madThreshold`. Firefox frees the
`SignalBuffers` of the last initialization when it collects them. A new run of the motion correction drops the motion
correction on the CPU. A new run of the motion correction or of the compression drops the compression on the CPU.

A new deconvolution only removes the last one (`removeDeconvolution`): its lines in the signal plots and its outputs
on the GPU. It reads the traces of the demixing and does not change them, so the demixing keeps its GPU memory.

### An error: the error dialog

An error of the page opens the error dialog (`error_dialog.js`, `error-dialog`), so that the user sees it without the
console of the browser. For each error, the dialog shows what failed, then the error with its stack trace, and after
"Caused by:" the errors of its `cause`. "Copy" copies the text of all the errors. If the browser refuses the copy, the
dialog selects the text. "Close" or Escape closes the dialog and empties it. These errors open it:

| Error | What failed |
|---|---|
| An error of a run of a step (`runStep`), except a `NoSignalsDetectedError` and an abort | the title of the card and "failed", for example "Compression failed" |
| An uncaptured WebGPU error, and the loss of the device (`createDevice`) | "WebGPU error", "The WebGPU device was lost" |
| An error of the tuning of an adapter (`tuneAdapters`) | "Could not tune the kernels of" the adapter, with a note: the kernels use their default parameters until the next visit |
| An error of the opening of a movie, of a drop, of the highpassed image, of an export or of the traces of a region | "Could not open the movie", for example |
| An error of the contours of new signals (`showSignals`), which does not stop the step | "Could not compute the contours of the signals" |
| An exception that no code of the page catches, also in a promise | "Unexpected error" |
| A movie too small for the pipeline and the first step of the start dialog, with no error text: a note with the limits and the size of the movie | "This movie is too small for the" pipeline "pipeline" |

The console gets each of these errors too, except the movies that are too small. The status shows them too, except the
errors of the contours, the exceptions that no code catches and the movies that are too small. While the dialog is
open, a new error adds a section below the others, and the same error again counts its repeats. After 20 sections, the
dialog only counts the other errors. A new error also puts the dialog on top of a modal dialog that opened after it,
such as the start dialog after a drop: `show` opens it again when the focus is outside it.

### The motion correction: `motionCorrect(values, card)`

1. `createMotionCorrector(values)` creates a `RigidMotionCorrector` with `maxShifts`, or a
   `PiecewiseRigidMotionCorrector` with `minimumPatchSizes`, `overlaps`, `maxRigidShifts` and `maxDeviationRigid`, as
   the kind of the card chooses. Both get masknmf's `frame_batch_size` of 300 (`FRAME_BATCH_SIZE`).
2. `computeTemplate(corrector, values.templatePasses, card)` runs `corrector.computeTemplate(movie, { numIterations })`.
   The progress bar of the card moves without a value during the first template, then counts the steps.
3. `MotionCorrectionProjections(movie, corrector).motionCorrect()` estimates the shifts. In the same read of the raw
   movie, it computes the mean and the max projections of the raw and the motion corrected movie, into
   `projectionImages.motionCorrection` by the names of their images, `movie` and `corrected`. The frames before the
   last change of masknmf's window are read again. If the raw frames of a batch do not fit one part of the corrector
   (`getEstimationBytes`), `corrector.motionCorrect(movie)` estimates the shifts without the projections. The progress
   bar counts the frames. With the metrics switch of the card (`metrics`), both pass `metrics: true` to the corrector,
   which computes the metrics of the motion correction in the same read (`MotionCorrectionMetrics`, see
   `computation.md`) into `result.metrics`. The metrics make the run several times slower.
4. `corrector.destroy()` frees the GPU buffers of the corrector.
5. `showMotionCorrection(result)` shows the result.
6. The status shows "motion corrected, rigid", or "motion corrected, piecewise rigid, R x C patches". With the metrics,
   the message of the card ends with their summary (`getMetricsSummary`), raw then corrected: "Raw → corrected: mean
   correlation with the template 0.721 → 0.766, crispness 28,840 → 38,660, mean flow norm 552 → 91.9 px". The
   crispness is that of the mean image, and the flow norm the mean of the norms of the flows of the averaged frames.

`showMotionCorrection(result)` does these steps:

1. It creates `MotionCorrectedFrames(movie, result)`. `computeVminVmax()` gives the minimum and maximum of 10 motion
   corrected frames, the contrast range of the motion corrected image.
2. `addImage("corrected", ...)` adds the motion corrected image right of the movie image.
3. `getShiftTraces(result)` gives `shiftTraces`. With piecewise rigid shifts, `createVectors` adds the vectors.
4. It shows frame `t`.

### A drop of a motion correction: `openMotionCorrection(file)`

With a raw movie open that starts with the motion correction, a drop of masknmf's HDF5 file of a motion correction
loads it (`loadMotionCorrection`), as a run of the motion correction (`runStep`). `Hdf5Movie.list` finds such a file by
its group `RigidRegistrationArray` or `PiecewiseRigidRegistrationArray`. For example, masknmf's
`RigidRegistrationArray.export` writes such a file in Python. Without such a movie, the status shows "name holds a
motion correction: start its raw movie with the motion correction". If the file has a template of another size than
the movie, the card shows an error. Else `showMotionCorrection` shows it, the card gets the kind of its shifts and
the status "done · loaded", and the status shows "name: the rigid motion correction of N frames". A file of the export
with the group `metrics` also gives the metrics: the switch of the card turns on, the message ends with their summary,
and the shift plots show their subplots.
`MotionCorrection` checks the number of frames. A later file replaces the motion correction, and the results after
it.

### Export of the motion correction: `downloadMotionCorrection()`

`exportMotionCorrection(motionCorrection)` gives the bytes of masknmf's HDF5 file. With the metrics, the file also
has the group `metrics`, which masknmf does not read: `correlations`, `mean_images`, `correlation_images`, `crispness`,
`flow_norms`, `flow_magnitudes` and `flow_magnitude_images`, each with the raw frames at index 0 and the motion
corrected frames at index 1, and `border`, the rows and the columns left out at each edge. The names are those of the
Python version. The page downloads them as `<movie name>_motion_correction.hdf5`. `updateSteps` disables the export
button without a motion correction, and for a loaded file without a template.

### The compression: `compress(values, card)`

1. `main.js` makes the compression detrender with `getSplineDetrender(nFrames, values.frameRate, 40, 25, 0.3)`: a
   window of 40 s, a knot every 25 s, a smoothing of 0.3 s. The `Compressor` gets `blockSizes`, `maxComponents`,
   `simConf`, `maxConsecutiveFailures` and `computeNormalizer` of the card.
2. `compressor.fitsGpuMemory(movie, { corrected, weighted })` measures whether the compression holds the movie in the
   GPU memory: one row group of one row of blocks of all frames and the buffers of a stage, as `compress` lays them
   out (`_measureLayout`). If not, `compress` calls `compressOutOfCore(values, card, true)`, see "The out-of-core
   compression". With blocks whose width is not a multiple of 4, or with "compute normalizer" off, it stops with an
   error instead: "This movie does not fit in GPU memory, so it needs out-of-core compression. Out-of-core
   compression needs a block width that is a multiple of 4 and compute normalizer turned on."
3. For a raw movie with a motion correction, the option `{ motionCorrection }` gives its shifts to the compression.
   For a raw movie without one that starts with the motion correction, `createMotionCorrector` creates the corrector
   of the values of the card of the motion correction, and `computeTemplate` computes its template with the progress
   bar of the card of the compression. The option `{ motionCorrector }` gives it to the compression, which estimates
   the shifts. A movie that starts with the compression gets no option: a raw movie is compressed as it is.
4. `compressor.compress(movie, 0, { onProgress, ...options })` compresses the movie. `onProgress` writes the step to
   the card and the status.
5. `logChecksums` writes the rank, the times and three sums to the console, to compare with the Python version.
6. For the shifts that the compression estimated, `showMotionCorrection(compression.motionCorrection)` shows them, and
   the card of the motion correction gets the status "done · in the compression".
7. `showCompressionResult(compression, values, card)` shows the compression, see "The steps after the compression".

### The steps after the compression: the out-of-core switches

The card of each step after the compression with an out-of-core version has the switch "out-of-core" in its first row,
off by default: the filters (`filters-out-of-core`), the initialization (`initialization-out-of-core`), the filtered
demixing (`filtered-demixing-out-of-core`) and the demixing (`demixing-out-of-core`). The motion correction and the
deconvolution have no out-of-core version. Off, the step runs out of core when it does not fit in the GPU memory; on, it
always runs out of core (`isOutOfCore`). The help texts: "Filters V in chunks of frames from a file. Runs this way
automatically when the filters don't fit in GPU memory; turn it on to always use it." for the filters, and "Reads V in
chunks of frames from a file. Runs this way automatically when the demixing doesn't fit in GPU memory; turn it on to
always use it." for the demixing steps, with "The demixing step after it uses the same demixer, so it also runs out of
core." for the initialization.

`isOutOfCore(step)` estimates the GPU memory of the step with the compressions of the page in the GPU memory
(`Demixer.getMemoryBytes`), with the background downsampling factor of the card of its demixing: the filters during
their run (`CompressionFilters.getMemoryBytes`), the initialization with one demixing, beside V of the filtered
compressions in the one-photon pipeline, and the demixing of the one-photon pipeline also with the demixer of the
filtered demixing if it is in the GPU memory. `Demixer.fitsGpuMemory` then gives whether the step fits: V
`[rank, nFrames]` in one storage binding, a window of the local correlation images with at most the frames of
`LocalCorrelationImage.getMaxFrames`, and the estimate at most 80% of the GPU memory that the device can allocate, less
512 MiB (`measureDeviceMemory`). The console says where each step runs.

The initialization and the pass after it (the demixing of the two-photon pipeline, the filtered demixing of the
one-photon pipeline) use one demixer, as in masknmf. So the initialization also runs out of core with the switch of
the pass on, and the pass runs as the initialization ran, or out of core with its switch on. If the switch of the pass
turns on after an initialization in the GPU memory, the pass first runs the initialization again out of core, with
the values of its last run (`prepareRun`).

Before a step runs, `prepareRun` moves V of the compression that it reads where it runs (`moveCompressions`): the
compression, or the filtered compressions for the initialization and the filtered demixing of the one-photon pipeline,
which move together. The page keeps a copy in the GPU memory and one in a file once a step needed it
(`compressionInMemory`, `outOfCoreCompression`, `filteredCopies`), so it writes or reads each V at most once:

- Into a file, `writeCompressionFile` writes V of the compression into the file `v.bin` of the folder of the page
  (`OutOfCoreCompression.fromCompression`), in chunks of the streaming chunk frames of the run of the compression, or
  of 64 MiB of V, and `writeFilteredFiles` writes V of the filtered compressions into `v_global.bin` and
  `v_highpassed.bin`. They ask for persistent storage, outside the click.
- Into the GPU memory, `toCompression` reads V from the file.

When V moved, `prepareRun` frees the GPU memory and shows the results of the steps before again, as after a run of a
later step: `showFileCompression` shows a compression in its file, whose frames `OutOfCoreFrames` computes from the
rows of V and whose region traces come from the file (`fileTrace`), and `showFilters` shows the filtered compressions
in their files, or in the GPU memory with U of the compression on the GPU (`withTemporal` of the buffers of the
demixing tab). The other compressions stay where they are. The demixing of the one-photon pipeline takes the signals of
the filtered demixing from either demixer: `getCustomSignals` gives their footprints and traces in the form of the
custom initialization of its demixer.

After the compression, `showCompressionResult(result, values, card)` puts V where the step after the compression runs
(the filters in the one-photon pipeline, the initialization in the other), with the streaming chunk frames of the card,
and shows it:

1. In the GPU memory, `showCompression` creates `CompressionBuffers` and `DemixingFrames`. `frames.computeVminVmax()`
   gives the minimum and maximum of 10 PMD frames: the contrast range of the compressed, AC and residual images.
   `addImage` adds these three images, which show the textures `frames.pmd`, `frames.ac` and `frames.residual`, and the
   contour overlay of the AC and residual images.
2. Out of core, `showFileCompression` shows it from the file.
3. `computeMaxImages(frames, card)` computes the max projection of the compressed movie
   (`DemixingFrames.computeMaxImages`), from the file if V is there, into `projectionImages.compression`, with the
   progress in the card. The console shows its time, which the time of the run includes.

### The out-of-core compression: `compressOutOfCore(values, card, automatic)`

`compress` calls `compressOutOfCore` for a movie that does not fit in the GPU memory (`automatic`), and always with the
switch "out-of-core" in the first row of the card of the compression on. The switch is off by default. Its help text:
"Compresses the movie in chunks of frames and saves V to a file. Movies too large for the GPU memory use it
automatically; turn it on to always use it." The advanced field "streaming chunk frames" shows with the switch on.
Off, its default, the compression takes a chunk from the free GPU memory. Out of core, the blocks need a multiple of 4
columns, and "compute normalizer" must be on (`checkStep` with the switch on, `compress` without it).

1. With the switch on, the click of the run asks the browser for persistent storage (`requestPersistentStorage` in
   `out_of_core/v_file.js`), because the browser shows its prompt only in a click. Without the switch,
   `compressOutOfCore` asks at its start, outside the click. Without persistent storage, Firefox allows 10 GiB for the
   site. Nothing waits for the answer.
2. `compressOutOfCore` removes the files of V of the page (`removeVFiles`) and opens the folder of the page in the
   origin private file system (OPFS) of the site (`checkVFolder`). A window without OPFS, such as a private window,
   stops the run at once: "This window cannot store the V file: browser storage is off, as in a private window."
3. `OutOfCoreCompressor.compress` runs with the values of the card, an `OutOfCoreDetrender` of the compression
   detrender of the pipeline (`getSplineParameters`), and the motion correction as `compress` gives it. V goes to the
   file `v.bin` of the folder (`VFile`). A file larger than the space left for the site stops the run, for example:
   "The V file needs 12.3 GiB of browser storage, but this site can store only 9.8 GiB more. Allow this site to use
   persistent storage, or free disk space, then run the step again." An error or an abort removes the file.
4. `showCompressionResult` shows the compression where the step after it runs, see "The steps after the compression":
   in the GPU memory with V read from the file, or from the file.

Each page has its own folder in OPFS, `fastophys-v-` and a random UUID, and holds a Web Lock of its name while it
lives. The files of V of the page go when a new movie opens (`clearMovie`) or the compression runs again
(`prepareRun`). At its load, a page removes the folders whose lock no page holds (`removeStaleFolders`): those of the
pages before a reload, a close or a crash.

### The steps out of core

With V in its file, a step after the compression runs out of core, with the same card, values, statuses and tab:

| Step | Computation |
|---|---|
| Filters | `OutOfCoreFilters` in place of `CompressionFilters` (`filterCompression`): the global signal filter subtracts the global signal where the highpass reads V, and the spatial highpass writes its V into the file `v_highpassed.bin` of the folder of the page. The click of the run asks for persistent storage, as that of the compression with its switch on. `showFilters` shows both from their files (`OutOfCoreFrames`). |
| Initialization, demixing | An `OutOfCoreDemixer` in place of the `Demixer` (`createDemixer`). Its local correlation images come from the windows of the `Demixer` (`getWindowFrames`), so the demixing detrender is that of a window (`getDemixingDetrender`). Its signals hold their traces in the memory of the page: `OutOfCoreSignalBuffers` gives them to the frames, the contours and the plots (`getInitializedSignals`, `getDemixerSignals`). |
| Deconvolution | As after `compress`: the traces of the signals of the last pass in one storage buffer (`OutOfCoreSignalBuffers.getTracesBuffer`). |
| Export | `OutOfCoreDemixer.getResults` with the demixing detrender, then the HDF5 file as after `compress`, with V from its file. |

### The initialization: `initialize(values, card)`

`computeInitialization(values, card)` does these steps:

1. The progress bar of the card moves without a value.
2. At the first initialization, `Demixer.create(compressionBuffers, compression, { frameBatchSize: 300, windowFrames
   })` prepares the demixing (`createDemixer`), with `windowFrames` the optional value "correlation window frames" of
   the card, `null` when its switch is off. An initialization with other windows than those of the demixer frees the
   GPU memory first and makes a new demixer (`hasInitializationWindows` in `prepareRun`). The demixer of the demixing
   of the one-photon pipeline gets the value of the last run of the initialization (`getStepWindowFrames`).
3. `getDemixingDetrender()` makes the demixing detrender, `getSplineDetrender(windowFrames, frameRate, 20, 20, 0.3)`
   at the frame rate of the last run of the compression, for the frames of a window of the local correlation images
   (`demixer.windowFrames`, `getWindowFrames`): without a value in the card, all frames of a movie of at most 20,000
   frames, else 10,000.
4. `demixer.initializeSignals({ ...values, detrender, onProgress })` gives the first signals, with
   `madCorrelationThreshold`, `sign`, `madThreshold`, `minPeakDistance`, `residualThreshold` and `patchSize` of the
   card. For a movie of more frames than a window, the local correlation image is the largest value of each pixel over
   the images of the windows, which overlap by half, as in the Python version. `onProgress` writes the
   progress into the card (`showStepProgress`). During the local correlation image, the message is "initializing: local
   correlation image, window i of n...", and the progress bar shows the windows done, with the bands of the current
   window that the GPU has run. After the peaks, the message is "initializing: pure superpixels...". Out of core, the
   progress bar then shows the frames of V read, else it moves without a value. An abort stops the initialization at
   the next report, except at the report of a band, which comes after the GPU work, outside the run.
5. `showSignals` shows them. The initialization does not wait for their contours.
6. `showSuperpixels` adds the image of the initialization with its superpixel overlay.

The status shows "initialized, n signals". The message of the card shows the number of pure superpixels and of all
superpixels.

### The demixing: `demix(values, card)`

1. `getDemixingDetrender()` makes the demixing detrender.
2. `demixer.demix(signals, { ...values, sign, detrender })` returns the async generator of the pass, from the signals
   of the initialization, with the values of the card and the `sign` of the last run of the initialization.
3. After each `await iterations.next()`, `main.js` updates the UI. See the next section.
4. When the generator ends, `main.js` computes the contours of the final signals and waits for them.
5. `computeDemixingMaxImages("demixing", card)` computes the max projections of the AC, residual and fluctuating
   background frames of the final signals into `projectionImages.demixing`. The one-photon pipeline does the same after
   its filtered demixing (`projectionImages.filteredDemixing`), and after its filters for the frames without the global
   signal and the highpassed frames (`projectionImages.filters`). The time of the run includes them.
6. The status shows "demixed, n signals". The progress bar disappears. `main.js` destroys the detrender.

Errors stop the pass. A `NoSignalsDetectedError` shows "no signals: ...", other errors "error: ...". A new run of the
demixing runs the pass again from the same initialization, see "A run of a step".

### The UI updates after each iteration

| Case | What `main.js` does |
|---|---|
| `demixer.signals` is the object that the UI shows | `frames.setSignals(signals)`, so that the AC and residual frames show the new values, and `signalPlots.refresh()`, so that the plots show the new traces of the chosen signals, from their buffer on the GPU. |
| `demixer.signals` is a new object | `showSignals(demixer.signals)`, which clears the choice of signals: their indices are those of the signals before. It does not wait for the contours. |
| Both cases | `render()`, the status "iteration i, n signals, background rank r" in the card and the top bar, and the progress `i + 1` of the iterations of the card. |
| After the last iteration | The status "despeckle and the outputs of the pass...", or "the outputs of the pass..." without despeckle. |

`demixer.signals` is a new object after each change of the support of the footprints or of the number of signals:
merges, deletions, mask expansions and despeckle. The values of `a` and `c` change in place in the other iterations.

### The deconvolution: `deconvolve(values, card)`

1. `new Deconvolver(nSignals, nFrames, nFramesPadded)` for the signals of the last pass (`deconvolution.js`).
2. `deconvolver.deconvolve(traces, { order, decayTime, riseTime, frameRate, onProgress })`, with `traces`
   `signals.buffers.temporalDemixed`, or `signals.getTracesBuffer()` for the `OutOfCoreSignalBuffers` of an out-of-core
   demixing, runs oasis's `deconvolve` on the trace of each signal, with the model of the card: AR(1) on the GPU, AR(2)
   in Web Workers. The decay time of the card, and for AR(2) its rise time, give g at the frame rate of the compression.
   Without the decay time, the deconvolution estimates g of each trace. The progress bar counts the signals.
3. `deconvolution` keeps the `Deconvolver` and the signals that it deconvolved. Its outputs stay on the GPU.
   `updateSignalPlots` adds the fit and the spikes of the chosen signals to the signal plots.
4. The status shows "deconvolved, n signals". For estimated coefficients, the message of the card shows the median of
   the decay times of the traces, and for AR(2) of their rise times, as oasis's `ar1_to_tau` and `ar2_to_tau` give
   them. For given times, it shows the number of signals.

The card has three fields: the model, AR(1) or AR(2); the decay time, optional; and the rise time, which shows only for
AR(2) with a given decay time, as oasis takes a rise time only with a decay time.

An error or an abort destroys the outputs of the run. The demixing keeps its results.

### Export of the demixing results: `downloadDemixingResults()`

`demixer.getResults()` reads back masknmf's `DemixingResults` of the last pass, and `writeDemixingResults` writes its
HDF5 file from its start to its end (`writeHdf5` in `io/hdf5_writer.js`). After a deconvolution of these signals, the
file also holds the group `Deconvolution` (`Deconvolver.getResults`): oasis's `c` and `s` `[n_frames, n_signals]`, and
`b`, `g`, `sn` and `lam` `[n_signals]`. The download has the name `<movie name>_2p_results.hdf5`, or
`<movie name>_1p_results.hdf5` with the one-photon pipeline: the names of the export of the Python version.

`createDownloadWriter` gives the writer of the download (`io/download.js`). A `DownloadWriter` streams the parts through
the service worker `io/download_worker.js`: the first part starts the download, and each next part goes when the
browser asks for more data. So the page never holds the whole file, whose V can be larger than its memory. Without
service workers, as in a private window, a `MemoryDownloadWriter` keeps the parts in the memory of the page and gives
them to the browser at the end. An error ends the download as failed, and the error dialog shows it.

While the file is written, `exporting` is `true`: `isBusy` is then true, so no step can run, and `updateSteps` disables
the export button, as while a step runs and without a run of the demixing.

### A new frame: `showFrame(t)`

1. `showMovieFrames(t)`: `movie.getFrame(t)` reads frame t of the movie. At the same time, `corrected.computeFrame(t)`
   computes the motion corrected frame t, if there is a motion correction. `device.queue.writeTexture` writes frame t
   into the movie texture. In the tab of the motion correction with a rolling window of more than one frame, `rolling`
   writes the rolling means into both textures instead, see "The rolling mean".
2. `frames.t = t` makes `DemixingFrames` compute the PMD, AC and residual frames of frame t on the GPU. With V of an
   out-of-core compression in its file, `outOfCoreFrames.show(t)` first reads the row of V of frame t.
3. `render()` shows the images, and `setFrame(t)` of each `LinePlots` moves its white line and its values to frame t.

### The rolling mean: `RollingFrames`

With a window w of more than one frame, the tab of the motion correction shows the mean of the frames t - (w - 1) / 2
to t + (w - 1) / 2 of the raw and of the motion corrected movie, clipped to the frames of the movie, as fastplotlib's
window functions do. `RollingFrames` of `motion_correct/frames.js` holds two caches of w slots on the GPU: the raw
frames as float32 values and their motion corrected frames, frame f in slot f mod w. A frame of the window that no slot
holds is read once from the file. Its raw values go into its slot, and `MotionCorrection.correctRawFrame` corrects it
from the same read into the slot of the corrected frames. `frame_mean_texture` of `frame_texture.wgsl` then writes the
mean of the slots of the window into the movie texture and the texture of the motion corrected frames. A step of the
slider by one frame reads and corrects one frame.

- The caches take 8 bytes per pixel and slot. `loadMovie` sets the max of the window field so that they stay within
  `ROLLING_BYTES` (256 MiB): 99 frames (`MAX_ROLLING_WINDOW`) for 512 x 512 pixels, 31 for 1024 x 1024 pixels.
- Only the tab of the motion correction uses the window: `setActiveTab` shows the frame again, and the other tabs show
  single frames. `showMovieFrames` frees the caches at a window of one frame or in another tab, and makes new ones at a
  new window or a new motion correction.
- Before a run of the motion correction, the cache of the raw frames alone gives the mean of the raw movie.

While `showFrame` reads a frame, it keeps only the last new request. So two calls of `corrected.computeFrame` do not
run at the same time. The slider, the plots, the end of `loadMovie` and `showMotionCorrection` call `showFrame`. `showFrame` returns the promise of the frames that it reads, `showing`.
`loadMovie` waits for frame 0 with it. `clearImages` waits for it before it destroys the textures.

## Rendering

`render()` draws the scene once with `renderer.render(scene, camera)`. There is no animation loop. Each change of a
texture, a uniform or a mesh must call `render()`.

### Images

`createImage(gpuTexture, height, width, colormap)` returns `{ mesh, vmin, vmax, colormap, colormapNode, frameMaterial,
projection, frameColorbar }`. `createImageMaterial` makes the material of the plane, `frameMaterial`. `projection` and
`frameColorbar` hold the projection of the image, see "Projections".

- `mesh` is a plane of `width` x `height` units with a `MeshBasicNodeMaterial`.
- Its color node reads the texel of the pixel `viewPixel(height, width)` with `textureLoad`, so no filtering occurs.
- The color is the colormap at `clamp((value - vmin) / (vmax - vmin), 0, 1)`.
- `vmin` and `vmax` are TSL uniforms. A change of their `.value` takes effect at the next `render()`.
- `gpuTexture` must be a `r32float` texture with `TEXTURE_BINDING` usage. `THREE.ExternalTexture` wraps it without a
  copy.

| Name | Texture | Written by | Colormap | Contrast range | Overlay |
|---|---|---|---|---|---|
| `movie` | `movieTexture` | `showFrame`, from the file | plasma | Minimum and maximum of 10 frames | The patches of a raw movie, the vectors of piecewise rigid shifts, and the region without a motion correction |
| `corrected`, raw movies only | `corrected.frame` | `MotionCorrectedFrames` | plasma | Minimum and maximum of 10 motion corrected frames | The patches, and the region |
| `template`, raw movies only | `templateTexture` | `addTemplateImage`, once | plasma | Minimum and maximum of the template | None |
| `compressed` | `frames.pmd` | `DemixingFrames` | plasma | Minimum and maximum of 10 PMD frames | The region, and the contours |
| `initialized` | `localCorrelationTexture` | `showSuperpixels`, at each initialization | gray | Minimum and maximum of the image | Superpixels |
| `ac` | `frames.ac` | `DemixingFrames` | plasma | As `compressed` | Contours |
| `residual` | `frames.residual` | `DemixingFrames` | plasma | As `compressed` | Contours |

### Projections

A run computes the projections of the movie images on the CPU, into `projectionImages` by its step and by the name of
the image:

| Run | Images | Projections |
|---|---|---|
| Motion correction | `movie`, `corrected` | The mean and the max, in the read of the shifts (`MotionCorrectionProjections`) |
| Compression | `compressed` | The max, after the run (`DemixingFrames.computeMaxImages`) |
| Filters, one-photon pipeline | `globalRemoved`, `highpassed` | The max, after the run |
| Demixing, filtered demixing | `ac`, `residual`, `background`; `filteredAc`, `filteredResidual`, `filteredBackground` | The max of the signals at the end of the run |

`getProjections(name)` gives the projections of an image in the active tab: the mean and the max in the tab of the
motion correction, the max in the other tabs. Once a run computed them, `placeImages` adds a switch for each to the
title of the image, "mean" before "max". `projectionSwitches` holds the switches that are on, by kind and image. One
switch of an image at a time is on: a switch that goes on turns the other one off. The max switch of `corrected` is
the same switch in the tab of the motion correction and in the tab of the compression. The switches stay on across
the tabs and the runs. A new movie sets them off. The highpassed raw movie, the template and the local correlation
image have no switch.

`showProjection(name)`, which `placeImages` calls for each image of the tab, shows the projection of an image whose
switch is on:

- `createProjection` writes the projection into an `r32float` texture and makes a material of it with the uniforms
  and the colormap of the image, when it is shown. It replaces the projection of the image before, for example the
  mean when the max switch goes on. A change of the colormap applies to both materials.
- The plane shows that material, so the playback does not change it. The colorbar spans the min and the max of the
  projection, and these are its contrast limits.
- With the switch off, the plane shows the frames again, and the colorbar gets back the range and the contrast limits
  that it had before the first projection.

A new run of a step removes the projections of that step and of the later steps (`prepareRun`). Their switches
disappear until the run computes them again.

### Overlays

`createOverlay(height, width)` returns `{ data, texture }`: RGBA bytes per pixel, row 0 at the top, and a
`DataTexture` of them. `addOverlayMesh(overlay, name)` puts a transparent mesh over the image `name`. The mesh reads
the same pixel through `viewPixel` and has `renderOrder` 1. To change an overlay, write `data`, set
`texture.needsUpdate = true`, and call `render()`.

| Overlay | Images | Content |
|---|---|---|
| `superpixelOverlay` | `initialized` | Squares of 2 r + 1 pixels: red at the superpixels, green at the pure superpixels. |
| `contourOverlay` | `compressed`, `ac`, `residual` | The contours of the signals, see "Signals, contours and the signal plots". Its colors are sRGB, so the colors of the chosen signals show as given. |
| `patchOverlay` | `movie`, `corrected` | The patches of the motion correction, see "The shift plots and the patches". Its colors are sRGB, so the highlight shows as given. |
| `regionOverlay` | `corrected`, or `movie` without a motion correction, and `compressed` | The pixels of the region, white with alpha 102/255, see "The region of the compression". |

### Vectors

With piecewise rigid shifts, white lines over the movie image show the shift of each patch, as the vectors of
masknmf's `MotionCorrectionVis`. `createVectors(patchGrid)` adds one `THREE.LineSegments` with three lines per patch:
the vector and the two lines of its arrowhead. `render()` calls `updateVectors()`, which sets the lines for frame `t`
and the view:

- A vector starts at the center of its patch. `getPatchCenters` gives masknmf's centers
  (`compute_pwrigid_patch_midpoints`): the rounded `linspace(0, height, n + 2)[1:-1]` of each axis, halves to even.
- Its length is `VECTOR_SCALE` (5) times the shift of the patch minus the mean shift of its frame, in pixels of the
  movie.
- The column shift goes along x and the row shift down the rows. masknmf's `pwrigid_shifts_to_ndvector` gives the
  centers as (x, y) but the shifts as (row, column).
- A vector that leaves the view is not drawn.

## Layout

`layoutTab()` runs at a change of the tab or of its images, and at each resize of the window. It calls `resize()`, which
computes these values:

| Value | Formula |
|---|---|
| CSS width of an image | `max(40, min(W / n - 80, (H - 90 - B - O - T - F - P) * width / height))` |
| CSS size of the image canvas | n x (image width + 80) by image height; the titles as wide |
| CSS width of the plots and the slider | W, the width of the viewer |
| `colorbarSpan` | 80 x `movie.width` / image width, in pixels of the movie |
| Camera | Left and right at -/+ n x (`movie.width` + `colorbarSpan`) / 2, top and bottom at +/- `movie.height` / 2 |

In the formulas, n is the length of `imageNames`, the images of the active tab. W is the CSS width of the viewer, and H
the CSS height of the main area. 90 is `VIEWER_SPACING`: the padding of the main area and the gaps of the viewer. B, O,
T and F are the heights of the tab bar, of the row of the options (at least 30 CSS pixels in every tab), of the titles
and of the frame controls, as the page lays them out. P is the
height of the plots of the tab as they show now (`getPlotsHeight`): the height of their subplots, at most 330, the
height of `MAX_SUBPLOTS` subplots, as more subplots scroll; 220 for the plot of the region (`REGION_PLOT_HEIGHT`); 0
without subplots. So the images take all the height that the plots leave, and they fill the width when that height
allows. A `ResizeObserver` on the boxes of the plots calls `resize()` and `drawPatchOverlay()` again when P changes,
for example when a subplot comes or goes. 80 is `COLORBAR_WIDTH`. In a window 1,800 CSS pixels wide, the panel
of the steps takes 360 CSS pixels and the padding 32: the movie alone fills the height, two images are at most 624 CSS
pixels wide, and three 389. `placeImages()` then puts each image `i` of `imageNames` into its slot, and hides the other
images with their overlays and colorbars:

- The slot width is `movie.width + colorbarSpan`.
- The meshes of the image and of its overlays have their center at `x = (i - n / 2) * slot + movie.width / 2`.
- The colorbar canvas has `left = 100 * (i * slot + movie.width) / (n * slot)` percent of the image box, and a width of
  80 CSS pixels.

`imageAt(event)` gives the image under the pointer and the position in it, as fractions `fx`, `fy` from its top left
corner. It returns `null` between and beside the images.

## The view: pan and zoom

`view` holds `(x, y, w, h)`: the first column, the first row, the width and the height of the view, in pixels of the
field of view. `viewPixel` maps the uv coordinates of a mesh to the pixel `(x + u w, y + (1 - v) h)`, clamped to the
field of view. All image and overlay shaders use `viewPixel`. So all images show the same region, as the shared
controller of `run_pipeline_2p.py` does.

| Input | Function | Effect |
|---|---|---|
| Wheel over an image | `zoomImages` | Multiplies the view width by `2^(distance / 300)`, `distance` the wheel distance in pixels. The pixel under the pointer stays in place. |
| Drag with the first button on an image | `startPan`, `pan` | Moves the view with the pointer. One CSS pixel is `h / canvas height` pixels of the field of view. |

The view always stays in the field of view. Its width is between `movie.width / 64` (`MAX_ZOOM`) and `movie.width`. Its
height keeps the aspect of the field of view. A zoom out with the wheel stops at the whole field of view.

## Signals, contours and the signal plots

### Contours: `showSignals` and `updateRois`

`showSignals(newSignals)` sets `signals` and calls `frames.setSignals`. It clears the choice of signals, whose indices
are those of the signals before, and calls `render()`. Then it returns the promise of `updateRois()`. The old contours
stay on the images until the new ones arrive.

`updateRois()` does these steps:

1. It increments `roisRequests` and keeps the value as the number of its request.
2. `getA()` reads the footprints from the GPU. The copy starts before the first `await`, so it comes before the GPU work
   of the next iteration.
3. It sends `{ pixels, signals, values, nSignals, fovShape }` to `rois_worker.js`.
4. The worker computes the contours and centers with `computeContours` and `computeCenters` of `rois.js`.
5. When the reply arrives, `updateRois` checks that no later request exists. If one exists, it drops the reply.
6. It sets `rois = { signals, contours, centers, values }`, calls `drawContours()` and `render()`.

The worker answers the messages in order. `roisReplies` holds the callbacks of the requests in the same order.

### The choice of signals: `pickSignal` and `chooseSignal`

In the tab of the demixing, a double click on the compressed, AC or residual image chooses a signal. A click and a drag
pan the view, as in the other tabs.

1. `getSignalPixel` gives no pixel outside the tab of the demixing, or if `rois.signals` is not the object in
   `signals`. So no double click chooses a signal by an old index.
2. It computes the pixel under the pointer through the view (`getViewPixel`): `(floor(x + fx w), floor(y + fy h))`.
3. `componentAtPixel` returns the signal with a positive value of its footprint at the pixel and the nearest center.
   It returns `null` if no signal has one.
4. `chooseSignal(signal, add)` changes `chosenSignals`, then the signal plots (`updateSignalPlots`) and the contours.

| Input | Effect |
|---|---|
| Double click on a signal | The signal is the only chosen signal, in one subplot |
| Double click outside the signals | No chosen signal |
| Shift+double click on a signal | One more chosen signal, in a subplot below the others, or one less if it is chosen |
| Pointer over a chosen signal on the images (`hoverImages`, `hoverSignal`) | Its footprint filled with its color, and its subplot highlighted; with the overlay switch the other traces dimmed |
| Pointer over a subplot, or over the entry of a signal in the legend of the overlay (`onHover` of `signalPlots`) | The same, and the entry highlighted, the other entries dimmed |

The pointer over a pixel highlights the signal that a double click there chooses, if it is chosen. A new chosen signal
takes the first color of `GLASBEY_LIGHT` (`colormaps.js`) that no other chosen signal has: colorcet's glasbey_light,
the glasbey colors for dark backgrounds. `drawContours()` draws the contours of all signals white with alpha 26/255
(`CONTOUR_ALPHA`), the contours of the chosen signals opaque in their colors, and the footprint of the chosen signal
under the pointer in its color with alpha 90/255 (`FOOTPRINT_ALPHA`).

### The signal plots

`updateSignalPlots()` gives `signalPlots` one subplot for each chosen signal, with the index of the signal as key and
`signal i` as the name of its series. With the overlay switch, one subplot of 330 CSS pixels holds all traces, with the
key `overlay` and a legend at its top right: an entry for each signal, a line in its color and its name.

The lines read `signalLines`, a buffer on the GPU with rows of `nFramesPadded` values (see `line_plots.js`), so the
labels show the names of the signals but no values:

| Rows | Content |
|---|---|
| One per chosen signal | Its trace, row `i` of `temporalDemixed`, times the mean of the values of its footprint on its support, as masknmf's demixing viewer scales a trace ("lam to scale"): the units of the compressed movie (`writeSignalLines`, `writeScaledTraces` of `RegionTraces`). For an out-of-core demixing, the traces of the chosen signals come from the memory of the page (`OutOfCoreSignalBuffers.getTraceBuffer`). |
| One per chosen signal, with the compressed switch | The mean of the compressed movie U V without rescaling over the support of its footprint, masknmf's `compression_array_roi_averages` (`writeCompressedMeans`): a line in the color of the signal mixed halfway to white, under its trace (`underlay`), in the same subplot and range. With V in its file, `getFileCompressedMeans` reads V in chunks, and the lines show the means when the read ends. |
| One per chosen signal, after the deconvolution of the signals shown | The fit b + c of its deconvolution, `calcium` of the `Deconvolver` times the scale of its trace plus that scale times b (the constant of `writeScaledTraces`): a white line over its trace, named `fit`, in the same subplot and range (`getFitRow`). |
| One per chosen signal, after the deconvolution | Its spikes s, `spikes` of the `Deconvolver` times the scale of its trace: a line in the color of the signal mixed halfway to white, named `spikes`, in the same subplot and range. |

The support of a footprint is its entries with a value other than 0, in the values of the last contours (`rois`).
After each iteration of the pass, `writeSignalLines` writes the scaled traces again, and `signalPlots.refresh()`
computes the ranges again and draws them. The means of the compressed movie stay, since the support of the footprints
stays within the same `SignalBuffers`. The pointer over the entry of a signal in the legend highlights both of its
lines.

### `rois.js`

| Function | Result | masknmf function |
|---|---|---|
| `computeContours(pixels, signals, values, nSignals, [height, width], relThreshold = 0.1)` | Per signal, the pixels of its contour. Of the pixels with `abs(value) >= relThreshold * peak`, the contour keeps the island with the largest sum of `abs(value)`. It applies a close, an open and a majority filter, and takes the inner boundary. | `compute_contours` |
| `computeCenters(pixels, signals, values, nSignals, width)` | `[n_signals * 2]`: the center of mass `(row, col)` of each footprint. | `SignalsArray` centers |
| `componentAtPixel(structures, values, centers, [height, width], [col, row])` | The signal at a pixel, or `null`. | `component_at_pixel` |

## The shift plots and the patches

### `line_plots.js`

`LinePlots.create(container, device, { background, highlight, unit, onFrame, onHover })` gives line plots that
three.js draws with a `WebGPURenderer` of their own, on the device of the computations. The plots are subplots of
`SUBPLOT_HEIGHT` (110) CSS pixels by default, one below the other:

| Member | Use |
|---|---|
| `setSubplots(subplots, { buffer, nFrames, subplotHeight })` | The subplots from the top, `{ key, title, series, legend, unit }` each, `unit` the text after its values, by default the `unit` of the plots. With `legend` true, the names of the series are in a legend at the top right of the subplot, each after a line in the color of its series, in place of the row of the title. A series is `{ key, name, color, values }` with its values on the CPU, one per frame, or `{ key, name, color, offset, getValue }` with its values from `offset` on in `buffer`, a storage buffer of f32 of the computations. `getValue(t)`, if given, gives the value at frame `t` for the label. The key of a series is optional. A series with `underlay` true draws under the other series and has no name in the label or the legend; a highlight of its key marks it with the other series of that key. The range of a subplot spans the values of its series. |
| `refresh()` | The ranges and the lines again, after the values in `buffer` changed. |
| `setFrame(t)` | The white line of each subplot at frame `t`, and the value of each series at `t` in its label. |
| `setHighlighted(key)` | The subplot of `key` with the background `highlight` behind it, or the series of `key` drawn over the other series of its subplot, which are dimmed. None for `null`. The attribute `data-highlighted` of `element` holds the key, for the tests. |
| `resize(width)` | The CSS width; the height is that of a subplot for each subplot. |
| `keys`, `element` | The keys of the subplots from the top, and the element of the plots. |

The plots draw all lines from storage buffers on the GPU, so that a line of `buffer` needs no copy back to the CPU:

- `setSubplots` puts `buffer` into the slot of a `StorageBufferAttribute` in the backend of three.js
  (`renderer.backend.get(attribute).buffer = buffer`). three.js then uses the buffer as it is and never writes into
  it. Before the next subplots, a buffer of 16 bytes of the plots takes the slot, so that three.js never destroys the
  buffer of the computations. The caller calls `setSubplots([])` before it destroys `buffer`.
- The values of the CPU series go into a storage buffer of three.js, one series after the other.
- The `positionNode` of each line (TSL, `getLinePosition`) reads the value of each vertex. For each column of device
  pixels, a line has two vertices, the minimum and the maximum of its frames in that column, in the order of their
  frames. NVIDIA leaves gaps between line segments shorter than a pixel. With at most two frames per column, the line
  has a vertex for each frame.
- Two compute passes of three.js find the range of each subplot (`createRangePasses`): the minimum and the maximum of
  each 64 frames of each series, then those of the series of each subplot. A flat range becomes one unit below and
  above its value.

An HTML label in a band at the top of each subplot gives its title, the name of each series with its value at the
frame, if it has one, and at the right end the range of a subplot without a series of `buffer`, "low to high". The band
is `LABEL_HEIGHT` (24) CSS pixels high, and the lines and the white line of the frame stay below it, so no line crosses
the text. A legend can reach below the band, on its own background. A click or a drag on a subplot calls `onFrame`
with the frame under the
pointer. The pointer over a subplot calls `onHover` with its key, over the name or the legend entry of a series with a
key with that key, and `null` outside them. The highlight plane of a subplot has the render order -1, and the white
lines 2: three.js sorts objects of the same render order by their materials, and the materials of the lines are older
than those of the planes.

### The shift plots

`updateShiftPlots()` gives `shiftPlots` the subplots of the motion correction: first the mean shifts (`shiftTraces`),
the row shift in orange and the column shift in blue as in masknmf's `MotionCorrectionVis`; then the shifts of each
chosen patch (`getPatchShifts`), with the index of the patch as key; then with metrics their two subplots
(`getMetricsSubplots`), the raw frames in blue and the motion corrected frames in orange, the colors of before and
after of the region plots: `correlation`, the correlation of each frame with the template, without a unit (the `unit`
of its subplot), and `flow`, the norm of the flow of the averaged frame that holds each frame. `showFrame` moves their
white lines. The plots take the height of their subplots, at most `MAX_SUBPLOTS` (3) subplots, and more subplots
scroll. The images of the tab take the height that the plots leave, so they shrink when the subplot of a patch comes
and grow when it goes.

### The patches

The patches are those of piecewise rigid shifts. `drawPatchOverlay()` draws them in `patchOverlay`:

| Content | When | Color |
|---|---|---|
| Each patch of the values of the card of the motion correction (`getPatches`, from `getPatchStarts` as the corrector computes them) | The "show patches" switch of the card is on. It shows for piecewise rigid only, and is not a value of the step. | White with alpha 26/255 for each patch, so overlaps add up and show brighter |
| The outline of each chosen patch of the motion correction (`getCorrectionPatches`) | A patch has a subplot | White, opaque |
| The outline of the chosen patch under the pointer | The pointer is over the patch or its subplot | Blue (`PATCH_HIGHLIGHT`), opaque |

A loaded file without the patch sizes gives the patch grid only: a chosen patch then shows as a square of 5 x 5 pixels
at its center. An outline is at least one CSS pixel wide at the size of the images, so `layoutTab` draws the overlay
again. A change of a value of the card of the motion correction draws it again too.

In the tab of a piecewise rigid motion correction, the pointer on the raw or the motion corrected movie gives a pixel
(`getPatchPixel`) and the patch whose center is the nearest (`getNearestPatch`, with the centers of the vectors):

| Input | Function | Effect |
|---|---|---|
| Click: the pointer stays at most `CLICK_DISTANCE` (4) CSS pixels from the press | `endPress`, `choosePatch` | The patch in one subplot below the mean shifts, in place of the chosen patches |
| Shift+Click | `endPress`, `choosePatch` | The patch in one more subplot below the others, or its subplot removed if it has one |
| Pointer over the images | `hoverImages`, `hoverPatch` | A chosen patch under the pointer: its outline blue, its subplot highlighted |
| Pointer over a subplot | `onHover` of `shiftPlots`, `hoverPatch` | The subplot highlighted, the outline of its patch blue |

A longer move pans the view (`startPan`, `pan`). The patches show in the tab of the motion correction only.

## The region of the compression

In the tab of the compression with its result, the pointer on the movie that the compression read or on the
compressed frames gives a pixel (`getRegionPixel`):

| Input | Function | Effect |
|---|---|---|
| Click | `endPress`, `setRegion` | The region is the pixel |
| Shift+Click | `endPress`, `setRegion` | The pixel added to the region |
| Drag with the lasso switch | `startPan`, `pan`, `endPress`, `getPolygonPixels` | A polygon through the points of the drag (`lasso-path`). At the release, the region is the pixels whose centers are inside the polygon, by the even-odd rule. |
| Shift+drag with the lasso switch | The same | The pixels inside the polygon added to the region |

`setRegion` refuses a region while a step runs: the trace before the compression would share its GPU memory. The
region shows white with alpha 102/255 over both images (`showRegion`). Its plot (`updateRegionPlots`) has one subplot
of 220 CSS pixels with two traces, the mean over the region in each frame, both in the units of the movie (see
`region_traces.js` in `CLAUDE.md`):

| Trace | Color | Source |
|---|---|---|
| Before compression | Blue | `movieTrace`, once `computeMovieTraces` has it: the rows of the region read from the file, or for a raw movie with a motion correction its motion corrected rows |
| After compression | Orange | `getCompressedTrace` of `regionTraces`: the line reads its buffer on the GPU, and the label its value from V on the CPU. With V of an out-of-core compression in its file, `fileTrace`, once `computeMovieTraces` has it from `getFileCompressedTrace`, which reads V in chunks. |

The trace before the compression takes a new read of the rows of the region in all frames. `setRegion` asks for it
(`requestedTrace`), and `computeMovieTraces` computes the traces that it asks for one after the other, the last one
only if several wait. The progress bar `region-progress` above the plot shows the frames read, in the tab of the
compression, and moves without a value before the first of them; at the end the status shows "the traces of a region
of n pixels". While it computes,
the runs of the steps and the drops wait (`isBusy`). The region and its trace before the compression stay for a new run
of a later step, and go with a new compression or a new movie.

## Colorbars: `colorbar.js`

Each image has a colorbar of its contrast limits at its right. `addImage` creates it. It repeats fastplotlib's
`ImguiColorbar` without a histogram, as `run_pipeline_2p.py` adds it with `size=80`.

`new Colorbar(canvas, colormap, [min, max], onChange)`:

- `canvas` is the 2D canvas of the colorbar. CSS sets its size.
- `colormap` holds the RGBA bytes of the colormap, `[256, 4]`.
- `[min, max]` is the range of the values. It is also the first `vmin` and `vmax`.
- `onChange(vmin, vmax)` runs when the user changes the limits. `addImage` passes a function that sets the uniforms of
  the image and calls `render()`.

| Member | Use |
|---|---|
| `draw()` | Draws the colorbar at the size of its canvas, for the device pixel ratio. `placeImages` calls it. |
| `vmin`, `vmax` | The contrast limits as the colorbar shows them: clamped to the axis. |
| `canvas` | The canvas of the colorbar. |

The axis of the bar spans the range plus 10% of it on each side. The bar shows the colormap from `vmin` to `vmax` and
its end colors beyond them. White lines mark the ends of the range.

| Input | Effect |
|---|---|
| Drag of the vmin or vmax handle | Moves the handle. The handles stay at least one handle height apart and on the axis. |
| Drag between the handles | Moves both handles. The distance between them stays the same. |
| Pointer over a handle | The handle turns yellow. The cursor shows `ns-resize`. |
| Double click on a value | Opens an input over the value. Enter sets the typed value. Escape or a click elsewhere closes the input. |

The values use the format of printf's `%.4g`. The colorbar draws a value that is wider than the space at the left of
the handles in a smaller font. A typed value outside the axis stays as typed for the image, and the handle stops at
the end of the axis.

The colorbar uses these sizes, as `ImguiColorbar` in imgui's default style:

| Size | CSS pixels |
|---|---|
| Padding | 8 |
| Width of the bar | 16 |
| Height of a handle | 8 |
| Overhang of a handle past the bar, on each side | 3 |
| Height of a text line | 13 |
| Height of a line with its spacing | 17 |

The bar is at the right edge of the canvas. Its top is at 25 CSS pixels, the padding and one line.

A right click on a colorbar opens the colormap menu (`ColormapMenu` of `colormap_menu.js`) at the pointer: a gradient
and the name of each colormap of `colormaps.js`, the colormap of the image checked. The colormaps are matplotlib's
plasma, viridis, magma, inferno and gnuplot2, and gray; the images take plasma, the local correlation image gray. A choice calls
`setImageColormap`: the texture node of the colormap of the image (`colormapNode` of `createImage`) takes the texture of
the new colormap, and `setColormap` draws the colorbar again. The choice stays for the images of that name of later
runs and movies, and `localStorage` keeps it for the next visit. Escape or a click elsewhere closes the menu.

`ImguiColorbar` features that the browser version does not have: the histogram and gamma.

## Progress, status and times

The status in the top bar shows each phase. During a run, the message line of the card of the step shows the same
text, and its progress bar the progress.

| Phase | Status | Progress bar of the card |
|---|---|---|
| First drop during the tuning | "waiting for the kernel parameters..." | None |
| Failed tuning | "error: the tuning of name failed: ..., the kernels of name use their values before the tuning" | None |
| First drop | "requesting the WebGPU device...", then "opening name..." | None |
| HDF5 file or folder with several arrays | "name holds N arrays: choose the dataset" | None |
| Movie open | "name: N dtype frames of H x W pixels", or "name path: ..." for an array of an HDF5 file or a folder | None |
| Start dialog closed | "set the values of the motion correction, then Run", or of the compression | None |
| Drop while a step runs | "wait for the end of the running step, then drop the file again" | Unchanged |
| Template of the motion correction, in its run or in the compression | "motion correction: the template...", then "motion correction: the template, step k of N" | Moving without a value, then k of N |
| Shifts of the motion correction | "motion correction: the shifts of k of N frames" | k of N |
| Motion correction done | "motion corrected, rigid" or "motion corrected, piecewise rigid, R x C patches" | Hidden |
| Drop of a motion correction | "opening name...", then "name: the rigid motion correction of N frames" | Moving, then hidden |
| Compression | "compressing, step k of N: rows a to b of H" | k of N |
| Last step of the compression | "compressing, step N of N: assembling U and V" | N of N |
| Compression done | "compressed, rank R" | Hidden |
| Initialization | "initializing..." | Moving, without a value |
| Initialization done | "initialized, n signals" | Hidden |
| Iteration i | "iteration i, n signals, background rank r" | `i + 1` of the iterations |
| End of the pass | "despeckle and the outputs of the pass..." | Full |
| Pass done | "demixed, n signals" | Hidden |
| Error | "error: ..." or "no signals: ...", also in red in the card | Hidden |

The compression has one step per row group and one last step. See `Compressor.compress` in `docs/computation.md`.

After a run, the header of the card shows the seconds of its computations:

- The motion correction: the template and the shifts.
- The compression: `Compressor.compress`. For a raw movie without a run of the motion correction, it includes the
  template and the shifts.
- The initialization: `Demixer.create` at the first initialization, and `initializeSignals`.
- The demixing: the `next()` calls of the generator. It does not count the UI work between the iterations.

## The tuning panel: `tuning_panel.js`

`showTuning(panel, adapters)` fills the tuning panel and opens it with `showModal()`. It has one section per entry of
the device menu, with the stored config of its adapter:

- The seconds of the tuning and of each part.
- A table of the hardware values that the tuner measured: the L2 size, the read bandwidth for each size, the bandwidth
  of the memory, the workgroups that run at the same time with the largest workgroup memory, the workgroup memory, the
  invocations per workgroup, whether the times come from timestamp queries, and the memory of the buffers that the
  compression uploads through.
- A table of the parameters: one row per point of the grid of `maximin.wgsl`, the two parameters of the detrender, one
  row per Gram matrix, the largest workgroup of `gram.wgsl`, and the two variants. Each row has the chosen value and the
  time of each candidate. The chosen candidate is bold. "(other bits)" marks a candidate whose output differs from the
  output of the default value.

An adapter without a stored config has the line "no stored tuning: the kernels use their values before the tuning".
The "close" button has the focus when the panel opens. So the panel opens at its top.

## Usage counts: `analytics.js`

The published site counts how the page is used, with Umami Cloud. `build_site.py` adds the script of Umami to
`index.html` only with the environment variable `UMAMI_WEBSITE_ID`. The deploy of `main` sets it from the repository
variable of the same name. Without the script, in development, in the tests, in the previews and behind ad blockers,
the events go nowhere. Ad blockers such as uBlock Origin block the script of Umami Cloud, so the counts are lower
limits. The Events page of Umami shows the count of each event and of each value of its properties. `docs/umami.md`
gives the steps to turn the counts on.

| Event | Properties | Sent by |
|---|---|---|
| `run` | `step`, `pipeline` | a click on the run button of a card, before `runStep` |
| `run done`, `run error`, `run aborted`, `run no signals` | `step`, `pipeline` | the same click, with the outcome that `runStep` returns |
| `movie opened` | `movie`: `raw` or `motion corrected`. `fov`: the height and the width, each rounded to 100 pixels, `600 x 600` for example. `frames`: the frames rounded to 500 | `loadMovie`, after the first frame shows |
| `movie not opened` | none | `loadMovie` and the drop handler, at an error |
| `start` | `pipeline` | `chooseStart`, when the start dialog closes |

`step` is the title of the card in lowercase, `motion correction` for example. `pipeline` is `2p` or `1p`. A drop of
a file of a motion correction runs `runStep` too, but sends no event. The events hold no file names, no error messages
and no values of the movie. The collapsed section "Usage analytics" of the start dialog (`start_dialog.js`) tells the
visitors what the site counts.

## The tutorial: `tutorial.js`

The Tutorial button starts a walk through the two-photon pipeline on the example movie, `yu_xin_2p.tif`
(`EXAMPLE_MOVIE_URL`): the first 10,000 frames of a raw two-photon movie of 512 x 512 pixels at 30.02 Hz, 5.2 GB. The
steps of `TUTORIAL_STEPS` go in this order: the download of the movie, its drop, the two-photon pipeline and Start in
the start dialog, then for each step of the pipeline its run and its results: the kind "piecewise rigid" and the
switch "show patches" in the card of the motion correction, then the images, the playback, the rolling mean, the
projections, the template, the shift plots, the choice of a patch and its shift plot, the crosshair, pan and zoom; the
compressed movie and the traces of a region; the local correlation image and its superpixels; the demixed images, the
choice of a signal, the signal plots, their options, the movie options, the projection of the residual and the export;
the deconvolution. The switch "show patches" shows only for the kind "piecewise rigid", so the step of the kind goes
on only once the user chooses it, and the motion correction of the tutorial is piecewise rigid.

Each step puts a ring around an element of the page, which dims the rest of the page, and its text in a box next to
the element, or at the center of the window without an element. The layer of the tutorial lets clicks through to the
page, so the user does what the step says. A step goes on in one of two ways:

| Step | Goes on |
|---|---|
| Without `waitFor`: an explanation | With its Next button |
| With `waitFor`: an action, such as the drop or a run | By itself, once `waitFor()` is true: the start dialog is open, a card has the status "done" |
| With `waitFor` and `optional`: an action that the user can skip | By itself, or with its Next button |

A step whose state the page has reached already goes on at once. For example, step 4, the choice of the two-photon
pipeline, goes on when the start dialog opens with two-photon chosen. A run that stops with an error or an abort shows
a hint in the box (`failed`). The steps read the page only through its DOM: the ids of its controls, and the status of
each card (`data-status` of `steps.js`). They do not read the state of `main.js`. `End tutorial` removes the
tutorial, and the Tutorial button starts it again from its first step.

The Previous button (`tutorial-previous`) shows the last step that showed before the step in the box: the tutorial
keeps the indices of the steps that showed (`_history`), without the steps that went on at once. Previous does not
show on the first step. A step that Previous shows while the page is in its state, for example a run whose card is
done, does not go on by itself: it shows its Next button. If the page leaves its state, the step works as before:
it goes on by itself once the page reaches its state again.

The tutorial checks the page every 150 ms (`TICK_MS`): the state of its step, and the places of the ring and the box,
which follow the element when the layout changes. The box goes below the element, else above, right or left of it,
else at the bottom of the window. While a modal dialog is open, such as the start dialog, the tutorial moves into it: a
modal dialog makes the rest of the page inert, so the buttons of the box would not respond outside it.

To add a step, add an entry to `TUTORIAL_STEPS` at its place: `target`, a function that gives the element, `html`,
its text, and for an action `waitFor`, a test of the DOM.

## How to extend the UI

### Add an image

1. Compute the array into a `r32float` texture with `TEXTURE_BINDING` usage. Add `STORAGE_BINDING` for a kernel, or
   `COPY_DST` for `writeTexture`.
2. Add the name to `IMAGE_NAMES` and to `RAW_IMAGE_NAMES`. The order of a list is the order in the row.
3. Call `addImage(name, createImage(texture, movie.height, movie.width, colormap), [min, max])`.
4. Call `render()`.

`resize` and `placeImages` compute the layout from the length of `imageNames`.

### Add an overlay

1. Call `createOverlay(movie.height, movie.width)`.
2. Call `addOverlayMesh(overlay, name)` after `addImage` of the image `name`.
3. Write the RGBA values into `overlay.data`.
4. Set `overlay.texture.needsUpdate = true`.
5. Call `render()`.

### Read the data of the signals

Use the methods of `SignalBuffers`: `getA()`, `getC()`, `getTrace(signal)` and `getB()`. Each is a readback, see
`docs/computation.md`. During a pass, read only after a yield, and only what the UI shows.

### Add a parameter

1. Add a field to the list of its step in `STEP_FIELDS` of `parameters.js`: its key, label, type, default, limits,
   help text with masknmf's name, and `advanced: true` for a value that most users keep. `when(values)` shows the
   field only for some values of its step, as the fields of the piecewise rigid motion correction.
2. Put a limit across values, or against the movie, into `checkStep`.
3. Pass the value to the computation in the function of the step in `main.js`. `createMotionCorrector` and `compress`
   pass each value by name. `initialize` and `demix` pass all values of their cards.

`FRAME_BATCH_SIZE` and the seconds of the two detrenders stay in `main.js`. `docs/computation.md` gives the meaning of
the parameters.

### Run more passes

The `Demixer` can run another `initializeSignals` and `demix` after a pass, as `run_multipass` of masknmf does. The UI
does not offer it: a new run of the initialization or of the demixing starts from the compression again.

## Limits of the UI

- One movie at a time. A drop of a new movie clears the open movie. The first step stays as the start dialog chose it:
  a drop of the movie again changes it.
- An HDF5 file or a zarr folder gives a movie from an array of 3 dimensions, `[frames, height, width]`, of 8-bit or
  16-bit integers or float32 values. It gives no frame rate. The tests used HDF5 files without compression and with
  gzip, and zarr folders with blosc and with zstd.
- A Miniscope folder gives a movie from its AVI files of uncompressed 8-bit grayscale frames (`GREY`, `Y800` or
  `Y8`), with an `idx1` index, of at most 1 GB each, and the frame rate of its `metaData.json`. Other codecs, such as
  FFV1 or MJPEG, give an error.
- The card of the motion correction has the values of masknmf's configs of the rigid and the piecewise rigid motion
  correction, and the template passes. No rolling average of the frames, and no mean subtraction.
- The UI reads the first saved channel of a ScanImage file.
- One pass. No export of the results, which is masknmf's `DemixingResults`.
- A new run of a step discards the results of the steps after it.
- The files of V of an out-of-core compression need space in the browser storage of the site: 10 GiB in Firefox, more
  once the user allows persistent storage. A private window has none, and the out-of-core compression stops there.
- The out-of-core demixing holds the traces of its signals in the memory of the page: 8 bytes per frame and signal.
- The colorbars change the contrast limits only.
- The images of one tab in one row, one to three. In a small window the images are small.
- The plots have no zoom of the time axis.
- The labels of the signal plots show no values: a value would need a copy back from the GPU.
- With rigid shifts, the trace of a region before the compression uses masknmf's window of the band of rows of the
  region. It can differ a little from the mean of the whole motion corrected frames that the image shows: up to 5 for
  one pixel of small_movie.tif, of values near 1000. With piecewise rigid shifts it is the same, up to the rounding of
  float32.
- The device menu shows at most two adapters, one for each power preference. Two equal GPUs give one entry.
- The first load of the page tunes the kernels of each adapter, after the first-visit dialog, about 15 s each in
  Firefox here; the dialog says about 30 seconds per GPU. A drop waits for it.
- The tests used Firefox only.
