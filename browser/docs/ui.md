# The UI of the browser version

The UI repeats the UI of `run_pipeline_2p.py`, which uses fastplotlib. It consists of `index.html`, `main.js`,
`colorbar.js`, `rois.js`, `rois_worker.js`, `plasma.js` and `tuning_panel.js`. `main.js` holds all state of the UI in
module variables.
It has no framework: plain DOM, three.js for the images, and 2D canvases for the colorbars and the trace.

## The page

`index.html` defines these elements:

| Element | `id` or class | Role |
|---|---|---|
| Device menu | `power` | One entry for each adapter that the browser gives, see `listAdapters`. The value of an entry is a power preference: `high-performance` or `low-power`. `main.js` reads it at the first drop only. |
| Tuning button | `tuning` | Opens the tuning panel. Disabled until the tuning ends. |
| Tuning overlay | `tuning-overlay`, with `tuning-step` and `tuning-progress` | A box at the bottom right, visible while the page tunes the kernels: the adapter, the part of the tuning, and a progress bar of all parts of all adapters. |
| Tuning panel | `tuning-panel`, with `tune-again` | A modal `dialog` with the stored config of each adapter, see `tuning_panel.js`. "tune again" removes the stored configs and reloads the page. It is disabled after the first drop. |
| Frame rate | `frame-rate` | Frames per second. The movie file can set it. "compress" stays disabled until it is above 0. |
| Compress button | `compress` | Runs `compress()`. |
| Demix button | `demix` | Runs `demix()`. |
| Times | `times` | "compression: X s, demixing: Y s". |
| Progress bar | `progress` | The iterations of the pass. Visible during `demix()` only. |
| Status | `status` | One line of text: the state, the step, the iteration, or an error. |
| WebGPU notice | `no-webgpu` | A box with guides to turn on WebGPU. An inline script shows it when the browser has no `navigator.gpu`. |
| Drop zone | `drop` | Visible until a movie opens. A drop anywhere on the page opens the file. |
| Image box | `images` | Holds the image canvas and the colorbar canvases. Its CSS position is `relative`. |
| Image canvas | `canvas` | The WebGPU canvas of three.js. It shows the five images. |
| Colorbar canvases | class `colorbar` | One 2D canvas per image, at the right of the image, in absolute position. `addImage` creates them. |
| Trace canvas | `trace` | A 2D canvas with the trace of the selected signal. |
| Slider | `slider` | The frame that the images show. |
| Frame label | `frame` | "frame t". |

`index.html` loads geotiff.js and ml-matrix as UMD scripts, with the globals `GeoTIFF` and `mlMatrix`. An import map
gives three.js to the modules as `three/webgpu` and `three/tsl`.

The inline script of the WebGPU notice is not in `main.js` on purpose. A browser that cannot load the modules of the
page also shows the notice.

## The state of `main.js`

| Variable | Holds | Set by |
|---|---|---|
| `adaptersListed` | A promise of the entries of the device menu: `{ powerPreference, label, configKey }` each. | `listAdapters`, at the load of the page |
| `adaptersTuned` | A promise that resolves when the tuning ends. | `tuneAdapters`, at the load of the page |
| `device` | The `GPUDevice` of the computations and of three.js. | `loadMovie`, at the first drop |
| `renderer` | The `THREE.WebGPURenderer` of the image canvas, on `device`. | `loadMovie`, at the first drop |
| `scene`, `camera` | The three.js scene and its `OrthographicCamera`. | `loadMovie`. `resize` sets the left and right of the camera. |
| `plasma`, `gray` | The colormaps as `DataTexture`s of 256 x 1 RGBA colors. | `loadMovie`, at the first drop |
| `movie` | The `TiffMovie`. | `loadMovie` |
| `movieTexture` | The `r32float` texture of the movie frame that the movie image shows. | `loadMovie`. `showFrame` writes it. |
| `images` | Per image name: `{ mesh, vmin, vmax, colormap, overlays, colorbar }`. | `addImage` |
| `colorbarSpan` | The width of a colorbar in the units of the scene, pixels of the movie. | `resize` |
| `view` | A vec4 uniform: first column, first row, width and height of the view, in pixels. | `loadMovie`, `zoomImages`, `pan` |
| `frames` | The `DemixingFrames`. | `compress` |
| `demixer` | The `Demixer`. | `compress` |
| `signals` | The `SignalBuffers` that the AC and residual images show. | `showSignals` |
| `rois` | `{ signals, contours, centers, values }` of the signals of the last contours. | `updateRois` |
| `selected` | The index of the selected signal, or `null`. | `select`, `showSignals` |
| `trace` | The trace of the selected signal as a `Float32Array`, or `null`. | `select`, `demix` |
| `contourOverlay`, `superpixelOverlay` | The overlays `{ data, texture }`. | `compress`, `showSuperpixels` |
| `t` | The frame that the images show. | `showFrame` |
| `compressing`, `demixing` | `true` while `compress` or `demix` runs. | `compress`, `demix` |
| `compressionSeconds`, `demixingSeconds` | The times in the top bar. | `compress`, `demix` |

## What each action does

### The load of the page: `listAdapters()`

WebGPU gives no list of the adapters. It gives one adapter for each power preference. `listAdapters` requests the
adapter of `high-performance`, then the adapter of `low-power`. If the information, the limits and the features of the
two adapters are equal, the menu shows one entry for them. Firefox gives no names of adapters, but the limits of two
different GPUs differ.

| Adapters | Entries of the device menu |
|---|---|
| None, or no WebGPU | None. `listAdapters` disables the menu. |
| One | One entry: the name of the adapter, or "the only adapter" if the browser gives no name. |
| Two | "high performance" and "low power", each with the name of its adapter if the browser gives one. |

The name of an adapter is its `description`. If the description is empty, the name is the `vendor` and the
`architecture` or `device`. Firefox gives none of them. The value of each entry is its power preference.

`listAdapters` returns the entries. Each entry holds the text of the menu as `label`, and the key of the stored config
of its adapter as `configKey`, see `getAdapterKey` in `docs/computation.md`.

### The tuning at the first visit: `tuneAdapters(adapters)`

After `listAdapters`, `tuneAdapters` tunes the kernels of each adapter that has no stored config. For each adapter, it
does these steps:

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

The tuning of one adapter takes about 13 s in Firefox on the Radeon 780M and on the RTX A1000. A second load of the
page finds the stored configs and does not tune.

### A drop of a movie: `loadMovie(file)`

1. At the first drop only, `loadMovie` waits until `listAdapters` and `tuneAdapters` end. While the tuning runs, the
   status shows "waiting for the kernel parameters...". Then `createDevice` requests the adapter of the chosen power
   preference. It requests a device with all limits and all features of the adapter. `main.js` disables the device
   menu and "tune again".
2. `createDevice` shows each uncaptured WebGPU error and the loss of the device in the status. It does not show the
   loss of a device that the page destroyed.
3. `setKernelConfig` sets the stored config of the adapter, or the default config if there is none. Then
   `setDevice(device)` gives the device to the computations.
4. `preloadShaders` fetches all WGSL files of the computations from `../project/`.
5. `main.js` creates the renderer on the image canvas and the device, and the two colormaps.
6. `TiffMovie.open(file)` reads the metadata of the file.
7. `main.js` creates the movie texture, the scene and the camera. It sets the view to the whole field of view.
8. The contrast range of the movie image is the minimum and maximum of 10 frames spread over the movie.
9. `addImage("movie", ...)` adds the movie image and its colorbar.
10. `main.js` hides the drop zone, shows the canvases, calls `resize()` and shows frame 0.

A second drop shows "reload the browser version to open another movie". One page load holds one movie.

### "compress": `compress()`

1. `main.js` makes the compression detrender with `getSplineDetrender(nFrames, frameRate, 40, 25, 0.3)`: a window of
   40 s, a knot every 25 s, a smoothing of 0.3 s.
2. `compressor.compress(movie, 0, { onProgress })` compresses the movie. `onProgress` writes the step to the status.
3. `logChecksums` writes the rank, the times and three sums to the console, to compare with the Python version.
4. `main.js` creates `CompressionBuffers` and `DemixingFrames`.
5. `frames.computeVminVmax()` gives the minimum and maximum of 10 PMD frames. This is the contrast range of the
   compressed, AC and residual images.
6. `addImage` adds these three images. They show the textures `frames.pmd`, `frames.ac` and `frames.residual`.
7. `main.js` adds the contour overlay to the AC and residual images.
8. `Demixer.create(compressionBuffers, compression, { frameBatchSize: 300 })` prepares the demixing.

### "demix": `demix()`

1. `main.js` shows the progress bar without a value, which shows that work runs.
2. `main.js` makes the demixing detrender with `getSplineDetrender(nFrames, frameRate, 20, 20, 0.3)`.
3. `demixer.initializeSignals({ ...INIT_CONFIG, detrender })` gives the first signals.
4. `showSignals` shows them. `demix()` does not wait for their contours.
5. `showSuperpixels` adds the image of the initialization with its superpixel overlay.
6. `demixer.demix(signals, { ...NMF_CONFIG, detrender })` returns the async generator of the pass.
7. After each `await iterations.next()`, `main.js` updates the UI. See the next section.
8. When the generator ends, `main.js` computes the contours of the final signals and waits for them.
9. The status shows "demixed, n signals". The progress bar disappears. `main.js` destroys the detrender.

Errors stop the pass. A `NoSignalsDetectedError` shows "no signals: ...", other errors "demix stopped: ...". The demix
button stays disabled after a pass, because `signals` is not `null`. One page load runs one pass.

### The UI updates after each iteration

| Case | What `main.js` does |
|---|---|
| `demixer.signals` is the object that the UI shows | `frames.setSignals(signals)`, so that the AC and residual frames show the new values. If the user selected a signal, `getTrace` reads its trace again. |
| `demixer.signals` is a new object | `showSignals(demixer.signals)`. It does not wait for the contours. |
| Both cases | `render()`, `drawTrace()`, the times, the status "iteration i, n signals, background rank r", and the progress `i + 1` of 40. |
| After the last iteration | The status "despeckle and the outputs of the pass...". |

`demixer.signals` is a new object after each change of the support of the footprints or of the number of signals:
merges, deletions, mask expansions and despeckle. The values of `a` and `c` change in place in the other iterations.

### A new frame: `showFrame(t)`

1. `movie.getFrame(t)` reads frame t from the file.
2. `device.queue.writeTexture` writes it into the movie texture.
3. `frames.t = t` makes `DemixingFrames` compute the PMD, AC and residual frames of frame t on the GPU.
4. `render()` and `drawTrace()` show the result.

While `showFrame` reads a frame, it keeps only the last new request. The slider, the trace canvas and the end of
`loadMovie` call `showFrame`.

## Rendering

`render()` draws the scene once with `renderer.render(scene, camera)`. There is no animation loop. Each change of a
texture, a uniform or a mesh must call `render()`.

### Images

`createImage(gpuTexture, height, width, colormap)` returns `{ mesh, vmin, vmax, colormap }`:

- `mesh` is a plane of `width` x `height` units with a `MeshBasicNodeMaterial`.
- Its color node reads the texel of the pixel `viewPixel(height, width)` with `textureLoad`, so no filtering occurs.
- The color is the colormap at `clamp((value - vmin) / (vmax - vmin), 0, 1)`.
- `vmin` and `vmax` are TSL uniforms. A change of their `.value` takes effect at the next `render()`.
- `gpuTexture` must be a `r32float` texture with `TEXTURE_BINDING` usage. `THREE.ExternalTexture` wraps it without a
  copy.

| Name | Texture | Written by | Colormap | Contrast range | Overlay |
|---|---|---|---|---|---|
| `movie` | `movieTexture` | `showFrame`, from the file | plasma | Minimum and maximum of 10 frames | None |
| `compressed` | `frames.pmd` | `DemixingFrames` | plasma | Minimum and maximum of 10 PMD frames | None |
| `initialized` | Texture of the local correlation image | `showSuperpixels`, once | gray | Minimum and maximum of the image | Superpixels |
| `ac` | `frames.ac` | `DemixingFrames` | plasma | As `compressed` | Contours |
| `residual` | `frames.residual` | `DemixingFrames` | plasma | As `compressed` | Contours |

### Overlays

`createOverlay(height, width)` returns `{ data, texture }`: RGBA bytes per pixel, row 0 at the top, and a
`DataTexture` of them. `addOverlayMesh(overlay, name)` puts a transparent mesh over the image `name`. The mesh reads
the same pixel through `viewPixel` and has `renderOrder` 1. To change an overlay, write `data`, set
`texture.needsUpdate = true`, and call `render()`.

| Overlay | Images | Content |
|---|---|---|
| `superpixelOverlay` | `initialized` | Squares of 5 x 5 pixels: red at the superpixels, green at the pure superpixels. |
| `contourOverlay` | `ac`, `residual` | The contours of the signals: white with alpha 26/255, the selected signal red and opaque. |

## Layout

`resize()` runs at the first movie and at each resize of the window. It computes these values:

| Value | Formula |
|---|---|
| CSS width of an image | `min(clientWidth / 5 - 80, (innerHeight - 160 - 220) * width / height)` |
| CSS size of the image canvas | 5 x (image width + 80) by image height |
| `colorbarSpan` | 80 x `movie.width` / image width, in pixels of the movie |
| Camera | Left and right at -/+ 5 x (`movie.width` + `colorbarSpan`) / 2, top and bottom at +/- `movie.height` / 2 |

In the formulas, 5 is the length of `IMAGE_NAMES`, 80 is `COLORBAR_WIDTH` and 220 is `TRACE_HEIGHT`. `placeImages()`
then puts each image `i` of `IMAGE_NAMES` into its slot:

- The slot width is `movie.width + colorbarSpan`.
- The meshes of the image and of its overlays have their center at `x = (i - 5 / 2) * slot + movie.width / 2`.
- The colorbar canvas has `left = 100 * (i * slot + movie.width) / (5 * slot)` percent of the image box, and a width of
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

## Signals, contours and selection

### Contours: `showSignals` and `updateRois`

`showSignals(newSignals)` sets `signals` and calls `frames.setSignals`. It clears the selection and calls `render()`.
Then it returns the promise of `updateRois()`. The old contours stay on the images until the new ones arrive.

`updateRois()` does these steps:

1. It increments `roisRequests` and keeps the value as the number of its request.
2. `getA()` reads the footprints from the GPU. The copy starts before the first `await`, so it comes before the GPU work
   of the next iteration.
3. It sends `{ pixels, signals, values, nSignals, fovShape }` to `rois_worker.js`.
4. The worker computes the contours and centers with `computeContours` and `computeCenters` of `rois.js`.
5. When the reply arrives, `updateRois` checks that no later request exists. If one exists, it drops the reply.
6. It sets `rois = { signals, contours, centers, values }`, calls `drawContours()` and `render()`.

The worker answers the messages in order. `roisReplies` holds the callbacks of the requests in the same order.

### Selection: `pickSignal` and `select`

A double click on the compressed, AC or residual image selects a signal:

1. `pickSignal` stops if `rois.signals` is not the object in `signals`. So no click selects a signal by an old index.
2. It computes the pixel under the pointer through the view: `(floor(x + fx w), floor(y + fy h))`.
3. `componentAtPixel` returns the signal with a positive value of its footprint at the pixel and the nearest center.
   It returns `null` if no signal has one.
4. `select(signal)` sets `selected`, draws the contours, reads the trace with `getTrace`, and draws it.

`select(null)` clears the selection.

### `rois.js`

| Function | Result | masknmf function |
|---|---|---|
| `computeContours(pixels, signals, values, nSignals, [height, width], relThreshold = 0.1)` | Per signal, the pixels of its contour. Of the pixels with `abs(value) >= relThreshold * peak`, the contour keeps the island with the largest sum of `abs(value)`. It applies a close, an open and a majority filter, and takes the inner boundary. | `compute_contours` |
| `computeCenters(pixels, signals, values, nSignals, width)` | `[n_signals * 2]`: the center of mass `(row, col)` of each footprint. | `SignalsArray` centers |
| `componentAtPixel(structures, values, centers, [height, width], [col, row])` | The signal at a pixel, or `null`. | `component_at_pixel` |

## The trace

`drawTrace()` draws the trace of the selected signal on the trace canvas in red. The trace spans the frames and its
range from minimum to maximum, with a margin of 8 CSS pixels. A white line marks the frame `t`. Without a selected
signal, the canvas stays empty. A click or a drag on the trace canvas shows the frame under the pointer
(`traceFrame`).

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

`ImguiColorbar` features that the browser version does not have: the histogram, gamma, the colormap picker and the
right-click menu.

## Progress, status and times

| Phase | Status | Progress bar |
|---|---|---|
| First drop during the tuning | "waiting for the kernel parameters..." | Hidden |
| Failed tuning | "error: the tuning of name failed: ..., the kernels of name use their values before the tuning" | Hidden |
| First drop | "requesting the WebGPU device...", then "opening name..." | Hidden |
| Movie open | "name: N frames of H x W pixels" | Hidden |
| Compression | "compressing...", then "compressing, step k of N: rows a to b of H" | Hidden |
| Last step of the compression | "compressing, step N of N: assembling U and V" | Hidden |
| Compression done | "compressed, rank R" | Hidden |
| Initialization | "initializing..." | Moving, without a value |
| Iteration i | "iteration i, n signals, background rank r" | `i + 1` of 40 |
| End of the pass | "despeckle and the outputs of the pass..." | 40 of 40 |
| Pass done | "demixed, n signals" | Hidden |
| Error | "error: ...", "no signals: ..." or "demix stopped: ..." | Hidden |

The compression has one step per row group and one last step. See `Compressor.compress` in `docs/computation.md`.

The times in the top bar:

- "compression" is the time of `Compressor.compress`.
- "demixing" is the time of `initializeSignals` and of the `next()` calls of the generator. It does not count the UI
  work between the iterations.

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

## How to extend the UI

### Add an image

1. Compute the array into a `r32float` texture with `TEXTURE_BINDING` usage. Add `STORAGE_BINDING` for a kernel, or
   `COPY_DST` for `writeTexture`.
2. Add the name to `IMAGE_NAMES`. The order of `IMAGE_NAMES` is the order in the row.
3. Call `addImage(name, createImage(texture, movie.height, movie.width, colormap), [min, max])`.
4. Call `render()`.

`resize` and `placeImages` compute the layout from the length of `IMAGE_NAMES`.

### Add an overlay

1. Call `createOverlay(movie.height, movie.width)`.
2. Call `addOverlayMesh(overlay, name)` after `addImage` of the image `name`.
3. Write the RGBA values into `overlay.data`.
4. Set `overlay.texture.needsUpdate = true`.
5. Call `render()`.

### Read the data of the signals

Use the methods of `SignalBuffers`: `getA()`, `getC()`, `getTrace(signal)` and `getB()`. Each is a readback, see
`docs/computation.md`. During a pass, read only after a yield, and only what the UI shows.

### Change the parameters

`INIT_CONFIG`, `NMF_CONFIG`, `FRAME_BATCH_SIZE` and the seconds of the two detrenders are at the top of `main.js` and in
`compress` and `demix`. `docs/computation.md` gives their meaning.

### Run more passes

The `Demixer` can run another `initializeSignals` and `demix` after a pass, as `run_multipass` of masknmf does. The UI
does not offer it: `updateButtons` disables the demix button while `signals` is not `null`.

## Limits of the UI

- One movie per page load.
- One pass. No export of the results, which is masknmf's `DemixingResults`.
- The colorbars change the contrast limits only.
- One row of five images. In a small window the images are small.
- The trace shows one signal and has no zoom.
- The device menu shows at most two adapters, one for each power preference. Two equal GPUs give one entry.
- The first load of the page tunes the kernels of each adapter, about 13 s each in Firefox. A drop waits for it.
- The tests used Firefox only.
