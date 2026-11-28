# A browser proof of principle: compression and demixing with WebGPU

The goal is a web app where a user drags and drops a motion corrected 2-photon movie and runs the compression and the
demixing with the WGSL kernels of this project.

The kernels themselves are the easy part. The work is in three places:

- fitting the kernels into the limits browsers expose;
- the CPU code that runs between GPU passes;
- getting a 12 GB file from a browser tab onto the GPU.

For display, three.js is not the best fit. A small renderer of our own on the same WebGPU device does what fastplotlib
does on the desktop.

## 1. Kernels in browser WebGPU

### Limits

`select_adapter` raises five limits above WebGPU's defaults (`project/_compression.py:15-35`):

- Storage buffers per shader stage: `spatial_hals.wgsl` binds 22, and `temporal_hals_projection.wgsl` and
  `residual_pixels.wgsl` bind 19 each, against a default of 8.
- Invocations per workgroup: `trace_statistics.wgsl` uses 1024, against a default of 256.
- The two buffer size limits.

Browsers report their own per-adapter limits, which can be lower than what wgpu-native gives. If a browser stops below
22 storage buffers, those kernels have to pack several arrays into fewer buffers. This is the first thing to check on
the target browsers and GPUs.

### Subgroups

Six kernels use subgroup operations, and the `subgroup_id` builtin appears five times. Browsers require
`enable subgroups;` at the top of the shader, which wgpu-native does not ask for and none of our kernels has. Whether
each browser supports subgroups and `subgroup_id` needs checking. Where it does not, the fallback is to do the same
reductions in workgroup memory.

## 2. The CPU side

The code that runs the kernels is about 7,700 lines of Python in `project/`, with float64 work between GPU passes:

- QR, eigh and SVD of small matrices in the compression (`project/_compressor.py:516-604`) and in the ring model
  (`project/_background.py:311-597`);
- scipy.sparse and scipy.ndimage;
- networkx (through masknmf) for merges;
- masknmf's despeckle and spline basis;
- torch for passing data to and from masknmf.

The plan is to keep it in Python and run it in Pyodide, which ships numpy, scipy and networkx, but not torch. The
project uses a small part of the WebGPU API: buffers, shader modules, compute pipelines with constants, bind groups,
compute passes, clear and copy, `write_buffer` and readback. A shim over the browser's WebGPU through Pyodide's JS
bridge can cover all of it. wgpu-py's own browser backend is not usable yet: `wgpu/backends/js_webgpu/__init__.py` in
the wgpu-py checkout says "this is just a stub for now".

The real porting work is the 50 `read_buffer` calls. They are synchronous, but readback in the browser (`mapAsync`) is
asynchronous, so every code path that reads back has to become async, or rely on Pyodide's JSPI support.

The other route, rewriting all of it in TypeScript with a float64 linear algebra library, is far more work, and the
results would have to be checked against masknmf again.

## 3. The movie

The motion corrected movie, `ek350_250610_00001_motion_corrected.tif`, is 12.4 GB of float32, which a browser tab
cannot hold. The dropped `File` can be read in slices (`File.slice`) and streamed to the GPU.

The Compressor reads one group of rows across all frames at a time, which in a frame-major TIFF means one small read per
frame. In practice that likely means a first pass that reads the frames in order and writes a copy in row-group order
to the browser's origin private file system. For a first version, a cropped or shorter movie that fits in memory avoids
this step.

## 4. Display, and three.js

fastplotlib shows the kernel outputs without copies because the kernels and pygfx share one device: `DemixingFrames`
computes into `TextureArray`s that `ImageGraphic`s display directly (`project/_viewer.py`).

three.js's `WebGPURenderer` creates and owns its own device, and its compute path is its own node system. As far as I
know, displaying buffers and textures from outside WGSL pipelines would mean going through its internals rather than a
public API. This was not checked against the current three.js API and needs verifying before relying on it.

What the proof of principle needs to show is simple: colormapped images from storage textures, highlighted footprints,
and traces as line strips. That is a few hundred lines of plain WebGPU on the same device, with no copies by design.

Running fastplotlib itself in the browser is possible later. rendercanvas already has a Pyodide canvas
(`rendercanvas/pyodide.py`), but pygfx needs a working wgpu-py browser backend first.
