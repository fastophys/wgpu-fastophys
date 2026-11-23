// The browser version of run_pipeline_2p.py: a motion corrected movie dropped onto the window, its frames read lazily
// from the file and shown with three.js on the WebGPU device of the computations, compressed with the compression of
// run_pipeline_2p.py when "compress" is clicked, then demixed with the first of masknmf's passes of
// TwoPhotonCalciumPipeline when "demix" is clicked, viewed while it runs.
//
// On top: the frames of the movie, the compressed frames, the local correlation image of the superpixel initialization
// with its superpixels (red) and pure superpixels (green), and the frames of masknmf's AC and residual arrays with the
// contours of the signals, each image with a colorbar of its contrast limits on its right: drag a handle to move it,
// between the handles to move both, and double click a value to type it in. The compressed, AC and residual frames are
// without rescaling. The wheel zooms the images around the pixel under the pointer and a drag pans them, all images
// together. Double click a signal in the compressed, AC or residual image to show its trace below, outside the signals
// to clear it. The trace and the slider at the bottom set the frame.
//
// At the first visit, the tuner (tuning.js) measures the parameters of the kernels for each adapter of the device menu
// and stores them in the browser, with an overlay that shows its progress. "tuning" shows the stored parameters.

import * as THREE from "three/webgpu";
import { clamp, float, ivec2, min, texture, textureLoad, uniform, uv, vec2 } from "three/tsl";

import { preloadShaders, setDevice } from "./gpu.js";
import {
    KernelConfig,
    getAdapterKey,
    loadKernelConfig,
    removeKernelConfig,
    saveKernelConfig,
    setKernelConfig,
} from "./kernel_config.js";
import { TUNING_SHADERS, measureUploadBytes, tuneKernelConfig } from "./tuning.js";
import { showTuning } from "./tuning_panel.js";
import { TiffMovie } from "./tiff.js";
import { DETRENDER_SHADERS, SplineDetrender } from "./detrender.js";
import { COMPRESSOR_SHADERS, Compressor } from "./compressor.js";
import { CompressionBuffers } from "./compression.js";
import { DemixingFrames, FRAMES_SHADERS } from "./frames.js";
import { DEMIXER_SHADERS, Demixer, NoSignalsDetectedError } from "./demixer.js";
import { componentAtPixel } from "./rois.js";
import { Colorbar } from "./colorbar.js";
import { PLASMA } from "./plasma.js";

const power = document.getElementById("power");
const tuningButton = document.getElementById("tuning");
const tuningOverlay = document.getElementById("tuning-overlay");
const tuningStep = document.getElementById("tuning-step");
const tuningProgress = document.getElementById("tuning-progress");
const tuningPanel = document.getElementById("tuning-panel");
const tuneAgainButton = document.getElementById("tune-again");
const frameRateInput = document.getElementById("frame-rate");
const compressButton = document.getElementById("compress");
const demixButton = document.getElementById("demix");
const timesText = document.getElementById("times");
const statusText = document.getElementById("status");
const progress = document.getElementById("progress");
const canvas = document.getElementById("canvas");
// the canvas of the images and the canvases of their colorbars over it
const imagesBox = document.getElementById("images");
const traceCanvas = document.getElementById("trace");
const drop = document.getElementById("drop");
const slider = document.getElementById("slider");
const frameText = document.getElementById("frame");

// the images in a row, each with its colorbar on its right, COLORBAR_WIDTH CSS pixels wide as in run_pipeline_2p.py
const IMAGE_NAMES = ["movie", "compressed", "initialized", "ac", "residual"];
const COLORBAR_WIDTH = 80;
// the images where a double click selects a signal
const PICKED_IMAGES = ["compressed", "ac", "residual"];
// the height of the trace in CSS pixels
const TRACE_HEIGHT = 220;
// the largest zoom of the images, from the whole field of view
const MAX_ZOOM = 64;

// masknmf's TwoPhotonCalciumPipeline: the first of its passes on the compression, with the superpixel initialization
// of its config, its mad_correlation_threshold 0.6 as in run_pipeline_2p.py, and its frame_batch_size
const INIT_CONFIG = {
    madThreshold: 1,
    madCorrelationThreshold: 0.6,
    minPeakDistance: 3,
    residualThreshold: 0.3,
    patchSize: [40, 40],
    sign: "positive",
    carryBackground: false,
};
const NMF_CONFIG = {
    maxiter: 40,
    supportThreshold: [0.95, 0.4],
    deletionThreshold: 0.2,
    minBrightness: 1,
    ringModelStartPt: 0,
    backgroundDownsamplingFactor: 30,
    ringRadius: 10,
    mergeThreshold: 0.6,
    mergeOverlapThreshold: 0.6,
    updateFrequency: 4,
    cNonneg: true,
    reassignBackground: true,
    sign: "positive",
    maxSpeckleSize: 3,
    speckleConnectivity: 8,
    speckleRelThreshold: 0.1,
};
const FRAME_BATCH_SIZE = 300;

let device = null;
let renderer = null;
let scene = null;
let camera = null;
let plasma = null;
let gray = null;
let movie = null;
// the texture of the frame of the movie that is shown
let movieTexture = null;
// the images by name: { mesh, vmin, vmax, colormap, overlays, colorbar }
const images = {};
// the width of a colorbar in pixels of the movie, the unit of the scene: COLORBAR_WIDTH at the size of the images
let colorbarSpan = 0;
// the region of the field of view that all images show, as the images of run_pipeline_2p.py share one controller: its
// first column and row, its width and height in pixels
const view = uniform(new THREE.Vector4(0, 0, 1, 1));
// the pointer position and the view at the start of a drag that pans the images
let panStart = null;
let compressing = false;
// the compressed, AC and residual frames and the demixer of the compression, after compress
let frames = null;
let demixer = null;
// the signals shown: of the superpixel initialization, then of the demixer during and after the pass
let signals = null;
// the contours, the centers and the values of a of rois.signals, for the overlays and the picking: those of the signals
// shown once updateRois has computed them
let rois = null;
// computes masknmf's contours and centers while the demixing runs (see updateRois), and answers in the order of the
// requests, whose callbacks roisReplies holds
const roisWorker = new Worker(new URL("./rois_worker.js", import.meta.url), { type: "module" });
const roisReplies = [];
roisWorker.addEventListener("message", ({ data }) => {
    const { resolve, reject } = roisReplies.shift();
    if (data.error === undefined) {
        resolve(data);
    } else {
        reject(new Error(data.error));
    }
});
// the calls of updateRois, so that the result of a call does not replace that of a later one
let roisRequests = 0;
let selected = null;
// the trace of the selected signal
let trace = null;
// the overlays of the superpixels and of the contours, RGBA textures over the images
let superpixelOverlay = null;
let contourOverlay = null;
let demixing = false;
let compressionSeconds = null;
let demixingSeconds = null;
// the frame shown, the frame asked for while another one was read
let t = 0;
let requestedFrame = null;
let reading = false;

function showStatus(text) {
    statusText.textContent = text;
}

function showTimes() {
    const times = [];
    if (compressionSeconds !== null) {
        times.push(`compression: ${compressionSeconds.toFixed(1)} s`);
    }
    if (demixingSeconds !== null) {
        times.push(`demixing: ${demixingSeconds.toFixed(1)} s`);
    }
    timesText.textContent = times.join(", ");
}

/**
 * The device menu: one entry for each adapter that a power preference gives, as WebGPU has no list of the adapters.
 * Two preferences give the same adapter if its information, limits and features are the same: Firefox gives no names
 * of adapters, but their limits differ. An entry shows the name that the browser gives, and the preference if there are
 * two entries. Its value is the preference. Returns the entries, { powerPreference, label, configKey } each, configKey
 * the key of the stored config of the adapter
 */
async function listAdapters() {
    if (navigator.gpu === undefined) {
        power.disabled = true;
        return [];
    }
    const adapters = [];
    for (const powerPreference of ["high-performance", "low-power"]) {
        const adapter = await navigator.gpu.requestAdapter({ powerPreference });
        if (adapter === null) {
            continue;
        }
        const { vendor, architecture, device, description } = adapter.info;
        const limits = [];
        for (const name in adapter.limits) {
            limits.push(adapter.limits[name]);
        }
        const key = JSON.stringify([vendor, architecture, device, description, limits, [...adapter.features].sort()]);
        if (!adapters.some((known) => known.key === key)) {
            const name = description || [vendor, architecture || device].filter((part) => part !== "").join(" ");
            adapters.push({ powerPreference, key, name, configKey: getAdapterKey(powerPreference, adapter) });
        }
    }
    for (const entry of adapters) {
        const preference = entry.powerPreference.replace("-", " ");
        const named = `${preference}${entry.name ? `: ${entry.name}` : ""}`;
        entry.label = adapters.length === 1 ? entry.name || "the only adapter" : named;
    }
    power.replaceChildren(...adapters.map(({ powerPreference, label }) => new Option(label, powerPreference)));
    power.disabled = adapters.length === 0;
    return adapters;
}

/**
 * the adapter of the chosen power preference and a device with all of its limits and features: a device gets WebGPU's
 * defaults for the limits it does not request
 */
async function createDevice(powerPreference) {
    if (navigator.gpu === undefined) {
        throw new Error("this browser has no WebGPU, see the guides below");
    }
    if (powerPreference === "") {
        throw new Error("this browser gives no WebGPU adapter");
    }
    const adapter = await navigator.gpu.requestAdapter({ powerPreference });
    if (adapter === null) {
        throw new Error(`no WebGPU adapter for ${powerPreference}`);
    }
    const requiredLimits = {};
    for (const name in adapter.limits) {
        requiredLimits[name] = adapter.limits[name];
    }
    const device = await adapter.requestDevice({ requiredLimits, requiredFeatures: [...adapter.features] });
    device.addEventListener("uncapturederror", (event) => {
        console.error(event.error);
        showStatus(`WebGPU error: ${event.error.message}`);
    });
    device.lost.then((info) => {
        if (info.reason !== "destroyed") {
            showStatus(`the WebGPU device was lost: ${info.message}`);
        }
    });
    console.log("adapter", adapter.info, "limits", requiredLimits, "features", [...adapter.features]);
    return device;
}

/**
 * The tuning of the kernels (tuning.js) for each adapter of adapters, the entries of the device menu, that has no
 * stored config, at the first visit, on a device of its own that it destroys after, with the overlay that shows its
 * progress. A failed tuning stores no config: the kernels of the adapter use the values before the tuning, and the next
 * visit tunes it again.
 */
async function tuneAdapters(adapters) {
    const untuned = adapters.filter(({ configKey }) => loadKernelConfig(configKey) === null);
    for (const [index, { powerPreference, label, configKey }] of untuned.entries()) {
        tuningOverlay.hidden = false;
        tuningStep.textContent = label;
        let tuningDevice = null;
        try {
            tuningDevice = await createDevice(powerPreference);
            setDevice(tuningDevice);
            await preloadShaders(TUNING_SHADERS);
            tuningDevice.pushErrorScope("out-of-memory");
            tuningDevice.pushErrorScope("validation");
            const config = await tuneKernelConfig((part, nParts, description) => {
                tuningStep.textContent = `${label}: ${description}`;
                tuningProgress.value = (index * nParts + part) / (untuned.length * nParts);
            });
            const errors = [await tuningDevice.popErrorScope(), await tuningDevice.popErrorScope()];
            const error = errors.find((scopeError) => scopeError !== null);
            if (error !== undefined) {
                throw new Error(`the tuning of ${label} failed: ${error.message}`);
            }
            tuningDevice.destroy();
            const adapter = await navigator.gpu.requestAdapter({ powerPreference });
            config.hardware.uploadBytes = await measureUploadBytes(adapter);
            saveKernelConfig(configKey, config);
            console.log("kernel config", label, config);
        } catch (error) {
            console.error(error);
            showStatus(`error: ${error.message}, the kernels of ${label} use their values before the tuning`);
        } finally {
            tuningDevice?.destroy();
        }
    }
    tuningOverlay.hidden = true;
    tuningButton.disabled = adapters.length === 0;
}

/** a colormap texture [256] from RGBA bytes */
function createColormap(rgba) {
    const colormap = new THREE.DataTexture(rgba, 256, 1, THREE.RGBAFormat);
    colormap.colorSpace = THREE.SRGBColorSpace;
    colormap.minFilter = THREE.LinearFilter;
    colormap.magFilter = THREE.LinearFilter;
    colormap.needsUpdate = true;
    return colormap;
}

/** the pixel (col, row) of the field of view [height, width] at the uv coordinates of an image, in view */
function viewPixel(height, width) {
    return ivec2(
        min(view.x.add(uv().x.mul(view.z)), width - 1),
        min(view.y.add(float(1).sub(uv().y).mul(view.w)), height - 1)
    );
}

/**
 * a plane that shows the view of a r32float GPUTexture [height, width] with the colormap from vmin to vmax, row 0 at
 * the top, one texel per pixel with textureLoad, so that the texture needs no filtering
 */
function createImage(gpuTexture, height, width, colormap) {
    const frameTexture = new THREE.ExternalTexture(gpuTexture);
    frameTexture.type = THREE.FloatType;
    const vmin = uniform(0);
    const vmax = uniform(1);
    const value = textureLoad(frameTexture, viewPixel(height, width)).r;
    const material = new THREE.MeshBasicNodeMaterial();
    material.colorNode = texture(colormap, vec2(clamp(value.sub(vmin).div(vmax.sub(vmin)), 0, 1), 0.5));
    return { mesh: new THREE.Mesh(new THREE.PlaneGeometry(width, height), material), vmin, vmax, colormap };
}

/** an RGBA overlay [height, width] over the images, its pixels in data, row 0 at the top */
function createOverlay(height, width) {
    const data = new Uint8Array(4 * height * width);
    const overlay = new THREE.DataTexture(data, width, height, THREE.RGBAFormat);
    overlay.needsUpdate = true;
    return { data, texture: overlay };
}

/** a plane that shows the view of overlay over the image with that name */
function addOverlayMesh(overlay, name) {
    const value = textureLoad(overlay.texture, viewPixel(movie.height, movie.width));
    const material = new THREE.MeshBasicNodeMaterial({ transparent: true, depthTest: false });
    material.colorNode = value.rgb;
    material.opacityNode = value.a;
    const mesh = new THREE.Mesh(new THREE.PlaneGeometry(movie.width, movie.height), material);
    mesh.renderOrder = 1;
    scene.add(mesh);
    images[name].overlays.push(mesh);
    placeImages();
}

/**
 * the image with that name in its place in the row, with its colorbar of the contrast limits over range [min, max],
 * the first vmin and vmax
 */
function addImage(name, image, [min, max]) {
    image.vmin.value = min;
    image.vmax.value = max;
    const colorbarCanvas = document.createElement("canvas");
    colorbarCanvas.className = "colorbar";
    colorbarCanvas.style.width = `${COLORBAR_WIDTH}px`;
    imagesBox.append(colorbarCanvas);
    image.colorbar = new Colorbar(colorbarCanvas, image.colormap.image.data, [min, max], (vmin, vmax) => {
        image.vmin.value = vmin;
        image.vmax.value = vmax;
        render();
    });
    image.overlays = [];
    scene.add(image.mesh);
    images[name] = image;
    placeImages();
}

/**
 * the images, their overlays and their colorbars in their places in the row: the slots of the images and their
 * colorbars side by side, centered at 0 in the scene
 */
function placeImages() {
    const n = IMAGE_NAMES.length;
    const slot = movie.width + colorbarSpan;
    for (const [name, image] of Object.entries(images)) {
        const i = IMAGE_NAMES.indexOf(name);
        for (const mesh of [image.mesh, ...image.overlays]) {
            mesh.position.x = (i - n / 2) * slot + movie.width / 2;
        }
        image.colorbar.canvas.style.left = `${(100 * (i * slot + movie.width)) / (n * slot)}%`;
        image.colorbar.draw();
    }
}

function render() {
    renderer.render(scene, camera);
}

/** the images and their colorbars as wide as the window, or as its height allows, the trace below them as wide */
function resize() {
    if (movie === null) {
        return;
    }
    const n = IMAGE_NAMES.length;
    // the CSS width of an image
    const imageWidth = Math.min(
        document.body.clientWidth / n - COLORBAR_WIDTH,
        ((window.innerHeight - 160 - TRACE_HEIGHT) * movie.width) / movie.height
    );
    const width = n * (imageWidth + COLORBAR_WIDTH);
    const height = (imageWidth * movie.height) / movie.width;
    colorbarSpan = (COLORBAR_WIDTH * movie.width) / imageWidth;
    camera.right = (n * (movie.width + colorbarSpan)) / 2;
    camera.left = -camera.right;
    camera.updateProjectionMatrix();
    canvas.style.width = `${width}px`;
    canvas.style.height = `${height}px`;
    renderer.setPixelRatio(window.devicePixelRatio);
    renderer.setSize(width, height, false);
    placeImages();
    traceCanvas.style.width = `${width}px`;
    traceCanvas.style.height = `${TRACE_HEIGHT}px`;
    traceCanvas.width = Math.round(width * window.devicePixelRatio);
    traceCanvas.height = Math.round(TRACE_HEIGHT * window.devicePixelRatio);
    render();
    drawTrace();
}

/** the trace of the selected signal over the frame index, in red, and the frame at a white line */
function drawTrace() {
    const context = traceCanvas.getContext("2d");
    const [width, height] = [traceCanvas.width, traceCanvas.height];
    const margin = 8 * window.devicePixelRatio;
    context.fillStyle = "#1b1b1b";
    context.fillRect(0, 0, width, height);
    if (trace === null) {
        return;
    }
    const nFrames = trace.length;
    let [low, high] = [Infinity, -Infinity];
    for (const value of trace) {
        [low, high] = [Math.min(low, value), Math.max(high, value)];
    }
    const span = high > low ? high - low : 1;
    const x = (frame) => margin + (frame / Math.max(nFrames - 1, 1)) * (width - 2 * margin);
    const y = (value) => height - margin - ((value - low) / span) * (height - 2 * margin);
    context.strokeStyle = "#ff3030";
    context.lineWidth = window.devicePixelRatio;
    context.beginPath();
    trace.forEach((value, frame) => {
        if (frame === 0) {
            context.moveTo(x(frame), y(value));
        } else {
            context.lineTo(x(frame), y(value));
        }
    });
    context.stroke();
    context.strokeStyle = "#ffffff";
    context.beginPath();
    context.moveTo(x(t), margin);
    context.lineTo(x(t), height - margin);
    context.stroke();
}

/** the frame at the horizontal position of a pointer event on the trace */
function traceFrame(event) {
    const box = traceCanvas.getBoundingClientRect();
    const margin = 8;
    const fraction = (event.clientX - box.left - margin) / (box.width - 2 * margin);
    return Math.round(Math.min(Math.max(fraction, 0), 1) * (movie.nFrames - 1));
}

/** shows frame value of the movie and of the compression, the last frame asked for while one is read */
async function showFrame(value) {
    requestedFrame = value;
    slider.value = value;
    if (reading) {
        return;
    }
    reading = true;
    while (requestedFrame !== null) {
        t = requestedFrame;
        requestedFrame = null;
        const frame = await movie.getFrame(t);
        device.queue.writeTexture({ texture: movieTexture }, frame, { bytesPerRow: 4 * movie.width }, [
            movie.width,
            movie.height,
        ]);
        if (frames !== null) {
            frames.t = t;
        }
        frameText.textContent = `frame ${t}`;
        render();
        drawTrace();
    }
    reading = false;
}

function updateButtons() {
    compressButton.disabled = movie === null || frames !== null || compressing || !(Number(frameRateInput.value) > 0);
    demixButton.disabled = demixer === null || signals !== null || demixing;
}

/** the device on the first drop, then the movie, its first frame and the vmin and vmax of its image */
async function loadMovie(file) {
    if (movie !== null) {
        showStatus("reload the browser version to open another movie");
        return;
    }
    try {
        if (device === null) {
            const adapters = await adaptersListed;
            if (!tuningOverlay.hidden) {
                showStatus("waiting for the kernel parameters...");
            }
            await adaptersTuned;
            showStatus("requesting the WebGPU device...");
            device = await createDevice(power.value);
            power.disabled = true;
            tuneAgainButton.disabled = true;
            const entry = adapters.find(({ powerPreference }) => powerPreference === power.value);
            setKernelConfig(loadKernelConfig(entry.configKey) ?? new KernelConfig());
            setDevice(device);
            await preloadShaders([
                ...new Set([...COMPRESSOR_SHADERS, ...DETRENDER_SHADERS, ...FRAMES_SHADERS, ...DEMIXER_SHADERS]),
            ]);
            renderer = new THREE.WebGPURenderer({ canvas, device, antialias: false });
            await renderer.init();
            plasma = createColormap(PLASMA);
            gray = createColormap(Uint8Array.from({ length: 1024 }, (_, i) => (i % 4 === 3 ? 255 : i >> 2)));
        }
        showStatus(`opening ${file.name}...`);
        const opened = await TiffMovie.open(file);

        movieTexture = device.createTexture({
            size: [opened.width, opened.height],
            format: "r32float",
            usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
        });
        scene = new THREE.Scene();
        scene.background = new THREE.Color("#1b1b1b");
        // its left and right in resize, from the width of the colorbars in the scene
        camera = new THREE.OrthographicCamera(-1, 1, opened.height / 2, -opened.height / 2, 0.1, 10);
        camera.position.z = 1;
        movie = opened;
        view.value.set(0, 0, movie.width, movie.height);

        // the vmin and vmax of 10 frames spread across the movie, as in run_pipeline_2p.py
        let vmin = Infinity;
        let vmax = -Infinity;
        for (let i = 0; i < 10; i++) {
            for (const value of await opened.getFrame(Math.trunc(i * ((opened.nFrames - 1) / 9)))) {
                vmin = Math.min(vmin, value);
                vmax = Math.max(vmax, value);
            }
        }
        addImage("movie", createImage(movieTexture, opened.height, opened.width, plasma), [vmin, vmax]);

        if (movie.frameRate !== null) {
            frameRateInput.value = movie.frameRate;
        }
        drop.hidden = true;
        canvas.hidden = false;
        traceCanvas.hidden = false;
        slider.max = movie.nFrames - 1;
        slider.disabled = false;
        resize();
        await showFrame(0);
        updateButtons();
        showStatus(`${file.name}: ${movie.nFrames} frames of ${movie.height} x ${movie.width} pixels`);
    } catch (error) {
        console.error(error);
        showStatus(`error: ${error.message}`);
    }
}

/** masknmf's spline_detrender of its pipelines, the window, the knot spacing and the smoothing in seconds */
function getSplineDetrender(nFrames, frameRate, windowSeconds, knotSeconds, sigmaSeconds) {
    return new SplineDetrender(nFrames, {
        numKnots: Math.max(4, Math.trunc(nFrames / frameRate / knotSeconds)),
        window: Math.trunc(windowSeconds * frameRate),
        sigma: Math.max(2.0, sigmaSeconds * frameRate),
    });
}

/**
 * the compression of run_pipeline_2p.py: masknmf's compress_config of TwoPhotonCalciumPipeline with blocks of 32 x 32
 * pixels and its compression detrender, then the compressed, AC and residual frames and the demixer of the compression
 */
async function compress() {
    compressing = true;
    updateButtons();
    frameRateInput.disabled = true;
    showStatus("compressing...");
    try {
        const frameRate = Number(frameRateInput.value);
        const start = performance.now();
        // masknmf's compression detrender: a window of 40 s, knots every 25 s and a smoothing of 0.3 s
        const detrender = getSplineDetrender(movie.nFrames, frameRate, 40, 25, 0.3);
        const compressor = new Compressor({
            blockSizes: [32, 32],
            maxComponents: 20,
            simConf: 5,
            maxConsecutiveFailures: 1,
            computeNormalizer: true,
            detrender,
        });
        const compression = await compressor.compress(movie, 0, {
            onProgress: (step, nSteps, what) => showStatus(`compressing, step ${step} of ${nSteps}: ${what}`),
        });
        detrender.destroy();
        compressionSeconds = (performance.now() - start) / 1000;
        const timings = compressor.getTimings();
        logChecksums(compression, compressionSeconds, timings);
        console.log("layout", compressor.getLayout());

        const compressionBuffers = new CompressionBuffers(compression);
        frames = new DemixingFrames(compressionBuffers);
        const [vmin, vmax] = await frames.computeVminVmax();
        for (const [name, frameTexture] of [
            ["compressed", frames.pmd],
            ["ac", frames.ac],
            ["residual", frames.residual],
        ]) {
            addImage(name, createImage(frameTexture, movie.height, movie.width, plasma), [vmin, vmax]);
        }
        frames.t = t;
        contourOverlay = createOverlay(movie.height, movie.width);
        addOverlayMesh(contourOverlay, "ac");
        addOverlayMesh(contourOverlay, "residual");
        demixer = await Demixer.create(compressionBuffers, compression, { frameBatchSize: FRAME_BATCH_SIZE });
        render();
        showTimes();
        showStatus(`compressed, rank ${compression.rank}`);
    } catch (error) {
        console.error(error);
        showStatus(`error: ${error.message}`);
        frameRateInput.disabled = false;
    }
    compressing = false;
    updateButtons();
}

/**
 * the rank, times and sums to compare with the Python Compressor, U V[:, 0] does not depend on the signs of
 * components
 */
function logChecksums(compression, seconds, timings) {
    const [nFrames, height, width] = compression.shape;
    const uv0 = new Float64Array(height * width);
    const { rows, cols, values } = compression.u;
    for (let entry = 0; entry < rows.length; entry++) {
        uv0[rows[entry]] += values[entry] * compression.v[cols[entry] * nFrames];
    }
    const sum = (array) => array.reduce((total, value) => total + value, 0);
    console.log({
        seconds,
        ...timings,
        rank: compression.rank,
        meanImageSum: sum(compression.meanImage),
        noiseStdImageSum: sum(compression.noiseStdImage),
        uv0SquaredNorm: sum(uv0.map((value) => value * value)),
    });
}

/** the contours of the signals in white, the selected one in red, in the overlay of the AC and residual images */
function drawContours() {
    const data = contourOverlay.data;
    data.fill(0);
    rois.contours.forEach((pixels, signal) => {
        if (signal !== selected) {
            for (const pixel of pixels) {
                data.set([255, 255, 255, 26], 4 * pixel);
            }
        }
    });
    if (selected !== null) {
        for (const pixel of rois.contours[selected]) {
            data.set([255, 0, 0, 255], 4 * pixel);
        }
    }
    contourOverlay.texture.needsUpdate = true;
}

/**
 * masknmf's contours and centers of the signals shown, computed by rois_worker.js while the demixing runs, then drawn.
 * The result of a call is dropped when updateRois was called again in the meantime.
 */
async function updateRois() {
    const request = ++roisRequests;
    const shown = signals;
    const a = await shown.getA();
    const { contours, centers } = await new Promise((resolve, reject) => {
        roisReplies.push({ resolve, reject });
        roisWorker.postMessage({ ...a, nSignals: shown.nSignals, fovShape: [movie.height, movie.width] });
    });
    if (request === roisRequests) {
        rois = { signals: shown, contours, centers, values: a.values };
        drawContours();
        render();
    }
}

/** highlight the contour of a signal and show its trace, null for no signal */
async function select(signal) {
    selected = signal;
    drawContours();
    trace = signal === null ? null : await signals.getTrace(signal);
    render();
    drawTrace();
}

/**
 * new signals in the frames, the selection cleared. The contours of the previous signals stay until those of the new
 * ones are computed: returns that update (updateRois)
 */
function showSignals(newSignals) {
    signals = newSignals;
    frames.setSignals(signals);
    if (selected !== null) {
        selected = null;
        trace = null;
        drawContours();
        drawTrace();
    }
    render();
    return updateRois();
}

/** the local correlation image of the superpixel initialization, its superpixels and pure superpixels */
function showSuperpixels() {
    const [image, peaks, purePeaks] = demixer.getSuperpixels();
    const [height, width] = [movie.height, movie.width];
    const imageTexture = device.createTexture({
        size: [width, height],
        format: "r32float",
        usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    device.queue.writeTexture({ texture: imageTexture }, image, { bytesPerRow: 4 * width }, [width, height]);
    let [vmin, vmax] = [Infinity, -Infinity];
    for (const value of image) {
        [vmin, vmax] = [Math.min(vmin, value), Math.max(vmax, value)];
    }
    addImage("initialized", createImage(imageTexture, height, width, gray), [vmin, vmax]);

    // squares of 5 x 5 pixels, the pure superpixels over the others
    superpixelOverlay = createOverlay(height, width);
    for (const [pixels, color] of [
        [peaks, [255, 0, 0, 255]],
        [purePeaks, [0, 255, 0, 255]],
    ]) {
        for (const pixel of pixels) {
            const [row, col] = [Math.floor(pixel / width), pixel % width];
            for (let y = Math.max(0, row - 2); y <= Math.min(height - 1, row + 2); y++) {
                for (let x = Math.max(0, col - 2); x <= Math.min(width - 1, col + 2); x++) {
                    superpixelOverlay.data.set(color, 4 * (y * width + x));
                }
            }
        }
    }
    superpixelOverlay.texture.needsUpdate = true;
    addOverlayMesh(superpixelOverlay, "initialized");
}

/**
 * the superpixel initialization and the pass of run_pipeline_2p.py with masknmf's demixing detrender, new signals
 * shown when they changed, after the last iteration the despeckled signals or the contours again
 */
async function demix() {
    demixing = true;
    updateButtons();
    showStatus("initializing...");
    // the iterations of the pass done, a bar without a value while the signals are initialized
    progress.max = NMF_CONFIG.maxiter;
    progress.removeAttribute("value");
    progress.hidden = false;
    const frameRate = Number(frameRateInput.value);
    // masknmf's demixing detrender: a window of 20 s, knots every 20 s and a smoothing of 0.3 s
    const detrender = getSplineDetrender(movie.nFrames, frameRate, 20, 20, 0.3);
    try {
        let start = performance.now();
        const initialSignals = await demixer.initializeSignals({ ...INIT_CONFIG, detrender });
        demixingSeconds = (performance.now() - start) / 1000;
        // the contours are computed while the pass runs, an error of theirs does not stop it
        showSignals(initialSignals).catch((error) => console.error(error));
        showSuperpixels();
        render();
        showTimes();

        const iterations = demixer.demix(signals, { ...NMF_CONFIG, detrender });
        for (;;) {
            start = performance.now();
            const { value: iteration, done } = await iterations.next();
            demixingSeconds += (performance.now() - start) / 1000;
            if (done) {
                break;
            }
            if (demixer.signals === signals) {
                frames.setSignals(signals);
                if (selected !== null) {
                    trace = await signals.getTrace(selected);
                }
            } else {
                showSignals(demixer.signals).catch((error) => console.error(error));
            }
            render();
            drawTrace();
            showTimes();
            showStatus(
                `iteration ${iteration}, ${signals.nSignals} signals, background rank ${demixer.backgroundRank}`
            );
            progress.value = iteration + 1;
            if (iteration + 1 === NMF_CONFIG.maxiter) {
                showStatus("despeckle and the outputs of the pass...");
            }
        }
        // the despeckled signals and the outputs of the pass, after its last iteration, with their contours
        if (demixer.signals === signals) {
            frames.setSignals(signals);
            await updateRois();
            await select(selected);
        } else {
            await showSignals(demixer.signals);
        }
        render();
        showTimes();
        showStatus(`demixed, ${signals.nSignals} signals`);
    } catch (error) {
        console.error(error);
        const stopped = error instanceof NoSignalsDetectedError ? "no signals" : "demix stopped";
        showStatus(`${stopped}: ${error.message}`);
    }
    progress.hidden = true;
    detrender.destroy();
    demixing = false;
    updateButtons();
}

/**
 * the image under a pointer event: its name and the position of the pointer in it, in fractions of its width and
 * height from its top left corner. Null between and beside the images
 */
function imageAt(event) {
    const box = canvas.getBoundingClientRect();
    const worldX = camera.left + ((event.clientX - box.left) / box.width) * (camera.right - camera.left);
    const worldY = camera.top - ((event.clientY - box.top) / box.height) * (camera.top - camera.bottom);
    const n = IMAGE_NAMES.length;
    for (let i = 0; i < n; i++) {
        const fx = (worldX - (i - n / 2) * (movie.width + colorbarSpan)) / movie.width;
        if (fx >= 0 && fx < 1) {
            return { name: IMAGE_NAMES[i], fx, fy: 0.5 - worldY / movie.height };
        }
    }
    return null;
}

/** masknmf's picking: the signal whose footprint contains the double clicked pixel, the nearest center of those */
function pickSignal(event) {
    // no picking until the contours of the signals shown are computed
    if (rois === null || rois.signals !== signals || movie === null) {
        return;
    }
    const at = imageAt(event);
    if (at !== null && PICKED_IMAGES.includes(at.name)) {
        const { x, y, z, w } = view.value;
        const [col, row] = [Math.floor(x + at.fx * z), Math.floor(y + at.fy * w)];
        const fovShape = [movie.height, movie.width];
        select(componentAtPixel(rois.signals.structures, rois.values, rois.centers, fovShape, [col, row]));
    }
}

/** zooms all images around the pixel under the pointer, from the whole field of view up to MAX_ZOOM */
function zoomImages(event) {
    const at = movie === null ? null : imageAt(event);
    if (at === null) {
        return;
    }
    event.preventDefault();
    const v = view.value;
    // the distance of the wheel in pixels, a zoom of 2 per 300 of them
    const distance = event.deltaY * [1, 16, 800][event.deltaMode];
    const width = Math.min(Math.max(v.z * 2 ** (distance / 300), movie.width / MAX_ZOOM), movie.width);
    const height = (width * movie.height) / movie.width;
    // the pixel under the pointer stays under it
    const [x, y] = [v.x + at.fx * (v.z - width), v.y + at.fy * (v.w - height)];
    v.set(
        Math.min(Math.max(x, 0), movie.width - width),
        Math.min(Math.max(y, 0), movie.height - height),
        width,
        height
    );
    render();
}

/** starts a drag that pans all images, with the first button on an image */
function startPan(event) {
    if (movie === null || event.button !== 0 || imageAt(event) === null) {
        return;
    }
    canvas.setPointerCapture(event.pointerId);
    panStart = { clientX: event.clientX, clientY: event.clientY, x: view.value.x, y: view.value.y };
}

/** pans all images with the drag, up to the edges of the field of view */
function pan(event) {
    if (panStart === null || !canvas.hasPointerCapture(event.pointerId)) {
        return;
    }
    const v = view.value;
    // the pixels of the field of view per CSS pixel: the canvas is as high as an image
    const scale = v.w / canvas.getBoundingClientRect().height;
    const x = panStart.x - (event.clientX - panStart.clientX) * scale;
    const y = panStart.y - (event.clientY - panStart.clientY) * scale;
    v.x = Math.min(Math.max(x, 0), movie.width - v.z);
    v.y = Math.min(Math.max(y, 0), movie.height - v.w);
    render();
}

// the entries of the device menu and the tuning of their adapters, which the first drop waits for
const adaptersListed = listAdapters();
const adaptersTuned = adaptersListed.then(tuneAdapters);
tuningButton.addEventListener("click", async () => showTuning(tuningPanel, await adaptersListed));
// the stored configs removed, the reload tunes all adapters again
tuneAgainButton.addEventListener("click", async () => {
    for (const { configKey } of await adaptersListed) {
        removeKernelConfig(configKey);
    }
    location.reload();
});
document.addEventListener("dragover", (event) => event.preventDefault());
document.addEventListener("drop", (event) => {
    event.preventDefault();
    const file = event.dataTransfer.files[0];
    if (file !== undefined) {
        loadMovie(file);
    }
});
slider.addEventListener("input", () => showFrame(Number(slider.value)));
frameRateInput.addEventListener("input", updateButtons);
compressButton.addEventListener("click", compress);
demixButton.addEventListener("click", demix);
canvas.addEventListener("dblclick", pickSignal);
canvas.addEventListener("wheel", zoomImages, { passive: false });
canvas.addEventListener("pointerdown", startPan);
canvas.addEventListener("pointermove", pan);
canvas.addEventListener("pointerup", () => {
    panStart = null;
});
traceCanvas.addEventListener("pointerdown", (event) => {
    if (trace !== null) {
        traceCanvas.setPointerCapture(event.pointerId);
        showFrame(traceFrame(event));
    }
});
traceCanvas.addEventListener("pointermove", (event) => {
    if (trace !== null && traceCanvas.hasPointerCapture(event.pointerId)) {
        showFrame(traceFrame(event));
    }
});
window.addEventListener("resize", resize);
