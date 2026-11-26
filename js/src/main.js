// The browser version of run_pipeline_2p.py: a motion corrected movie or a raw movie dropped onto the window, its
// frames read lazily from the file and shown with three.js on the WebGPU device of the computations, compressed with
// the compression of run_pipeline_2p.py when "compress" is clicked, then demixed with the first of masknmf's passes of
// TwoPhotonCalciumPipeline when "demix" is clicked, viewed while it runs. A raw movie, of 8-bit or 16-bit integers,
// gets masknmf's rigid or piecewise rigid motion correction: when "motion correct" is clicked, which shows the shifts
// before the compression, else in the compression. A drop of masknmf's HDF5 file of its motion correction loads that
// instead.
//
// On top: the frames of the movie, for a raw movie its motion corrected frames, the compressed frames, the local
// correlation image of the superpixel initialization with its superpixels (red) and pure superpixels (green), and the
// frames of masknmf's AC and residual arrays with the contours of the signals, each image with a colorbar of its
// contrast limits on its right: drag a handle to move it, between the handles to move both, and double click a value to
// type it in. The compressed, AC and residual frames are without rescaling. The wheel zooms the images around the pixel
// under the pointer and a drag pans them, all images together. Double click a signal in the compressed, AC or residual
// image to show its trace below, outside the signals to clear it. The trace and the slider at the bottom set the frame.
// For a raw movie, the shifts of its motion correction are between the images and the trace, as masknmf's
// MotionCorrectionVis shows them, and they also set the frame. With piecewise rigid shifts, white vectors over the
// movie show the shift of each patch minus the mean of its frame.
//
// At the first visit, the tuner (tuning.js) measures the parameters of the kernels for each adapter of the device menu
// and stores them in the browser, with an overlay that shows its progress. "tuning" shows the stored parameters.

import * as THREE from "three/webgpu";
import { clamp, float, ivec2, min, texture, textureLoad, uniform, uv, vec2 } from "three/tsl";

import { createTexture, destroyComputations, preloadShaders, setDevice } from "./core/gpu.js";
import {
    KernelConfig,
    getAdapterKey,
    loadKernelConfig,
    removeKernelConfig,
    saveKernelConfig,
    setKernelConfig,
} from "./core/kernel_config.js";
import { TUNING_SHADERS, measureUploadBytes, tuneKernelConfig } from "./tuning.js";
import { showTuning } from "./ui/tuning_panel.js";
import { TiffMovie } from "./io/tiff.js";
import { ScanImageTiff, isScanImageTiff } from "./io/scanimage_tiff.js";
import { Hdf5Movie, ZarrMovie } from "./io/array_movie.js";
import {
    PiecewiseRigidMotionCorrector,
    RigidMotionCorrector,
    exportMotionCorrection,
    loadMotionCorrection,
} from "./motion_correct/motion_correction.js";
import { MOTION_CORRECTED_FRAMES_SHADERS, MotionCorrectedFrames } from "./motion_correct/frames.js";
import { DETRENDER_SHADERS, SplineDetrender } from "./core/detrender.js";
import { COMPRESSOR_SHADERS, Compressor } from "./compress/compressor.js";
import { CompressionBuffers } from "./compress/compression.js";
import { DEMIXING_FRAMES_SHADERS, DemixingFrames } from "./demix/frames.js";
import { DEMIXER_SHADERS, Demixer, NoSignalsDetectedError } from "./demix/demixer.js";
import { componentAtPixel } from "./ui/rois.js";
import { Colorbar } from "./ui/colorbar.js";
import { PLASMA } from "./ui/plasma.js";

const power = document.getElementById("power");
const tuningButton = document.getElementById("tuning");
const tuningOverlay = document.getElementById("tuning-overlay");
const tuningStep = document.getElementById("tuning-step");
const tuningProgress = document.getElementById("tuning-progress");
const tuningPanel = document.getElementById("tuning-panel");
const tuneAgainButton = document.getElementById("tune-again");
const datasetControls = document.getElementById("dataset-controls");
const datasetMenu = document.getElementById("dataset");
const motionCorrectionControls = document.getElementById("motion-correction-controls");
const motionCorrectionMenu = document.getElementById("motion-correction");
const templatePassesInput = document.getElementById("template-passes");
const motionCorrectButton = document.getElementById("motion-correct");
const saveMotionCorrectionButton = document.getElementById("save-motion-correction");
const frameRateInput = document.getElementById("frame-rate");
const compressButton = document.getElementById("compress");
const demixButton = document.getElementById("demix");
const timesText = document.getElementById("times");
const statusText = document.getElementById("status");
const progress = document.getElementById("progress");
const canvas = document.getElementById("canvas");
// the canvas of the images and the canvases of their colorbars over it
const imagesBox = document.getElementById("images");
const shiftsCanvas = document.getElementById("shifts");
const traceCanvas = document.getElementById("trace");
const drop = document.getElementById("drop");
const slider = document.getElementById("slider");
const frameText = document.getElementById("frame");

// the images in a row, each with its colorbar on its right, COLORBAR_WIDTH CSS pixels wide as in run_pipeline_2p.py;
// for a raw movie also its motion corrected frames right of its frames
const IMAGE_NAMES = ["movie", "compressed", "initialized", "ac", "residual"];
const RAW_IMAGE_NAMES = ["movie", "corrected", "compressed", "initialized", "ac", "residual"];
const COLORBAR_WIDTH = 80;
// the images where a double click selects a signal
const PICKED_IMAGES = ["compressed", "ac", "residual"];
// the height of the trace and of the shifts of a raw movie in CSS pixels
const TRACE_HEIGHT = 220;
const SHIFTS_HEIGHT = 120;
// the colors of the row and the column shifts, those of masknmf's MotionCorrectionVis
const SHIFT_COLORS = ["rgb(255, 153, 51)", "rgb(102, 179, 255)"];
// the length of the vector of a shift of one pixel in pixels of the movie, as masknmf's MotionCorrectionVis draws it
const VECTOR_SCALE = 5;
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
// masknmf's RigidMotionCorrectionConfig and PiecewiseRigidMotionCorrectionConfig with the frame_batch_size of
// TwoPhotonCalciumPipeline, by the entry of the motion correction menu
const MOTION_CORRECTION_CONFIGS = {
    rigid: { maxShifts: [15, 15], batchSize: FRAME_BATCH_SIZE },
    "piecewise rigid": {
        minimumPatchSizes: [50, 50],
        overlaps: [5, 5],
        maxRigidShifts: [15, 15],
        maxDeviationRigid: [2, 2],
        batchSize: FRAME_BATCH_SIZE,
    },
};
// masknmf's num_iterations of compute_template, the template passes, by the entry of the motion correction menu: the
// default of the template passes input
const TEMPLATE_PASSES = { rigid: 3, "piecewise rigid": 1 };

let device = null;
let renderer = null;
let scene = null;
let camera = null;
let plasma = null;
let gray = null;
// the file or folder of the dataset menu, { name, open(path) }, open a promise of the movie of the array at path
let datasetSource = null;
let movie = null;
// whether the movie is a raw movie, of 8-bit or 16-bit integers, and the images of its row
let raw = false;
let imageNames = IMAGE_NAMES;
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
// the motion correction of a raw movie, the result of motionCorrect or loadMotionCorrection, its motion corrected
// frames, the row and the column shift of each frame (see getShiftTraces), and the vectors of its patches over the
// movie image (see createVectors)
let motionCorrection = null;
let corrected = null;
let shiftTraces = null;
let vectors = null;
let correcting = false;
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
const roisWorker = new Worker(new URL("./ui/rois_worker.js", import.meta.url), { type: "module" });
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
let motionCorrectionSeconds = null;
let compressionSeconds = null;
let demixingSeconds = null;
// the frame shown, the frame asked for while another one was read, and the promise of the frames that showFrame reads
// until no other one is asked for
let t = 0;
let requestedFrame = null;
let showing = null;
// the number of movies that clearMovie cleared: an async step of a cleared movie stops when it sees another number
let movieGeneration = 0;
// true while loadMovie opens a movie
let opening = false;

function showStatus(text) {
    statusText.textContent = text;
}

function showTimes() {
    const times = [];
    if (motionCorrectionSeconds !== null) {
        times.push(`motion correction: ${motionCorrectionSeconds.toFixed(1)} s`);
    }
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
    const n = imageNames.length;
    const slot = movie.width + colorbarSpan;
    for (const [name, image] of Object.entries(images)) {
        const i = imageNames.indexOf(name);
        for (const mesh of [image.mesh, ...image.overlays]) {
            mesh.position.x = (i - n / 2) * slot + movie.width / 2;
        }
        image.colorbar.canvas.style.left = `${(100 * (i * slot + movie.width)) / (n * slot)}%`;
        image.colorbar.draw();
    }
}

function render() {
    if (vectors !== null) {
        updateVectors();
    }
    renderer.render(scene, camera);
}

/**
 * the images and their colorbars as wide as the window, or as its height allows, the shifts of a raw movie and the
 * trace below them as wide
 */
function resize() {
    if (movie === null) {
        return;
    }
    const n = imageNames.length;
    // the CSS width of an image
    const imageWidth = Math.min(
        document.body.clientWidth / n - COLORBAR_WIDTH,
        ((window.innerHeight - 160 - TRACE_HEIGHT - (raw ? SHIFTS_HEIGHT : 0)) * movie.width) / movie.height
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
    for (const [plotCanvas, plotHeight] of [
        [shiftsCanvas, SHIFTS_HEIGHT],
        [traceCanvas, TRACE_HEIGHT],
    ]) {
        plotCanvas.style.width = `${width}px`;
        plotCanvas.style.height = `${plotHeight}px`;
        plotCanvas.width = Math.round(width * window.devicePixelRatio);
        plotCanvas.height = Math.round(plotHeight * window.devicePixelRatio);
    }
    render();
    drawShifts();
    drawTrace();
}

/**
 * the row (orange) and the column (blue) shift of each frame over the frame index, as masknmf's MotionCorrectionVis
 * shows them, their values at frame t and their range in pixels, and frame t at a white line
 */
function drawShifts() {
    const context = shiftsCanvas.getContext("2d");
    const [width, height] = [shiftsCanvas.width, shiftsCanvas.height];
    const margin = 8 * window.devicePixelRatio;
    context.fillStyle = "#1b1b1b";
    context.fillRect(0, 0, width, height);
    if (shiftTraces === null) {
        return;
    }
    const nFrames = shiftTraces[0].length;
    let [low, high] = [Infinity, -Infinity];
    for (const trace of shiftTraces) {
        for (const value of trace) {
            [low, high] = [Math.min(low, value), Math.max(high, value)];
        }
    }
    const span = high > low ? high - low : 1;
    const x = (frame) => margin + (frame / Math.max(nFrames - 1, 1)) * (width - 2 * margin);
    const y = (value) => height - margin - ((value - low) / span) * (height - 2 * margin);
    context.lineWidth = window.devicePixelRatio;
    shiftTraces.forEach((trace, axis) => {
        context.strokeStyle = SHIFT_COLORS[axis];
        context.beginPath();
        trace.forEach((value, frame) => {
            if (frame === 0) {
                context.moveTo(x(frame), y(value));
            } else {
                context.lineTo(x(frame), y(value));
            }
        });
        context.stroke();
    });
    context.strokeStyle = "#ffffff";
    context.beginPath();
    context.moveTo(x(t), margin);
    context.lineTo(x(t), height - margin);
    context.stroke();
    // the shifts at frame t at the top left, the range at the right
    const fontSize = 12 * window.devicePixelRatio;
    context.font = `${fontSize}px system-ui, sans-serif`;
    context.textBaseline = "top";
    ["row shift", "column shift"].forEach((label, axis) => {
        context.fillStyle = SHIFT_COLORS[axis];
        context.fillText(`${label} ${shiftTraces[axis][t].toFixed(2)} px`, 2 * margin, margin + axis * 1.4 * fontSize);
    });
    context.fillStyle = "#aaaaaa";
    context.textAlign = "right";
    context.fillText(`${high.toFixed(2)} px`, width - 2 * margin, margin);
    context.textBaseline = "bottom";
    context.fillText(`${low.toFixed(2)} px`, width - 2 * margin, height - margin);
    context.textAlign = "left";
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

/** the frame at the horizontal position of a pointer event on a canvas over the frames: the shifts or the trace */
function getFrameAt(plotCanvas, event) {
    const box = plotCanvas.getBoundingClientRect();
    const margin = 8;
    const fraction = (event.clientX - box.left - margin) / (box.width - 2 * margin);
    return Math.round(Math.min(Math.max(fraction, 0), 1) * (movie.nFrames - 1));
}

/**
 * shows frame value of the movie, of its motion correction and of the compression, the last frame asked for while one
 * is read; returns the promise of the frames read until no other one is asked for (showing)
 */
function showFrame(value) {
    requestedFrame = value;
    slider.value = value;
    showing ??= showRequestedFrames();
    return showing;
}

/** the frames that showFrame asks for, until no other one is asked for */
async function showRequestedFrames() {
    try {
        while (requestedFrame !== null) {
            t = requestedFrame;
            requestedFrame = null;
            const [frame] = await Promise.all([movie.getFrame(t), corrected?.computeFrame(t)]);
            device.queue.writeTexture({ texture: movieTexture }, frame, { bytesPerRow: 4 * movie.width }, [
                movie.width,
                movie.height,
            ]);
            if (frames !== null) {
                frames.t = t;
            }
            frameText.textContent = `frame ${t}`;
            render();
            drawShifts();
            drawTrace();
        }
    } finally {
        showing = null;
    }
}

function updateButtons() {
    const busy = correcting || compressing || demixing;
    // a raw movie without a motion correction needs a whole number of template passes, at least 1
    const templatePasses = Number(templatePassesInput.value);
    const noTemplate = raw && motionCorrection === null && !(Number.isInteger(templatePasses) && templatePasses >= 1);
    compressButton.disabled =
        movie === null || frames !== null || busy || !(Number(frameRateInput.value) > 0) || noTemplate;
    demixButton.disabled = demixer === null || signals !== null || demixing;
    motionCorrectButton.disabled = !raw || motionCorrection !== null || busy || noTemplate;
    motionCorrectionMenu.disabled = !raw || motionCorrection !== null || busy;
    templatePassesInput.disabled = motionCorrectionMenu.disabled;
    saveMotionCorrectionButton.disabled = motionCorrection === null || motionCorrection.template === null;
}

/**
 * the device on the first drop, then the movie of openMovie() of the file or folder name, its first frame and the vmin
 * and vmax of its image
 */
async function loadMovie(name, openMovie) {
    if (isBusy()) {
        showStatus("wait for the end of the running step, then drop the movie again");
        return;
    }
    opening = true;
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
                ...new Set([
                    ...COMPRESSOR_SHADERS,
                    ...DETRENDER_SHADERS,
                    ...DEMIXING_FRAMES_SHADERS,
                    ...MOTION_CORRECTED_FRAMES_SHADERS,
                    ...DEMIXER_SHADERS,
                ]),
            ]);
            renderer = new THREE.WebGPURenderer({ canvas, device, antialias: false });
            await renderer.init();
            plasma = createColormap(PLASMA);
            gray = createColormap(Uint8Array.from({ length: 1024 }, (_, i) => (i % 4 === 3 ? 255 : i >> 2)));
        }
        if (movie !== null) {
            await clearMovie();
        }
        showStatus(`opening ${name}...`);
        const opened = await openMovie();
        raw = opened.dtype !== "float32";
        imageNames = raw ? RAW_IMAGE_NAMES : IMAGE_NAMES;

        movieTexture = createTexture({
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
        motionCorrectionControls.hidden = !raw;
        shiftsCanvas.hidden = !raw;
        traceCanvas.hidden = false;
        slider.max = movie.nFrames - 1;
        slider.disabled = false;
        resize();
        await showFrame(0);
        updateButtons();
        // the name of the file or folder, and the path of the array in it of an HDF5 file or a zarr folder
        const where = movie.path === undefined ? name : `${name} ${movie.path}`;
        showStatus(`${where}: ${movie.nFrames} ${movie.dtype} frames of ${movie.height} x ${movie.width} pixels`);
    } catch (error) {
        console.error(error);
        showStatus(`error: ${error.message}`);
    } finally {
        opening = false;
    }
}

/** whether a step runs that a new movie must not interrupt: an opening, the motion correction, compress or demix */
function isBusy() {
    return opening || correcting || compressing || demixing;
}

/**
 * Clears the movie and all that the page made of it, for another movie: waits for the frame that showFrame reads,
 * destroys the GPU buffers and textures of the computations (destroyComputations), disposes of the meshes, materials
 * and overlays of three.js, removes the colorbars, stops the reads of the movie, and resets the state, the bar, the
 * shifts and the trace. The device, the renderer, the colormaps and the kernel configs stay.
 */
async function clearMovie() {
    requestedFrame = null;
    await showing?.catch(() => {});
    movieGeneration++;
    // a reply of rois_worker.js for the signals of the movie is dropped
    roisRequests++;
    for (const image of Object.values(images)) {
        for (const mesh of [image.mesh, ...image.overlays]) {
            mesh.geometry.dispose();
            mesh.material.dispose();
        }
        image.colorbar.canvas.remove();
    }
    for (const name of Object.keys(images)) {
        delete images[name];
    }
    superpixelOverlay?.texture.dispose();
    contourOverlay?.texture.dispose();
    if (vectors !== null) {
        vectors.lines.geometry.dispose();
        vectors.lines.material.dispose();
    }
    movie.destroy?.();
    destroyComputations();
    movie = movieTexture = frames = demixer = signals = rois = selected = trace = null;
    motionCorrection = corrected = shiftTraces = vectors = superpixelOverlay = contourOverlay = null;
    motionCorrectionSeconds = compressionSeconds = demixingSeconds = null;
    raw = false;
    imageNames = IMAGE_NAMES;
    t = 0;
    frameRateInput.value = "";
    frameRateInput.disabled = false;
    motionCorrectionMenu.value = "rigid";
    templatePassesInput.value = TEMPLATE_PASSES.rigid;
    showTimes();
    progress.hidden = true;
    for (const element of [canvas, motionCorrectionControls, shiftsCanvas, traceCanvas]) {
        element.hidden = true;
    }
    drop.hidden = false;
    slider.value = 0;
    slider.disabled = true;
    frameText.textContent = "frame 0";
    updateButtons();
}

/**
 * A drop, its entry (the entry of the first item, for a folder) and its Files: a folder is a zarr folder; an HDF5
 * file holds a movie, or a motion correction of masknmf for the open raw movie; other files are TIFF or ScanImage
 * movies. The array of a zarr folder or an HDF5 file opens as the movie, or the dataset menu chooses it if there are
 * several.
 */
async function openDrop(entry, files) {
    if (isBusy()) {
        showStatus("wait for the end of the running step, then drop the file again");
        return;
    }
    const folder = await getDroppedFolder(entry, files);
    if (folder !== null) {
        const { arrays } = await ZarrMovie.list(folder.files);
        chooseArray(folder.name, arrays, (path) => ZarrMovie.open(folder.name, folder.files, path));
        return;
    }
    const [file] = files;
    if (file === undefined) {
        return;
    }
    if (/\.(h5|hdf5)$/i.test(file.name)) {
        const { arrays, motionCorrection: isMotionCorrection } = await Hdf5Movie.list(file);
        if (isMotionCorrection) {
            if (raw) {
                await openMotionCorrection(file);
            } else {
                showStatus(`${file.name} holds a motion correction: open its raw movie first`);
            }
            return;
        }
        chooseArray(file.name, arrays, (path) => Hdf5Movie.open(file, path));
        return;
    }
    // a TIFF movie has no datasets
    datasetControls.hidden = true;
    await loadMovie(file.name, async () =>
        (await isScanImageTiff(file)) ? ScanImageTiff.open(file) : TiffMovie.open(file)
    );
}

/**
 * the dropped folder, { name, files }, its Files by their paths in it ([path, File] each), or null: from the entry of
 * a folder that a drop from the desktop gives, or from Files with a webkitRelativePath, as an input of a folder gives
 * them
 */
async function getDroppedFolder(entry, files) {
    if (entry?.isDirectory) {
        const folderFiles = [];
        // the entries of a folder come in batches, until an empty one
        const readFolder = async (folderEntry, prefix) => {
            const reader = folderEntry.createReader();
            for (;;) {
                const entries = await new Promise((resolve, reject) => reader.readEntries(resolve, reject));
                if (entries.length === 0) {
                    return;
                }
                for (const child of entries) {
                    if (child.isDirectory) {
                        await readFolder(child, `${prefix}${child.name}/`);
                    } else {
                        const file = await new Promise((resolve, reject) => child.file(resolve, reject));
                        folderFiles.push([`${prefix}${child.name}`, file]);
                    }
                }
            }
        };
        await readFolder(entry, "");
        return { name: entry.name, files: folderFiles };
    }
    const inFolder = files.filter((file) => file.webkitRelativePath !== "");
    if (inFolder.length === 0) {
        return null;
    }
    return {
        name: inFolder[0].webkitRelativePath.split("/")[0],
        files: inFolder.map((file) => [file.webkitRelativePath.split("/").slice(1).join("/"), file]),
    };
}

/**
 * the movie of the array of the file or folder name, arrays as ZarrMovie.list and Hdf5Movie.list give them, the only
 * one, or the one of the dataset menu if there are several; open(path) gives the movie of the array at path
 */
function chooseArray(name, arrays, open) {
    if (arrays.length === 0) {
        throw new Error(`${name} has no array of 3 dimensions of 8-bit or 16-bit integers or float32 values`);
    }
    if (arrays.length === 1) {
        datasetControls.hidden = true;
        loadMovie(name, () => open(arrays[0].path));
        return;
    }
    datasetSource = { name, open };
    datasetMenu.replaceChildren(
        new Option("choose", "", true, true),
        ...arrays.map(({ path, shape, dtype }) => new Option(`${path}: ${shape.join(" x ")} ${dtype}`, path))
    );
    datasetMenu.options[0].disabled = true;
    datasetControls.hidden = false;
    showStatus(`${name} holds ${arrays.length} arrays: choose the dataset`);
}

/** a corrector of the motion correction of the menu, see MOTION_CORRECTION_CONFIGS */
function createMotionCorrector() {
    const config = MOTION_CORRECTION_CONFIGS[motionCorrectionMenu.value];
    return motionCorrectionMenu.value === "rigid"
        ? new RigidMotionCorrector(config)
        : new PiecewiseRigidMotionCorrector(config);
}

/**
 * the template of a corrector of the raw movie (its computeTemplate) with the template passes of the input, with its
 * steps on the progress bar
 */
async function computeTemplate(corrector) {
    showStatus("motion correction: the template...");
    progress.removeAttribute("value");
    await corrector.computeTemplate(movie, {
        numIterations: Number(templatePassesInput.value),
        onProgress: (step, nSteps) => {
            progress.max = nSteps;
            progress.value = step;
            showStatus(`motion correction: the template, step ${step} of ${nSteps}`);
        },
    });
}

/**
 * masknmf's motion correction of the raw movie, rigid or piecewise rigid by the menu: the template and the shifts of
 * the frames, with the progress bar, then shown (showMotionCorrection)
 */
async function motionCorrect() {
    correcting = true;
    updateButtons();
    progress.hidden = false;
    try {
        const start = performance.now();
        const corrector = createMotionCorrector();
        let result;
        try {
            await computeTemplate(corrector);
            result = await corrector.motionCorrect(movie, {
                onProgress: (nDone, nFrames) => {
                    progress.max = nFrames;
                    progress.value = nDone;
                    showStatus(`motion correction: the shifts of ${nDone} of ${nFrames} frames`);
                },
            });
        } finally {
            // its GPU buffers freed before those of the motion corrected frames
            corrector.destroy();
        }
        motionCorrectionSeconds = (performance.now() - start) / 1000;
        await showMotionCorrection(result);
        showTimes();
        const patches = result.patchGrid === undefined ? "" : `, ${result.patchGrid.join(" x ")} patches`;
        showStatus(`motion corrected, ${motionCorrectionMenu.value}${patches}`);
    } catch (error) {
        console.error(error);
        showStatus(`error: ${error.message}`);
    }
    progress.hidden = true;
    correcting = false;
    updateButtons();
}

/**
 * a motion correction of the raw movie shown: its motion corrected frames right of the movie with the contrast limits
 * of 10 of them, its shifts below the images, and with piecewise rigid shifts the vectors of the patches over the movie
 */
async function showMotionCorrection(result) {
    const correctedFrames = new MotionCorrectedFrames(movie, result);
    const range = await correctedFrames.computeVminVmax();
    addImage("corrected", createImage(correctedFrames.frame, movie.height, movie.width, plasma), range);
    motionCorrection = result;
    corrected = correctedFrames;
    shiftTraces = getShiftTraces(result);
    motionCorrectionMenu.value = result.patchGrid === undefined ? "rigid" : "piecewise rigid";
    if (result.patchGrid !== undefined) {
        vectors = createVectors(result.patchGrid);
    }
    updateButtons();
    await showFrame(t);
}

/**
 * the row and the column shift of each frame of a motion correction, [rows, columns]: of piecewise rigid shifts the
 * mean over the patches, as masknmf's MotionCorrectionVis shows them
 */
function getShiftTraces({ shifts, patchGrid }) {
    const nPatches = patchGrid === undefined ? 1 : patchGrid[0] * patchGrid[1];
    const nFrames = shifts.length / (2 * nPatches);
    const traces = [new Float32Array(nFrames), new Float32Array(nFrames)];
    for (let frame = 0; frame < nFrames; frame++) {
        for (let axis = 0; axis < 2; axis++) {
            let sum = 0;
            for (let patch = 0; patch < nPatches; patch++) {
                sum += shifts[2 * (frame * nPatches + patch) + axis];
            }
            traces[axis][frame] = sum / nPatches;
        }
    }
    return traces;
}

/**
 * the centers of the patches of a patch grid, [row, column] each, the patches in row-major order: masknmf's
 * compute_pwrigid_patch_midpoints, torch.round of linspace(0, size, n + 2)[1:-1] for each axis, halves to even
 */
function getPatchCenters([nRows, nColumns]) {
    const getCenters = (n, size) =>
        Array.from({ length: n }, (_, i) => {
            const value = ((i + 1) * size) / (n + 1);
            const rounded = Math.round(value);
            return rounded - value === 0.5 && rounded % 2 === 1 ? rounded - 1 : rounded;
        });
    const columns = getCenters(nColumns, movie.width);
    return getCenters(nRows, movie.height).flatMap((row) => columns.map((column) => [row, column]));
}

/**
 * the vectors of the patches of a patch grid over the movie image, white lines, three per patch with the arrowhead,
 * set at each render by updateVectors: { lines, centers }
 */
function createVectors(patchGrid) {
    const centers = getPatchCenters(patchGrid);
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute("position", new THREE.BufferAttribute(new Float32Array(centers.length * 6 * 3), 3));
    const material = new THREE.LineBasicNodeMaterial({ color: 0xffffff, depthTest: false });
    const lines = new THREE.LineSegments(geometry, material);
    lines.renderOrder = 2;
    lines.frustumCulled = false;
    scene.add(lines);
    return { lines, centers };
}

/**
 * The vectors of the patches at frame t in the view of the movie image, as masknmf's MotionCorrectionVis draws them:
 * from the center of each patch, VECTOR_SCALE times its shift minus the mean shift of its frame, its column shift along
 * x and its row shift down the rows (masknmf's pwrigid_shifts_to_ndvector gives the centers as (x, y) but the shifts as
 * (row, column)). A vector that leaves the view is not drawn.
 */
function updateVectors() {
    const { lines, centers } = vectors;
    const positions = lines.geometry.attributes.position;
    const { x: viewX, y: viewY, z: viewWidth, w: viewHeight } = view.value;
    // the left edge of the movie image in the scene, the scene units per pixel of the view
    const left = (imageNames.indexOf("movie") - imageNames.length / 2) * (movie.width + colorbarSpan);
    const [scaleX, scaleY] = [movie.width / viewWidth, movie.height / viewHeight];
    // the arrowhead: the vector turned by 150 degrees each way, 0.3 times as long, from the tip
    const [cos, sin] = [0.3 * Math.cos((5 * Math.PI) / 6), 0.3 * Math.sin((5 * Math.PI) / 6)];
    const shifts = motionCorrection.shifts;
    let nVertices = 0;
    centers.forEach(([row, column], patch) => {
        const first = 2 * (t * centers.length + patch);
        const dx = VECTOR_SCALE * (shifts[first + 1] - shiftTraces[1][t]);
        const dy = VECTOR_SCALE * (shifts[first] - shiftTraces[0][t]);
        // the center of the pixel, in pixels of the movie from its top left corner
        const start = [column + 0.5, row + 0.5];
        const tip = [start[0] + dx, start[1] + dy];
        const points = [start, tip];
        for (const side of [1, -1]) {
            points.push(tip, [tip[0] + cos * dx - side * sin * dy, tip[1] + side * sin * dx + cos * dy]);
        }
        const inView = ([x, y]) => x >= viewX && x <= viewX + viewWidth && y >= viewY && y <= viewY + viewHeight;
        if (points.every(inView)) {
            for (const [x, y] of points) {
                positions.setXYZ(nVertices++, left + (x - viewX) * scaleX, movie.height / 2 - (y - viewY) * scaleY, 0);
            }
        }
    });
    lines.geometry.setDrawRange(0, nVertices);
    positions.needsUpdate = true;
}

/**
 * masknmf's HDF5 file of a motion correction of the raw movie (see loadMotionCorrection) shown, in place of "motion
 * correct"
 */
async function openMotionCorrection(file) {
    if (motionCorrection !== null || correcting || compressing) {
        showStatus("the movie has a motion correction, drop the movie again to load another one");
        return;
    }
    correcting = true;
    updateButtons();
    showStatus(`opening ${file.name}...`);
    try {
        const result = await loadMotionCorrection(new Uint8Array(await file.arrayBuffer()));
        if (result.template !== null && (result.height !== movie.height || result.width !== movie.width)) {
            throw new Error(
                `the template of ${file.name} has ${result.height} x ${result.width} pixels, not ` +
                    `${movie.height} x ${movie.width}`
            );
        }
        await showMotionCorrection(result);
        showStatus(`${file.name}: the ${motionCorrectionMenu.value} motion correction of ${movie.nFrames} frames`);
    } catch (error) {
        console.error(error);
        showStatus(`error: ${error.message}`);
    }
    correcting = false;
    updateButtons();
}

/** masknmf's HDF5 file of the motion correction (exportMotionCorrection), downloaded */
async function saveMotionCorrection() {
    try {
        const bytes = await exportMotionCorrection(motionCorrection);
        const link = document.createElement("a");
        link.href = URL.createObjectURL(new Blob([bytes], { type: "application/x-hdf5" }));
        link.download = `${movie.file.name.replace(/\.[^.]*$/, "")}_motion_correction.hdf5`;
        link.click();
        // after the download has the bytes
        setTimeout(() => URL.revokeObjectURL(link.href), 60000);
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
        // a raw movie with the shifts of its motion correction, else with the corrector of the menu and its template:
        // the compression estimates the shifts
        const options = {};
        if (raw && motionCorrection !== null) {
            options.motionCorrection = motionCorrection;
        } else if (raw) {
            options.motionCorrector = createMotionCorrector();
            progress.hidden = false;
            await computeTemplate(options.motionCorrector);
            progress.hidden = true;
            showStatus("compressing...");
        }
        const compression = await compressor.compress(movie, 0, {
            onProgress: (step, nSteps, what) => showStatus(`compressing, step ${step} of ${nSteps}: ${what}`),
            ...options,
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
        if (raw && motionCorrection === null) {
            await showMotionCorrection(compression.motionCorrection);
        }
        render();
        showTimes();
        showStatus(`compressed, rank ${compression.rank}`);
    } catch (error) {
        console.error(error);
        showStatus(`error: ${error.message}`);
        frameRateInput.disabled = false;
    }
    progress.hidden = true;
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
    const generation = movieGeneration;
    selected = signal;
    drawContours();
    const signalTrace = signal === null ? null : await signals.getTrace(signal);
    // not the trace of a cleared movie
    if (generation === movieGeneration) {
        trace = signalTrace;
        render();
        drawTrace();
    }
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
    const imageTexture = createTexture({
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
    const n = imageNames.length;
    for (let i = 0; i < n; i++) {
        const fx = (worldX - (i - n / 2) * (movie.width + colorbarSpan)) / movie.width;
        if (fx >= 0 && fx < 1) {
            return { name: imageNames[i], fx, fy: 0.5 - worldY / movie.height };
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
// a movie, or masknmf's HDF5 file of the motion correction of the raw movie; the entry and the Files of a drop are only
// there during its event
document.addEventListener("drop", (event) => {
    event.preventDefault();
    const entry = event.dataTransfer.items[0]?.webkitGetAsEntry() ?? null;
    openDrop(entry, [...event.dataTransfer.files]).catch((error) => {
        console.error(error);
        showStatus(`error: ${error.message}`);
    });
});
// the array of the dataset menu as the movie
datasetMenu.addEventListener("change", () => {
    const { name, open } = datasetSource;
    loadMovie(name, () => open(datasetMenu.value));
});
slider.addEventListener("input", () => showFrame(Number(slider.value)));
frameRateInput.addEventListener("input", updateButtons);
// the template passes of masknmf for the chosen motion correction
motionCorrectionMenu.addEventListener("change", () => {
    templatePassesInput.value = TEMPLATE_PASSES[motionCorrectionMenu.value];
    updateButtons();
});
templatePassesInput.addEventListener("input", updateButtons);
motionCorrectButton.addEventListener("click", motionCorrect);
saveMotionCorrectionButton.addEventListener("click", saveMotionCorrection);
compressButton.addEventListener("click", compress);
demixButton.addEventListener("click", demix);
canvas.addEventListener("dblclick", pickSignal);
canvas.addEventListener("wheel", zoomImages, { passive: false });
canvas.addEventListener("pointerdown", startPan);
canvas.addEventListener("pointermove", pan);
canvas.addEventListener("pointerup", () => {
    panStart = null;
});
// a click or a drag on the shifts or on the trace sets the frame
for (const [plotCanvas, isShown] of [
    [shiftsCanvas, () => shiftTraces !== null],
    [traceCanvas, () => trace !== null],
]) {
    plotCanvas.addEventListener("pointerdown", (event) => {
        if (isShown()) {
            plotCanvas.setPointerCapture(event.pointerId);
            showFrame(getFrameAt(plotCanvas, event));
        }
    });
    plotCanvas.addEventListener("pointermove", (event) => {
        if (isShown() && plotCanvas.hasPointerCapture(event.pointerId)) {
            showFrame(getFrameAt(plotCanvas, event));
        }
    });
}
window.addEventListener("resize", resize);
