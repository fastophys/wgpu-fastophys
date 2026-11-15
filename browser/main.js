// The browser proof of principle: a motion corrected movie dropped onto the page, its frames read lazily from the file
// and shown with three.js on the WebGPU device of the compression, compressed with the compression of
// run_pipeline_2p.py when "compress" is clicked, the compressed frames then shown next to the movie's

import * as THREE from "three/webgpu";
import { clamp, float, ivec2, min, texture, textureLoad, uniform, uv, vec2 } from "three/tsl";

import { preloadShaders, setDevice } from "./gpu.js";
import { TiffMovie } from "./tiff.js";
import { DETRENDER_SHADERS, SplineDetrender } from "./detrender.js";
import { COMPRESSOR_SHADERS, Compressor } from "./compressor.js";
import { CompressionBuffers, DemixingFrames, FRAMES_SHADERS } from "./frames.js";
import { PLASMA } from "./plasma.js";

const power = document.getElementById("power");
const frameRateInput = document.getElementById("frame-rate");
const compressButton = document.getElementById("compress");
const statusText = document.getElementById("status");
const canvas = document.getElementById("canvas");
const drop = document.getElementById("drop");
const slider = document.getElementById("slider");
const frameText = document.getElementById("frame");

// the gap between the movie and the compressed frames, in pixels of the movie
const GAP = 16;

let device = null;
let renderer = null;
let scene = null;
let camera = null;
let colormap = null;
let movie = null;
// the texture of the frame of the movie that is shown
let movieTexture = null;
let compressing = false;
// the compressed frames, after compress
let frames = null;
// the frame shown, the frame the slider asked for while another one was read
let t = 0;
let requestedFrame = null;
let reading = false;

function showStatus(text) {
    statusText.textContent = text;
}

/**
 * the adapter of the chosen power preference and a device with all of its limits and features: a device gets WebGPU's
 * defaults for the limits it does not request
 */
async function createDevice(powerPreference) {
    if (navigator.gpu === undefined) {
        throw new Error("this page has no WebGPU, open it as http://localhost:<port>/browser/");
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
    device.lost.then((info) => showStatus(`the WebGPU device was lost: ${info.message}`));
    console.log("adapter", adapter.info, "limits", requiredLimits, "features", [...adapter.features]);
    return device;
}

/**
 * a plane that shows a r32float GPUTexture [height, width] with the colormap from vmin to vmax, row 0 at the top, one
 * texel per pixel with textureLoad, so that the texture needs no filtering
 */
function createImage(gpuTexture, height, width) {
    const frameTexture = new THREE.ExternalTexture(gpuTexture);
    frameTexture.type = THREE.FloatType;
    const vmin = uniform(0);
    const vmax = uniform(1);
    const pixel = ivec2(min(uv().x.mul(width), width - 1), min(float(1).sub(uv().y).mul(height), height - 1));
    const value = textureLoad(frameTexture, pixel).r;
    const material = new THREE.MeshBasicNodeMaterial();
    material.colorNode = texture(colormap, vec2(clamp(value.sub(vmin).div(vmax.sub(vmin)), 0, 1), 0.5));
    return { mesh: new THREE.Mesh(new THREE.PlaneGeometry(width, height), material), vmin, vmax };
}

function render() {
    renderer.render(scene, camera);
}

/** the canvas as wide as the page, or as the height of the window allows */
function resize() {
    if (movie === null) {
        return;
    }
    const aspect = (2 * movie.width + GAP) / movie.height;
    const width = Math.min(document.body.clientWidth, (window.innerHeight - 140) * aspect);
    canvas.style.width = `${width}px`;
    canvas.style.height = `${width / aspect}px`;
    renderer.setPixelRatio(window.devicePixelRatio);
    renderer.setSize(width, width / aspect, false);
    render();
}

/** shows frame value of the movie and of the compression, the last frame asked for while one is read */
async function showFrame(value) {
    requestedFrame = value;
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
    }
    reading = false;
}

function updateCompressButton() {
    compressButton.disabled = movie === null || frames !== null || compressing || !(Number(frameRateInput.value) > 0);
}

/** the device on the first drop, then the movie, its first frame and the vmin and vmax of its image */
async function loadMovie(file) {
    if (movie !== null) {
        showStatus("reload the page to open another movie");
        return;
    }
    try {
        if (device === null) {
            showStatus("requesting the WebGPU device...");
            device = await createDevice(power.value);
            power.disabled = true;
            setDevice(device);
            await preloadShaders([...COMPRESSOR_SHADERS, ...DETRENDER_SHADERS, ...FRAMES_SHADERS]);
            renderer = new THREE.WebGPURenderer({ canvas, device, antialias: false });
            await renderer.init();
            colormap = new THREE.DataTexture(PLASMA, 256, 1, THREE.RGBAFormat);
            colormap.colorSpace = THREE.SRGBColorSpace;
            colormap.minFilter = THREE.LinearFilter;
            colormap.magFilter = THREE.LinearFilter;
            colormap.needsUpdate = true;
        }
        showStatus(`opening ${file.name}...`);
        const opened = await TiffMovie.open(file);

        movieTexture = device.createTexture({
            size: [opened.width, opened.height],
            format: "r32float",
            usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
        });
        const movieImage = createImage(movieTexture, opened.height, opened.width);
        movieImage.mesh.position.x = -(opened.width + GAP) / 2;
        scene = new THREE.Scene();
        scene.background = new THREE.Color("#1b1b1b");
        scene.add(movieImage.mesh);
        const halfWidth = (2 * opened.width + GAP) / 2;
        camera = new THREE.OrthographicCamera(-halfWidth, halfWidth, opened.height / 2, -opened.height / 2, 0.1, 10);
        camera.position.z = 1;

        // the vmin and vmax of 10 frames spread across the movie, as in run_pipeline_2p.py
        let vmin = Infinity;
        let vmax = -Infinity;
        for (let i = 0; i < 10; i++) {
            for (const value of await opened.getFrame(Math.trunc(i * ((opened.nFrames - 1) / 9)))) {
                vmin = Math.min(vmin, value);
                vmax = Math.max(vmax, value);
            }
        }
        movieImage.vmin.value = vmin;
        movieImage.vmax.value = vmax;

        movie = opened;
        if (movie.frameRate !== null) {
            frameRateInput.value = movie.frameRate;
        }
        drop.hidden = true;
        canvas.hidden = false;
        slider.max = movie.nFrames - 1;
        slider.disabled = false;
        resize();
        await showFrame(0);
        updateCompressButton();
        showStatus(`${file.name}: ${movie.nFrames} frames of ${movie.height} x ${movie.width} pixels`);
    } catch (error) {
        console.error(error);
        showStatus(`error: ${error.message}`);
    }
}

/**
 * the compression of run_pipeline_2p.py: masknmf's compress_config of TwoPhotonCalciumPipeline with blocks of 32 x 32
 * pixels and its compression detrender, then the compressed frames next to the movie's
 */
async function compress() {
    compressing = true;
    updateCompressButton();
    frameRateInput.disabled = true;
    showStatus("compressing...");
    try {
        const frameRate = Number(frameRateInput.value);
        const start = performance.now();
        // masknmf's spline_detrender with a window of 40 s, knots every 25 s and a smoothing of 0.3 s
        const detrender = new SplineDetrender(movie.nFrames, {
            numKnots: Math.max(4, Math.trunc(movie.nFrames / frameRate / 25)),
            window: Math.trunc(40 * frameRate),
            sigma: Math.max(2.0, 0.3 * frameRate),
        });
        const compressor = new Compressor({
            blockSizes: [32, 32],
            maxComponents: 20,
            simConf: 5,
            maxConsecutiveFailures: 1,
            computeNormalizer: true,
            detrender,
        });
        const compression = await compressor.compress(movie);
        const seconds = (performance.now() - start) / 1000;
        const timings = compressor.getTimings();
        logChecksums(compression, seconds, timings);

        frames = new DemixingFrames(new CompressionBuffers(compression));
        const [vmin, vmax] = await frames.computeVminVmax();
        const compressedImage = createImage(frames.pmd, movie.height, movie.width);
        compressedImage.vmin.value = vmin;
        compressedImage.vmax.value = vmax;
        compressedImage.mesh.position.x = (movie.width + GAP) / 2;
        scene.add(compressedImage.mesh);
        frames.t = t;
        render();
        const { movie: waitingForMovie, gpu, reads, uploads } = timings;
        showStatus(
            `compressed in ${seconds.toFixed(1)} s, rank ${compression.rank}: waiting for the movie ` +
                `${waitingForMovie.toFixed(1)} s and for the GPU ${gpu.toFixed(1)} s, the rest ` +
                `${(seconds - waitingForMovie - gpu).toFixed(1)} s (reads ${reads.toFixed(1)} s and uploads ` +
                `${uploads.toFixed(1)} s overlap them)`
        );
    } catch (error) {
        console.error(error);
        showStatus(`error: ${error.message}`);
        frameRateInput.disabled = false;
    }
    compressing = false;
    updateCompressButton();
}

/** the rank, times and sums to compare with the Python Compressor, U V[:, 0] does not depend on the signs of components */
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

document.addEventListener("dragover", (event) => event.preventDefault());
document.addEventListener("drop", (event) => {
    event.preventDefault();
    const file = event.dataTransfer.files[0];
    if (file !== undefined) {
        loadMovie(file);
    }
});
slider.addEventListener("input", () => showFrame(Number(slider.value)));
frameRateInput.addEventListener("input", updateCompressButton);
compressButton.addEventListener("click", compress);
window.addEventListener("resize", resize);
