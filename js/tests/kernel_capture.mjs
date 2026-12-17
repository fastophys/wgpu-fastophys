// The kernel files of the kernels that only the browser version runs (KERNELS: the *_bounds kernels of its cells of
// 16 x 16 pixels, region_traces.wgsl, the rolling mean of frame_texture.wgsl and the kernels of the deconvolution),
// captured in runs of the page js/index.html through its UI on a crop of a test movie
// (python/tests/kernels/kernel_data.py), as make_kernel_files.py captures the Python version: a run that counts the
// dispatches of each kernel, then a run that captures the middle one with its bindings before and after
// (kernels/gpu_capture.js, appended to the gpu.js that the page loads, so that js/src/ stays as it is). The rolling mean
// is captured at its first dispatch, since the number of its dispatches follows the rendering. The file of each kernel,
// in the format of store.py, goes to data/kernel_tests/kernels/<set>/<movie>/<kernel>.h5, beside those of the Python
// version. The steps: the motion correction and a rolling mean of 5 frames in its tab, the compression and a region of
// one pixel in its tab, the filters of the one-photon pipeline, the initialization, the filtered demixing of the
// one-photon pipeline, the demixing pass and the deconvolution. The kernel config is that of the tuning with the
// original kernel files, as make_kernel_files.py runs them. Usage, from the root of the repository:
//
//     MOVIE=2p|1p GPU=<gpu> [SET=ci] [POWER=low-power] node js/tests/kernel_capture.mjs
//
// GPU is the name of the GPU of the adapter for the attribute "gpu" of the kernel files, as kernel_data.get_gpu_name
// gives it for the Python version, for example amd_radeon_780m_radv_phoenix: Firefox does not give the name of the
// device. POWER chooses the adapter, "high-performance" (the default) or "low-power". On Linux without a display, run
// it with xvfb-run.

import { chownSync, mkdirSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { dropFile, launchFirefox, newPage, REPOSITORY, serve, waitForStatus } from "./helpers.mjs";

// the kernels that only the browser version runs, by the name of store.py, <file stem>.<entry point>
const KERNELS = [
    "cell_gram_bounds.cell_gram_bounds",
    "cell_quadratic_form_bounds.cell_quadratic_form_bounds",
    "cell_spmm_bounds.cell_spmm_bounds",
    "cell_spmm_t_bounds.cell_spmm_t_bounds",
    "demixing_frames_bounds.demixing_frames_bounds",
    "frame_texture.frame_mean_texture",
    "neighbor_correlations_bounds.neighbor_correlations_bounds",
    "region_traces.region_means",
    "region_traces.weighted_rows",
    "residual_image_values_bounds.residual_image_values_bounds",
    "residual_image_values_bounds.residual_image_values_bounds_x",
    "residual_pixels_bounds.residual_pixels_bounds",
    "residual_pixels_bounds.residual_pixels_bounds_x",
    "residual_traces_bounds.residual_traces_bounds",
    "spatial_hals_bounds.spatial_hals_bounds",
    "spatial_hals_bounds.spatial_hals_bounds_u_diff",
    "standard_image_bitmasks_bounds.standard_image_bitmasks_bounds",
    "temporal_hals_w_bounds.temporal_hals_w_bounds",
    "trace_noise.noise_segments",
    "trace_noise.noise_totals",
    "trace_decay.frame_sums",
    "trace_decay.lag_sums",
    "trace_decay.decay_estimate",
    "oasis_ar1.select_counts",
    "oasis_ar1.select_digit",
    "oasis_ar1.select_next",
    "oasis_ar1.initial_baseline",
    "oasis_ar1.merge_frames",
    "oasis_ar1.merge_pools",
    "oasis_ar1.residual_sums",
    "oasis_ar1.fit_sums",
    "oasis_ar1.shift_sums",
    "oasis_ar1.update_baseline",
    "oasis_ar1.check_fit",
    "oasis_ar1.update_shift",
    "oasis_ar1.outputs",
];
// the kernels captured at their first dispatch, not at the middle one
const FIRST_DISPATCH = ["frame_texture.frame_mean_texture"];
// the frame rate and the pipeline of each test movie (kernel_data.MOVIES)
const MOVIES = {
    "2p": { frameRate: 19.6568, pipeline: "two-photon" },
    "1p": { frameRate: 20, pipeline: "one-photon" },
};
// the longest times of the tuning, of the opening of the movie and of a step, in ms
const TUNING_TIMEOUT = 5 * 60 * 1000;
const OPEN_TIMEOUT = 10 * 60 * 1000;
const STEP_TIMEOUT = 60 * 60 * 1000;

const { MOVIE, GPU, SET = "ci", POWER = "high-performance" } = process.env;
if (!(MOVIE in MOVIES) || GPU === undefined) {
    console.error("set MOVIE to 2p or 1p, and GPU to the name of the GPU of the adapter");
    process.exit(2);
}
const { frameRate, pipeline } = MOVIES[MOVIE];
const onePhoton = pipeline === "one-photon";
const crop = join(REPOSITORY, "data", "kernel_tests", "crops", `${MOVIE}_${SET}.tif`);
const folder = join(REPOSITORY, "data", "kernel_tests", "kernels", SET, MOVIE);

const server = await serve(REPOSITORY);
const browser = await launchFirefox();
const errors = [];
const page = await newPage(browser, { errors });
const gpuCapture = readFileSync(join(REPOSITORY, "js", "tests", "kernels", "gpu_capture.js"), "utf8");
await page.route("**/js/src/core/gpu.js", async (route) => {
    const response = await route.fetch();
    await route.fulfill({ response, body: `${await response.text()}\n${gpuCapture}` });
});
// COPY_SRC for the buffers and the storage textures that kernels bind, so that gpu_capture.js can copy them
await page.addInitScript(() => {
    if (typeof GPUDevice === "undefined") {
        return;
    }
    const createBuffer = GPUDevice.prototype.createBuffer;
    GPUDevice.prototype.createBuffer = function (descriptor) {
        const bound = GPUBufferUsage.STORAGE | GPUBufferUsage.UNIFORM;
        const mapped = GPUBufferUsage.MAP_READ | GPUBufferUsage.MAP_WRITE;
        const copied = descriptor.usage & bound && !(descriptor.usage & mapped);
        const usage = descriptor.usage | (copied ? GPUBufferUsage.COPY_SRC : 0);
        return createBuffer.call(this, { ...descriptor, usage });
    };
    const createTexture = GPUDevice.prototype.createTexture;
    GPUDevice.prototype.createTexture = function (descriptor) {
        const copied = descriptor.usage & GPUTextureUsage.STORAGE_BINDING;
        const usage = descriptor.usage | (copied ? GPUTextureUsage.COPY_SRC : 0);
        return createTexture.call(this, { ...descriptor, usage });
    };
});

/** the rectangle of image i of the active tab, as getImageRect of ui_test.mjs */
async function getImageRect(i) {
    const canvas = await page.locator("#canvas").boundingBox();
    const colorbars = await page.evaluate(() =>
        [...document.querySelectorAll(".colorbar")]
            .filter((colorbar) => !colorbar.hidden)
            .map((colorbar) => colorbar.getBoundingClientRect().left)
            .sort((a, b) => a - b)
    );
    const width = colorbars[0] - canvas.x;
    return { x: colorbars[i] - width, y: canvas.y, width, height: canvas.height };
}

/** clicks the run button of a step and waits for its end, a status that matches pattern; returns the status */
async function runStep(button, pattern) {
    await page.click(button);
    await waitForStatus(page, pattern, STEP_TIMEOUT);
    const status = await page.evaluate(() => document.getElementById("status").textContent);
    console.log(status);
    if (/error|no signals/.test(status)) {
        throw new Error(`${button}: ${status}`);
    }
    return status;
}

/** the steps of a run on the crop, with the capture on from the start dialog on; returns the frames of the crop */
async function runSteps() {
    await dropFile(page, crop);
    await waitForStatus(page, "frames of|error", OPEN_TIMEOUT);
    const opened = await page.evaluate(() => document.getElementById("status").textContent);
    const nFrames = Number(/: (\d+) \w+ frames of/.exec(opened)?.[1]);
    await page.fill("#start-frame-rate", String(frameRate));
    await page.click(`#start-${pipeline}`);
    await page.click("#start");
    await page.evaluate(() => {
        window.kernelCapture.enabled = true;
    });
    await runStep("#motion-correct", "^motion corrected|error");
    // a rolling mean of 5 frames in the tab of the motion correction, until it has run, then single frames again
    await page.fill("#rolling-window", "5");
    await page.press("#rolling-window", "Enter");
    await page.waitForFunction(() => (window.kernelCapture.counts["frame_texture.frame_mean_texture"] ?? 0) > 0);
    await page.fill("#rolling-window", "1");
    await page.press("#rolling-window", "Enter");
    await runStep("#compress", "^compressed|error");
    // a pixel of the movie of the compression tab: its traces before the compression and after it
    const image = await getImageRect(0);
    await page.mouse.click(image.x + image.width / 2, image.y + image.height / 2);
    await waitForStatus(page, "^the traces of a region|error", STEP_TIMEOUT);
    if (onePhoton) {
        await runStep("#filter", "^filtered the compression|error");
    }
    await runStep("#initialize", "^initialized|no signals|error");
    if (onePhoton) {
        await runStep("#demix-filtered", "^filtered demixing|no signals|error");
    }
    await runStep("#demix", "^demixed|no signals|error");
    await runStep("#deconvolve", "^deconvolved|error");
    return nFrames;
}

try {
    await page.goto(`${server.url}js/`);
    await page.waitForFunction(() => document.getElementById("power").options.length > 0);
    // the first visit: the default adapter of POWER and the tuning
    const dialog = await page
        .waitForSelector("#first-visit[open]", { timeout: 10000 })
        .then(() => true)
        .catch(() => false);
    if (dialog) {
        await page.click(`#first-visit .choice[data-power="${POWER}"]`);
        await page.click("#begin-tuning");
    }
    await page.waitForSelector("#tuning:not([disabled])", { timeout: TUNING_TIMEOUT });
    // the original kernel files, without the variants that the tuning chose
    await page.evaluate(() => {
        for (const key of Object.keys(localStorage).filter((name) => name.startsWith("kernel-config "))) {
            localStorage.setItem(key, JSON.stringify({ ...JSON.parse(localStorage.getItem(key)), shaders: {} }));
        }
    });

    // the dispatches of each kernel in the run that counts them, and the index of the dispatch to capture
    let totals = {};
    let targets = {};
    let nFrames = 0;
    for (const counting of [true, false]) {
        await page.reload();
        await page.waitForSelector("#tuning:not([disabled])", { timeout: TUNING_TIMEOUT });
        await page.evaluate(
            ([names, counting, totals, targets]) => {
                window.kernelCapture = {
                    names: new Set(names),
                    enabled: false,
                    counting,
                    totals,
                    targets,
                    counts: {},
                    captured: new Set(),
                    records: [],
                    errors: [],
                    pending: 0,
                };
            },
            [KERNELS, counting, totals, targets]
        );
        nFrames = await runSteps();
        const counts = await page.evaluate(() => window.kernelCapture.counts);
        console.log(`${counting ? "counted" : "captured run"}: ${JSON.stringify(counts)}`);
        if (counting) {
            totals = counts;
            targets = Object.fromEntries(
                Object.entries(counts).map(([name, n]) => [name, FIRST_DISPATCH.includes(name) ? 0 : Math.floor(n / 2)])
            );
        }
    }

    // the kernel files, saved into the folder as the page downloads them
    mkdirSync(folder, { recursive: true });
    const saves = [];
    page.on("download", (download) => {
        const path = join(folder, download.suggestedFilename());
        saves.push(download.saveAs(path).then(() => chownSync(path, 1000, 1000)));
    });
    const captured = await page.evaluate(
        async (attrs) => {
            const { writeKernelFiles } = await import("/js/tests/kernels/capture_store.js");
            return writeKernelFiles(attrs);
        },
        { movie: MOVIE, set: SET, gpu: GPU, frames: nFrames }
    );
    // the events of the last downloads can come after the end of writeKernelFiles
    const deadline = Date.now() + STEP_TIMEOUT;
    while (saves.length < captured.length && Date.now() < deadline) {
        await new Promise((resolve) => setTimeout(resolve, 100));
    }
    await Promise.all(saves);
    const missing = KERNELS.filter((kernel) => !captured.includes(kernel));
    console.log(`${saves.length} kernel files in ${folder}`);
    console.log(`not captured: ${missing.length === 0 ? "none" : missing.join(", ")}`);
    const captureErrors = await page.evaluate(() => window.kernelCapture.errors);
    if (errors.length > 0 || captureErrors.length > 0) {
        console.log(`errors: ${[...errors, ...captureErrors].join("; ")}`);
    }
} finally {
    await browser.close();
    server.close();
}
