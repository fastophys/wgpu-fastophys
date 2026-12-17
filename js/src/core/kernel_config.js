// The parameters of the kernels that depend on the GPU, in the KernelConfig of the device, as
// python/w_fastophys/core/_kernel_config.py. The tuner (tuning.js) measures them for each adapter at the first visit of
// the page and stores the config of each adapter in localStorage, under a key of the adapter. A config holds the hash
// of the kernels that its tuning ran (hashShaders of TUNING_SHADERS): after a change of one of them, the page does not
// use it and tunes the adapter again. Without a config, the parameters are the values of the kernels before the
// tuning, bounded by the limits of the device.

// part of the adapter key, changed when the code or a list of candidates of the tuner changes, so that the configs of
// older tunings are not used; a change of a kernel changes the hash of the kernels instead. The browser version's is one
// more than the Python version's since its kernels of 16 x 16 cells (the *_bounds.wgsl kernels), which the Python version
// does not run
export const TUNING_VERSION = 11;
// the segment length of maximin.wgsl at most without tuned values: 1536 was the fastest on the Radeon 780M for windows
// of 221 and 441 frames
export const DEFAULT_SEGMENT_FRAMES = 1536;
// the parameters of the kernels of the motion correction (motion_correction.js) that the tuner measures for each FFT
// length, and their values without tuned values: the invocations of a workgroup of real_fft_rows.wgsl, of fft_columns
// and ifft_columns of fft_columns.wgsl, of subpixel_sums of subpixel_shifts.wgsl, of shift_rows, shift_rows_forward and
// shift_rows_inverse of apply_rigid_shifts.wgsl and of patch_peaks of patch_shifts.wgsl, and the chunk of
// subpixel_shifts.wgsl
export const MOTION_CORRECTION_DEFAULTS = {
    realFftRowsWorkgroup: 128,
    fftColumnsWorkgroup: 256,
    subpixelSumsWorkgroup: 64,
    subpixelChunk: 64,
    shiftRowsWorkgroup: 256,
    patchPeaksWorkgroup: 64,
};

/** the length of the fewest equal segments of at most maxFrames frames that cover nFrames frames */
export function getEqualSegmentFrames(nFrames, maxFrames) {
    return Math.ceil(nFrames / Math.ceil(nFrames / maxFrames));
}

/** the parameters of the kernels that depend on the GPU, by default the values before the tuning */
export class KernelConfig {
    constructor({
        // the tuned segment lengths of maximin.wgsl, { tiled, window, nFrames, segmentFrames } each, see
        // getSegmentFrames
        maximinSegments = [],
        // traces of an invocation of the kernel that subtracts the spline trends from traces in rows: 1 for
        // subtract_trend.wgsl, 4 for subtract_trend_rows.wgsl. Traces in tiles always use subtract_trend.wgsl
        subtractTrendTracesPerInvocation = 1,
        // invocations in a workgroup of gram.wgsl at most, null for the device limit, see Gram.supports. 0, the GEMM
        // only, without a tuning: gram.wgsl gave wrong sums on an Apple M4 with each WGSL compiler, and the tuner
        // enables it only where its bits equal those of the GEMM
        gramMaxInvocations = 0,
        // whether block_sketch of block_products.wgsl loads the words of the next step of frames during the products of
        // a step (prefetch_words): the faster on some GPUs only, the same values either way
        blockSketchPrefetch = true,
        // whether block_projection of block_products.wgsl loads the words of the next row of a block during the
        // products of a row (prefetch_rows): the faster on some GPUs only, the same values either way
        blockProjectionPrefetch = true,
        // the tile of the ring kernel of the background of the demixing, [columns, rows] (ringWgsl): 64 x 16 without a
        // tuning, a single wave of an AMD GPU
        ringTile = [64, 16],
        // the tuned values of the parameters of MOTION_CORRECTION_DEFAULTS, [FFT length, value] each, by parameter,
        // see getMotionCorrectionValue
        motionCorrection = {},
        // shader files that replace those of kernels/, by file name, see loadShader
        shaders = {},
        // the hardware values that the tuner measured, see tuning.js
        hardware = {},
        // the times in ms of the candidates that the tuner measured, by parameter, and whether their bits were equal
        measurements = {},
        // the hash of the kernels that the tuning ran (hashShaders of TUNING_SHADERS), null without a tuning
        kernelHash = null,
    } = {}) {
        if (![1, 4].includes(subtractTrendTracesPerInvocation)) {
            throw new Error(`subtractTrendTracesPerInvocation must be 1 or 4, got ${subtractTrendTracesPerInvocation}`);
        }
        if (ringTile.length !== 2 || !ringTile.every((size) => Number.isInteger(size) && size >= 1)) {
            throw new Error(`ringTile must be [columns, rows] of positive integers, got ${JSON.stringify(ringTile)}`);
        }
        this.maximinSegments = maximinSegments;
        this.subtractTrendTracesPerInvocation = subtractTrendTracesPerInvocation;
        this.gramMaxInvocations = gramMaxInvocations;
        this.blockSketchPrefetch = blockSketchPrefetch;
        this.blockProjectionPrefetch = blockProjectionPrefetch;
        this.ringTile = ringTile;
        this.motionCorrection = motionCorrection;
        this.shaders = shaders;
        this.hardware = hardware;
        this.measurements = measurements;
        this.kernelHash = kernelHash;
    }

    /**
     * the segment length of maximin.wgsl for traces of nFrames frames in equal segments of at most maxFrames: of the
     * tuned segment of the layout nearest to window, then to nFrames, by ratio, the available length nearest to its
     * length by ratio, the longer of two equally near. Without tuned segments of the layout, the length of the fewest
     * segments of at most DEFAULT_SEGMENT_FRAMES
     */
    getSegmentFrames(tiled, window, nFrames, maxFrames) {
        const tuned = this.maximinSegments.filter((segment) => segment.tiled === tiled);
        if (tuned.length === 0) {
            return getEqualSegmentFrames(nFrames, Math.min(DEFAULT_SEGMENT_FRAMES, maxFrames));
        }
        const distance = (a, b) => Math.abs(Math.log(a / b));
        const windows = [...new Set(tuned.map((segment) => segment.window))];
        const nearestWindow = windows.reduce((best, w) => (distance(w, window) < distance(best, window) ? w : best));
        const nearest = tuned
            .filter((segment) => segment.window === nearestWindow)
            .reduce((best, s) => (distance(s.nFrames, nFrames) < distance(best.nFrames, nFrames) ? s : best));
        // the lengths of the fewest segments and of one, two, ... more, down to the first of at most the tuned length
        const lengths = [];
        let nSegments = Math.ceil(nFrames / maxFrames);
        while (lengths.length === 0 || (lengths.at(-1) > nearest.segmentFrames && nSegments <= nFrames)) {
            lengths.push(Math.ceil(nFrames / nSegments));
            nSegments += 1;
        }
        const target = nearest.segmentFrames;
        return lengths.reduce((best, length) => {
            const d = distance(length, target);
            const dBest = distance(best, target);
            return d < dBest || (d === dBest && length > best) ? length : best;
        });
    }

    /**
     * the value of a parameter of MOTION_CORRECTION_DEFAULTS for FFTs of length: the value of the tuned length nearest
     * to length, by ratio, the longer of two equally near; without tuned values the default
     */
    getMotionCorrectionValue(parameter, length) {
        const tuned = this.motionCorrection[parameter] ?? [];
        if (tuned.length === 0) {
            return MOTION_CORRECTION_DEFAULTS[parameter];
        }
        const distance = ([tunedLength]) => Math.abs(Math.log(tunedLength / length));
        return tuned.reduce((best, entry) => {
            const d = distance(entry);
            const dBest = distance(best);
            return d < dBest || (d === dBest && entry[0] > best[0]) ? entry : best;
        })[1];
    }
}

/**
 * the key of the stored config of an adapter: its power preference, information, limits and features, which tell the
 * adapters apart as the device menu does, the browser, whose updates change the compiled kernels, and TUNING_VERSION
 */
export function getAdapterKey(powerPreference, adapter) {
    const limits = [];
    for (const name in adapter.limits) {
        limits.push(adapter.limits[name]);
    }
    const { vendor, architecture, device, description } = adapter.info;
    const parts = [TUNING_VERSION, powerPreference, navigator.userAgent, vendor, architecture, device, description];
    return `kernel-config ${JSON.stringify([...parts, limits, [...adapter.features].sort()])}`;
}

// the configs that this page load saved, by key, for a browser that gives no localStorage
const savedConfigs = new Map();
// the hash of the kernels of the tuner on this page (hashShaders of TUNING_SHADERS), see setKernelHash
let kernelHash = null;

/** the hash of the kernels of the tuner on this page: a stored config of other kernels is not loaded */
export function setKernelHash(hash) {
    kernelHash = hash;
}

/**
 * the stored config of the key of an adapter, or the one that this page load saved, null if there is none or if the
 * kernels of its tuning changed (setKernelHash)
 */
export function loadKernelConfig(key) {
    let config = savedConfigs.get(key) ?? null;
    try {
        const text = localStorage.getItem(key);
        if (text !== null) {
            config = new KernelConfig(JSON.parse(text));
        }
    } catch {
        // no localStorage
    }
    return config !== null && config.kernelHash === kernelHash ? config : null;
}

/** stores config under the key of an adapter, for this page load, and in localStorage if the browser gives it */
export function saveKernelConfig(key, config) {
    savedConfigs.set(key, config);
    try {
        localStorage.setItem(key, JSON.stringify(config));
    } catch {
        // blocked storage: the next visit tunes again
    }
}

/** removes the stored config of the key of an adapter, so that the next visit tunes it again */
export function removeKernelConfig(key) {
    savedConfigs.delete(key);
    try {
        localStorage.removeItem(key);
    } catch {
        // no localStorage, nothing stored
    }
}

let kernelConfig = new KernelConfig();

/** uses config for the kernels created from now on */
export function setKernelConfig(config) {
    kernelConfig = config;
}

/** the kernel config of the device, the values before the tuning until setKernelConfig */
export function getKernelConfig() {
    return kernelConfig;
}
