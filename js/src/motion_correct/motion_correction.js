// masknmf's motion correction of a raw movie on the GPU, as python/w_uphoria/motion_correct/_correctors.py and
// _correction.py: the template and the rigid shifts of its frames (RigidMotionCorrector) or of their patches
// (PiecewiseRigidMotionCorrector)

import {
    GPUComputation,
    UploadPool,
    createBuffer,
    createEmptyBuffer,
    dispatchGrid,
    getDevice,
    getFittingConstant,
    getTiledWidth,
    nextPowerOfTwo,
    pollUntil,
    readBuffer,
    setConstantsAndResources,
    writeBuffer,
} from "../core/gpu.js";
import { getKernelConfig } from "../core/kernel_config.js";

// the WGSL files of RigidMotionCorrector, PiecewiseRigidMotionCorrector and MotionCorrection, for preloadShaders
export const MOTION_CORRECTION_SHADERS = [
    "fft.wgsl",
    "real_fft_rows.wgsl",
    "fft_columns.wgsl",
    "cross_correlation_peaks.wgsl",
    "integer_shifts.wgsl",
    "subpixel_shifts.wgsl",
    "pixel_median.wgsl",
    "chunk_mean.wgsl",
    "apply_rigid_shifts.wgsl",
    "patch_shifts.wgsl",
    "apply_pwrigid_shifts.wgsl",
    "tile_frames.wgsl",
];

// [bits, signed] of the values of the raw movies on the GPU, by the dtype of ScanImageTiff: 8-bit values are uploaded
// as int16 (see _upload)
const RAW_FORMATS = { uint8: [16, true], int8: [16, true], uint16: [16, false], int16: [16, true] };
// masknmf's limit of the frames of the first template (compute_template)
const TEMPLATE_FRAMES = 500;
// the frames of the inverse column FFTs at once, see cross_correlation_peaks.wgsl
const PEAK_FRAMES = 32;
// the most bytes of a buffer of a part of a batch, besides one binding: 3 such buffers exist together (the raw frames,
// the spectra, the inverse column FFTs), up to 1.5 GiB. A batch of 300 frames of 512 x 512 pixels is one part.
const MAX_PART_BYTES = 2 ** 29;
// the frames of a chunk of the template corrected at once, 8 bytes per pixel and frame in apply_rigid_shifts.wgsl, and
// the most bytes of each buffer of a part of a chunk of the template or of a chunk of MotionCorrection: the buffers of
// the template exist together with the buffers of the shifts of the batches
const PART_FRAMES = 64;
export const MAX_CORRECTION_BYTES = 2 ** 27;
// the reads of chunks of raw frames in flight in a motion correction read: 4 made the compression of the raw test
// movie 9 to 14% faster than 1 on the Radeon 780M, the RTX A1000 and the RTX 3080 in Firefox; a raw chunk has at most
// MAX_CORRECTION_BYTES
const READS_IN_FLIGHT = 4;
// the sums of a column of a frame in subpixel_shifts.wgsl: Q_a of the 13 values of a grid, then C
const N_SUMS = 14;
// masknmf's sinc_margin of a RigidRegistrationArray, in its HDF5 file
const SINC_MARGIN = 12;

// the pairs of int64 values of the strategies in masknmf's HDF5 files, and their names in the results of motionCorrect
const RIGID_PAIRS = { max_shifts: "maxShifts" };
const PIECEWISE_PAIRS = {
    max_deviation_rigid: "maxDeviationRigid",
    max_rigid_shifts: "maxRigidShifts",
    minimum_patch_sizes: "minimumPatchSizes",
    overlaps: "overlaps",
};

/**
 * the bytes of masknmf's HDF5 file of the motion correction of motionCorrect, as the export of masknmf's
 * RigidRegistrationArray, or with patchGrid of its PiecewiseRigidRegistrationArray, writes it with masknmf's
 * Serializer: the group of the strategy with batch_size and its pairs (int64, RIGID_PAIRS or PIECEWISE_PAIRS) and the
 * template [height, width] (float32), and the group of the array with the shifts (float32, [nFrames, 2] or [nFrames,
 * patch rows, patch columns, 2], with the attribute layout "strided" of a torch tensor), and for rigid shifts
 * sinc_margin (int64). Written with h5wasm in its memory file system.
 */
export async function exportMotionCorrection(result) {
    const { default: h5wasm } = await import("h5wasm");
    const { FS } = await h5wasm.ready;
    const name = `motion_correction_${performance.now()}.hdf5`;
    const file = new h5wasm.File(name, "w");
    const { shifts, template, height, width, batchSize, patchGrid } = result;
    const piecewise = patchGrid !== undefined;
    const int64 = (values) => BigInt64Array.from(values, (value) => BigInt(value));
    try {
        const strategy = file.create_group(piecewise ? "PiecewiseRigidMotionCorrector" : "RigidMotionCorrector");
        strategy.create_dataset({ name: "batch_size", data: int64([batchSize]), shape: [], dtype: "<q" });
        for (const [key, field] of Object.entries(piecewise ? PIECEWISE_PAIRS : RIGID_PAIRS)) {
            strategy.create_dataset({ name: key, data: int64(result[field]), shape: [2], dtype: "<q" });
        }
        strategy.create_dataset({ name: "template", data: template, shape: [height, width], dtype: "<f" });
        const arrayName = piecewise ? "PiecewiseRigidRegistrationArray" : "RigidRegistrationArray";
        const registration = file.create_group(arrayName);
        const shape = piecewise
            ? [shifts.length / (2 * patchGrid[0] * patchGrid[1]), ...patchGrid, 2]
            : [shifts.length / 2, 2];
        registration
            .create_dataset({ name: "shifts", data: shifts, shape, dtype: "<f" })
            .create_attribute("layout", "strided");
        if (!piecewise) {
            registration.create_dataset({ name: "sinc_margin", data: int64([SINC_MARGIN]), shape: [], dtype: "<q" });
        }
    } finally {
        file.close();
    }
    const bytes = FS.readFile(name);
    FS.unlink(name);
    return bytes;
}

/**
 * masknmf's HDF5 file of a rigid or piecewise rigid motion correction (the bytes of a file of the export of masknmf's
 * RigidRegistrationArray or PiecewiseRigidRegistrationArray, or of exportMotionCorrection) as the result of
 * motionCorrect, as from_hdf5 reads it; template is null if the file has no strategy, a pair null if the strategy has
 * no such dataset
 */
export async function loadMotionCorrection(bytes) {
    const { default: h5wasm } = await import("h5wasm");
    const { FS } = await h5wasm.ready;
    const name = `motion_correction_${performance.now()}.hdf5`;
    FS.writeFile(name, bytes);
    const file = new h5wasm.File(name, "r");
    try {
        const piecewise = file.get("PiecewiseRigidRegistrationArray") !== null;
        const registration = file.get(piecewise ? "PiecewiseRigidRegistrationArray" : "RigidRegistrationArray");
        if (registration === null) {
            throw new Error(
                "the file has no motion correction of masknmf: no group RigidRegistrationArray or " +
                    "PiecewiseRigidRegistrationArray"
            );
        }
        // a scalar dataset gives its value, others a typed array
        const first = (value) => Number(ArrayBuffer.isView(value) || Array.isArray(value) ? value[0] : value);
        const shifts = registration.get("shifts");
        const pairs = piecewise ? PIECEWISE_PAIRS : RIGID_PAIRS;
        const result = { shifts: Float32Array.from(shifts.value), template: null, height: null, width: null };
        if (piecewise) {
            result.patchGrid = shifts.shape.slice(1, 3);
        }
        for (const field of Object.values(pairs)) {
            result[field] = null;
        }
        result.batchSize = null;
        const strategy = file.get(piecewise ? "PiecewiseRigidMotionCorrector" : "RigidMotionCorrector");
        if (strategy !== null) {
            const template = strategy.get("template");
            [result.height, result.width] = template.shape;
            result.template = Float32Array.from(template.value);
            for (const [key, field] of Object.entries(pairs)) {
                const dataset = strategy.get(key);
                result[field] = dataset === null ? null : Array.from(dataset.value, Number);
            }
            result.batchSize = first(strategy.get("batch_size").value);
        }
        return result;
    } finally {
        file.close();
        FS.unlink(name);
    }
}

/**
 * the bytes of raw frames (a typed array, or one per frame as readRowsPerFrame gives them) as the GPU reads them,
 * 16-bit integers (8-bit values as int16) two per u32 from the low bits on, padded to a multiple of 4 bytes: a list of
 * Uint8Arrays, one after the other, views of the frames where they are 16-bit
 */
export function getRawBytes(frames) {
    const pieces = (ArrayBuffer.isView(frames) ? [frames] : frames).map((piece) => {
        const values = piece.BYTES_PER_ELEMENT === 1 ? Int16Array.from(piece) : piece;
        return new Uint8Array(values.buffer, values.byteOffset, values.byteLength);
    });
    const nBytes = pieces.reduce((total, piece) => total + piece.length, 0);
    if (nBytes % 4 !== 0) {
        pieces.push(new Uint8Array(4 - (nBytes % 4)));
    }
    return pieces;
}

/** exp(-2 pi i m / n) for m < n, [n, 2] float32 computed in float64 */
export function getTwiddles(n) {
    const twiddles = new Float32Array(2 * n);
    for (let m = 0; m < n; m++) {
        const angle = (-2 * Math.PI * m) / n;
        twiddles[2 * m] = Math.cos(angle);
        twiddles[2 * m + 1] = Math.sin(angle);
    }
    return twiddles;
}

/** the frequency index kappa of index k of an axis of length n: k, or k - n from (n + 1) / 2 on, as torch's fftfreq */
function getKappa(k, n) {
    return k < Math.floor((n + 1) / 2) ? k : k - n;
}

/**
 * masknmf's phase ramps of apply_rigid_shifts for the shifts [nFrames, 2] and transforms of the lengths of the rows and
 * of the columns: exp(-2 pi i s f) for the float32 fftfreq f of each length in float64, times 1 / length (the 1 /
 * sqrt(length) of each of the two orthonormal transforms), as torch computes them in complex128: [nFrames, 2 (rows +
 * columns)] float32, the pairs of each complex value
 */
export function getPhaseRamps(shifts, lengths) {
    const nFrames = shifts.length / 2;
    const nValues = lengths.reduce((total, length) => total + length, 0);
    const ramps = new Float32Array(2 * nFrames * nValues);
    const minusTwoPi = Math.fround(-2 * Math.PI);
    for (let t = 0; t < nFrames; t++) {
        let first = t * nValues;
        lengths.forEach((length, axis) => {
            const inverse = 1 / length;
            const step = Math.fround(1 / length);
            for (let k = 0; k < length; k++) {
                const frequency = Math.fround(minusTwoPi * Math.fround(getKappa(k, length) * step));
                const phase = shifts[2 * t + axis] * frequency;
                ramps[2 * (first + k)] = Math.cos(phase) * inverse;
                ramps[2 * (first + k) + 1] = Math.sin(phase) * inverse;
            }
            first += length;
        });
    }
    return ramps;
}

/**
 * torch.fft.fftfreq(n) as torch computes it, kappa times float32(1 / n) in float32, and its difference from kappa / n:
 * [n, 2] float32, see subpixel_shifts.wgsl
 */
export function getFftFrequencies(n) {
    const frequencies = new Float32Array(2 * n);
    const step = Math.fround(1 / n);
    for (let k = 0; k < n; k++) {
        const kappa = getKappa(k, n);
        frequencies[2 * k] = Math.fround(kappa * step);
        frequencies[2 * k + 1] = frequencies[2 * k] - kappa / n;
    }
    return frequencies;
}

/**
 * masknmf's grids of subpixel_shift_method, torch.arange(-6 p, 6 p, step=p) for the precisions p 0.1, 0.01 and
 * 0.001: 13, 12 and 12 values, as torch computes them on CUDA, float32 start + step i with one rounding (an FMA)
 */
export function getSubpixelGrids() {
    return [0.1, 0.01, 0.001].map((precision) => {
        const offset = 6 * precision;
        const n = Math.ceil((offset + offset) / precision);
        const start = Math.fround(-offset);
        const step = Math.fround(precision);
        return Float32Array.from({ length: n }, (_, i) => start + step * i);
    });
}

/**
 * the first shift in row-major order that estimate_rigid_shifts treats as invalid, 0xffffffff if all are valid: row r
 * is valid if r <= maxShifts[0] or r >= height - 1 - maxShifts[0], a column likewise
 */
export function getFirstInvalid(height, width, maxShifts) {
    const isValidRow = (r) => r <= maxShifts[0] || r >= height - 1 - maxShifts[0];
    const isValidColumn = (c) => c <= maxShifts[1] || c >= width - 1 - maxShifts[1];
    for (let r = 0; r < height; r++) {
        for (let c = 0; c < width; c++) {
            if (!isValidRow(r) || !isValidColumn(c)) {
                return r * width + c;
            }
        }
    }
    return 0xffffffff;
}

/** masknmf's _compute_frame_chunks: [start, stop) of chunks of framesPerSplit frames, the last ending at nFrames */
export function getFrameChunks(nFrames, framesPerSplit) {
    const starts = [];
    for (let start = 0; start < nFrames; start += framesPerSplit) {
        starts.push(start);
    }
    if (starts.at(-1) > nFrames - framesPerSplit && starts.at(-1) > 0) {
        starts[starts.length - 1] = nFrames - framesPerSplit;
    }
    return starts.map((start) => [start, Math.min(nFrames, start + framesPerSplit)]);
}

/**
 * [the first pixel of each patch on an axis of length pixels, the size of the patches]: masknmf's
 * compute_stride_routine, the start of patch i floor(i (length - overlap) / nPatches) in exact arithmetic, and the
 * size, length minus the last start, rounded up to nextFastLen so that its prime factors are 2, 3, 5 and 7. A patch
 * that then crosses the end of the axis starts at length - size. masknmf's float32 linspace gives one pixel less for
 * some starts, see get_patch_starts of the Python version.
 */
export function getPatchStarts(length, minimumPatchSize, overlap) {
    if (length <= overlap) {
        throw new Error(`the overlap ${overlap} must be smaller than the side of the frames, ${length}`);
    }
    if (length <= minimumPatchSize) {
        throw new Error(
            `the minimum patch size ${minimumPatchSize} must be smaller than the side of the frames, ${length}`
        );
    }
    if (minimumPatchSize <= 2 * overlap) {
        throw new Error(`the minimum patch size ${minimumPatchSize} must be more than twice the overlap ${overlap}`);
    }
    const nPatches = Math.floor((length - overlap) / (minimumPatchSize - overlap));
    const starts = Array.from({ length: nPatches }, (_, i) => Math.floor((i * (length - overlap)) / nPatches));
    const size = nextFastLen(length - starts.at(-1));
    if (size > length) {
        throw new Error(
            `no patch size of at least ${length - starts.at(-1)} pixels with the prime factors 2, 3, 5 and 7 fits ` +
                `the side of the frames, ${length}`
        );
    }
    return [starts.map((start) => Math.min(start, length - size)), size];
}

/**
 * masknmf's normalized pixel centers of an axis of n pixels (subsample_shifts), torch.linspace(-1 + 1 / n, 1 - 1 / n,
 * n) as torch computes it on CUDA: float32 start + step i before the middle and end - step (n - 1 - i) from it on,
 * each with one rounding (an FMA)
 */
export function getPixelCenters(n) {
    const start = Math.fround(-1 + 1 / n);
    const end = Math.fround(1 - 1 / n);
    if (n === 1) {
        return Float32Array.of(start);
    }
    const step = Math.fround(Math.fround(end - start) / (n - 1));
    const half = Math.floor(n / 2);
    return Float32Array.from({ length: n }, (_, i) => (i < half ? start + step * i : end - step * (n - 1 - i)));
}

/** masknmf's next_fast_len: the smallest length of at least n whose prime factors are 2, 3, 5 and 7 */
export function nextFastLen(n) {
    if (n <= 1) {
        return 1;
    }
    for (let length = n; ; length++) {
        let remainder = length;
        for (const factor of [2, 3, 5, 7]) {
            while (remainder % factor === 0) {
                remainder /= factor;
            }
        }
        if (remainder === 1) {
            return length;
        }
    }
}

// Python's random.Random of an integer seed: the Mersenne Twister MT19937 of CPython's _randommodule.c, seeded by
// init_by_array with the 32-bit words of |seed|, and random.sample of range(n)
export class PythonRandom {
    constructor(seed) {
        this._state = new Uint32Array(624);
        this._index = 624;
        let value = BigInt(Math.abs(seed));
        const key = [];
        do {
            key.push(Number(value & 0xffffffffn));
            value >>= 32n;
        } while (value > 0n);
        this._initByArray(key);
    }

    _initGenrand(seed) {
        const state = this._state;
        state[0] = seed;
        for (let i = 1; i < 624; i++) {
            state[i] = Math.imul(1812433253, state[i - 1] ^ (state[i - 1] >>> 30)) + i;
        }
    }

    _initByArray(key) {
        const state = this._state;
        this._initGenrand(19650218);
        let i = 1;
        let j = 0;
        for (let k = Math.max(624, key.length); k > 0; k--) {
            state[i] = (state[i] ^ Math.imul(state[i - 1] ^ (state[i - 1] >>> 30), 1664525)) + key[j] + j;
            i++;
            j++;
            if (i >= 624) {
                state[0] = state[623];
                i = 1;
            }
            if (j >= key.length) {
                j = 0;
            }
        }
        for (let k = 623; k > 0; k--) {
            state[i] = (state[i] ^ Math.imul(state[i - 1] ^ (state[i - 1] >>> 30), 1566083941)) - i;
            i++;
            if (i >= 624) {
                state[0] = state[623];
                i = 1;
            }
        }
        state[0] = 0x80000000;
        this._index = 624;
    }

    /** genrand_uint32 */
    _next() {
        const state = this._state;
        if (this._index >= 624) {
            for (let k = 0; k < 624; k++) {
                const y = (state[k] & 0x80000000) | (state[(k + 1) % 624] & 0x7fffffff);
                state[k] = state[(k + 397) % 624] ^ (y >>> 1) ^ (y & 1 ? 0x9908b0df : 0);
            }
            this._index = 0;
        }
        let y = state[this._index++];
        y ^= y >>> 11;
        y ^= (y << 7) & 0x9d2c5680;
        y ^= (y << 15) & 0xefc60000;
        y ^= y >>> 18;
        return y >>> 0;
    }

    /** _randbelow_with_getrandbits: a uniform integer in [0, n), for 0 < n < 2^32 */
    _randbelow(n) {
        const bits = 32 - Math.clz32(n);
        let r = this._next() >>> (32 - bits);
        while (r >= n) {
            r = this._next() >>> (32 - bits);
        }
        return r;
    }

    /** random.sample(range(n), k) */
    sample(n, k) {
        if (!(k >= 0 && k <= n)) {
            throw new Error("Sample larger than population or is negative");
        }
        const result = new Array(k);
        let setSize = 21;
        if (k > 5) {
            setSize += 4 ** Math.ceil(Math.log(k * 3) / Math.log(4));
        }
        if (n <= setSize) {
            const pool = Array.from({ length: n }, (_, i) => i);
            for (let i = 0; i < k; i++) {
                const j = this._randbelow(n - i);
                result[i] = pool[j];
                pool[j] = pool[n - i - 1];
            }
        } else {
            const selected = new Set();
            for (let i = 0; i < k; i++) {
                let j = this._randbelow(n);
                while (selected.has(j)) {
                    j = this._randbelow(n);
                }
                selected.add(j);
                result[i] = j;
            }
        }
        return result;
    }
}

/**
 * masknmf's RigidMotionCorrector on the GPU, in float32: the template of a raw movie (computeTemplate) and the rigid
 * shift of each frame onto the template (motionCorrect), with masknmf's algorithm. The raw movie is a ScanImageTiff of
 * 8-bit or 16-bit integers. The FFTs have lengths whose prime factors are 2, 3, 5 and 7: a height or a width with
 * another prime factor is padded to masknmf's next_fast_len by repeats of the last row or column, and the shifts of
 * such frames differ a little from masknmf's. maxShifts are the largest shifts in rows and in columns; template is the
 * template [height * width] or null for computeTemplate to compute it; batchSize is the frames whose shifts are
 * estimated together: the invalid shifts of a frame are set below the largest cross-correlation of its batch.
 * masknmf's TwoPhotonCalciumPipeline uses its frame_batch_size, 300.
 */
export class RigidMotionCorrector extends GPUComputation {
    constructor({ maxShifts = [15, 15], template = null, batchSize = 300 } = {}) {
        super();
        this._maxShifts = [Math.abs(Math.trunc(maxShifts[0])), Math.abs(Math.trunc(maxShifts[1]))];
        this._template = template === null ? null : Float32Array.from(template);
        this._batchSize = batchSize;
        // [height, width, bits, signed] of the movie that the buffers and constants are for, see _setMovieFormat
        this._movieFormat = null;
        // the uploads of the raw frames: one part of a batch at most. A larger pool was not faster at fields of view of
        // 128 to 2,048 pixels on the Radeon 780M, the RTX A1000 and the RTX 3080, and one of 128 MiB was up to 12%
        // slower at 1,024 and 2,048 pixels
        this._uploads = new UploadPool(MAX_PART_BYTES);
    }

    /** frees the buffers by name and the buffers of the uploads now, see GPUComputation.destroy */
    destroy() {
        this._uploads.destroy();
        super.destroy();
    }

    get maxShifts() {
        return this._maxShifts;
    }

    get template() {
        return this._template;
    }

    get batchSize() {
        return this._batchSize;
    }

    /**
     * masknmf's compute_template of the raw movie: without a template the median of the first 500 frames, then
     * numIterations times the median of the means of numSplitsPerIteration chunks of numFramesPerSplit frames, each
     * corrected with the template (register_frames_rigid). The chunks are those of PythonRandom(seed).sample, the
     * chunks of masknmf's random.sample after random.seed(seed). onProgress(step, nSteps) after each chunk.
     */
    async computeTemplate(
        movie,
        { numSplitsPerIteration = 10, numFramesPerSplit = 200, numIterations = 3, seed = 0, onProgress = null } = {}
    ) {
        if (numIterations <= 0) {
            throw new Error(`numIterations must be at least 1, not ${numIterations}`);
        }
        await this._beginTemplate(movie);
        const nChunks = Math.min(numSplitsPerIteration, getFrameChunks(movie.nFrames, numFramesPerSplit).length);
        let step = 0;
        await this._iterateTemplate(
            movie,
            numSplitsPerIteration,
            numFramesPerSplit,
            numIterations,
            new PythonRandom(seed),
            (...args) => this._correctChunkMean(...args),
            () => onProgress?.(++step, numIterations * nChunks)
        );
        this._template = await readBuffer(this._buffers.get("template"), Float32Array, this._nPixels);
    }

    /**
     * masknmf's motion_correct of the raw movie: the shift of each frame onto the template (computed first with
     * computeTemplate if there is none), in batches of batchSize frames. Returns { shifts [nFrames * 2] float32, the
     * (row, column) shift of each frame, template, height, width, maxShifts, batchSize }, the contents of masknmf's
     * HDF5 file of the motion correction, see exportMotionCorrection. onProgress(frames, nFrames) after each batch.
     * onBatch(raw, start, n, shifts), if given, is awaited for each batch once the GPU work of the next batch is
     * submitted: raw is the buffer of the raw frames of the batch (all rows, see _upload), which no later batch writes
     * before the call returns, and shifts a promise of the shifts of its frames, not polled (see pollUntil), a
     * Float32Array as in the result. onBatch needs the raw frames of a batch in one part, see getEstimationBytes.
     */
    async motionCorrect(movie, { onProgress = null, onBatch = null } = {}) {
        if (this._template === null) {
            await this.computeTemplate(movie);
        }
        this._setMovieFormat(movie);
        writeBuffer(this._buffer("template", 4 * this._nPixels), this._template);
        const encoder = this._newEncoder();
        this._encodeTemplateSpectrum(encoder);
        this._submit(encoder);
        const { nFrames } = movie;
        const shifts = this._buffer("shifts", 8 * nFrames);
        // the first part of each batch (see _estimateShifts), read while the GPU works on the batch before it
        const readFirstPart = (start) =>
            movie.readRowsPerFrame(
                start,
                start + Math.min(this._batchSize, nFrames - start, this._spectrumFrames),
                0,
                movie.height
            );
        let reading = readFirstPart(0);
        // with onBatch, the arguments of the batch before, whose raw frames stay in the other of two buffers
        let previous = null;
        for (let start = 0; start < nFrames; start += this._batchSize) {
            const n = Math.min(this._batchSize, nFrames - start);
            const firstPart = await reading;
            if (start + n < nFrames) {
                reading = readFirstPart(start + n);
            }
            const firstStop = Math.min(n, this._spectrumFrames);
            const read = async (first, last) =>
                first === 0 && last === firstStop
                    ? firstPart
                    : movie.readRowsPerFrame(start + first, start + last, 0, movie.height);
            const rawName = onBatch === null ? "raw" : `raw ${(start / this._batchSize) % 2}`;
            const raw = await this._estimateShifts(read, n, shifts, start, rawName);
            if (onBatch !== null) {
                const batchShifts = readBuffer(shifts, Float32Array, 2 * n, { poll: false, offset: 8 * start });
                previous = await this._callOnBatch(onBatch, previous, [raw, start, n, batchShifts]);
            }
            onProgress?.(start + n, nFrames);
        }
        if (previous !== null) {
            await onBatch(...previous);
        }
        return {
            shifts: await readBuffer(shifts, Float32Array, 2 * nFrames),
            template: this._template,
            height: movie.height,
            width: movie.width,
            maxShifts: this._maxShifts,
            batchSize: this._batchSize,
        };
    }

    /**
     * The bytes of the GPU buffers of motionCorrect of movie with onBatch: the template and its spectrum, the shifts,
     * the raw frames of two batches, the spectra, the inverse column FFTs, the peaks, the integer shifts and the sums
     * of the subpixel rounds of a batch, and the MAP_WRITE buffers of the uploads. null if the raw frames of a batch do
     * not fit one part, which onBatch needs.
     */
    getEstimationBytes(movie) {
        const batchBytes = this._getBatchBytes(movie);
        return batchBytes === null ? null : batchBytes + 8 * movie.nFrames;
    }

    get _nPixels() {
        return this._movieFormat[0] * this._movieFormat[1];
    }

    /** the bytes of getEstimationBytes but those of the shifts of all frames, or null, see there */
    _getBatchBytes(movie) {
        this._setMovieFormat(movie);
        const n = Math.min(this._batchSize, movie.nFrames);
        if (n > this._spectrumFrames) {
            return null;
        }
        const [height, width] = this._movieFormat;
        const [paddedHeight, paddedWidth] = this._frameWindows.lengths;
        const spectrumBytes = 8 * paddedHeight * (Math.floor(paddedWidth / 2) + 1);
        const rawBytes = 4 * Math.ceil((n * height * width) / 2);
        return (
            4 * height * width +
            spectrumBytes +
            2 * rawBytes +
            n * spectrumBytes +
            Math.min(this._peakFrames, n) * spectrumBytes +
            16 * n * paddedHeight +
            8 * n +
            8 * N_SUMS * n * paddedWidth +
            this._uploads.maxBytes
        );
    }

    /**
     * onBatch of motionCorrect for the batch before, previous (or none if null), once the GPU work of batch, the
     * arguments of onBatch for the current batch, is submitted; returns batch, the batch before the next one
     */
    async _callOnBatch(onBatch, previous, batch) {
        if (batch[0] === null) {
            throw new Error("onBatch needs the raw frames of each batch in one part, see getEstimationBytes");
        }
        if (previous !== null) {
            await onBatch(...previous);
        }
        return batch;
    }

    /** the buffers and constants for the raw frames of movie */
    _setMovieFormat(movie) {
        const { height, width, dtype } = movie;
        const format = RAW_FORMATS[dtype];
        if (format === undefined) {
            throw new Error(`the raw movie must have 8-bit or 16-bit integers, not ${dtype}`);
        }
        if (this._template !== null && this._template.length !== height * width) {
            throw new Error(`the template has ${this._template.length} pixels, the frames ${height * width}`);
        }
        const movieFormat = [height, width, ...format];
        if (this._movieFormat?.every((value, i) => value === movieFormat[i])) {
            return;
        }
        const device = getDevice();
        this._movieFormat = movieFormat;
        // The whole frame padded to the lengths of the FFTs, one window at (0, 0), see real_fft_rows.wgsl: the lengths,
        // getTwiddles and getFftFrequencies of each, the first row and column of each window, and the columns of
        // fft_columns.wgsl at once (FFTWindows of the Python version). The columns of fft_columns.wgsl and the lines of
        // apply_rigid_shifts.wgsl in workgroup memory at once: 2, or 1 where two do not fit the device, with the same
        // results.
        const padded = [nextFastLen(height), nextFastLen(width)];
        const [paddedHeight, paddedWidth] = padded;
        const nHalf = Math.floor(paddedWidth / 2) + 1;
        this._frameWindows = {
            lengths: padded,
            twiddles: padded.map((n) => createBuffer(getTwiddles(n))),
            frequencies: padded.map((n) => createBuffer(getFftFrequencies(n))),
            origins: createBuffer(new Uint32Array(2)),
            nWindows: 1,
            columnLines: getFittingConstant(
                "fft_columns.wgsl",
                { height: paddedHeight, n_half: nHalf, wg_size: 256 },
                "lines",
                [2, 1]
            ),
        };
        const grids = getSubpixelGrids();
        const table = new Float32Array(16 * grids.length);
        grids.forEach((grid, r) => table.set(grid, 16 * r));
        this._grids = createBuffer(table);
        // the values of each grid and the index of its center, masknmf's integer_pixel_indices
        this._rounds = grids.map((grid) => {
            const magnitudes = Array.from(grid, Math.abs);
            return [grid.length, magnitudes.indexOf(Math.min(...magnitudes))];
        });
        this._firstInvalid = getFirstInvalid(paddedHeight, paddedWidth, this._maxShifts);
        this._placeholder = createEmptyBuffer(16);
        // the bytes of a buffer of a part: the frames of a batch in parts whose spectra and raw frames fit in it, see
        // _estimateShifts, and the inverse column FFTs of at most as many frames as fit in it, see _encodePeaks
        const bindingBytes = Math.min(device.limits.maxStorageBufferBindingSize, device.limits.maxBufferSize);
        this._partBytes = Math.min(bindingBytes, MAX_PART_BYTES);
        const spectrumFrames = Math.floor(this._partBytes / (8 * paddedHeight * nHalf));
        const rawFrames = Math.floor(this._partBytes / ((height * width * format[0]) / 8));
        this._spectrumFrames = Math.max(1, Math.min(spectrumFrames, rawFrames));
        this._peakFrames = Math.max(1, Math.min(PEAK_FRAMES, spectrumFrames));
        this._applyLines = getFittingConstant(
            "apply_rigid_shifts.wgsl",
            { n_window_rows: paddedHeight, n_window_cols: paddedWidth, wg_size: 256 },
            "lines",
            [2, 1]
        );
    }

    /**
     * the buffer name, "raw" by default, with raw frames (a typed array, or one per frame), see getRawBytes, uploaded
     * through the UploadPool: the copies come after the GPU work submitted before, which may still read the buffer
     */
    async _upload(frames, name = "raw") {
        const pieces = getRawBytes(frames);
        const raw = this._buffer(name, pieces.reduce((total, piece) => total + piece.length, 0));
        await this._uploads.write(raw, pieces);
        return raw;
    }

    /**
     * the template of computeTemplate into the buffer template, and its spectrum: without a template masknmf's first
     * template, the median of the first TEMPLATE_FRAMES frames
     */
    async _beginTemplate(movie) {
        this._setMovieFormat(movie);
        const template = this._buffer("template", 4 * this._nPixels);
        if (this._template === null) {
            await this._computeFirstTemplate(movie, template);
        } else {
            writeBuffer(template, this._template);
        }
        const encoder = this._newEncoder();
        this._encodeTemplateSpectrum(encoder);
        this._submit(encoder);
    }

    /**
     * numIterations iterations of masknmf's compute_template on the template in the buffer template: the median of the
     * means of numSplitsPerIteration chunks of numFramesPerSplit frames that generator.sample selects, each motion
     * corrected with the template by correctChunkMean(read, n, means, index) (see _correctChunkMean), then onChunk()
     */
    async _iterateTemplate(
        movie,
        numSplitsPerIteration,
        numFramesPerSplit,
        numIterations,
        generator,
        correctChunkMean,
        onChunk
    ) {
        const template = this._buffers.get("template");
        const chunks = getFrameChunks(movie.nFrames, numFramesPerSplit);
        const nChunks = Math.min(numSplitsPerIteration, chunks.length);
        for (let iteration = 0; iteration < numIterations; iteration++) {
            const means = this._buffer("means", 4 * nChunks * this._nPixels);
            const sampled = generator.sample(chunks.length, nChunks);
            for (const [index, c] of sampled.entries()) {
                const [start, stop] = chunks[c];
                const read = (first, last) => movie.readRowsPerFrame(start + first, start + last, 0, movie.height);
                await correctChunkMean(read, stop - start, means, index);
                onChunk();
            }
            const encoder = this._newEncoder();
            this._encodeMedian(encoder, "means", means, nChunks, this._nPixels, 0, template, true);
            this._encodeTemplateSpectrum(encoder);
            this._submit(encoder);
        }
    }

    /**
     * masknmf's first template, the median of the first TEMPLATE_FRAMES frames, into template: in bands of rows whose
     * raw frames fit one part
     */
    async _computeFirstTemplate(movie, template) {
        const nFrames = Math.min(movie.nFrames, TEMPLATE_FRAMES);
        const [height, width, bits] = this._movieFormat;
        const rowBytes = (nFrames * width * bits) / 8;
        const bandRows = Math.max(1, Math.min(height, Math.floor(this._partBytes / rowBytes)));
        for (let firstRow = 0; firstRow < height; firstRow += bandRows) {
            const lastRow = Math.min(firstRow + bandRows, height);
            const raw = await this._upload(await movie.readRowsPerFrame(0, nFrames, firstRow, lastRow));
            const encoder = this._newEncoder();
            const nPixels = (lastRow - firstRow) * width;
            this._encodeMedian(encoder, "first", raw, nFrames, nPixels, firstRow * width, template, false);
            this._submit(encoder);
        }
    }

    /**
     * the median of each of nPixels pixels over nFrames frames into out from firstPixel on: raw frames, or float32
     * with numpyMedian
     */
    _encodeMedian(encoder, key, frames, nFrames, nPixels, firstPixel, out, numpyMedian) {
        const shader = this._shader("pixel_median", key);
        const [bits, signed] = numpyMedian ? [0, false] : this._movieFormat.slice(2);
        const constants = {
            n_frames: nFrames,
            n_padded: nextPowerOfTwo(nFrames),
            raw_bits: bits,
            raw_signed: signed,
            numpy_median: numpyMedian,
            wg_size: 256,
        };
        setConstantsAndResources(shader, constants, { 0: frames, 1: out });
        shader.setUniform(2, new Uint32Array([nPixels, firstPixel, 0, 0]));
        shader.encode(encoder, ...dispatchGrid(Math.ceil(nPixels / 8)));
    }

    /** the half spectrum of the padded template, masknmf's fft2 of the template, see real_fft_rows.wgsl */
    _encodeTemplateSpectrum(encoder) {
        const [height, width] = this._frameWindows.lengths;
        const spectrum = this._buffer("template_spectrum", 8 * height * (Math.floor(width / 2) + 1));
        this._encodeHalfSpectra(encoder, "template", this._buffers.get("template"), 1, 0, spectrum, this._frameWindows);
    }

    /**
     * the half spectra of the n padded raw frames of raw times the conjugate spectrum of the template into spectrum:
     * masknmf's fft_l2_objective, see fft_columns.wgsl
     */
    _encodeSpectra(encoder, raw, n, spectrum) {
        const template = this._buffers.get("template_spectrum");
        this._encodeHalfSpectra(encoder, "frames", raw, n, 0, spectrum, this._frameWindows, template);
    }

    /**
     * the half spectra [n windows.nWindows, height, nHalf] of the windows of the frames first:first + n of frames into
     * spectrum, see real_fft_rows.wgsl: of raw frames times the conjugate half spectra of the windows of the template
     * in templateSpectrum, masknmf's fft_l2_objective (see fft_columns.wgsl), or without templateSpectrum of float32
     * frames, the template
     */
    _encodeHalfSpectra(encoder, key, frames, n, first, spectrum, windows, templateSpectrum = null) {
        const [height, width] = this._movieFormat;
        const [windowHeight, windowWidth] = windows.lengths;
        const nHalf = Math.floor(windowWidth / 2) + 1;
        const [bits, signed] = templateSpectrum === null ? [0, false] : this._movieFormat.slice(2);
        const config = getKernelConfig();
        const rows = this._shader("real_fft_rows", key, { fft: true });
        const constants = {
            height,
            width,
            padded_height: windowHeight,
            padded_width: windowWidth,
            n_windows: windows.nWindows,
            raw_bits: bits,
            raw_signed: signed,
            wg_size: config.getMotionCorrectionValue("realFftRowsWorkgroup", windowWidth),
        };
        setConstantsAndResources(rows, constants, {
            0: frames,
            1: windows.twiddles[1],
            2: spectrum,
            4: windows.origins,
        });
        rows.setUniform(3, new Uint32Array([first, 0, 0, 0]));
        rows.encode(encoder, Math.ceil(windowHeight / 2), n * windows.nWindows);
        const columns = this._shader("fft_columns", key, { fft: true });
        const template = templateSpectrum ?? this._placeholder;
        setConstantsAndResources(
            columns,
            {
                height: windowHeight,
                n_half: nHalf,
                multiply_template: templateSpectrum !== null,
                n_windows: windows.nWindows,
                lines: windows.columnLines,
                wg_size: config.getMotionCorrectionValue("fftColumnsWorkgroup", windowHeight),
            },
            { 0: spectrum, 1: windows.twiddles[0], 2: template }
        );
        columns.encode(encoder, Math.ceil(nHalf / windows.columnLines), n * windows.nWindows);
    }

    /**
     * the maxima of the cross-correlations of the n frames of spectrum, per row, into the frames firstPeak:firstPeak +
     * n of peaks, this._peakFrames frames at a time, see cross_correlation_peaks.wgsl
     */
    _encodePeaks(encoder, spectrum, n, firstPeak, peaks) {
        const windows = this._frameWindows;
        const [height, width] = windows.lengths;
        const nHalf = Math.floor(width / 2) + 1;
        const step = this._peakFrames;
        const columns = this._buffer("columns", 8 * Math.min(step, n) * height * nHalf);
        const starts = [];
        for (let start = 0; start < n; start += step) {
            starts.push(start);
        }
        const inverse = this._shader("fft_columns", "inverse", { entryPoint: "ifft_columns", fft: true });
        setConstantsAndResources(
            inverse,
            {
                height,
                n_half: nHalf,
                multiply_template: false,
                lines: windows.columnLines,
                wg_size: getKernelConfig().getMotionCorrectionValue("fftColumnsWorkgroup", height),
            },
            { 0: spectrum, 1: windows.twiddles[0], 3: columns }
        );
        inverse.setUniform(4, starts.map((start) => new Uint32Array([Math.min(step, n - start), start, 0, 0])));
        const maxima = this._shader("cross_correlation_peaks", null, { fft: true });
        const constants = {
            height,
            width,
            n_half: nHalf,
            max_shift_rows: this._maxShifts[0],
            max_shift_cols: this._maxShifts[1],
            wg_size: 128,
        };
        setConstantsAndResources(maxima, constants, { 0: columns, 1: windows.twiddles[1], 2: peaks });
        maxima.setUniform(
            3,
            starts.map((start) => new Uint32Array([Math.min(step, n - start), firstPeak + start, 0, 0]))
        );
        starts.forEach((start, i) => {
            const nColumns = Math.min(step, n - start);
            inverse.encode(encoder, Math.ceil(nHalf / windows.columnLines), nColumns, 1, i);
            maxima.encode(encoder, Math.ceil(height / 2), nColumns, 1, i);
        });
    }

    /**
     * masknmf's three subpixel rounds of the windows first:first + n of shifts, whose spectra are the n windows of
     * spectrum, then their final shifts clipped to maxShifts into out[firstOut:firstOut + n], see subpixel_shifts.wgsl
     */
    _encodeSubpixel(encoder, key, spectrum, n, first, shifts, out, firstOut, windows, maxShifts) {
        const [height, width] = windows.lengths;
        const sums = this._buffer(`${key}_subpixel_sums`, 8 * N_SUMS * n * width);
        const config = getKernelConfig();
        const wgSums = config.getMotionCorrectionValue("subpixelSumsWorkgroup", height);
        const constants = {
            height,
            width,
            inverse_height: Math.fround(1 / height),
            inverse_width: Math.fround(1 / width),
            max_shift_rows: maxShifts[0],
            max_shift_cols: maxShifts[1],
            chunk: config.getMotionCorrectionValue("subpixelChunk", height),
        };
        // per round: the round, the values of its grid, its center, whether it is the last; the frames, the first of
        // them in out and in shifts
        const last = this._rounds.length - 1;
        const rounds = this._rounds.map(
            ([size, center], r) => new Uint32Array([r, size, center, r === last ? 1 : 0, n, firstOut, first, 0])
        );
        const sumsShader = this._shader("subpixel_shifts", key, { entryPoint: "subpixel_sums" });
        setConstantsAndResources(sumsShader, { ...constants, wg_sums: wgSums }, {
            0: spectrum,
            1: shifts,
            2: sums,
            3: windows.frequencies[0],
            5: this._grids,
        });
        sumsShader.setUniform(7, rounds);
        const stepShader = this._shader("subpixel_shifts", key, { entryPoint: "subpixel_step" });
        setConstantsAndResources(stepShader, constants, {
            1: shifts,
            2: sums,
            4: windows.frequencies[1],
            5: this._grids,
            6: out,
        });
        stepShader.setUniform(7, rounds);
        for (let r = 0; r < this._rounds.length; r++) {
            sumsShader.encode(encoder, Math.ceil((Math.floor(width / 2) + 1) / wgSums), n, 1, r);
            stepShader.encode(encoder, n, 1, 1, r);
        }
    }

    /**
     * masknmf's estimate_rigid_shifts of n raw frames, one batch, into out[firstOut:firstOut + n]; read(start, stop)
     * gives a promise of the raw frames start:stop of the batch (a typed array). The frames are read and uploaded into
     * the buffer rawName (see _upload) in parts whose spectra and raw frames fit one part each, and for more than one
     * part read and transformed again for the subpixel rounds, after the integer shifts of all frames of the batch.
     * Returns the buffer of the raw frames if one part holds them all, else null.
     */
    async _estimateShifts(read, n, out, firstOut, rawName = "raw") {
        const [height, width] = this._frameWindows.lengths;
        const partFrames = Math.min(n, this._spectrumFrames);
        const starts = [];
        for (let start = 0; start < n; start += partFrames) {
            starts.push(start);
        }
        const spectrum = this._buffer("spectrum", 8 * partFrames * height * (Math.floor(width / 2) + 1));
        const peaks = this._buffer("peaks", 16 * n * height);
        const shifts = this._buffer("batch_shifts", 8 * n);
        let raw = null;
        for (const start of starts) {
            const stop = Math.min(start + partFrames, n);
            raw = await this._upload(await read(start, stop), rawName);
            const encoder = this._newEncoder();
            this._encodeSpectra(encoder, raw, stop - start, spectrum);
            this._encodePeaks(encoder, spectrum, stop - start, start, peaks);
            this._submit(encoder);
        }
        const integerShifts = this._shader("integer_shifts");
        const constants = {
            height,
            width,
            max_shift_rows: this._maxShifts[0],
            first_invalid: this._firstInvalid,
            wg_size: 256,
        };
        setConstantsAndResources(integerShifts, constants, { 0: peaks, 1: shifts });
        integerShifts.setUniform(2, new Uint32Array([n, 0, 0, 0]));
        let encoder = this._newEncoder();
        integerShifts.encode(encoder, 1);
        for (const start of starts) {
            const stop = Math.min(start + partFrames, n);
            if (starts.length > 1) {
                this._submit(encoder);
                raw = await this._upload(await read(start, stop), rawName);
                encoder = this._newEncoder();
                this._encodeSpectra(encoder, raw, stop - start, spectrum);
            }
            this._encodeSubpixel(
                encoder,
                "frames",
                spectrum,
                stop - start,
                start,
                shifts,
                out,
                firstOut + start,
                this._frameWindows,
                this._maxShifts
            );
        }
        this._submit(encoder);
        return starts.length === 1 ? raw : null;
    }

    /**
     * the mean of n raw frames motion corrected with the template, into means[index]; read(start, stop) gives a promise
     * of the raw frames start:stop of the chunk (a typed array). masknmf's register_frames_rigid (estimate_rigid_shifts
     * in batches of batchSize frames, apply_rigid_shifts of whole frames and interpolate_to_border) and np.mean of the
     * corrected frames, in parts of at most PART_FRAMES frames whose buffers fit one part each. The shifts apply to the
     * padded frames, as masknmf applies them to the windows of a RigidRegistrationArray.
     */
    async _correctChunkMean(read, n, means, index) {
        const [height, width, , signed] = this._movieFormat;
        const [paddedHeight, paddedWidth] = this._frameWindows.lengths;
        const shifts = this._buffer("chunk_shifts", 8 * n);
        let raw = null;
        for (let start = 0; start < n; start += this._batchSize) {
            const readBatch = (first, last) => read(start + first, start + last);
            raw = await this._estimateShifts(readBatch, Math.min(this._batchSize, n - start), shifts, start);
        }
        // the raw frames of the chunk stay in raw if they were one part of one batch
        if (n > this._batchSize) {
            raw = null;
        }
        const chunkShifts = await readBuffer(shifts, Float32Array, 2 * n);
        const ramps = this._buffer("ramps", 8 * n * (paddedHeight + paddedWidth));
        writeBuffer(ramps, getPhaseRamps(chunkShifts, [paddedHeight, paddedWidth]));
        const lines = this._applyLines;
        // the bytes per frame of the motion corrected rows, of the tiles, and with one line of the spectra
        const spectraBytes = lines === 1 ? 8 * Math.max(width * paddedHeight, height * paddedWidth) : 0;
        const frameBytes = Math.max(8 * height * width, 4 * height * getTiledWidth(width), spectraBytes);
        const correctionBytes = Math.min(this._partBytes, MAX_CORRECTION_BYTES);
        const partFrames = Math.max(1, Math.min(PART_FRAMES, Math.floor(correctionBytes / frameBytes)));
        const windowRows = this._buffer("window_rows", 8 * partFrames * height * width);
        const tiles = this._buffer("tiles", 4 * partFrames * height * getTiledWidth(width));
        const spectra = lines === 1 ? this._buffer("apply_spectra", partFrames * spectraBytes) : this._placeholder;
        const sums = this._buffer("chunk_sums", 4 * this._nPixels);
        const constants = {
            height,
            width,
            raw_unsigned: !signed,
            n_window_rows: paddedHeight,
            n_window_cols: paddedWidth,
            window_first_row: 0,
            col_offset: 0,
            first_row: 0,
            n_rows: height,
            n_out_frames: partFrames,
            lines,
        };
        const [rowsTwiddles, columnsTwiddles] = this._frameWindows.twiddles;
        const rowsWgSize = getKernelConfig().getMotionCorrectionValue("shiftRowsWorkgroup", paddedWidth);
        // the entry points of apply_rigid_shifts.wgsl: invocations, bindings besides raw (0), workgroups per frame
        const entries =
            lines === 2
                ? [
                      ["shift_columns", 128, { 1: ramps, 2: rowsTwiddles, 3: windowRows }, Math.ceil(width / 2)],
                      [
                          "shift_rows",
                          rowsWgSize,
                          { 1: ramps, 2: columnsTwiddles, 3: windowRows, 4: tiles },
                          Math.ceil(height / 2),
                      ],
                  ]
                : [
                      ["shift_columns_forward", 128, { 1: ramps, 2: rowsTwiddles, 6: spectra }, Math.ceil(width / 2)],
                      ["shift_columns_inverse", 128, { 2: rowsTwiddles, 3: windowRows, 6: spectra }, width],
                      ["shift_rows_forward", rowsWgSize, { 2: columnsTwiddles, 3: windowRows, 6: spectra }, height],
                      [
                          "shift_rows_inverse",
                          rowsWgSize,
                          { 1: ramps, 2: columnsTwiddles, 4: tiles, 6: spectra },
                          Math.ceil(height / 2),
                      ],
                  ];
        const starts = [];
        for (let start = 0; start < n; start += partFrames) {
            starts.push(start);
        }
        // per part: its frames, its first frame in the ramps, in the tiles and in raw, whose frames are those of the
        // chunk, or those of the part if raw is null
        const parts = starts.map(
            (start) => new Uint32Array([Math.min(partFrames, n - start), start, 0, raw === null ? 0 : start])
        );
        const shaders = entries.map(([entryPoint, wgSize, resources, nWorkgroups]) => {
            const shader = this._shader("apply_rigid_shifts", entryPoint, { entryPoint, fft: true });
            setConstantsAndResources(shader, { ...constants, wg_size: wgSize }, resources);
            shader.setUniform(5, parts);
            return [shader, nWorkgroups];
        });
        // the first entry point reads the raw frames
        const readsRaw = shaders[0][0];
        const mean = this._shader("chunk_mean");
        setConstantsAndResources(
            mean,
            { height, width, n_chunk: n, tile_frames: partFrames, wg_size: 256 },
            { 0: tiles, 1: shifts, 2: sums, 3: means }
        );
        mean.setUniform(
            4,
            starts.map(
                (start) =>
                    new Uint32Array([
                        Math.min(partFrames, n - start),
                        start,
                        start + partFrames >= n ? 1 : 0,
                        index * this._nPixels,
                    ])
            )
        );
        const encodePart = (encoder, i, nPart) => {
            for (const [shader, nWorkgroups] of shaders) {
                shader.encode(encoder, nWorkgroups, nPart, 1, i);
            }
            mean.encode(encoder, ...dispatchGrid(Math.ceil(this._nPixels / 256)), 1, i);
        };
        await this._submitChunkParts(read, n, raw, partFrames, readsRaw, encodePart);
    }

    /**
     * encodePart(encoder, i, nPart) for each part i of partFrames frames of a chunk of n raw frames, whose raw frames
     * binding 0 of readsRaw holds: raw, or without raw the frames of the part, read(start, stop). The parts go in one
     * submit if they read raw: on NVIDIA, a submit per part makes the next upload of raw frames slower. Else each part
     * reads its own raw frames, uploaded after the submit of the parts before it.
     */
    async _submitChunkParts(read, n, raw, partFrames, readsRaw, encodePart) {
        if (raw !== null) {
            readsRaw.setResource(0, raw);
        }
        let encoder = this._newEncoder();
        for (let i = 0, start = 0; start < n; i++, start += partFrames) {
            const nPart = Math.min(partFrames, n - start);
            if (raw === null) {
                if (i > 0) {
                    this._submit(encoder);
                    encoder = this._newEncoder();
                }
                readsRaw.setResource(0, await this._upload(await read(start, start + nPart)));
            }
            encodePart(encoder, i, nPart);
        }
        this._submit(encoder);
    }
}

/**
 * masknmf's PiecewiseRigidMotionCorrector on the GPU, in float32: the template of a raw movie (computeTemplate) and the
 * rigid shift of each patch of each frame onto the template (motionCorrect), with masknmf's algorithm. A batch gets the
 * rigid shifts of its frames (see RigidMotionCorrector), then each patch the shift of the largest cross-correlation
 * within maxDeviationRigid of the rigid shift of its frame (see patch_shifts.wgsl) and masknmf's subpixel rounds. The
 * patches are masknmf's patches with sizes whose prime factors are 2, 3, 5 and 7 (see getPatchStarts): where masknmf's
 * sizes have other prime factors, the shifts differ a little from masknmf's. minimumPatchSizes are the smallest height
 * and width of a patch, overlaps the rows and the columns that adjacent patches share at least, maxRigidShifts the
 * largest rigid shifts of the frames, maxDeviationRigid the largest difference of the shift of a patch from the rigid
 * shift of its frame, and template and batchSize those of RigidMotionCorrector: the invalid shifts of a frame and of
 * its patches are set below the largest cross-correlation of their batch. masknmf's pipelines use their
 * frame_batch_size, 300.
 */
export class PiecewiseRigidMotionCorrector extends RigidMotionCorrector {
    constructor({
        minimumPatchSizes = [50, 50],
        overlaps = [5, 5],
        maxRigidShifts = [15, 15],
        maxDeviationRigid = [2, 2],
        template = null,
        batchSize = 300,
    } = {}) {
        super({ maxShifts: maxRigidShifts, template, batchSize });
        this._minimumPatchSizes = minimumPatchSizes.map((value) => Math.trunc(value));
        this._overlaps = overlaps.map((value) => Math.trunc(value));
        this._maxDeviationRigid = maxDeviationRigid.map((value) => Math.abs(Math.trunc(value)));
    }

    get minimumPatchSizes() {
        return this._minimumPatchSizes;
    }

    get overlaps() {
        return this._overlaps;
    }

    get maxRigidShifts() {
        return this._maxShifts;
    }

    get maxDeviationRigid() {
        return this._maxDeviationRigid;
    }

    /**
     * masknmf's compute_template of a PiecewiseRigidMotionCorrector: the template of masknmf's compute_template of a
     * RigidMotionCorrector with its defaults (see RigidMotionCorrector.computeTemplate), then numIterations times the
     * median of the means of numSplitsPerIteration chunks of numFramesPerSplit frames, each corrected with the template
     * (register_frames_pwrigid). One PythonRandom(seed) selects the chunks of all iterations, as masknmf's
     * random.sample after random.seed(seed). onProgress(step, nSteps) after each chunk.
     */
    async computeTemplate(
        movie,
        { numSplitsPerIteration = 10, numFramesPerSplit = 200, numIterations = 1, seed = 0, onProgress = null } = {}
    ) {
        if (numIterations <= 0) {
            throw new Error(`numIterations must be at least 1, not ${numIterations}`);
        }
        await this._beginTemplate(movie);
        const generator = new PythonRandom(seed);
        const countChunks = (splits, frames) => Math.min(splits, getFrameChunks(movie.nFrames, frames).length);
        const nSteps = 3 * countChunks(10, 200) + numIterations * countChunks(numSplitsPerIteration, numFramesPerSplit);
        let step = 0;
        const onChunk = () => onProgress?.(++step, nSteps);
        const correctRigid = (...args) => super._correctChunkMean(...args);
        await this._iterateTemplate(movie, 10, 200, 3, generator, correctRigid, onChunk);
        // the buffers that only the rigid correction of the chunks uses
        for (const name of ["window_rows", "apply_spectra"]) {
            this._buffers.get(name)?.destroy();
            this._buffers.delete(name);
        }
        await this._iterateTemplate(
            movie,
            numSplitsPerIteration,
            numFramesPerSplit,
            numIterations,
            generator,
            (...args) => this._correctChunkMean(...args),
            onChunk
        );
        this._template = await readBuffer(this._buffers.get("template"), Float32Array, this._nPixels);
    }

    /**
     * masknmf's motion_correct of a PiecewiseRigidMotionCorrector: the shift of each patch of each frame onto the
     * template (computed first with computeTemplate if there is none), in batches of batchSize frames. Returns {
     * shifts [nFrames * patch rows * patch columns * 2] float32, the (row, column) shift of each patch of each frame,
     * patchGrid [patch rows, patch columns], template, height, width, minimumPatchSizes, overlaps, maxRigidShifts,
     * maxDeviationRigid, batchSize }, the contents of masknmf's HDF5 file of the motion correction, see
     * exportMotionCorrection. onProgress(frames, nFrames) after each batch. onBatch as in RigidMotionCorrector, with
     * the shifts of the patches of the frames of each batch.
     */
    async motionCorrect(movie, { onProgress = null, onBatch = null } = {}) {
        if (this._template === null) {
            await this.computeTemplate(movie);
        }
        this._setMovieFormat(movie);
        writeBuffer(this._buffer("template", 4 * this._nPixels), this._template);
        const encoder = this._newEncoder();
        this._encodeTemplateSpectrum(encoder);
        this._submit(encoder);
        const { nFrames } = movie;
        const nPatches = this._patchWindows.nWindows;
        // the shifts of the patches of segments of whole batches whose shifts fit one part buffer
        const batches = Math.max(1, Math.floor(this._partBytes / (8 * nPatches * this._batchSize)));
        const segmentFrames = batches * this._batchSize;
        const out = this._buffer("patch_shifts", 8 * Math.min(segmentFrames, nFrames) * nPatches);
        const rigidShifts = this._buffer("rigid_shifts", 8 * this._batchSize);
        const shifts = new Float32Array(2 * nFrames * nPatches);
        // the first part of each batch (see _estimateShifts), read while the GPU works on the batch before it
        const readFirstPart = (start) =>
            movie.readRowsPerFrame(
                start,
                start + Math.min(this._batchSize, nFrames - start, this._spectrumFrames),
                0,
                movie.height
            );
        let reading = readFirstPart(0);
        // with onBatch, the arguments of the batch before, whose raw frames stay in the other of two buffers
        let previous = null;
        for (let segment = 0; segment < nFrames; segment += segmentFrames) {
            const segmentStop = Math.min(segment + segmentFrames, nFrames);
            for (let start = segment; start < segmentStop; start += this._batchSize) {
                const n = Math.min(this._batchSize, nFrames - start);
                const firstPart = await reading;
                if (start + n < nFrames) {
                    reading = readFirstPart(start + n);
                }
                const firstStop = Math.min(n, this._spectrumFrames);
                const read = async (first, last) =>
                    first === 0 && last === firstStop
                        ? firstPart
                        : movie.readRowsPerFrame(start + first, start + last, 0, movie.height);
                const rawName = onBatch === null ? "raw" : `raw ${(start / this._batchSize) % 2}`;
                const raw = await this._estimateShifts(read, n, rigidShifts, 0, rawName);
                await this._estimatePatchShifts(read, raw, n, rigidShifts, out, start - segment);
                if (onBatch !== null) {
                    const batchShifts = readBuffer(out, Float32Array, 2 * n * nPatches, {
                        poll: false,
                        offset: 8 * (start - segment) * nPatches,
                    });
                    previous = await this._callOnBatch(onBatch, previous, [raw, start, n, batchShifts]);
                }
                onProgress?.(start + n, nFrames);
            }
            const values = await readBuffer(out, Float32Array, 2 * (segmentStop - segment) * nPatches);
            shifts.set(values, 2 * segment * nPatches);
        }
        if (previous !== null) {
            await onBatch(...previous);
        }
        return {
            shifts,
            patchGrid: this._patchGrid,
            template: this._template,
            height: movie.height,
            width: movie.width,
            minimumPatchSizes: this._minimumPatchSizes,
            overlaps: this._overlaps,
            maxRigidShifts: this._maxShifts,
            maxDeviationRigid: this._maxDeviationRigid,
            batchSize: this._batchSize,
        };
    }

    /** the patch rows and patch columns of the frames of movie */
    getPatchGrid(movie) {
        this._setMovieFormat(movie);
        return this._patchGrid;
    }

    /**
     * The bytes of the GPU buffers of motionCorrect of movie with onBatch, see RigidMotionCorrector, with the buffers
     * of the patches: the spectrum of the template, the shifts of the frames of a segment, and the spectra, the inverse
     * column FFTs, the peaks, the integer shifts and the sums of the subpixel rounds of a batch. null if the raw frames
     * of a batch do not fit one part.
     */
    getEstimationBytes(movie) {
        const batchBytes = this._getBatchBytes(movie);
        if (batchBytes === null) {
            return null;
        }
        const n = Math.min(this._batchSize, movie.nFrames);
        const [paddedHeight, paddedWidth] = this._frameWindows.lengths;
        const spectrumBytes = 8 * paddedHeight * (Math.floor(paddedWidth / 2) + 1);
        const windows = this._patchWindows;
        const [patchHeight, patchWidth] = windows.lengths;
        const nPatches = windows.nWindows;
        // the spectra of the patches of a frame, and the frames of a part of the patches
        const patchSpectraBytes = 8 * nPatches * patchHeight * (Math.floor(patchWidth / 2) + 1);
        const partFrames = Math.min(n, this._patchFrames);
        const segmentBatches = Math.max(1, Math.floor(this._partBytes / (8 * nPatches * this._batchSize)));
        // the buffers spectrum and columns of a batch hold the patches after the frames: a larger buffer for the
        // patches has 1.5 times their bytes, and the first one stays until it is collected, see checkBufferSize
        const bindingBytes = getDevice().limits.maxStorageBufferBindingSize;
        const getGrownBytes = (first, second) =>
            second > first ? Math.max(second, Math.min(Math.floor(1.5 * second), bindingBytes)) : 0;
        return (
            batchBytes +
            8 * this._batchSize +
            8 * Math.min(segmentBatches * this._batchSize, movie.nFrames) * nPatches +
            patchSpectraBytes +
            getGrownBytes(n * spectrumBytes, partFrames * patchSpectraBytes) +
            getGrownBytes(Math.min(this._peakFrames, n) * spectrumBytes, partFrames * patchSpectraBytes) +
            16 * n * nPatches +
            8 * n * nPatches +
            8 * N_SUMS * partFrames * nPatches * patchWidth
        );
    }

    /** the buffers and constants for the raw frames of movie, and the patches */
    _setMovieFormat(movie) {
        const movieFormat = this._movieFormat;
        super._setMovieFormat(movie);
        if (this._movieFormat === movieFormat) {
            return;
        }
        const device = getDevice();
        const { height, width } = movie;
        const [rowStarts, patchHeight] = getPatchStarts(height, this._minimumPatchSizes[0], this._overlaps[0]);
        const [columnStarts, patchWidth] = getPatchStarts(width, this._minimumPatchSizes[1], this._overlaps[1]);
        this._patchGrid = [rowStarts.length, columnStarts.length];
        const nPatches = rowStarts.length * columnStarts.length;
        const maxWorkgroups = device.limits.maxComputeWorkgroupsPerDimension;
        if (nPatches > maxWorkgroups) {
            throw new Error(`the frames have ${nPatches} patches, more than ${maxWorkgroups}: use larger patches`);
        }
        const nHalf = Math.floor(patchWidth / 2) + 1;
        const origins = new Uint32Array(2 * nPatches);
        rowStarts.forEach((r, i) => {
            columnStarts.forEach((c, j) => origins.set([r, c], 2 * (i * columnStarts.length + j)));
        });
        this._patchWindows = {
            lengths: [patchHeight, patchWidth],
            twiddles: [patchHeight, patchWidth].map((n) => createBuffer(getTwiddles(n))),
            frequencies: [patchHeight, patchWidth].map((n) => createBuffer(getFftFrequencies(n))),
            origins: createBuffer(origins),
            nWindows: nPatches,
            columnLines: getFittingConstant(
                "fft_columns.wgsl",
                { height: patchHeight, n_half: nHalf, wg_size: 256 },
                "lines",
                [2, 1]
            ),
        };
        // the frames of a part of the patches: their spectra fit one part buffer, and their patches one dispatch
        const spectrumBytes = 8 * nPatches * patchHeight * nHalf;
        const partFrames = Math.min(Math.floor(this._partBytes / spectrumBytes), Math.floor(maxWorkgroups / nPatches));
        this._patchFrames = Math.max(1, partFrames);
        this._pixelCenters = [height, width].map((n) => createBuffer(getPixelCenters(n)));
    }

    /** the half spectra of the padded template and of its patches, masknmf's fft2 of each, see real_fft_rows.wgsl */
    _encodeTemplateSpectrum(encoder) {
        super._encodeTemplateSpectrum(encoder);
        const windows = this._patchWindows;
        const [patchHeight, patchWidth] = windows.lengths;
        const nValues = windows.nWindows * patchHeight * (Math.floor(patchWidth / 2) + 1);
        const spectrum = this._buffer("template_patch_spectrum", 8 * nValues);
        this._encodeHalfSpectra(encoder, "template_patches", this._buffers.get("template"), 1, 0, spectrum, windows);
    }

    /**
     * masknmf's _estimate_patchwise_rigid_shifts of n raw frames, one batch, with their rigid shifts in rigidShifts,
     * into the frames firstOut:firstOut + n of out [frames, patches]: raw holds the raw frames of the batch, or is null
     * and read(start, stop) gives a promise of the raw frames start:stop of the batch. The patches of parts of the
     * batch whose spectra fit one part buffer go to the GPU together, and for more than one part their spectra are
     * computed again for the subpixel rounds, after the integer shifts of all patches of the batch.
     */
    async _estimatePatchShifts(read, raw, n, rigidShifts, out, firstOut) {
        const windows = this._patchWindows;
        const [patchHeight, patchWidth] = windows.lengths;
        const nHalf = Math.floor(patchWidth / 2) + 1;
        const nPatches = windows.nWindows;
        const partFrames = Math.min(n, this._patchFrames);
        const starts = [];
        for (let start = 0; start < n; start += partFrames) {
            starts.push(start);
        }
        // the buffers of the spectra and of the inverse column FFTs of the rigid shifts, which the batch no longer uses
        const spectrum = this._buffer("spectrum", 8 * partFrames * nPatches * patchHeight * nHalf);
        const columns = this._buffer("columns", 8 * partFrames * nPatches * patchHeight * nHalf);
        const peaks = this._buffer("patch_peaks", 16 * n * nPatches);
        const shifts = this._buffer("patch_batch_shifts", 8 * n * nPatches);
        const template = this._buffers.get("template_patch_spectrum");
        const constants = {
            patch_height: patchHeight,
            patch_width: patchWidth,
            n_patches: nPatches,
            max_deviation_rows: this._maxDeviationRigid[0],
            max_deviation_cols: this._maxDeviationRigid[1],
        };
        const config = getKernelConfig();
        const inverse = this._shader("fft_columns", "patch_inverse", { entryPoint: "ifft_columns", fft: true });
        setConstantsAndResources(
            inverse,
            {
                height: patchHeight,
                n_half: nHalf,
                multiply_template: false,
                lines: windows.columnLines,
                wg_size: config.getMotionCorrectionValue("fftColumnsWorkgroup", patchHeight),
            },
            { 0: spectrum, 1: windows.twiddles[0], 3: columns }
        );
        const maxima = this._shader("patch_shifts", null, { entryPoint: "patch_peaks", fft: true });
        setConstantsAndResources(
            maxima,
            { ...constants, wg_size: config.getMotionCorrectionValue("patchPeaksWorkgroup", patchWidth) },
            { 0: columns, 1: windows.twiddles[1], 2: rigidShifts, 3: peaks }
        );
        // the buffer of the raw frames start:stop of the batch, and the first of them in it
        const upload = async (start, stop) =>
            raw !== null ? [raw, start] : [await this._upload(await read(start, stop)), 0];
        for (const start of starts) {
            const stop = Math.min(start + partFrames, n);
            const [frames, first] = await upload(start, stop);
            const nSpectra = (stop - start) * nPatches;
            const encoder = this._newEncoder();
            this._encodeHalfSpectra(encoder, "patches", frames, stop - start, first, spectrum, windows, template);
            inverse.setUniform(4, new Uint32Array([nSpectra, 0, 0, 0]));
            inverse.encode(encoder, Math.ceil(nHalf / windows.columnLines), nSpectra);
            maxima.setUniform(5, new Uint32Array([nSpectra, start * nPatches, 0, 0]));
            maxima.encode(encoder, nSpectra);
            this._submit(encoder);
        }
        const integerShifts = this._shader("patch_shifts", null, { entryPoint: "patch_integer_shifts", fft: true });
        setConstantsAndResources(
            integerShifts,
            { ...constants, wg_size: 256 },
            { 2: rigidShifts, 3: peaks, 4: shifts }
        );
        integerShifts.setUniform(5, new Uint32Array([n * nPatches, 0, 0, 0]));
        let encoder = this._newEncoder();
        integerShifts.encode(encoder, 1);
        for (const start of starts) {
            const stop = Math.min(start + partFrames, n);
            if (starts.length > 1) {
                this._submit(encoder);
                const [frames, first] = await upload(start, stop);
                encoder = this._newEncoder();
                this._encodeHalfSpectra(encoder, "patches", frames, stop - start, first, spectrum, windows, template);
            }
            this._encodeSubpixel(
                encoder,
                "patches",
                spectrum,
                (stop - start) * nPatches,
                start * nPatches,
                shifts,
                out,
                (firstOut + start) * nPatches,
                windows,
                windows.lengths
            );
        }
        this._submit(encoder);
    }

    /**
     * the mean of n raw frames motion corrected with the template, into means[index]; read(start, stop) gives a promise
     * of the raw frames start:stop of the chunk (a typed array). masknmf's register_frames_pwrigid (the shifts of the
     * patches in batches of batchSize frames, apply_pwrigid_shifts of whole frames) and np.mean of the corrected
     * frames, in parts of at most PART_FRAMES frames whose tiles fit one part buffer each, see
     * apply_pwrigid_shifts.wgsl
     */
    async _correctChunkMean(read, n, means, index) {
        const [height, width, , signed] = this._movieFormat;
        const [nPatchRows, nPatchCols] = this._patchGrid;
        const shifts = this._buffer("chunk_patch_shifts", 8 * n * nPatchRows * nPatchCols);
        const rigidShifts = this._buffer("rigid_shifts", 8 * Math.min(n, this._batchSize));
        let raw = null;
        for (let start = 0; start < n; start += this._batchSize) {
            const readBatch = (first, last) => read(start + first, start + last);
            const nBatch = Math.min(this._batchSize, n - start);
            raw = await this._estimateShifts(readBatch, nBatch, rigidShifts, 0);
            await this._estimatePatchShifts(readBatch, raw, nBatch, rigidShifts, shifts, start);
        }
        // the raw frames of the chunk stay in raw if they were one part of one batch
        if (n > this._batchSize) {
            raw = null;
        }
        const tiledWidth = getTiledWidth(width);
        const correctionBytes = Math.min(this._partBytes, MAX_CORRECTION_BYTES);
        const partFrames = Math.max(1, Math.min(PART_FRAMES, Math.floor(correctionBytes / (4 * height * tiledWidth))));
        const tiles = this._buffer("tiles", 4 * partFrames * height * tiledWidth);
        const sums = this._buffer("chunk_sums", 4 * this._nPixels);
        const starts = [];
        for (let start = 0; start < n; start += partFrames) {
            starts.push(start);
        }
        const apply = this._shader("apply_pwrigid_shifts", "chunk");
        const constants = {
            height,
            width,
            n_patch_rows: nPatchRows,
            n_patch_cols: nPatchCols,
            first_row: 0,
            n_rows: height,
            raw_unsigned: !signed,
            n_out_frames: partFrames,
        };
        setConstantsAndResources(apply, constants, {
            1: shifts,
            2: this._pixelCenters[0],
            3: this._pixelCenters[1],
            4: tiles,
        });
        // per part: its frames, its first frame in the shifts, in the tiles and in raw, whose frames are those of the
        // chunk, or those of the part if raw is null
        const parts = starts.map(
            (start) => new Uint32Array([Math.min(partFrames, n - start), start, 0, raw === null ? 0 : start])
        );
        apply.setUniform(5, parts);
        const mean = this._shader("chunk_mean", "pwrigid");
        setConstantsAndResources(
            mean,
            { height, width, n_chunk: n, tile_frames: partFrames, interpolate_to_border: false, wg_size: 256 },
            { 0: tiles, 1: this._placeholder, 2: sums, 3: means }
        );
        mean.setUniform(
            4,
            starts.map(
                (start) =>
                    new Uint32Array([
                        Math.min(partFrames, n - start),
                        start,
                        start + partFrames >= n ? 1 : 0,
                        index * this._nPixels,
                    ])
            )
        );
        const encodePart = (encoder, i, nPart) => {
            apply.encode(encoder, ...dispatchGrid(Math.ceil((nPart * height * width) / 64)), 1, i);
            mean.encode(encoder, ...dispatchGrid(Math.ceil(this._nPixels / 256)), 1, i);
        };
        await this._submitChunkParts(read, n, raw, partFrames, apply, encodePart);
    }
}

/**
 * The shifts of a motion correction (the result of motionCorrect or loadMotionCorrection) applied on the GPU to its raw
 * movie of 8-bit or 16-bit integers (a ScanImageTiff), in reads of the raw frames, each for a band of rows. Rigid
 * shifts: the band in masknmf's window of it (_window_bounds of the RigidRegistrationArray), masknmf's
 * registration[frames, first_row:last_row, :], see apply_rigid_shifts.wgsl; for all rows masknmf's whole frames.
 * Piecewise rigid shifts: the values of whole frames, from the rows of the raw frames that the band samples, see
 * apply_pwrigid_shifts.wgsl. correct stores the values rounded to int16 minus offset (32768 for a uint16 movie) for the
 * compression, correctFrames float32 frames. As MotionCorrection of the Python version.
 */
export class MotionCorrection extends GPUComputation {
    constructor(movie, motionCorrection) {
        super();
        const { nFrames, height, width, dtype } = movie;
        const format = RAW_FORMATS[dtype];
        if (format === undefined) {
            throw new Error(`the raw movie must have 8-bit or 16-bit integers, not ${dtype}`);
        }
        const { shifts, patchGrid } = motionCorrection;
        this._rigid = patchGrid === undefined;
        const shiftsPerFrame = this._rigid ? 2 : 2 * patchGrid[0] * patchGrid[1];
        if (shifts.length !== nFrames * shiftsPerFrame) {
            throw new Error(
                `the motion correction has the shifts of ${shifts.length / shiftsPerFrame} frames, not ${nFrames}`
            );
        }
        this._movie = movie;
        this._shape = [nFrames, height, width];
        this._unsigned = !format[1];
        this._shifts = shifts;
        this._shiftsPerFrame = shiftsPerFrame;
        // the most bytes of a buffer of a chunk; a binding takes all of a buffer
        const device = getDevice();
        this._maxChunkBytes = Math.min(
            MAX_CORRECTION_BYTES,
            device.limits.maxStorageBufferBindingSize,
            device.limits.maxBufferSize
        );
        // the uploads of the raw frames: one chunk at most, which the compression counts in its GPU memory
        this._uploads = new UploadPool(MAX_CORRECTION_BYTES);
        if (this._rigid) {
            // getTwiddles of each length of the transforms
            this._twiddles = new Map();
        } else {
            this._patchGrid = patchGrid;
            // masknmf's normalized pixel centers (subsample_shifts), as torch computes them on the CPU
            this._grid = [createBuffer(getPixelCenters(height)), createBuffer(getPixelCenters(width))];
        }
        // the largest absolute shift of each axis (rows, columns), as float32 values
        const largest = [0, 0];
        for (let i = 0; i < shifts.length; i++) {
            largest[i % 2] = Math.max(largest[i % 2], Math.abs(shifts[i]));
        }
        this._setLargestShifts(largest);
    }

    /** subtracted from the corrected values before they are rounded to int16 */
    get offset() {
        return this._unsigned ? 32768 : 0;
    }

    /** frees the buffers by name, the twiddles, the grids and the buffers of the uploads now */
    destroy() {
        this._uploads.destroy();
        this._twiddles?.forEach((buffer) => buffer.destroy());
        this._twiddles?.clear();
        this._grid?.forEach((buffer) => buffer.destroy());
        super.destroy();
    }

    /**
     * One motion correction read: the corrected rows of all frames of each row group of groups, [firstRow, nRows,
     * parts], into its parts of partWidth columns from the columns partFirstColumns, as int16 values two per u32 in
     * tiles (see TILE_WIDTH and tile_frames.wgsl). The band of the read is the rows of all groups.
     */
    async correct(groups, partFirstColumns, partWidth) {
        const { firstRow, lastRow, encodeTiles } = this._prepareTiles(groups, partFirstColumns, partWidth);
        await this._correctBand(firstRow, lastRow, [0, this._shape[0]], null, encodeTiles);
    }

    /**
     * masknmf's motion corrected whole frames of [start, stop) (all frames by default) into out, float32 in tiles (see
     * TILE_WIDTH) of the stop - start frames
     */
    async correctFrames(out, frames = null) {
        const [nFrames, height] = this._shape;
        await this._correctBand(0, height, frames ?? [0, nFrames], out, null);
    }

    /**
     * The windows of the bands from the largest absolute shift of each axis, [rows, columns]: for rigid shifts
     * masknmf's guard band (the ceil of the largest shift plus sinc_margin, per axis) and the window of all columns
     * (_window_bounds: its length and the column of the window at the first column of the frame); for piecewise rigid
     * shifts the rows of the raw frames that a band samples beyond its rows, the 4 rows of the bicubic interpolation at
     * the largest row shift
     */
    _setLargestShifts(largest) {
        const width = this._shape[2];
        if (this._rigid) {
            this._guard = largest.map((value) => Math.ceil(value) + SINC_MARGIN);
            const length = nextFastLen(width + 2 * this._guard[1]);
            this._columnWindow = [length, Math.floor((length - width) / 2)];
        } else {
            this._margin = Math.ceil(largest[0]) + 2;
        }
    }

    /** the lengths of masknmf's window of a band of nRows rows, [rows, columns], with rigid shifts */
    _getWindowLengths(nRows) {
        return [nextFastLen(nRows + 2 * this._guard[0]), this._columnWindow[0]];
    }

    /**
     * The rows of the row groups of a read of correct, firstRow:lastRow, and encodeTiles(encoder, rows, start, stop),
     * which stores the corrected rows of the frames start:stop, int16 values in the buffer rows (see _prepareBand),
     * into the tiles of the parts of each group
     */
    _prepareTiles(groups, partFirstColumns, partWidth) {
        const [nFrames, , width] = this._shape;
        const firstRow = Math.min(...groups.map(([first]) => first));
        const lastRow = Math.max(...groups.map(([first, nRows]) => first + nRows));
        // the int16 tiles of each part of each group, and their words per frame
        const tiles = [];
        groups.forEach(([groupFirst, groupRows, parts], g) => {
            parts.forEach((part, p) => {
                const shader = this._shader("tile_frames", `${g} ${p}`);
                setConstantsAndResources(
                    shader,
                    {
                        width: partWidth,
                        source_width: width,
                        first_column: partFirstColumns[p],
                        n_rows: groupRows,
                        source_rows: lastRow - firstRow,
                        source_first_row: groupFirst - firstRow,
                        n_frames: nFrames,
                        int16_values: true,
                        int16_rows: true,
                        offset: this.offset,
                    },
                    { 1: part }
                );
                tiles.push([shader, groupRows * Math.ceil(partWidth / 2)]);
            });
        });
        const encodeTiles = (encoder, rows, start, stop) => {
            for (const [shader, words] of tiles) {
                shader.setResource(0, rows);
                shader.setUniform(2, new Uint32Array([stop - start, start, 0, 0]));
                shader.encode(encoder, ...dispatchGrid(Math.ceil(((stop - start) * words) / 256)));
            }
        };
        return { firstRow, lastRow, encodeTiles };
    }

    /**
     * the buffer name for the chunks of a read of nFrames frames, frameBytes per frame: the most bytes of a chunk, or
     * fewer bytes for fewer frames, so that the chunks of later reads fit in it too. A new buffer has these bytes
     * exactly, since a binding takes all of a buffer.
     */
    _chunkBuffer(name, frameBytes, chunkFrames, nFrames) {
        const nBytes = Math.max(chunkFrames * frameBytes, Math.min(this._maxChunkBytes, nFrames * frameBytes));
        if (!this._buffers.has(name) || this._buffers.get(name).size < nBytes) {
            this._buffers.set(name, createEmptyBuffer(nBytes));
        }
        return this._buffers.get(name);
    }

    /** getTwiddles(length) on the GPU */
    _getTwiddles(length) {
        if (!this._twiddles.has(length)) {
            this._twiddles.set(length, createBuffer(getTwiddles(length)));
        }
        return this._twiddles.get(length);
    }

    /**
     * A read of the raw frames [start, stop) of frames for the band firstRow:lastRow, see _prepareBand: read with
     * readRowsPerFrame, uploaded and corrected in chunks, submitted without waiting for the GPU, the reads of the next
     * chunks while the GPU corrects one.
     */
    async _correctBand(firstRow, lastRow, frames, out, encodeOutput) {
        const [frameStart, frameStop] = frames;
        const band = this._prepareBand(firstRow, lastRow, frames, out, encodeOutput);
        const [rawFirst, rawLast] = band.rawRows;
        const { chunkFrames } = band;
        const raw = this._chunkBuffer(
            "raw",
            2 * (rawLast - rawFirst) * this._shape[2],
            chunkFrames,
            frameStop - frameStart
        );
        // the reads of the next chunks, READS_IN_FLIGHT at most, in the order of the chunks
        const reads = [];
        let nextRead = frameStart;
        const startRead = () => {
            if (nextRead < frameStop) {
                const last = Math.min(nextRead + chunkFrames, frameStop);
                reads.push(this._movie.readRowsPerFrame(nextRead, last, rawFirst, rawLast));
                nextRead = last;
            }
        };
        for (let i = 0; i < READS_IN_FLIGHT; i++) {
            startRead();
        }
        for (let start = frameStart; start < frameStop; start += chunkFrames) {
            const rawFrames = await reads.shift();
            startRead();
            await this._uploads.write(raw, getRawBytes(rawFrames));
            band.correctChunk(raw, 0, start, Math.min(start + chunkFrames, frameStop));
        }
    }

    /**
     * The correction of the band firstRow:lastRow of the frames [frameStart, frameStop) of frames in chunks, with at
     * most MAX_CORRECTION_BYTES and one binding in each buffer: its shaders and buffers. The corrected rows go into out
     * in tiles (see TILE_WIDTH), float32, the frames of frames; or without out into the buffer rows [frames of the
     * chunk, rows of the band, ceil(width / 2)] u32, the values rounded to int16 minus offset two per u32 (int16_rows
     * of apply_rigid_shifts.wgsl), and encodeOutput(encoder, rows, start, stop) stores those of the frames start:stop.
     * Returns { rawRows, chunkFrames, correctChunk }: the rows [first, last) of the raw frames that the band reads, the
     * most frames of a chunk, and correctChunk(raw, rawFrame, start, stop), which corrects the frames start:stop, at
     * most chunkFrames, from the frames rawFrame: of the buffer raw, whose frames hold the rows rawRows, and submits
     * the work without waiting for the GPU.
     */
    _prepareBand(firstRow, lastRow, [frameStart, frameStop], out, encodeOutput) {
        const [, height, width] = this._shape;
        const nRows = lastRow - firstRow;
        const nOut = frameStop - frameStart;
        const tiled = out !== null;
        // the u32 of a row of rows
        const wordsPerRow = Math.ceil(width / 2);
        const constants = {
            height,
            width,
            first_row: firstRow,
            n_rows: nRows,
            raw_unsigned: this._unsigned,
            int16_rows: !tiled,
            offset: this.offset,
        };
        let rawFirst;
        let rawLast;
        let frameBytes;
        let length;
        let columnLength;
        let lines;
        let spectraBytes;
        if (this._rigid) {
            // masknmf's window of the band (_window_bounds)
            [length, columnLength] = this._getWindowLengths(nRows);
            const windowFirstRow = firstRow - Math.floor((length - nRows) / 2);
            rawFirst = Math.max(0, windowFirstRow);
            rawLast = Math.min(height, windowFirstRow + length);
            const colOffset = this._columnWindow[1];
            lines = getFittingConstant(
                "apply_rigid_shifts.wgsl",
                { n_window_rows: length, n_window_cols: columnLength, wg_size: 256 },
                "lines",
                [2, 1]
            );
            // the bytes per frame of the corrected rows, of the spectra with one line and of the ramps
            spectraBytes = lines === 1 ? 8 * Math.max(width * length, nRows * columnLength) : 0;
            frameBytes = Math.max(8 * nRows * width, spectraBytes, 8 * (length + columnLength));
            Object.assign(constants, {
                n_window_rows: length,
                n_window_cols: columnLength,
                window_first_row: windowFirstRow,
                col_offset: colOffset,
                lines,
            });
        } else {
            rawFirst = Math.max(0, firstRow - this._margin);
            rawLast = Math.min(height, lastRow + this._margin);
            frameBytes = 4 * this._shiftsPerFrame;
            Object.assign(constants, { n_patch_rows: this._patchGrid[0], n_patch_cols: this._patchGrid[1] });
        }
        Object.assign(constants, { raw_first_row: rawFirst, raw_rows: rawLast - rawFirst });
        frameBytes = Math.max(frameBytes, 2 * (rawLast - rawFirst) * width, tiled ? 0 : 4 * nRows * wordsPerRow);
        const chunkFrames = Math.max(1, Math.min(nOut, Math.floor(this._maxChunkBytes / frameBytes)));
        constants.n_out_frames = tiled ? nOut : chunkFrames;
        if (!tiled) {
            out = this._chunkBuffer("rows", 4 * nRows * wordsPerRow, chunkFrames, nOut);
        }
        // the shaders and their workgroups for the n frames of a chunk; the first one reads the raw frames
        let dispatches;
        let ramps = null;
        let shifts = null;
        if (this._rigid) {
            ramps = this._buffer("ramps", 8 * chunkFrames * (length + columnLength));
            const rowTwiddles = this._getTwiddles(length);
            const columnTwiddles = this._getTwiddles(columnLength);
            const windowRows = this._chunkBuffer("window_rows", 8 * nRows * width, chunkFrames, nOut);
            // the entry points: invocations, bindings besides raw (0), workgroups per frame; 128 invocations along the
            // columns, the fastest on the Radeon 780M, and the tuned invocations along the rows
            const rowsWgSize = getKernelConfig().getMotionCorrectionValue("shiftRowsWorkgroup", columnLength);
            let entries;
            if (lines === 2) {
                entries = [
                    ["shift_columns", 128, { 1: ramps, 2: rowTwiddles, 3: windowRows }, Math.ceil(width / 2)],
                    [
                        "shift_rows",
                        rowsWgSize,
                        { 1: ramps, 2: columnTwiddles, 3: windowRows, 4: out },
                        Math.ceil(nRows / 2),
                    ],
                ];
            } else {
                const spectra = this._chunkBuffer("spectra", spectraBytes, chunkFrames, nOut);
                entries = [
                    ["shift_columns_forward", 128, { 1: ramps, 2: rowTwiddles, 6: spectra }, Math.ceil(width / 2)],
                    ["shift_columns_inverse", 128, { 2: rowTwiddles, 3: windowRows, 6: spectra }, width],
                    ["shift_rows_forward", rowsWgSize, { 2: columnTwiddles, 3: windowRows, 6: spectra }, nRows],
                    [
                        "shift_rows_inverse",
                        rowsWgSize,
                        { 1: ramps, 2: columnTwiddles, 4: out, 6: spectra },
                        Math.ceil(nRows / 2),
                    ],
                ];
            }
            dispatches = entries.map(([entryPoint, wgSize, resources, nWorkgroups]) => {
                const shader = this._shader("apply_rigid_shifts", "band", { entryPoint, fft: true });
                setConstantsAndResources(shader, { ...constants, wg_size: wgSize }, resources);
                return [shader, (n) => [nWorkgroups, n]];
            });
        } else {
            shifts = this._buffer("patch_shifts", 4 * chunkFrames * this._shiftsPerFrame);
            const shader = this._shader("apply_pwrigid_shifts", "band");
            setConstantsAndResources(shader, constants, { 1: shifts, 2: this._grid[0], 3: this._grid[1], 4: out });
            // one invocation per pixel of tiles or per u32 of rows, 64 per workgroup
            const rowInvocations = tiled ? width : wordsPerRow;
            dispatches = [[shader, (n) => dispatchGrid(Math.ceil((n * nRows * rowInvocations) / 64))]];
        }
        const correctChunk = (raw, rawFrame, start, stop) => {
            const n = stop - start;
            if (this._rigid) {
                writeBuffer(ramps, getPhaseRamps(this._shifts.subarray(2 * start, 2 * stop), [length, columnLength]));
            } else {
                writeBuffer(shifts, this._shifts.subarray(start * this._shiftsPerFrame, stop * this._shiftsPerFrame));
            }
            // frames of the chunk, its first frame in the ramps or shifts, in out and in raw
            const chunk = new Uint32Array([n, 0, tiled ? start - frameStart : 0, rawFrame]);
            const encoder = this._newEncoder();
            dispatches[0][0].setResource(0, raw);
            for (const [shader, getGrid] of dispatches) {
                shader.setUniform(5, chunk);
                shader.encode(encoder, ...getGrid(n));
            }
            if (encodeOutput !== null) {
                encodeOutput(encoder, out, start, stop);
            }
            this._submit(encoder);
        };
        return { rawRows: [rawFirst, rawLast], chunkFrames, correctChunk };
    }
}

/**
 * A MotionCorrection whose shifts motionCorrector, a RigidMotionCorrector or PiecewiseRigidMotionCorrector with its
 * template, estimates in the first motion correction read of correct, which must hold all rows: the read corrects the
 * raw frames of each batch of motionCorrect (its onBatch) in the buffer of the estimation, so that the raw movie is
 * read once for both. masknmf's rigid window depends on the largest shift of all frames: each batch is corrected with
 * the window of the largest shifts so far, and after the last batch the frames whose window has other lengths than
 * the final one are read and corrected again. So the values are those of a MotionCorrection with the shifts of
 * motionCorrect. After the first read, motionCorrection holds the result of motionCorrect, and the GPU buffers of
 * motionCorrector are freed. As MotionCorrectionWithEstimation of the Python version.
 */
export class MotionCorrectionWithEstimation extends MotionCorrection {
    constructor(movie, motionCorrector) {
        const patchGrid =
            motionCorrector instanceof PiecewiseRigidMotionCorrector ? motionCorrector.getPatchGrid(movie) : undefined;
        const shiftsPerFrame = patchGrid === undefined ? 2 : 2 * patchGrid[0] * patchGrid[1];
        // the shifts estimated so far, 0 for the other frames
        super(movie, { shifts: new Float32Array(movie.nFrames * shiftsPerFrame), patchGrid });
        this._motionCorrector = motionCorrector;
        // the result of motionCorrect, after the first read
        this.motionCorrection = null;
    }

    /** the motion correction read of MotionCorrection.correct, the first one with the shift estimation */
    async correct(groups, partFirstColumns, partWidth) {
        if (this.motionCorrection !== null) {
            await super.correct(groups, partFirstColumns, partWidth);
            return;
        }
        const [nFrames, height] = this._shape;
        const { firstRow, lastRow, encodeTiles } = this._prepareTiles(groups, partFirstColumns, partWidth);
        // the largest absolute shift of each axis so far, the band for its window, the lengths of that window and
        // the first frame that the band corrects
        const largest = [0, 0];
        let band = null;
        let bandLengths = [];
        let bandStart = 0;
        const onBatch = async (raw, start, n, shifts) => {
            const values = await pollUntil(shifts);
            this._shifts.set(values, start * this._shiftsPerFrame);
            values.forEach((value, i) => {
                largest[i % 2] = Math.max(largest[i % 2], Math.abs(value));
            });
            this._setLargestShifts(largest);
            const lengths = this._rigid ? this._getWindowLengths(lastRow - firstRow) : [];
            if (band === null || lengths.some((length, i) => length !== bandLengths[i])) {
                band = this._prepareBand(firstRow, lastRow, [0, nFrames], null, encodeTiles);
                bandLengths = lengths;
                bandStart = start;
                if (band.rawRows[0] !== 0 || band.rawRows[1] !== height) {
                    throw new Error("MotionCorrectionWithEstimation needs a first motion correction read of all rows");
                }
            }
            for (let first = start; first < start + n; first += band.chunkFrames) {
                band.correctChunk(raw, first - start, first, Math.min(first + band.chunkFrames, start + n));
            }
        };
        this.motionCorrection = await this._motionCorrector.motionCorrect(this._movie, { onBatch });
        this._motionCorrector.destroy();
        // the frames that a window of other lengths corrected
        if (bandStart > 0) {
            await this._correctBand(firstRow, lastRow, [0, bandStart], null, encodeTiles);
        }
    }
}
