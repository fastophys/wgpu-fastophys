// Farnebäck's dense optical flow on the GPU, OpenCV's calcOpticalFlowFarneback with the arguments of the residual
// optical flow of the metrics of the motion correction (the NoRMCorre paper), from a template to groups of images, as
// python/w_fastophys/motion_correct/_flow.py: see FarnebackFlow

import {
    GPUComputation,
    createBuffer,
    createEmptyBuffer,
    dispatchGrid,
    readBuffer,
    roundUp,
    setConstantsAndResources,
} from "../core/gpu.js";
import { pairwiseSum, roundHalfEven } from "../core/arrays.js";

// the arguments of calcOpticalFlowFarneback of the residual optical flow: pyr_scale, levels, winsize, iterations,
// poly_n and poly_sigma, with flags 0; winsize and poly_n are constants of farneback.wgsl
const PYR_SCALE = 0.5;
const LEVELS = 3;
const WINSIZE = 100;
const ITERATIONS = 15;
const POLY_N = 5;
const POLY_SIGMA = 1.2 / 5;
// OpenCV's smallest side of a level of the pyramid
const MIN_SIZE = 32;
// OpenCV's kernels of getGaussianKernel for odd sizes up to 7 and sigma <= 0
const FIXED_GAUSSIAN_KERNELS = {
    1: [1.0],
    3: [0.25, 0.5, 0.25],
    5: [0.0625, 0.25, 0.375, 0.25, 0.0625],
    7: [0.03125, 0.109375, 0.21875, 0.28125, 0.21875, 0.109375, 0.03125],
};
// box_rows_solve of farneback.wgsl: the windows of an invocation, the invocations of a workgroup and the floats of its
// workgroup memory
const RUN = 16;
const ROWS_WORKGROUP = 256;
const LINES_SIZE = 4096;
// the floats per pixel of the buffers of encode for each image: the row blurs, the level images, the 5 planes of the
// coefficients, of the matrices and of the column sums, and the 2 planes of each of the two flows
export const IMAGE_FLOATS = 21;
// np.finfo(np.float32).eps
const FLOAT32_EPSILON = 2 ** -23;

/**
 * the [height, width] of each level of OpenCV's pyramid of an image of height x width pixels, level 0 the image: the
 * levels whose sides stay at least MIN_SIZE, with cvRound's halves to even
 */
export function getLevelSizes(height, width) {
    const sizes = [[height, width]];
    let scale = 1.0;
    for (let i = 0; i < LEVELS; i++) {
        scale *= PYR_SCALE;
        if (width * scale < MIN_SIZE || height * scale < MIN_SIZE) {
            break;
        }
        sizes.push([roundHalfEven(height * scale), roundHalfEven(width * scale)]);
    }
    return sizes;
}

/** OpenCV's getGaussianKernel(n, sigma, CV_32F) */
export function getGaussianKernel(n, sigma) {
    let taps;
    if (n % 2 === 1 && n <= 7 && sigma <= 0) {
        taps = Float32Array.from(FIXED_GAUSSIAN_KERNELS[n]);
    } else {
        const s = sigma > 0 ? sigma : ((n - 1) * 0.5 - 1) * 0.3 + 0.8;
        const scale = -0.5 / (s * s);
        taps = Float32Array.from({ length: n }, (_, i) => Math.exp(scale * (i - (n - 1) * 0.5) * (i - (n - 1) * 0.5)));
    }
    // the float64 sum of the float32 taps in their order, as OpenCV's
    let total = 0;
    for (const tap of taps) {
        total += tap;
    }
    return taps.map((tap) => tap * (1 / total));
}

/** the taps from the center of OpenCV's Gaussian blur of the image at full resolution for level k of the pyramid */
export function getLevelBlur(k) {
    const scale = PYR_SCALE ** k;
    const sigma = (1 / scale - 1) * 0.5;
    const n = Math.max(roundHalfEven(sigma * 5) | 1, 3);
    return getGaussianKernel(n, sigma).slice(Math.floor(n / 2));
}

/**
 * OpenCV's resize with INTER_LINEAR from source to target samples on one axis: for each target sample the first source
 * sample and the float32 weight of the next one [target * 2], clamped at the edges
 */
export function getLinearSamples(source, target) {
    const scale = 1 / (target / source);
    const samples = new Float32Array(2 * target);
    for (let i = 0; i < target; i++) {
        const position = Math.fround((i + 0.5) * scale - 0.5);
        const first = Math.floor(position);
        const beyond = first < 0 || first >= source - 1;
        samples[2 * i] = Math.min(Math.max(first, 0), source - 1);
        samples[2 * i + 1] = beyond ? 0 : position - first;
    }
    return samples;
}

/** the inverse of a square matrix, an array of Float64Array rows, by Gauss-Jordan elimination with partial pivoting */
function invert(matrix) {
    const n = matrix.length;
    const a = matrix.map((row, i) => Float64Array.from([...row, ...Array.from({ length: n }, (_, j) => +(i === j))]));
    for (let column = 0; column < n; column++) {
        let pivot = column;
        for (let row = column + 1; row < n; row++) {
            if (Math.abs(a[row][column]) > Math.abs(a[pivot][column])) {
                pivot = row;
            }
        }
        [a[column], a[pivot]] = [a[pivot], a[column]];
        const scale = a[column][column];
        for (let j = 0; j < 2 * n; j++) {
            a[column][j] /= scale;
        }
        for (let row = 0; row < n; row++) {
            if (row !== column && a[row][column] !== 0) {
                const factor = a[row][column];
                for (let j = 0; j < 2 * n; j++) {
                    a[row][j] -= factor * a[column][j];
                }
            }
        }
    }
    return a.map((row) => row.slice(n));
}

/**
 * OpenCV's FarnebackPrepareGaussian(POLY_N, POLY_SIGMA): [weights, inverse], weights its g, xg and xxg from the center,
 * POLY_N + 1 each, float32, and inverse ig11, ig03, ig33 and ig55 of the inverse of its matrix G
 */
export function getExpansionConstants() {
    const n = POLY_N;
    const sigma = POLY_SIGMA >= FLOAT32_EPSILON ? POLY_SIGMA : n * 0.3;
    const gaussian = Float32Array.from({ length: 2 * n + 1 }, (_, i) =>
        Math.exp(-((i - n) * (i - n)) / (2 * sigma * sigma))
    );
    let total = 0;
    for (const value of gaussian) {
        total += value;
    }
    const g = gaussian.map((value) => value * (1 / total));
    const positions = Float32Array.from({ length: 2 * n + 1 }, (_, i) => i - n);
    const xg = g.map((value, i) => positions[i] * value);
    const xxg = g.map((value, i) => Math.fround(positions[i] * positions[i]) * value);
    // OpenCV's float32 products, summed in float64 in its order
    const matrix = Array.from({ length: 6 }, () => new Float64Array(6));
    for (let i = 0; i < 2 * n + 1; i++) {
        for (let j = 0; j < 2 * n + 1; j++) {
            const product = Math.fround(g[i] * g[j]);
            const [x, y] = [positions[j], positions[i]];
            const xx = Math.fround(Math.fround(product * x) * x);
            matrix[0][0] += product;
            matrix[1][1] += xx;
            matrix[3][3] += Math.fround(Math.fround(xx * x) * x);
            matrix[5][5] += Math.fround(Math.fround(xx * y) * y);
        }
    }
    matrix[2][2] = matrix[0][3] = matrix[0][4] = matrix[3][0] = matrix[4][0] = matrix[1][1];
    matrix[4][4] = matrix[3][3];
    matrix[3][4] = matrix[4][3] = matrix[5][5];
    const inverse = invert(matrix);
    const weights = new Float32Array(3 * (n + 1));
    [g, xg, xxg].forEach((values, i) => weights.set(values.subarray(n), i * (n + 1)));
    return [weights, [inverse[1][1], inverse[0][3], inverse[3][3], inverse[5][5]]];
}

/** box_rows_solve: the words of a line of tileCols columns and their windows in workgroup memory */
export function getLineStride(tileCols) {
    const length = tileCols + WINSIZE;
    return length + Math.floor(length / RUN) + 1;
}

/**
 * box_rows_solve: [the columns of a tile, a multiple of RUN, the rows of a workgroup], whose lines of the 5 planes fit
 * LINES_SIZE floats of workgroup memory, with at most one run per invocation
 */
export function getRowTiles(height, width) {
    let tileCols = roundUp(width, RUN);
    while (5 * getLineStride(tileCols) > LINES_SIZE || (5 * tileCols) / RUN > ROWS_WORKGROUP) {
        tileCols -= RUN;
    }
    const lineWords = 5 * getLineStride(tileCols);
    const groupRows = Math.max(
        1,
        Math.min(Math.floor(LINES_SIZE / lineWords), Math.floor(ROWS_WORKGROUP / ((5 * tileCols) / RUN)), height)
    );
    return [tileCols, groupRows];
}

/**
 * Farnebäck's dense optical flow on the GPU, in float32: OpenCV's calcOpticalFlowFarneback(template, image, None, 0.5,
 * 3, 100, 15, 5, 0.24, 0) from a template to each image of groups of at most nImages images, the arguments of the
 * residual optical flow, see farneback.wgsl. The level images and the polynomial expansions of the template
 * are computed once, in create. OpenCV computes the expansion and the window sums in float64; here the expansion of an
 * image is that of its difference to the template plus that of the template, and the window sums do not subtract. As
 * FarnebackFlow of the Python version. template: the template, a Float32Array [rows * cols] of shape [rows, cols], the
 * first image of each flow.
 */
export class FarnebackFlow extends GPUComputation {
    /** a FarnebackFlow with the levels and the expansions of the template */
    static async create(template, shape, nImages) {
        const flow = new FarnebackFlow(template, shape, nImages);
        await flow._computeTemplateLevels();
        return flow;
    }

    constructor(template, shape, nImages) {
        super();
        this._template = template;
        this._shape = shape;
        this._nImages = nImages;
        this._sizes = getLevelSizes(...shape);
        const [weights, inverseConstants] = getExpansionConstants();
        this._inverseConstants = inverseConstants;
        this._placeholder = createBuffer(new Float32Array(4));
        this._buffers.set("expansion weights", createBuffer(weights));
        const [rows, cols] = shape;
        const concatenate = (a, b) => {
            const values = new Float32Array(a.length + b.length);
            values.set(a);
            values.set(b, a.length);
            return values;
        };
        // the radius of the Gaussian of each level
        this._radii = [];
        this._sizes.forEach(([height, width], k) => {
            const taps = getLevelBlur(k);
            this._radii.push(taps.length - 1);
            this._buffers.set(`blur ${k}`, createBuffer(taps));
            const samples = concatenate(getLinearSamples(cols, width), getLinearSamples(rows, height));
            this._buffers.set(`resize ${k}`, createBuffer(samples));
            if (k + 1 < this._sizes.length) {
                const [coarseHeight, coarseWidth] = this._sizes[k + 1];
                const upsample = concatenate(
                    getLinearSamples(coarseWidth, width),
                    getLinearSamples(coarseHeight, height)
                );
                this._buffers.set(`upsample ${k}`, createBuffer(upsample));
            }
        });
    }

    get levelSizes() {
        return this._sizes;
    }

    /**
     * the flows from the template to the n images [n, rows, cols] of images from image firstImage on, at most
     * nImages; returns the buffer of the flows [n, 2, rows, cols], the x and then the y displacement. The uniforms are
     * written at once: the dispatches of one submission must have the same n and firstImage. The buffers hold nImages
     * images, so that the groups of other sizes reuse them.
     */
    encode(encoder, images, n, firstImage = 0) {
        if (n > this._nImages) {
            throw new Error(`a group has at most ${this._nImages} images, not ${n}`);
        }
        const [rows, cols] = this._shape;
        const imageBytes = 4 * rows * cols * this._nImages;
        const rowBlurs = this._buffer("row blurs", imageBytes);
        const levels = this._buffer("level images", imageBytes);
        const coefficients = this._buffer("coefficients", 5 * imageBytes);
        const matrices = this._buffer("matrices", 5 * imageBytes);
        const columnSums = this._buffer("column sums", 5 * imageBytes);
        const flows = [0, 1].map((i) => this._buffer(`flows ${i}`, 2 * imageBytes));
        const params = new Uint32Array([n, 0, 0, 0]);
        for (let k = this._sizes.length - 1; k >= 0; k--) {
            const [height, width] = this._sizes[k];
            this._encodeLevel(encoder, k, k, images, rowBlurs, levels, n, true, firstImage);
            this._encodeExpansion(encoder, k, k, levels, coefficients, n, true);
            const constants = { height, width };
            const update = this._shader("farneback", k, { entryPoint: "update_matrices" });
            const coarsest = k === this._sizes.length - 1;
            const [coarseHeight, coarseWidth] = coarsest ? [height, width] : this._sizes[k + 1];
            setConstantsAndResources(
                update,
                { ...constants, source_height: coarseHeight, source_width: coarseWidth, coarsest },
                {
                    4: this._buffers.get(coarsest ? `resize ${k}` : `upsample ${k}`),
                    5: this._buffers.get(`template coefficients ${k}`),
                    6: coefficients,
                    7: matrices,
                    9: flows[(k + 1) % 2],
                }
            );
            update.setUniform(10, params);
            update.encode(encoder, ...dispatchGrid(Math.ceil((n * height * width) / 256)));
            const columns = this._shader("farneback", k, { entryPoint: "box_columns" });
            setConstantsAndResources(columns, constants, { 7: matrices, 8: columnSums });
            columns.setUniform(10, params);
            // one workgroup per 64 columns of a run of 16 rows of a plane of an image
            const nColumns = n * 5 * Math.ceil(width / 64) * Math.ceil(height / RUN);
            const [tileCols, groupRows] = getRowTiles(height, width);
            const solve = this._shader("farneback", k, { entryPoint: "box_rows_solve" });
            setConstantsAndResources(
                solve,
                { ...constants, tile_cols: tileCols, group_rows: groupRows, rows_workgroup: ROWS_WORKGROUP },
                {
                    5: this._buffers.get(`template coefficients ${k}`),
                    6: coefficients,
                    7: matrices,
                    8: columnSums,
                    9: flows[k % 2],
                }
            );
            // one row per dispatch: 1 in the last iteration
            solve.setUniform(10, [new Uint32Array([n, 0, 0, 0]), new Uint32Array([n, 1, 0, 0])]);
            const nSolve = n * Math.ceil(height / groupRows) * Math.ceil(width / tileCols);
            for (let i = 0; i < ITERATIONS; i++) {
                columns.encode(encoder, ...dispatchGrid(nColumns));
                solve.encode(encoder, ...dispatchGrid(nSolve), 1, i === ITERATIONS - 1 ? 1 : 0);
            }
        }
        return flows[0];
    }

    /**
     * the level images of level k of the n images [n, rows, cols] of images from image firstImage on into out, minus
     * the template's if relative
     */
    _encodeLevel(encoder, key, k, images, rowBlurs, out, n, relative, firstImage = 0) {
        const [height, width] = this._sizes[k];
        const [rows, cols] = this._shape;
        const blur = this._buffers.get(`blur ${k}`);
        const constants = { height, width, source_height: rows, source_width: cols, radius: this._radii[k] };
        const rowShader = this._shader("farneback", key, { entryPoint: "blur_rows" });
        setConstantsAndResources(rowShader, constants, { 0: images, 1: rowBlurs, 3: blur });
        rowShader.setUniform(10, new Uint32Array([n, 0, firstImage, 0]));
        rowShader.encode(encoder, ...dispatchGrid(Math.ceil((n * rows * cols) / 256)));
        const shader = this._shader("farneback", key, { entryPoint: "resize_level" });
        const template = relative ? this._buffers.get(`template level ${k}`) : this._placeholder;
        setConstantsAndResources(
            shader,
            { ...constants, relative },
            { 0: rowBlurs, 1: out, 2: template, 3: blur, 4: this._buffers.get(`resize ${k}`) }
        );
        shader.setUniform(10, new Uint32Array([n, 0, 0, 0]));
        shader.encode(encoder, ...dispatchGrid(Math.ceil((n * height * width) / 256)));
    }

    /** the polynomial expansions of the n level images of level k into out, plus that of the template if relative */
    _encodeExpansion(encoder, key, k, levels, out, n, relative) {
        const [height, width] = this._sizes[k];
        const [ig11, ig03, ig33, ig55] = this._inverseConstants;
        const shader = this._shader("farneback", key, { entryPoint: "polynomial_expansion" });
        const template = relative ? this._buffers.get(`template coefficients ${k}`) : this._placeholder;
        setConstantsAndResources(
            shader,
            { height, width, relative, ig11, ig03, ig33, ig55 },
            { 0: levels, 1: out, 2: template, 3: this._buffers.get("expansion weights") }
        );
        shader.setUniform(10, new Uint32Array([n, 0, 0, 0]));
        shader.encode(encoder, ...dispatchGrid(n * Math.ceil(height / 16) * Math.ceil(width / 16)));
    }

    /**
     * the level images of the template, and their polynomial expansions: those of the level images minus their means,
     * since a constant does not change the coefficients
     */
    async _computeTemplateLevels() {
        const template = createBuffer(this._template);
        const rowBlurs = createEmptyBuffer(4 * this._template.length);
        let encoder = this._newEncoder();
        this._sizes.forEach(([height, width], k) => {
            const level = this._buffer(`template level ${k}`, 4 * height * width);
            this._encodeLevel(encoder, `template ${k}`, k, template, rowBlurs, level, 1, false);
        });
        this._submit(encoder);
        const centered = [];
        encoder = this._newEncoder();
        for (const [k, [height, width]] of this._sizes.entries()) {
            const level = await readBuffer(this._buffers.get(`template level ${k}`), Float32Array, height * width);
            const values = Float64Array.from(level);
            const mean = pairwiseSum(values) / values.length;
            centered.push(createBuffer(Float32Array.from(values, (value) => value - mean)));
            const out = this._buffer(`template coefficients ${k}`, 4 * 5 * height * width);
            this._encodeExpansion(encoder, `template ${k}`, k, centered.at(-1), out, 1, false);
        }
        this._submit(encoder);
        await readBuffer(this._buffers.get(`template coefficients ${this._sizes.length - 1}`), Float32Array, 1);
        for (const buffer of [template, rowBlurs, ...centered]) {
            buffer.destroy();
        }
    }
}
