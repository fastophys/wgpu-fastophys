// masknmf's fluctuating_baseline_update on the GPU, as python/w_fastophys/demix/_background.py: the ring model of the
// fluctuating background, the factorized ring term (q0, q1) of the background U q0 q1 that HALS reads, and its
// reassignment to the signals (FluctuatingBaseline). Unlike the Python version, the QR and the eigendecompositions run
// on the GPU (linalg.js) and the products of their results are float32 GEMMs, so that Q and the eigenvectors stay on
// the GPU.

import {
    ComputeShader,
    GPUComputation,
    Gram,
    createBuffer,
    createEmptyBuffer,
    dispatchGrid,
    getDevice,
    readBuffer,
    roundUp,
    setConstantsAndResources,
} from "../core/gpu.js";
import {
    bincount,
    componentLabels,
    countingArgsort,
    getEntryGroups,
    getPointers,
    searchsorted,
    sortedUnique,
} from "../core/arrays.js";
import { BlockJacobiEigh, LINALG_SHADERS, QR } from "../core/linalg.js";
import { getKernelConfig } from "../core/kernel_config.js";

// the WGSL files of FluctuatingBaseline, for preloadShaders; the kernel of the ring model is generated, see ringWgsl
export const BACKGROUND_SHADERS = [
    ...LINALG_SHADERS,
    "a_downsample.wgsl",
    "a_spmm_t.wgsl",
    "cell_spmm_bounds.wgsl",
    "cell_spmm_t_bounds.wgsl",
    "cell_spmm_t_unrolled_bounds.wgsl",
    "col_reduce.wgsl",
    "gather_columns.wgsl",
    "gemm_nt.wgsl",
    "gram.wgsl",
    "gram_loop.wgsl",
    "normal.wgsl",
    "random.wgsl",
    "ring_weights.wgsl",
    "rows_combination.wgsl",
    "transpose.wgsl",
    "x_add_y.wgsl",
];

// np.finfo(np.float32).eps and np.finfo(np.float64).eps
const FLOAT32_EPS = 2 ** -23;
const FLOAT64_EPS = 2 ** -52;

/** [n_taps * 2] (dy, dx) of masknmf's ring kernel, the pixels at distance radius +- 0.5, by dy, then dx */
export function ringTaps(radius) {
    const taps = [];
    for (let dy = -radius; dy <= radius; dy++) {
        for (let dx = -radius; dx <= radius; dx++) {
            // the distance in float32, as masknmf
            const distance = Math.fround(Math.sqrt(dx * dx + dy * dy));
            if (distance >= radius - 0.5 && distance <= radius + 0.5) {
                taps.push(dy, dx);
            }
        }
    }
    return Int32Array.from(taps);
}

/**
 * WGSL of masknmf's ring model with unit weights and support (RingModel.forward) for the taps of ringTaps(radius):
 * wx[j, p] is the sum of x[j] over the ring of pixels around p, zero outside the field of view, for x and wx
 * [n_j, image_stride], a row-major image of height * width pixels at the start of each row.
 *
 * One workgroup per tile of tileWidth columns and tileHeight rows of image j = workgroup z (the kernel config's
 * ringTile), each invocation the pixels of one column. The rows of x that the rings of the tile cross, the tile's
 * columns and radius columns on each side, zero outside the field of view, are staged one at a time through two
 * alternating buffers of workgroup memory, from which each pixel whose ring crosses the row adds its taps, in the order
 * of the taps (by dy, then dx), so that each tile gives the same values. The statements are generated per row and tap,
 * with the taps at constant offsets: in a loop over the taps most of the instructions load the taps and run the loop.
 * A loop over j would keep the masks and addresses of all the rows in registers, the weights of lowrank_ring_update
 * are computed by ring_weights.wgsl. The default tile, 64 x 16, is a single wave of an AMD GPU; on an Apple M4 the
 * time grew with the statements of a tile, and 32 x 2 was 4 times as fast, so the tuner chooses the tile (tuneRing in
 * tuning.js).
 */
export function ringWgsl(radius, [tileWidth, tileHeight]) {
    const taps = ringTaps(radius);
    // the staged columns from x0 - radius: the tile's columns and radius on each side, nLoads per invocation
    const nLoads = Math.ceil((tileWidth + 2 * radius) / tileWidth);
    const span = tileWidth * nLoads;

    const lines = [];
    for (let i = 0; i < nLoads; i++) {
        lines.push(`let xx_${i} = i32(x0 + l) + ${tileWidth * i - radius};`, `let col_ok_${i} = u32(xx_${i}) < width;`);
    }
    for (let m = 0; m < tileHeight; m++) {
        lines.push(`var s_${m} = 0.0;`);
    }
    for (let k = 0; k < tileHeight + 2 * radius; k++) {
        const buffer = (k % 2) * span;
        const block = [
            `let yy = i32(y0) + ${k - radius};`,
            "let base = image + u32(yy) * width;",
            "let row_ok = u32(yy) < height;",
        ];
        for (let i = 0; i < nLoads; i++) {
            block.push(
                `rows[${buffer + tileWidth * i}u + l] = select(0.0, x[base + u32(xx_${i})], row_ok && col_ok_${i});`
            );
        }
        block.push("workgroupBarrier();");
        // pixel row m of the tile crosses the row at dy = k - radius - m
        for (let m = 0; m < tileHeight; m++) {
            for (let t = 0; t < taps.length / 2; t++) {
                if (taps[2 * t] === k - radius - m) {
                    block.push(`s_${m} += rows[${buffer + radius + taps[2 * t + 1]}u + l];`);
                }
            }
        }
        lines.push("{", ...block.map((statement) => `    ${statement}`), "}");
    }
    for (let m = 0; m < tileHeight; m++) {
        lines.push(
            `if (y0 + ${m}u < height && col < width) {`,
            `    wx[image + (y0 + ${m}u) * width + col] = s_${m};`,
            "}"
        );
    }
    const body = lines.map((line) => `    ${line}`).join("\n");
    return `@group(0) @binding(0)
var<storage, read> x: array<f32>;
@group(0) @binding(1)
var<storage, read_write> wx: array<f32>;

override height: u32;
override width: u32;
override image_stride: u32;

// two buffers of one staged row
var<workgroup> rows: array<f32, ${2 * span}>;

@compute @workgroup_size(${tileWidth})
fn ring(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) l: u32) {
    let image = wid.z * image_stride;
    let x0 = wid.x * ${tileWidth}u;
    let y0 = wid.y * ${tileHeight}u;
    let col = x0 + l;
${body}
}
`;
}

/** bin of each pixel of masknmf's spatial downsampling by factor x factor bins, -1 beyond the last full bin */
export function downsampleBins(pixels, [height, width], factor) {
    const w = Math.floor(width / factor);
    const h = Math.floor(height / factor);
    return Int32Array.from(pixels, (pixel) => {
        const binRow = Math.floor(Math.floor(pixel / width) / factor);
        const binCol = Math.floor((pixel % width) / factor);
        return binRow < h && binCol < w ? binRow * w + binCol : -1;
    });
}

/**
 * masknmf's _sparse_transpose_times_laplacian: a^T L [n_signals, n_pixels] for a^T [n_signals, n_pixels] in CSR
 * format ({ indptr, indices, data }, data in float64), with L the graph Laplacian of the 8 neighbors of each pixel at
 * offset rows and columns in the fov: (a^T L)[k, p] is deg_p a[p, k] minus the sum of a[q, k] over the neighbors q of
 * p. Duplicate entries summed, pixels sorted, in CSR format.
 */
export function applyLaplacian({ indptr, indices, data }, [height, width], offset) {
    const nSignals = indptr.length - 1;
    // masknmf's order of the neighbors
    const directions = [
        [0, 1],
        [1, 0],
        [-1, 0],
        [0, -1],
        [-1, -1],
        [-1, 1],
        [1, -1],
        [1, 1],
    ];
    const counts = new Uint32Array(nSignals);
    const outIndices = [];
    const outData = [];
    for (let s = 0; s < nSignals; s++) {
        const [first, end] = [indptr[s], indptr[s + 1]];
        if (first === end) {
            continue;
        }
        // the signal's entries and their neighbors, in a box of the field of view
        let [top, left, bottom, right] = [height, width, 0, 0];
        for (let e = first; e < end; e++) {
            const [row, col] = [Math.floor(indices[e] / width), indices[e] % width];
            [top, left] = [Math.min(top, row), Math.min(left, col)];
            [bottom, right] = [Math.max(bottom, row + 1), Math.max(right, col + 1)];
        }
        [top, left] = [Math.max(0, top - offset), Math.max(0, left - offset)];
        [bottom, right] = [Math.min(height, bottom + offset), Math.min(width, right + offset)];
        const boxWidth = right - left;
        const sums = new Float64Array((bottom - top) * boxWidth);
        const touched = new Uint8Array(sums.length);
        // the duplicates summed in the order of the entries of scipy's COO matrix: by direction, then entry, then the
        // degree terms
        const degree = new Float64Array(end - first);
        for (const [dy, dx] of directions) {
            for (let e = first; e < end; e++) {
                const row = Math.floor(indices[e] / width) + dy * offset;
                const col = (indices[e] % width) + dx * offset;
                if (row >= 0 && row < height && col >= 0 && col < width) {
                    degree[e - first]++;
                    const k = (row - top) * boxWidth + col - left;
                    sums[k] += -data[e];
                    touched[k] = 1;
                }
            }
        }
        for (let e = first; e < end; e++) {
            const k = (Math.floor(indices[e] / width) - top) * boxWidth + (indices[e] % width) - left;
            sums[k] += degree[e - first] * data[e];
            touched[k] = 1;
        }
        // the pixels in order
        for (let k = 0; k < sums.length; k++) {
            if (touched[k]) {
                outIndices.push((top + Math.floor(k / boxWidth)) * width + left + (k % boxWidth));
                outData.push(sums[k]);
                counts[s]++;
            }
        }
    }
    return { indptr: getPointers(counts), indices: Uint32Array.from(outIndices), data: Float64Array.from(outData) };
}

/**
 * np.linalg.lstsq(matrix, rhs, rcond=None)[0] for matrix [n, n] and rhs [n, nRhs], row-major float64: the matrix is
 * split into the groups of signals that its nonzero entries connect, and each group solved by the SVD of its block
 * (ml-matrix), with numpy's cutoff for the whole matrix, eps max(n, n) times its largest singular value. The
 * pseudo-inverse of a block diagonal matrix is block diagonal, so the solution is the same.
 */
export function solveLeastSquaresByGroups(matrix, n, rhs, nRhs) {
    const { Matrix, SingularValueDecomposition } = globalThis.mlMatrix;
    const edgesI = [];
    const edgesJ = [];
    for (let i = 0; i < n; i++) {
        for (let j = 0; j < n; j++) {
            if (i !== j && matrix[i * n + j] !== 0) {
                edgesI.push(i);
                edgesJ.push(j);
            }
        }
    }
    const labels = componentLabels(n, edgesI, edgesJ);
    const groups = new Map();
    labels.forEach((label, i) => {
        if (!groups.has(label)) {
            groups.set(label, []);
        }
        groups.get(label).push(i);
    });
    const decompositions = [...groups.values()].map((members) => {
        const block = Matrix.from1DArray(
            members.length,
            members.length,
            members.flatMap((i) => members.map((j) => matrix[i * n + j]))
        );
        return [members, new SingularValueDecomposition(block, { autoTranspose: true })];
    });
    const largest = Math.max(...decompositions.flatMap(([, svd]) => svd.diagonal));
    const cutoff = FLOAT64_EPS * n * largest;

    // x = V diag(1 / s) U^T b in each group, the singular values up to the cutoff dropped
    const solution = new Float64Array(n * nRhs);
    for (const [members, svd] of decompositions) {
        const m = members.length;
        const u = Float64Array.from(svd.leftSingularVectors.to1DArray());
        const v = Float64Array.from(svd.rightSingularVectors.to1DArray());
        const s = svd.diagonal;
        // [m, nRhs] U^T b, summed over the members in order
        const coefficients = new Float64Array(m * nRhs);
        for (let a = 0; a < m; a++) {
            const b = members[a] * nRhs;
            for (let l = 0; l < m; l++) {
                const weight = u[a * m + l];
                for (let c = 0; c < nRhs; c++) {
                    coefficients[l * nRhs + c] += weight * rhs[b + c];
                }
            }
        }
        for (let l = 0; l < m; l++) {
            for (let c = 0; c < nRhs; c++) {
                coefficients[l * nRhs + c] = s[l] > cutoff ? coefficients[l * nRhs + c] / s[l] : 0;
            }
        }
        for (let a = 0; a < m; a++) {
            const x = members[a] * nRhs;
            for (let l = 0; l < m; l++) {
                const weight = v[a * m + l];
                for (let c = 0; c < nRhs; c++) {
                    solution[x + c] += weight * coefficients[l * nRhs + c];
                }
            }
        }
    }
    return solution;
}

/**
 * masknmf's fluctuating_baseline_update: a randomized SVD of the downsampled residual UV - a c^T (b is 0 in masknmf's
 * demix loop) gives a temporal basis of the background, the residual projected onto it at full resolution gives the
 * spatial part, which the ring model (the sum over a ring of pixels around each pixel, with per-pixel weights) turns
 * into the factorized ring term, projected onto the spatial basis with U's local projector.
 *
 * The downsampled movie of U V is computed once. The QR and the SVDs of masknmf's lowrank_background_svd are computed
 * from Gram matrices and factorizations of (rank + 5) x (rank + 5) matrices on the GPU, only the eigenvalues read back.
 */
export class FluctuatingBaseline extends GPUComputation {
    /**
     * compression: CompressionBuffers. u: U, the entries { rows, cols, values } of the compression result, pixels in
     * row-major order. downsamplingFactor, ringRadius, backgroundSketch: masknmf's parameters of the same names.
     */
    constructor(compression, u, { downsamplingFactor = 20, ringRadius = 10, backgroundSketch = 300 } = {}) {
        super();
        this._compression = compression;
        this._factor = downsamplingFactor;
        this._backgroundSketch = backgroundSketch;

        const [height, width] = compression.fovShape;
        const nBinCols = Math.floor(width / downsamplingFactor);
        this._nBins = Math.floor(height / downsamplingFactor) * nBinCols;
        // rows of the downsampled movie, a multiple of 4 so that they can be the reduction dimension of a GEMM
        this._nBins4 = roundUp(this._nBins, 4);
        this._n4 = compression.nFramesPadded / 4;

        // U downsampled as masknmf's downsample_sparse, CSR over the bins: the sums over the pixels of each bin of
        // U / factor^2, in float64 and in the order of the pixels as scipy's product of the indicator of the bins with
        // U, then in float32. Sums that are exactly 0 are dropped
        const nPixels = height * width;
        const uPtr = getPointers(bincount(u.rows, nPixels));
        const squaredFactor = downsamplingFactor ** 2;
        const sums = new Float64Array(compression.rank);
        const touched = new Uint8Array(compression.rank);
        const indptr = [0];
        const indices = [];
        const data = [];
        for (let bin = 0; bin < this._nBins; bin++) {
            const [binRow, binCol] = [Math.floor(bin / nBinCols), bin % nBinCols];
            const columns = [];
            for (let y = binRow * downsamplingFactor; y < (binRow + 1) * downsamplingFactor; y++) {
                for (let x = binCol * downsamplingFactor; x < (binCol + 1) * downsamplingFactor; x++) {
                    const pixel = y * width + x;
                    for (let e = uPtr[pixel]; e < uPtr[pixel + 1]; e++) {
                        const col = u.cols[e];
                        if (!touched[col]) {
                            touched[col] = 1;
                            columns.push(col);
                        }
                        sums[col] += u.values[e] / squaredFactor;
                    }
                }
            }
            columns.sort((a, b) => a - b);
            for (const col of columns) {
                if (sums[col] !== 0) {
                    indices.push(col);
                    data.push(sums[col]);
                }
                sums[col] = 0;
                touched[col] = 0;
            }
            indptr.push(indices.length);
        }
        for (let bin = this._nBins; bin < this._nBins4; bin++) {
            indptr.push(indices.length);
        }

        // the downsampled movie of U V, [n_bins4, n_frames_padded], U downsampled as rows_combination.wgsl reads it
        this._movieDs = createEmptyBuffer(16 * this._nBins4 * this._n4);
        this._uDs = {
            0: createBuffer(Uint32Array.from(indptr)),
            1: createBuffer(Uint32Array.from(indices)),
            2: createBuffer(Float32Array.from(data)),
        };
        this._zerosDs = createEmptyBuffer(16 * this._nBins4 * this._n4);
        const encoder = this._newEncoder();
        this._encodeDownsampledMovie(encoder);
        this._submit(encoder);

        // the tile columns of each column of U, for col_reduce
        const [, cellCols] = compression.getCellStructure();
        this._colTiles = createBuffer(countingArgsort(cellCols, compression.rank));
        this._colTilePtr = createBuffer(getPointers(bincount(cellCols, compression.rank)));
        this._nTileCols = cellCols.length;

        // the tile of the ring kernel, [columns, rows], see ringWgsl
        this._ringTile = getKernelConfig().ringTile;
        this._ring = new ComputeShader(ringWgsl(ringRadius, this._ringTile), { entryPoint: "ring", label: "ring" });
        this._ones = createBuffer(new Float32Array(nPixels).fill(1));
        this._qr = new QR("ring_model qr");
        this._eighs = new Map();

        // the factorized ring term, reallocated when the padded background rank changes
        this._ringRankPadded = null;
        this._ringTerm = null;
        this._signals = null;
    }

    /** the downsampled movie of U V into _movieDs, U downsampled times V (rows_combination.wgsl) */
    _encodeDownsampledMovie(encoder) {
        const shader = this._shader("rows_combination", "movie_ds");
        setConstantsAndResources(
            shader,
            { n4: this._n4 },
            { ...this._uDs, 3: this._compression.temporalCompressed, 4: this._zerosDs, 5: this._movieDs }
        );
        shader.encode(encoder, Math.ceil(this._n4 / 256), this._nBins4);
    }

    /** the (bin, signal) pairs of the downsampled footprints, recomputed when the support of a changes */
    setSignals(signals) {
        const s = signals.structures;
        const n = signals.nSignals;
        const aSignals = getEntryGroups(s.aPtr);
        const bins = downsampleBins(s.aPixels, this._compression.fovShape, this._factor);
        const entries = [];
        bins.forEach((bin, e) => {
            if (bin >= 0) {
                entries.push(e);
            }
        });
        // the entries in a bin sorted by (bin, signal), stably: by signal, then by bin
        const bySignal = countingArgsort(Uint32Array.from(entries, (e) => aSignals[e]), n);
        const byBin = countingArgsort(Uint32Array.from(bySignal, (k) => bins[entries[k]]), this._nBins4);
        const order = Uint32Array.from(byBin, (j) => entries[bySignal[j]]);
        const keys = Float64Array.from(order, (e) => bins[e] * n + aSignals[e]);
        const pairKeys = sortedUnique(keys);
        this._nPairs = pairKeys.length;
        const entryPtr = new Uint32Array(this._nPairs + 1);
        entryPtr.set(searchsorted(keys, pairKeys));
        entryPtr[this._nPairs] = order.length;
        const pairBins = Uint32Array.from(pairKeys, (key) => (key - (key % n)) / n);
        this._pairBuffers = {
            entryPtr: createBuffer(entryPtr),
            entries: createBuffer(order),
            binPtr: createBuffer(getPointers(bincount(pairBins, this._nBins4))),
            pairSignals: createBuffer(Uint32Array.from(pairKeys, (key) => key % n)),
            pairValues: createEmptyBuffer(4 * this._nPairs),
        };
        this._signals = signals;
    }

    /** the downsampled residual M = ds(U V) - ds(a) c^T and its transpose */
    _encodeMovie(encoder) {
        const signals = this._signals;
        const p = this._pairBuffers;
        let shader = this._shader("a_downsample");
        setConstantsAndResources(
            shader,
            { scale: -1.0 / this._factor ** 2 },
            { 0: p.entryPtr, 1: p.entries, 2: signals.buffers.aValues, 3: p.pairValues }
        );
        shader.setUniform(4, new Uint32Array([this._nPairs, 0, 0, 0]));
        shader.encode(encoder, ...dispatchGrid(Math.max(Math.ceil(this._nPairs / 256), 1)));

        const movie = this._buffer("movie", 16 * this._nBins4 * this._n4);
        shader = this._shader("rows_combination", "residual");
        setConstantsAndResources(
            shader,
            { n4: this._n4 },
            {
                0: p.binPtr,
                1: p.pairSignals,
                2: p.pairValues,
                3: signals.buffers.temporalDemixed,
                4: this._movieDs,
                5: movie,
            }
        );
        shader.encode(encoder, Math.ceil(this._n4 / 256), this._nBins4);

        const movieT = this._buffer("movie_t", 16 * this._nBins4 * this._n4);
        this._encodeTranspose(encoder, "movie", movie, this._nBins4, 4 * this._n4, movieT, this._nBins4);
    }

    /**
     * the random matrix Omega^T [k8, n_frames_padded], standard normal on the GPU from seed, zero beyond k and the
     * frames
     */
    _encodeOmega(encoder, k, k8, seed) {
        const comp = this._compression;
        const omegaT = this._buffer("omega_t", 4 * k8 * comp.nFramesPadded);
        const shader = this._shader("normal", k8, { random: true });
        setConstantsAndResources(
            shader,
            { n_rows: k8, n_cols: comp.nFramesPadded, n_used: k, n_cols_used: comp.nFrames },
            { 0: omegaT }
        );
        shader.setUniform(1, new Uint32Array([seed, 0, 0, 0]));
        shader.encode(encoder, ...dispatchGrid(Math.ceil((k8 * comp.nFramesPadded) / 256)));
        return omegaT;
    }

    /**
     * the eigenvalues, descending, and the eigenvectors as rows, zero beyond k, of the Gram matrix of the first k rows
     * of x [nRows, nCols], on the GPU: returns their buffers, [nRows] and [nRows, nRows]
     */
    _encodeGramEig(encoder, name, x, nRows, nCols, k) {
        return this._encodeEig(encoder, name, this._encodeGram(encoder, name, x, nRows, nCols), nRows, k);
    }

    /** the Gram matrix [nRows, nRows] of x [nRows, nCols] into the buffer that it returns */
    _encodeGram(encoder, name, x, nRows, nCols) {
        const gram = this._buffer(`${name}_gram`, 4 * nRows * nRows);
        let g;
        if (Gram.supports(nRows)) {
            g = this._gram(`${name}_gram`, nRows);
            g.setArguments(x, gram, nRows, nCols);
        } else {
            g = this._gemm(`${name}_gram`);
            g.setArguments(x, x, gram, nRows, nRows, nCols);
        }
        g.encode(encoder);
        return gram;
    }

    /**
     * the eigenvalues, descending, and the eigenvectors as rows, zero beyond k, of the first k rows and columns of the
     * symmetric matrix gram [nRows, nRows] on the GPU: returns their buffers, [nRows] and [nRows, nRows]
     */
    _encodeEig(encoder, name, gram, nRows, k) {
        const values = this._buffer(`${name}_values`, 4 * nRows);
        const vectors = this._buffer(`${name}_vectors`, 4 * nRows * nRows);
        encoder.clearBuffer(vectors);
        if (!this._eighs.has(name)) {
            this._eighs.set(name, new BlockJacobiEigh({ label: `${name} eigh` }));
        }
        const eigh = this._eighs.get(name);
        eigh.setArguments(gram, k, nRows, values, vectors, nRows);
        eigh.encode(encoder);
        return [values, vectors];
    }

    /** out [n, nCols] = diag(scales) x for x [n, nCols], n = scales.length, see rows_combination.wgsl */
    _encodeScaleRows(encoder, x, scales, nCols) {
        const n = scales.length;
        const ptr = Uint32Array.from({ length: n + 1 }, (_, i) => i);
        const out = this._buffer("scaled_rows", 4 * n * nCols);
        const shader = this._shader("rows_combination", "scale_rows");
        setConstantsAndResources(
            shader,
            { n4: nCols / 4 },
            {
                0: createBuffer(ptr),
                1: createBuffer(ptr.subarray(0, n)),
                2: createBuffer(scales),
                3: x,
                // zeros, never written
                4: this._buffer("scale_rows_base", 4 * n * nCols),
                5: out,
            }
        );
        shader.encode(encoder, Math.ceil(nCols / 4 / 256), n);
        return out;
    }

    /**
     * masknmf's lowrank_background_svd with k = rank + oversamples random columns, up to the SVD of the residual
     * projected onto the temporal basis v_bkgd, L = (U V - a c^T) v_bkgd^T: its transpose is left in the buffer
     * "left_t" [k8 = k rounded up to 8, n_pixels], the right singular vectors W of L as the rows of "left_vectors"
     * [k8, k8] and G' with v_bkgd = G' M in "g_prime" [k8, n_bins4].
     *
     * Returns the squared singular values of L, descending, min(k, n_bins) of them
     */
    async _svd(k, seed) {
        const comp = this._compression;
        const signals = this._signals;
        const nfp = comp.nFramesPadded;
        const k8 = roundUp(k, 8);
        // the columns of numpy's reduced QR of Y [n_bins, k]
        const kUsed = Math.min(k, this._nBins);
        const movie = this._buffers.get("movie");
        const movieT = this._buffers.get("movie_t");

        // Y^T = Omega^T M^T, and the Q of its QR in place, Q^T [k8, n_bins4]: numpy's Q up to the signs of its columns,
        // which the products below cancel
        let encoder = this._newEncoder();
        const omegaT = this._encodeOmega(encoder, k, k8, seed);
        const qT = this._buffer("q_t", 4 * k8 * this._nBins4);
        let g = this._gemm("y_t");
        g.setArguments(omegaT, movie, qT, k8, this._nBins4, nfp);
        g.encode(encoder);
        this._qr.setArguments(qT, k, this._nBins, this._nBins4);
        this._qr.encode(encoder);

        // the right term Q^T M and the eigendecomposition of its Gram matrix: v_bkgd = S^-1 W^T Q^T M = G' M
        const right = this._buffer("right", 4 * k8 * nfp);
        g = this._gemm("right");
        g.setArguments(qT, movieT, right, k8, nfp, this._nBins4);
        g.encode(encoder);
        const [rightValues, rightVectors] = this._encodeGramEig(encoder, "right", right, k8, nfp, kUsed);
        this._submit(encoder);
        const eigenvalues = await readBuffer(rightValues, Float32Array, kUsed);

        // G' = S^-1 W^T Q^T, directions that a float32 Gram matrix cannot resolve dropped
        const invS = new Float32Array(k8);
        for (let i = 0; i < kUsed; i++) {
            if (eigenvalues[i] > eigenvalues[0] * FLOAT32_EPS) {
                invS[i] = 1 / Math.sqrt(eigenvalues[i]);
            }
        }
        encoder = this._newEncoder();
        const scaled = this._encodeScaleRows(encoder, rightVectors, invS, k8);
        const q = this._buffer("q", 4 * this._nBins4 * k8);
        this._encodeTranspose(encoder, "q", qT, k8, this._nBins4, q, k8);
        const gPrime = this._buffer("g_prime", 4 * k8 * this._nBins4);
        g = this._gemm("g_prime");
        g.setArguments(scaled, q, gPrime, k8, this._nBins4, k8);
        g.encode(encoder);

        // v_bkgd, phi = V v_bkgd^T, psi = c v_bkgd^T, L^T = (U phi - a psi)^T and the eigendecomposition of its Gram
        // matrix
        const vBkgd = this._buffer("v_bkgd", 4 * k8 * nfp);
        g = this._gemm("v_bkgd");
        g.setArguments(gPrime, movieT, vBkgd, k8, nfp, this._nBins4);
        g.encode(encoder);
        const phi = this._buffer("phi", 4 * comp.rank * k8);
        g = this._gemm("phi");
        g.setArguments(comp.temporalCompressed, vBkgd, phi, comp.rank, k8, nfp);
        g.encode(encoder);
        const psi = this._buffer("psi", 4 * signals.nSignals * k8);
        g = this._gemm("psi");
        g.setArguments(signals.buffers.temporalDemixed, vBkgd, psi, signals.nSignals, k8, nfp);
        g.encode(encoder);
        const leftT = this._buffer("left_t", 4 * k8 * comp.nPixelsPadded);
        this._encodeCellSpmm(encoder, phi, psi, leftT, k8, true);
        const [leftValues] = this._encodeGramEig(encoder, "left", leftT, k8, comp.nPixelsPadded, kUsed);
        this._submit(encoder);
        return Float64Array.from(await readBuffer(leftValues, Float32Array, kUsed));
    }

    /**
     * out [nJ, n_pixels_padded] = (U phi - a psi)^T, the a term only if withSignals, the values past the pixels left as
     * they are
     */
    _encodeCellSpmm(encoder, phi, psi, out, nJ, withSignals) {
        const comp = this._compression;
        const tiles = comp.spatialCompressed;
        const s = this._signals.buffers;
        const shader = this._shader("cell_spmm_bounds", `${nJ}|${withSignals}`);
        setConstantsAndResources(
            shader,
            {
                cell_size: comp.cellSize,
                n_cells_x: comp.nCells[1],
                height: comp.fovShape[0],
                width: comp.fovShape[1],
                n_pixels: comp.nPixelsPadded,
                max_cell_cols: comp.maxCellCols,
                n_j: nJ,
                with_signals: withSignals,
            },
            {
                0: tiles.cellColPtr,
                1: tiles.cellCols,
                2: tiles.tiles,
                3: phi,
                4: s.pixelPtr,
                5: s.pixelEntries,
                6: s.pixelSignals,
                7: s.aValues,
                8: psi,
                9: out,
            }
        );
        shader.encode(encoder, nJ / 8, comp.nCells[1], comp.nCells[0]);
    }

    /**
     * out [rank, outStride] = T^T (scale * x^T) in columns :nOut, 0 in the others, x is [nJ, n_pixels_padded], scale
     * [n_pixels] and T U or its local projector, whose cell tiles are tiles
     */
    _encodeProjection(encoder, tiles, x, scale, nJ, nOut, outStride, out, name) {
        const comp = this._compression;
        const partial = this._buffer(`${name}_partial`, 4 * this._nTileCols * nJ);
        let shader = this._shader("cell_spmm_t_bounds", nJ);
        const [height, width] = comp.fovShape;
        const nPixels = comp.nPixelsPadded;
        setConstantsAndResources(
            shader,
            { cell_size: comp.cellSize, n_cells_x: comp.nCells[1], height, width, n_pixels: nPixels, n_j: nJ },
            { 0: tiles.cellColPtr, 1: tiles.tiles, 2: x, 3: scale, 4: partial }
        );
        shader.encode(encoder, Math.ceil(nJ / 64), comp.nCells[1], comp.nCells[0]);
        shader = this._shader("col_reduce", `${nJ}|${nOut}|${outStride}`);
        setConstantsAndResources(
            shader,
            { rank: comp.rank, n_j: nJ, n_out: nOut, out_stride: outStride },
            { 0: this._colTilePtr, 1: this._colTiles, 2: partial, 3: out }
        );
        shader.encode(encoder, ...dispatchGrid(Math.ceil((comp.rank * outStride) / 256)));
    }

    /**
     * masknmf's fluctuating_baseline_update for the signals of setSignals, sets their factorized ring term (see
     * SignalBuffers.setRingTermBuffers): a HALS that uses them needs HALS.setSignals when their ringRankPadded
     * changed. The buffers are reused while it does not change. backgroundRank null estimates it first from
     * backgroundSketch + 5 columns, as masknmf does at the start and after each support update. The random matrices
     * are drawn on the GPU from seed. Returns the background rank.
     */
    async update(backgroundRank, seed = 0) {
        let encoder = this._newEncoder();
        this._encodeMovie(encoder);
        this._submit(encoder);
        const r = await this._updateRingLeft(backgroundRank, seed);
        encoder = this._newEncoder();
        this._encodeRingRight(encoder);
        this._submit(encoder);
        this._signals.setRingTermBuffers(...this._ringTerm, r);
        return r;
    }

    /**
     * masknmf's lowrank_background_svd and its ring model up to q0 for update: the background rank, estimated first if
     * null, q0 in the buffers of the ring term, which are reallocated when the padded rank changes, and B^T G'
     * [ring_rank_padded, n_bins4] in the buffer "bg", for q1 = (B^T G') M. Returns the background rank.
     */
    async _updateRingLeft(backgroundRank, seed) {
        const comp = this._compression;
        const [height, width] = comp.fovShape;
        // the length of the rows of pixels, 0 past the pixels
        const nPixels = comp.nPixelsPadded;
        const nfp = comp.nFramesPadded;
        if (backgroundRank === null) {
            // np.argmax(np.cumsum(s2) / np.sum(s2) >= 0.99) + 1
            const eigenvalues = await this._svd(this._backgroundSketch + 5, seed);
            const s2 = eigenvalues.slice(0, this._backgroundSketch).map((value) => Math.max(value, 0));
            const total = s2.reduce((sum, value) => sum + value, 0);
            let first = 0;
            let cumulative = 0;
            for (let i = 0; i < s2.length; i++) {
                cumulative += s2[i];
                if (cumulative / total >= 0.99) {
                    first = i;
                    break;
                }
            }
            backgroundRank = first + 1;
            seed += 1;
        }

        const r = backgroundRank;
        await this._svd(r + 5, seed);
        const k8 = roundUp(r + 5, 8);
        const rrp = roundUp(r, 4);
        const r8 = roundUp(r, 8);

        // B = W[:, :r]: u_bkgd s_bkgd = L B and q1 = B^T v_bkgd = (B^T G') M, B^T the first r eigenvectors of L^T L
        const encoder = this._newEncoder();
        const bT = this._buffer("b_t", 4 * r8 * k8);
        encoder.clearBuffer(bT);
        encoder.copyBufferToBuffer(this._buffers.get("left_vectors"), 0, bT, 0, 4 * r * k8);
        const gPrimeT = this._buffer("g_prime_t", 4 * this._nBins4 * k8);
        this._encodeTranspose(encoder, "g_prime", this._buffers.get("g_prime"), k8, this._nBins4, gPrimeT, k8);
        const bg = this._buffer("bg", 4 * rrp * this._nBins4);
        let g = this._gemm("bg");
        g.setArguments(bT, gPrimeT, bg, rrp, this._nBins4, k8);
        g.encode(encoder);

        if (rrp !== this._ringRankPadded) {
            this._ringTerm = [
                createEmptyBuffer(4 * comp.rank * rrp),
                createEmptyBuffer(4 * rrp * nfp),
                createEmptyBuffer(4 * rrp * nfp),
            ];
            this._ringRankPadded = rrp;
        }
        const q0 = this._ringTerm[0];

        // Z = U_proj^T L B, masknmf's projection of u_bkgd * s_bkgd onto the spatial basis
        const p1 = this._buffer("p1", 4 * comp.rank * k8);
        const projector = comp.spatialCompressedLocalProjector;
        this._encodeProjection(encoder, projector, this._buffers.get("left_t"), this._ones, k8, k8, k8, p1, "p1");
        const z = this._buffer("z", 4 * comp.rank * r8);
        g = this._gemm("z");
        g.setArguments(p1, bT, z, comp.rank, r8, k8);
        g.encode(encoder);
        // X^T = (U Z)^T, the ring model and its weights, q0 = U_proj^T (weights * wx)
        const xT = this._buffer("x_t", 4 * r8 * nPixels);
        this._encodeCellSpmm(encoder, z, z, xT, r8, false);
        const wxT = this._buffer("wx_t", 4 * r8 * nPixels);
        const weights = this._buffer("weights", 4 * nPixels);
        setConstantsAndResources(this._ring, { height, width, image_stride: nPixels }, { 0: xT, 1: wxT });
        const [tileWidth, tileHeight] = this._ringTile;
        this._ring.encode(encoder, Math.ceil(width / tileWidth), Math.ceil(height / tileHeight), r8);
        const shader = this._shader("ring_weights", r8);
        setConstantsAndResources(shader, { n_pixels: nPixels, n_j: r8 }, { 0: xT, 1: wxT, 2: weights });
        shader.encode(encoder, ...dispatchGrid(Math.ceil(nPixels / 256)));
        this._encodeProjection(encoder, projector, wxT, weights, r8, r, rrp, q0, "q0");
        this._submit(encoder);
        return r;
    }

    /**
     * q1 = (B^T G') M and its transpose into the buffers of the ring term, B^T G' in the buffer "bg" of
     * _updateRingLeft
     */
    _encodeRingRight(encoder) {
        const nfp = this._compression.nFramesPadded;
        const [, q1, q1T] = this._ringTerm;
        const rrp = this._ringRankPadded;
        const bg = this._buffers.get("bg");
        const movieT = this._buffers.get("movie_t");
        let g = this._gemm("q1");
        g.setArguments(bg, movieT, q1, rrp, nfp, this._nBins4);
        g.encode(encoder);
        g = this._gemm("q1_t");
        g.setArguments(movieT, bg, q1T, nfp, rrp, this._nBins4);
        g.encode(encoder);
    }

    /**
     * masknmf's reassign_background_to_signal for the signals of setSignals and their ring term: the part of the
     * background U q0 q1 that the Laplacian L of applyLaplacian attributes to the signals is moved into c,
     * c += (X q1)^T with X = (a^T L a)^-1 a^T L U q0, clipped at 0 if cNonneg. a^T L and a^T L a are computed in
     * float64 on the CPU, (U q0)^T and a^T L U q0 on the GPU, X in float64 on the CPU by solveLeastSquaresByGroups
     * (masknmf solves in float32), and c on the GPU. Returns X q1 [n_signals, n_frames_padded], masknmf's c_diff
     * transposed.
     */
    async reassignBackgroundToSignal(laplacianOffset, cNonneg = true) {
        const comp = this._compression;
        const b = this._signals.buffers;
        const n = this._signals.nSignals;
        const rrp = this._signals.ringRankPadded;
        const nfp = comp.nFramesPadded;
        const x = await this.getReassignment(laplacianOffset);
        const xBuffer = this._buffer("reassign_x", x.byteLength);
        getDevice().queue.writeBuffer(xBuffer, 0, x);
        const encoder = this._newEncoder();
        const xQ1 = this._buffer("reassign_x_q1", 4 * n * nfp);
        const g = this._gemm("reassign_x_q1");
        g.setArguments(xBuffer, b.ringRightT, xQ1, n, nfp, rrp);
        g.encode(encoder);
        const shader = this._shader("x_add_y", cNonneg);
        setConstantsAndResources(shader, { nonneg: cNonneg }, { 0: b.temporalDemixed, 1: xQ1 });
        shader.setUniform(2, new Uint32Array([n * nfp, 0, 0, 0]));
        shader.encode(encoder, ...dispatchGrid(Math.ceil((n * nfp) / 256)));
        this._submit(encoder);
        return xQ1;
    }

    /**
     * X = (a^T L a)^-1 a^T L U q0 of reassignBackgroundToSignal [n_signals, ring_rank_padded], float32, 0 beyond the
     * ring rank
     */
    async getReassignment(laplacianOffset) {
        const comp = this._compression;
        const signals = this._signals;
        const s = signals.structures;
        const b = signals.buffers;
        const n = signals.nSignals;
        const r = signals.ringRank;
        const rrp = signals.ringRankPadded;
        const r8 = roundUp(r, 8);
        // the length of the rows of pixels
        const nPixels = comp.nPixelsPadded;

        // a^T L and a^T L a, its sums in the order of scipy's product
        const aValues = Float64Array.from(await readBuffer(b.aValues, Float32Array, s.aPixels.length));
        const aT = { indptr: s.aPtr, indices: s.aPixels, data: aValues };
        const atl = applyLaplacian(aT, comp.fovShape, laplacianOffset);
        const atla = new Float64Array(n * n);
        for (let i = 0; i < n; i++) {
            for (let e = atl.indptr[i]; e < atl.indptr[i + 1]; e++) {
                const pixel = atl.indices[e];
                for (let q = s.pixelPtr[pixel]; q < s.pixelPtr[pixel + 1]; q++) {
                    atla[i * n + s.pixelSignals[q]] += atl.data[e] * aValues[s.pixelEntries[q]];
                }
            }
        }

        // a^T L U q0: q0 in r8 columns for cell_spmm, (U q0)^T [r8, n_pixels] in the buffer of X^T of update
        const encoder = this._newEncoder();
        const q0Padded = this._buffer("reassign_q0", 4 * comp.rank * r8);
        let shader = this._shader("gather_columns", "reassign_q0");
        setConstantsAndResources(
            shader,
            { n_rows: comp.rank, x_stride: rrp, n_columns: r, n_out_cols: r8 },
            { 0: b.ringLeft, 1: createBuffer(Uint32Array.from({ length: r }, (_, i) => i)), 2: q0Padded }
        );
        shader.encode(encoder, Math.ceil(r8 / 256), ...dispatchGrid(comp.rank));
        const uQ0T = this._buffer("x_t", 4 * r8 * nPixels);
        this._encodeCellSpmm(encoder, q0Padded, q0Padded, uQ0T, r8, false);
        const atlUQ0 = this._buffer("reassign_atl_u_q0", 4 * n * r8);
        shader = this._shader("a_spmm_t", "reassign");
        setConstantsAndResources(
            shader,
            { n_pixels: nPixels, n_j: r8 },
            {
                0: createBuffer(atl.indptr),
                1: createBuffer(atl.indices),
                2: createBuffer(Float32Array.from(atl.data)),
                3: uQ0T,
                4: atlUQ0,
            }
        );
        shader.setUniform(5, new Uint32Array([n, 0, 0, 0]));
        shader.encode(encoder, Math.ceil(r8 / 256), n);
        this._submit(encoder);

        // X, in the columns of q0
        const atlUQ0Values = await readBuffer(atlUQ0, Float32Array, n * r8);
        const rhs = new Float64Array(n * r);
        for (let i = 0; i < n; i++) {
            for (let j = 0; j < r; j++) {
                rhs[i * r + j] = atlUQ0Values[i * r8 + j];
            }
        }
        const solution = solveLeastSquaresByGroups(atla, n, rhs, r);
        const x = new Float32Array(n * rrp);
        for (let i = 0; i < n; i++) {
            for (let j = 0; j < r; j++) {
                x[i * rrp + j] = solution[i * r + j];
            }
        }
        return x;
    }

    /**
     * masknmf's apply_reassignment_background_term after reassignBackgroundToSignal, whose X q1 [n_signals,
     * n_frames_padded] is xQ1: the part of the background that it moved into c leaves the ring term,
     * q0 -= P^T a (X q1) q1^T with P U's local projector. On the GPU, P^T (a C) with C = (X q1) q1^T, where masknmf
     * computes (P^T a) C.
     */
    applyReassignmentBackgroundTerm(xQ1) {
        const signals = this._signals;
        const n = signals.nSignals;
        const rrp = signals.ringRankPadded;
        const encoder = this._newEncoder();
        const c = this._buffer("reassign_c", 4 * n * rrp);
        const g = this._gemm("reassign_c");
        g.setArguments(xQ1, signals.buffers.ringRight, c, n, rrp, this._compression.nFramesPadded);
        g.encode(encoder);
        this._encodeReassignedQ0(encoder, c);
        this._submit(encoder);
    }

    /** q0 -= P^T (a C) of applyReassignmentBackgroundTerm, C [n_signals, ring_rank_padded] in c */
    _encodeReassignedQ0(encoder, c) {
        const comp = this._compression;
        const signals = this._signals;
        const b = signals.buffers;
        const n = signals.nSignals;
        const r = signals.ringRank;
        const rrp = signals.ringRankPadded;
        const r8 = roundUp(r, 8);
        // the length of the rows of pixels
        const nPixels = comp.nPixelsPadded;

        // C in r8 columns for cell_spmm
        const cPadded = this._buffer("reassign_c_padded", 4 * n * r8);
        let shader = this._shader("gather_columns", "reassign_c");
        setConstantsAndResources(
            shader,
            { n_rows: n, x_stride: rrp, n_columns: r, n_out_cols: r8 },
            { 0: c, 1: createBuffer(Uint32Array.from({ length: r }, (_, i) => i)), 2: cPadded }
        );
        shader.encode(encoder, Math.ceil(r8 / 256), ...dispatchGrid(n));
        // (0 - a C)^T [r8, n_pixels] in the buffer of X^T of update, then q0 += P^T (0 - a C)
        const zeros = this._buffer("reassign_zeros", 4 * comp.rank * r8);
        encoder.clearBuffer(zeros);
        const aCT = this._buffer("x_t", 4 * r8 * nPixels);
        this._encodeCellSpmm(encoder, zeros, cPadded, aCT, r8, true);
        const q0Change = this._buffer("reassign_q0_change", 4 * comp.rank * rrp);
        const projector = comp.spatialCompressedLocalProjector;
        this._encodeProjection(encoder, projector, aCT, this._ones, r8, r, rrp, q0Change, "reassign_q0_change");
        shader = this._shader("x_add_y", "reassign_q0");
        setConstantsAndResources(shader, { nonneg: false }, { 0: b.ringLeft, 1: q0Change });
        shader.setUniform(2, new Uint32Array([comp.rank * rrp, 0, 0, 0]));
        shader.encode(encoder, ...dispatchGrid(Math.ceil((comp.rank * rrp) / 256)));
    }
}
