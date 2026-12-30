// masknmf's fluctuating_baseline_update of an out-of-core compression, the ring model over all frames with V and c read
// in chunks of frames: OutOfCoreFluctuatingBaseline, as python/w_fastophys/out_of_core/_background.py.

import { getEntryGroups, pairwiseSum } from "../core/arrays.js";
import { dispatchGrid, readBuffer, readBuffers, roundUp, setConstantsAndResources, writeBuffer } from "../core/gpu.js";
import { FluctuatingBaseline, downsampleBins } from "../demix/background.js";
import { GpuSums, addToSums } from "./sums.js";

// np.finfo(np.float32).eps
const FLOAT32_EPS = 2 ** -23;
// the most values of the rows of Q^T M and of q1 of a product of writeRingRight on the GPU, 16 MiB of float32
export const RING_CHUNK_VALUES = 2 ** 22;

/** the key of the map of Y of the random matrix of k columns and seed */
function getYKey(k, seed) {
    return `${k},${seed}`;
}

/**
 * The FluctuatingBaseline of OutOfCoreDemixer, on its movie of chunk frames whose V and c each chunk overwrites, over
 * all nFrames frames: readInChunks(encodeChunk, addChunk) writes V and c of the current signals of each chunk into the
 * buffers of the movie and of the signals, encodeChunk(encoder, first, last) encodes the work of the chunk and returns
 * the reads [buffer, length] of its float32 results, and addChunk(values, first, last) adds their values, chunk after
 * chunk (OutOfCoreDemixer._readInChunks). M of a chunk, the downsampled residual, is that of the FluctuatingBaseline
 * for a movie of the chunk's frames.
 *
 * update computes the SVDs of masknmf's lowrank_background_svd in two reads each: Y = M Omega with the random matrices
 * of the FluctuatingBaseline (normal_frames.wgsl), unless a read of the demixer computed it (encodeY, setNextY), then
 * with Q of the QR of Y the Gram matrix of Q^T M, V (Q^T M)^T, c (Q^T M)^T and Q^T M itself, from which phi =
 * V v_bkgd^T and psi = c v_bkgd^T, as v_bkgd = S^-1 W^T Q^T M. Then q0 as the FluctuatingBaseline computes it. q1 =
 * B^T v_bkgd and its sums over all frames come from the sums of the last SVD (writeRingRight), or q1 of each chunk from
 * a read (encodeRingRight). As OutOfCoreFluctuatingBaseline of the Python version, except that the QR of Y and the
 * eigendecomposition of the Gram matrix of Q^T M run on the GPU, as FluctuatingBaseline runs them: their inputs, sums
 * over all frames in float64, go to the GPU in float32.
 */
export class OutOfCoreFluctuatingBaseline extends FluctuatingBaseline {
    /**
     * compression: the CompressionBuffers of the movie of a chunk of frames. u, options: see FluctuatingBaseline.
     * nFrames: the frames of the out-of-core compression. readInChunks: a read of V and c in chunks of frames, see
     * above
     */
    constructor(compression, u, options, nFrames, readInChunks) {
        super(compression, u, options);
        this._allFrames = nFrames;
        this._readInChunks = readInChunks;
        // Y [n_bins4, k rounded up to 8], float64, by getYKey of the next SVDs from a read of the demixer (setNextY) or
        // of the first SVD, and the sums over all frames of the last SVD (writeRingRight)
        this._nextY = new Map();
        this._lastSvd = null;
        // the sums over the chunks of the right term of the SVDs on the GPU: its Gram matrix, V (Q^T M)^T and
        // c (Q^T M)^T, those of the last SVD in their buffers for writeRingRight
        this._rightSums = new GpuSums();
    }

    /** frees the buffers by name and the sums of the right term now, see GPUComputation.destroy */
    destroy() {
        this._rightSums.destroy();
        super.destroy();
    }

    /** M of the chunk of frames in the buffers of V and c, and its transpose */
    _encodeChunkMovie(encoder) {
        this._encodeDownsampledMovie(encoder);
        this._encodeMovie(encoder);
    }

    /**
     * The [columns, seed] of the random matrices of the SVDs of update with backgroundRank and seed, for Y from one
     * read (encodeY): of the first SVD, and when the background rank is estimated also of the second one, then with
     * backgroundSketch + 5 columns, as many as the first: the columns of a random matrix of normal_frames.wgsl do not
     * depend on their number, so its first columns are those of the second SVD
     */
    getYRequests(backgroundRank, seed) {
        const k = this._backgroundSketch + 5;
        if (backgroundRank === null) {
            return [
                [k, seed],
                [k, seed + 1],
            ];
        }
        return [[backgroundRank + 5, seed]];
    }

    /**
     * Y = M Omega of the chunk of frames first:last in the buffers of V and c for each [columns k, seed] of requests,
     * at most 2, as the first read of _svd computes it: the reads [buffer, length] of Y, [n_bins4, k rounded up to 8]
     */
    encodeY(encoder, requests, first, last) {
        const nPadded = this._compression.nFramesPadded;
        this._encodeChunkMovie(encoder);
        return requests.map(([k, seed], slot) => {
            const k8 = roundUp(k, 8);
            const omegaT = this._encodeChunkOmega(encoder, slot, k, seed, first, last);
            const y = this._buffer(`y_${slot}`, 4 * this._nBins4 * k8);
            const g = this._gemm(`y_${slot}`);
            g.setArguments(this._buffers.get("movie"), omegaT, y, this._nBins4, k8, nPadded);
            g.encode(encoder);
            return [y, this._nBins4 * k8];
        });
    }

    /**
     * x Omega of the chunk of frames first:last for each [columns k, seed] of requests, x [nRows4, chunk frames rounded
     * up to 4] traces of the chunk and Omega its random matrix of encodeY, which withOmega encodes first, else the
     * encodeY of this encoder: the reads [buffer, length] of the products, [nRows4, k rounded up to 8]
     */
    encodeOmegaProducts(encoder, requests, x, nRows4, first, last, withOmega = true) {
        const nPadded = this._compression.nFramesPadded;
        return requests.map(([k, seed], slot) => {
            const k8 = roundUp(k, 8);
            const omegaT = withOmega
                ? this._encodeChunkOmega(encoder, slot, k, seed, first, last)
                : this._buffers.get(`omega_t_${slot}`);
            const products = this._buffer(`x_omega_${slot}`, 4 * nRows4 * k8);
            const g = this._gemm(`x_omega_${slot}`);
            g.setArguments(x, omegaT, products, nRows4, k8, nPadded);
            g.encode(encoder);
            return [products, nRows4 * k8];
        });
    }

    /**
     * the random matrix of k columns and seed of the chunk of frames first:last (normal_frames.wgsl), transposed, into
     * the buffer of slot that it returns, [k rounded up to 8, chunk frames rounded up to 4]
     */
    _encodeChunkOmega(encoder, slot, k, seed, first, last) {
        const nPadded = this._compression.nFramesPadded;
        const k8 = roundUp(k, 8);
        const omegaT = this._buffer(`omega_t_${slot}`, 4 * k8 * nPadded);
        const shader = this._shader("out_of_core/normal_frames", `${k8}|${k}|${slot}`, { random: true });
        setConstantsAndResources(
            shader,
            { n_rows: k8, n_cols: nPadded, n_used: k, n_frames_padded: roundUp(this._allFrames, 4) },
            { 0: omegaT }
        );
        shader.setUniform(1, new Uint32Array([seed, first, last - first, 0]));
        shader.encode(encoder, ...dispatchGrid(Math.ceil((k8 * nPadded) / 256)));
        return omegaT;
    }

    /**
     * the downsampled footprints of signals with the values aValues of their entries, [n_bins4, n_signals] float64, as
     * _encodeMovie sums them on the GPU: the values of each bin of factor x factor pixels / factor^2
     */
    getDownsampledFootprints(signals, aValues) {
        const s = signals.structures;
        const n = signals.nSignals;
        const aSignals = getEntryGroups(s.aPtr);
        const bins = downsampleBins(s.aPixels, this._compression.fovShape, this._factor);
        const footprints = new Float64Array(this._nBins4 * n);
        bins.forEach((bin, e) => {
            if (bin >= 0) {
                footprints[bin * n + aSignals[e]] += aValues[e] / this._factor ** 2;
            }
        });
        return footprints;
    }

    /**
     * Y [n_bins4, k rounded up to 8] over all frames by [columns k, seed], a Map of [requests, values], from the reads
     * of encodeY, which the next SVDs use instead of their first read
     */
    setNextY(ys) {
        this._nextY = new Map(Array.from(ys, ([[k, seed], y]) => [getYKey(k, seed), y]));
    }

    /**
     * Y of setNextY after a change of the signals, without a read: M = ds(U V) - ds(a) c^T, so Y + ds(a_old)
     * (c_old Omega) - ds(a_new) (c_new Omega), float64, with old and new [the downsampled footprints of
     * getDownsampledFootprints [n_bins4, n], a Map of the key of getYKey to c Omega [n, k rounded up to 8]]
     */
    correctNextY([oldFootprints, oldProducts], [newFootprints, newProducts]) {
        const nBins4 = this._nBins4;
        for (const [key, y] of this._nextY) {
            const k8 = y.length / nBins4;
            const oldTerm = multiply(oldFootprints, oldProducts.get(key), nBins4, k8);
            const newTerm = multiply(newFootprints, newProducts.get(key), nBins4, k8);
            this._nextY.set(
                key,
                y.map((value, i) => value + oldTerm[i] - newTerm[i])
            );
        }
    }

    /**
     * Y of an SVD with k columns and seed from setNextY or the first SVD, from the first k columns of Y of
     * backgroundSketch + 5 columns of the same seed, else null
     */
    _takeY(k, seed) {
        const key = getYKey(k, seed);
        if (this._nextY.has(key)) {
            const y = this._nextY.get(key);
            this._nextY.delete(key);
            return y;
        }
        const wide = this._backgroundSketch + 5;
        const wideKey = getYKey(wide, seed);
        if (k < wide && this._nextY.has(wideKey)) {
            const yWide = this._nextY.get(wideKey);
            this._nextY.delete(wideKey);
            const [k8, wide8] = [roundUp(k, 8), roundUp(wide, 8)];
            const y = new Float64Array(this._nBins4 * k8);
            for (let b = 0; b < this._nBins4; b++) {
                for (let j = 0; j < k; j++) {
                    y[b * k8 + j] = yWide[b * wide8 + j];
                }
            }
            return y;
        }
        return null;
    }

    /**
     * FluctuatingBaseline._svd over all frames in two reads, the random matrix drawn from seed: the same buffers
     * "left_t", "left_vectors" and "g_prime" for _updateRingLeft, and the squared singular values of L
     */
    async _svd(k, seed) {
        const comp = this._compression;
        const signals = this._signals;
        const nPadded = comp.nFramesPadded;
        const [nBins, nBins4] = [this._nBins, this._nBins4];
        const rank = comp.rank;
        const n = signals.nSignals;
        const k8 = roundUp(k, 8);
        // the columns of numpy's reduced QR of Y [n_bins, k]
        const kUsed = Math.min(k, nBins);

        // Y = M Omega, from setNextY, from the read of the first SVD, or from a read: with backgroundSketch + 5
        // columns, those of the first SVD of an estimate of the background rank, the read also computes Y of the second
        // SVD (getYRequests)
        let y = this._takeY(k, seed);
        if (y === null) {
            const requests = [[k, seed]];
            if (k === this._backgroundSketch + 5) {
                requests.push([k, seed + 1]);
            }
            const ys = requests.map(([columns]) => new Float64Array(nBins4 * roundUp(columns, 8)));
            await this._readInChunks(
                (encoder, first, last) => this.encodeY(encoder, requests, first, last),
                (values) => ys.forEach((sums, i) => addToSums(sums, values[i]))
            );
            y = ys[0];
            this._nextY = new Map(requests.slice(1).map(([columns, s], i) => [getYKey(columns, s), ys[i + 1]]));
        }

        // Q^T [k8, n_bins4] of the QR of Y on the GPU, from Y^T in float32: numpy's Q up to the signs of its columns,
        // which the products below cancel
        const qTValues = new Float32Array(k8 * nBins4);
        for (let i = 0; i < k; i++) {
            for (let b = 0; b < nBins; b++) {
                qTValues[i * nBins4 + b] = y[b * k8 + i];
            }
        }
        const qT = this._buffer("q_t", 4 * k8 * nBins4);
        writeBuffer(qT, qTValues);
        let encoder = this._newEncoder();
        this._qr.setArguments(qT, k, nBins, nBins4);
        this._qr.encode(encoder);
        this._submit(encoder);

        // the right term Q^T M: its Gram matrix, V (Q^T M)^T and c (Q^T M)^T summed over the chunks on the GPU
        // (GpuSums), and Q^T M of all frames, a frame per row, with its sums over the frames, for writeRingRight
        const right = this._buffer("right", 4 * k8 * nPadded);
        const vRight = this._buffer("v_right", 4 * rank * k8);
        const cRight = this._buffer("c_right", 4 * n * k8);
        const rightT = new Float32Array(this._allFrames * k8);
        const rightSums = new Float64Array(k8);
        await this._readInChunks(
            (chunkEncoder, first) => {
                this._encodeChunkMovie(chunkEncoder);
                let g = this._gemm("right");
                g.setArguments(qT, this._buffers.get("movie_t"), right, k8, nPadded, nBins4);
                g.encode(chunkEncoder);
                const gramChunk = this._encodeGram(chunkEncoder, "right", right, k8, nPadded);
                g = this._gemm("v_right");
                g.setArguments(comp.temporalCompressed, right, vRight, rank, k8, nPadded);
                g.encode(chunkEncoder);
                g = this._gemm("c_right");
                g.setArguments(signals.buffers.temporalDemixed, right, cRight, n, k8, nPadded);
                g.encode(chunkEncoder);
                this._rightSums.encodeAdd(chunkEncoder, "gram", gramChunk, k8 * k8, first === 0);
                this._rightSums.encodeAdd(chunkEncoder, "v_right", vRight, rank * k8, first === 0);
                this._rightSums.encodeAdd(chunkEncoder, "c_right", cRight, n * k8, first === 0);
                return [[right, k8 * nPadded]];
            },
            ([rightValues], first, last) => {
                for (let i = 0; i < k8; i++) {
                    for (let t = 0; t < last - first; t++) {
                        rightT[(first + t) * k8 + i] = rightValues[i * nPadded + t];
                    }
                    rightSums[i] += pairwiseSum(rightValues, i * nPadded, last - first);
                }
            }
        );
        const { gram } = await this._rightSums.read(["gram"]);

        // the eigendecomposition of the Gram matrix of Q^T M on the GPU, from its sums there: v_bkgd = S^-1 W^T Q^T M
        // = G' M, directions that a float32 Gram matrix cannot resolve dropped
        encoder = this._newEncoder();
        const gramSums = this._rightSums.getBuffer("gram");
        const [rightValues, rightVectors] = this._encodeEig(encoder, "right", gramSums, k8, kUsed);
        this._submit(encoder);
        const [eigenvalues, vectors] = await readBuffers([
            [rightValues, Float32Array, kUsed],
            [rightVectors, Float32Array, k8 * k8],
        ]);
        const invS = new Float32Array(k8);
        for (let i = 0; i < kUsed; i++) {
            if (eigenvalues[i] > eigenvalues[0] * FLOAT32_EPS) {
                invS[i] = 1 / Math.sqrt(eigenvalues[i]);
            }
        }
        encoder = this._newEncoder();
        const scaled = this._encodeScaleRows(encoder, rightVectors, invS, k8);
        const q = this._buffer("q", 4 * nBins4 * k8);
        this._encodeTranspose(encoder, "q", qT, k8, nBins4, q, k8);
        const gPrime = this._buffer("g_prime", 4 * k8 * nBins4);
        const g = this._gemm("g_prime");
        g.setArguments(scaled, q, gPrime, k8, nBins4, k8);
        g.encode(encoder);

        // phi = V v_bkgd^T = V (Q^T M)^T W S^-1 and psi = c v_bkgd^T on the GPU in float32, the sums of the read times
        // (S^-1 W^T)^T, then L^T = (U phi - a psi)^T and the eigendecomposition of its Gram matrix. The sums stay in
        // their buffers for writeRingRight
        const sInvWT = new Float64Array(k8 * k8);
        for (let i = 0; i < kUsed; i++) {
            for (let j = 0; j < kUsed; j++) {
                sInvWT[i * k8 + j] = invS[i] * vectors[i * k8 + j];
            }
        }
        const sInvWTBuffer = this._buffer("s_inv_w_t", 4 * k8 * k8);
        writeBuffer(sInvWTBuffer, Float32Array.from(sInvWT));
        const phi = this._buffer("phi", 4 * rank * k8);
        const phiGemm = this._gemm("right_phi");
        phiGemm.setArguments(this._rightSums.getBuffer("v_right"), sInvWTBuffer, phi, rank, k8, k8);
        phiGemm.encode(encoder);
        const psi = this._buffer("psi", 4 * n * k8);
        const psiGemm = this._gemm("right_psi");
        psiGemm.setArguments(this._rightSums.getBuffer("c_right"), sInvWTBuffer, psi, n, k8, k8);
        psiGemm.encode(encoder);
        const leftT = this._buffer("left_t", 4 * k8 * comp.nPixelsPadded);
        this._encodeCellSpmm(encoder, phi, psi, leftT, k8, true);
        const [leftValues] = this._encodeGramEig(encoder, "left", leftT, k8, comp.nPixelsPadded, kUsed);
        this._submit(encoder);
        this._lastSvd = { kUsed, k8, rightT, rightSums, gram, sInvWT };
        return Float64Array.from(await readBuffer(leftValues, Float32Array, kUsed));
    }

    /**
     * q1 = B^T v_bkgd = A Q^T M of the last update over all frames into q1 [n_frames, ringRankPadded], a frame per
     * row, from the sums of its last SVD instead of a read: A = B^T S^-1 W^T, B the first r eigenvectors of the ring
     * model ("left_vectors"). Returns [the sums of q1 for the correlation images, float64, padded to ringRankPadded:
     * vQ1 = V q1^T [rank, ringRankPadded], q1Gram = q1 q1^T and q1Sums = q1 1, and c q1^T [n_signals,
     * ringRankPadded]]. q1, vQ1 and c q1^T are products of A on the GPU in float32, q1 in chunks of the rows of Q^T M
     * of RING_CHUNK_VALUES values
     */
    async writeRingRight(q1, r, ringRankPadded) {
        const { kUsed: k, k8, rightT, rightSums, gram, sInvWT } = this._lastSvd;
        const rrp = ringRankPadded;
        const rank = this._compression.rank;
        const n = this._signals.nSignals;
        if (rrp === 0) {
            const none = new Float64Array(0);
            return [{ vQ1: none, q1Gram: none, q1Sums: none }, none];
        }
        const leftVectors = await readBuffer(this._buffers.get("left_vectors"), Float32Array, k8 * k8);
        const a = new Float64Array(rrp * k);
        for (let row = 0; row < r; row++) {
            for (let j = 0; j < k; j++) {
                let sum = 0;
                for (let i = 0; i < k; i++) {
                    sum += leftVectors[row * k8 + i] * sInvWT[i * k8 + j];
                }
                a[row * k + j] = sum;
            }
        }
        // A [rrp, k8] in float32, 0 beyond k
        const aRows = new Float32Array(rrp * k8);
        for (let row = 0; row < rrp; row++) {
            for (let j = 0; j < k; j++) {
                aRows[row * k8 + j] = a[row * k + j];
            }
        }
        const aBuffer = this._buffer("ring_a", 4 * rrp * k8);
        writeBuffer(aBuffer, aRows);
        const nFrames = this._allFrames;
        const chunk = Math.min(nFrames, Math.max(1, Math.floor(RING_CHUNK_VALUES / Math.max(k8, rrp))));
        const rightRows = this._buffer("ring_right_rows", 4 * chunk * k8);
        const q1Rows = this._buffer("ring_q1_rows", 4 * chunk * rrp);
        for (let first = 0; first < nFrames; first += chunk) {
            const nRows = Math.min(chunk, nFrames - first);
            writeBuffer(rightRows, rightT.subarray(first * k8, (first + nRows) * k8));
            const encoder = this._newEncoder();
            const g = this._gemm("ring_q1_rows");
            g.setArguments(rightRows, aBuffer, q1Rows, nRows, rrp, k8);
            g.encode(encoder);
            this._submit(encoder);
            q1.set(await readBuffer(q1Rows, Float32Array, nRows * rrp), first * rrp);
        }
        // V q1^T = (V (Q^T M)^T) A^T and c q1^T from the sums of the last SVD in their buffers
        const vQ1Buffer = this._buffer("ring_v_q1", 4 * rank * rrp);
        const cqBuffer = this._buffer("ring_c_q1", 4 * n * rrp);
        const encoder = this._newEncoder();
        let g = this._gemm("ring_v_q1");
        g.setArguments(this._rightSums.getBuffer("v_right"), aBuffer, vQ1Buffer, rank, rrp, k8);
        g.encode(encoder);
        g = this._gemm("ring_c_q1");
        g.setArguments(this._rightSums.getBuffer("c_right"), aBuffer, cqBuffer, n, rrp, k8);
        g.encode(encoder);
        this._submit(encoder);
        const [vQ1Values, cqValues] = await readBuffers([
            [vQ1Buffer, Float32Array, rank * rrp],
            [cqBuffer, Float32Array, n * rrp],
        ]);
        const vQ1 = Float64Array.from(vQ1Values);
        // A G A^T and A sums
        const aGram = new Float64Array(rrp * k);
        for (let row = 0; row < rrp; row++) {
            for (let j = 0; j < k; j++) {
                let sum = 0;
                for (let i = 0; i < k; i++) {
                    sum += a[row * k + i] * gram[i * k8 + j];
                }
                aGram[row * k + j] = sum;
            }
        }
        const q1Gram = multiplyTransposedFloat64(aGram, rrp, k, a, rrp, k, new Float64Array(rrp * rrp));
        const q1Sums = Float64Array.from({ length: rrp }, (_, row) => {
            let sum = 0;
            for (let j = 0; j < k; j++) {
                sum += a[row * k + j] * rightSums[j];
            }
            return sum;
        });
        return [{ vQ1, q1Gram, q1Sums }, Float64Array.from(cqValues)];
    }

    /**
     * FluctuatingBaseline.update over all frames, without q1, which writeRingRight or encodeRingRight computes. The
     * random matrices are drawn from seed.
     */
    async update(backgroundRank, seed = 0) {
        const r = await this._updateRingLeft(backgroundRank, seed);
        // Y of the SVDs of this update that they did not use
        this._nextY = new Map();
        this._signals.setRingTermBuffers(...this._ringTerm, r);
        return r;
    }

    /**
     * q1 = (B^T G') M of the chunk of frames in the buffers of V and c, and its transpose, into the buffers of the ring
     * term, B^T G' of the last update
     */
    encodeRingRight(encoder) {
        this._encodeChunkMovie(encoder);
        this._encodeRingRight(encoder);
    }

    /**
     * q0 -= P^T (a C) of applyReassignmentBackgroundTerm, C = (X q1) q1^T [n_signals, ring_rank_padded], float64
     * values
     */
    applyReassignment(c) {
        const buffer = this._buffer("reassign_c", 4 * c.length);
        writeBuffer(buffer, Float32Array.from(c));
        const encoder = this._newEncoder();
        this._encodeReassignedQ0(encoder, buffer);
        this._submit(encoder);
    }
}

/**
 * rows [nRows, stride] of float64 values times a^T, a [rrp, k] float64, into out [nRows, rrp], float64: the sums of
 * the products of the first k values of each row. Only for float64 arrays: Firefox ran a loop that got both float32
 * and float64 arrays about 3 times slower after its first call
 */
function multiplyTransposedFloat64(values, nRows, stride, a, rrp, k, out) {
    for (let t = 0; t < nRows; t++) {
        for (let row = 0; row < rrp; row++) {
            let sum = 0;
            for (let j = 0; j < k; j++) {
                sum += values[t * stride + j] * a[row * k + j];
            }
            out[t * rrp + row] = sum;
        }
    }
    return out;
}

/** x [m, inner] times y [inner, n], float64 row-major values, as numpy's matmul gives it: [m, n] */
function multiply(x, y, m, n) {
    const inner = x.length / m;
    const out = new Float64Array(m * n);
    for (let i = 0; i < m; i++) {
        for (let l = 0; l < inner; l++) {
            const value = x[i * inner + l];
            if (value !== 0) {
                for (let j = 0; j < n; j++) {
                    out[i * n + j] += value * y[l * n + j];
                }
            }
        }
    }
    return out;
}
