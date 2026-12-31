// masknmf's maximin spline detrending of the traces of the local correlation images of OutOfCoreDemixer, with kernels
// of its own: OutOfCoreSplineDetrender, as python/w_fastophys/out_of_core/_detrend.py.

import { SplineDetrender } from "../core/detrender.js";
import {
    createBuffer,
    dispatchGrid,
    getDevice,
    getShaderSource,
    getWorkgroupStorageSize,
    setConstantsAndResources,
} from "../core/gpu.js";

// the WGSL files of OutOfCoreSplineDetrender, for preloadShaders
export const OUT_OF_CORE_DETRENDER_SHADERS = ["out_of_core/spline_products.wgsl"];

// the functions of a block of 64 frames of spline_products.wgsl at most
const MAX_SLOTS = 8;
// no partial sum in a row of the offsets of function_sums of spline_products.wgsl
const NO_BLOCK = 0xffffffff;

/**
 * The SplineDetrender of the local correlation images of OutOfCoreDemixer, the same values with the kernels of
 * spline_products.wgsl for the right-hand sides of its solves: one invocation per trace and block of 64 frames for the
 * partial sums of the blocks, those of the step of iterative refinement without writing y - B c into the envelopes,
 * which keep y, and their sums from a table of the offsets of the blocks of each function. The kernels of the
 * SplineDetrender where a block of 64 frames has more than MAX_SLOTS functions or where the partial sums of a trace do
 * not fit in workgroup memory. As OutOfCoreSplineDetrender of the Python version.
 */
export class OutOfCoreSplineDetrender extends SplineDetrender {
    /** nFrames and the parameters of SplineDetrender */
    constructor(nFrames, parameters) {
        super(nFrames, parameters);
        // the buffer of the offsets of function_sums and the blocks of a function at most, made at the first use
        this._blockOffsets = null;
        // the kernels of spline_products.wgsl, unless a block has more than MAX_SLOTS functions or the partial sums of
        // a trace do not fit in the workgroup memory of function_sums
        const wgsl = getShaderSource("out_of_core/spline_products.wgsl");
        const size = getWorkgroupStorageSize(wgsl, { n_frames: this._nFrames, n_slots: this._nSlots });
        this._ownKernels = this._nSlots <= MAX_SLOTS && size <= getDevice().limits.maxComputeWorkgroupStorageSize;
    }

    /**
     * SplineDetrender._setRightSides with block_products, residual_products and function_sums of spline_products.wgsl
     */
    _setRightSides(envelope, partials, coefficients, corrections, batches) {
        if (!this._ownKernels) {
            return super._setRightSides(envelope, partials, coefficients, corrections, batches);
        }
        const constants = {
            n_frames: this._nFrames,
            n_frames_padded: this._nFramesPadded,
            n_slots: this._nSlots,
            n_vec4: this._rank4 / 4,
        };
        // both kernels bind the coefficients, which their common function reads with residual only
        const resources = { 0: envelope, 1: this._basis, 2: this._frameGroups, 3: coefficients, 6: partials };
        const products = this._shader("out_of_core/spline_products", null, { entryPoint: "block_products" });
        setConstantsAndResources(products, constants, resources);
        const residualProducts = this._shader("out_of_core/spline_products", null, { entryPoint: "residual_products" });
        setConstantsAndResources(residualProducts, constants, resources);
        const [offsets, maxBlocks] = this._getBlockOffsets();
        const sumConstants = {
            n_frames: this._nFrames,
            n_slots: this._nSlots,
            rank: this._rank,
            rank4: this._rank4,
            max_blocks: maxBlocks,
        };
        const sums = this._shader("out_of_core/spline_products", "coefficients", { entryPoint: "function_sums" });
        setConstantsAndResources(sums, sumConstants, { 5: coefficients, 6: partials, 7: offsets });
        const correctionSums = this._shader("out_of_core/spline_products", "corrections", {
            entryPoint: "function_sums",
        });
        setConstantsAndResources(correctionSums, sumConstants, { 5: corrections, 6: partials, 7: offsets });
        for (const shader of [products, residualProducts, sums, correctionSums]) {
            shader.setUniform(4, batches);
        }

        return (encoder, i, n, refinement) => {
            // workgroups of 64 envelopes of a block, then one workgroup per envelope
            (refinement ? residualProducts : products).encode(encoder, Math.ceil(n / 64), this._nBlocks, 1, i);
            (refinement ? correctionSums : sums).encode(encoder, ...dispatchGrid(n), 1, i);
        };
    }

    /**
     * The buffer of the offsets of function_sums [rank, maxBlocks] and maxBlocks: for each function, the offsets
     * b n_slots + k of its slot k in the partial sums of each block b of its support, the blocks that block_sums of
     * spline_coefficients.wgsl adds, in block order, then NO_BLOCK
     */
    _getBlockOffsets() {
        if (this._blockOffsets === null) {
            const [rank, nFrames, nSlots, first] = [this._rank, this._nFrames, this._nSlots, this._first];
            // the first vec4 group of the functions of each block, frame_groups[64 b].x
            const blockGroups = Int32Array.from({ length: this._nBlocks }, (_, b) => Math.floor(first[64 * b] / 4));
            const rows = [];
            for (let i = 0, start = 0, end = 0; i < rank; i++) {
                // the support of function i, [start, end), as in the constructor of SplineDetrender
                while (start < nFrames && first[start] + 3 < i) {
                    start++;
                }
                while (end < nFrames && first[end] <= i) {
                    end++;
                }
                const row = [];
                for (let b = Math.floor(start / 64); b <= Math.floor((end - 1) / 64); b++) {
                    const slot = i - 4 * blockGroups[b];
                    if (slot >= 0 && slot < nSlots) {
                        row.push(b * nSlots + slot);
                    }
                }
                rows.push(row);
            }
            const maxBlocks = rows.reduce((most, row) => Math.max(most, row.length), 0);
            const table = new Uint32Array(rank * maxBlocks).fill(NO_BLOCK);
            rows.forEach((row, i) => table.set(row, i * maxBlocks));
            this._blockOffsets = [createBuffer(table), maxBlocks];
        }
        return this._blockOffsets;
    }
}
