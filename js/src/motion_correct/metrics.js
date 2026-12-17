// The metrics of a motion correction of the NoRMCorre paper (section 2.2), computed batch by batch in the shift pass
// of a motion corrector, as python/w_fastophys/motion_correct/_metrics.py: see MotionCorrectionMetrics

import {
    GPUComputation,
    createBuffer,
    dispatchGrid,
    getSubmissionUnits,
    readBuffers,
    setConstantsAndResources,
} from "../core/gpu.js";
import { pairwiseSum, roundHalfEven } from "../core/arrays.js";
import { FarnebackFlow, IMAGE_FLOATS } from "./flow.js";

// the correlation image of more than MAX_SINGLE_CHUNK frames is the maximum of those of chunks of CHUNK_FRAMES frames,
// the last one with the frames after them
const CHUNK_FRAMES = 1500;
const MAX_SINGLE_CHUNK = 3000;
// the residual optical flow is that of the frames averaged over time to this fraction of their number, with OpenCV's
// INTER_AREA
const FLOW_TIME_FACTOR = 0.2;
// the bytes of the buffers of FarnebackFlow for a group of averaged frames, at most: a quarter of those of the Python
// version, for the GPU memory of the page. The results do not depend on the groups.
const FLOW_GROUP_BYTES = 2 ** 26;
// the index of the raw frames and of the motion corrected frames in the results
const RAW = 0;
const CORRECTED = 1;

/** the frame after the last frame of each chunk of the correlation image of nFrames frames */
export function getChunkEnds(nFrames) {
    if (nFrames <= MAX_SINGLE_CHUNK) {
        return [nFrames];
    }
    const nChunks = Math.floor(nFrames / CHUNK_FRAMES);
    return [...Array.from({ length: nChunks - 1 }, (_, i) => CHUNK_FRAMES * (i + 1)), nFrames];
}

/**
 * the crispness of an image [rows * cols]: the Frobenius norm of its gradient field, the differences of np.gradient,
 * in float64
 */
export function getCrispness(image, rows, cols) {
    const n = rows * cols;
    const squares = new Float64Array(2 * n);
    for (let r = 0; r < rows; r++) {
        for (let c = 0; c < cols; c++) {
            const i = r * cols + c;
            let down;
            if (r === 0) {
                down = image[i + cols] - image[i];
            } else if (r === rows - 1) {
                down = image[i] - image[i - cols];
            } else {
                down = (image[i + cols] - image[i - cols]) / 2;
            }
            let right;
            if (c === 0) {
                right = image[i + 1] - image[i];
            } else if (c === cols - 1) {
                right = image[i] - image[i - 1];
            } else {
                right = (image[i + 1] - image[i - 1]) / 2;
            }
            squares[i] = down * down;
            squares[n + i] = right * right;
        }
    }
    return Math.sqrt(pairwiseSum(squares));
}

/** the frames of nFrames frames averaged over time by FLOW_TIME_FACTOR, at least 1 */
export function getFlowFrames(nFrames) {
    return Math.max(1, Math.trunc(FLOW_TIME_FACTOR * nFrames));
}

/**
 * OpenCV's resize with INTER_AREA from nFrames to nOut frames along time: each output frame is a weighted sum of
 * frames, in their order. Returns { outputs, weights }: for each frame the output frames that it
 * adds to [nFrames * 2], the second one the first one if it adds to one only, and their float32 weights [nFrames * 2],
 * 0 for none: for a scale of an integer number of frames the mean of the frames of each output frame
 * (resizeAreaFast_), else the weights of the overlaps of the frames with each output frame (computeResizeAreaTab)
 */
export function getAreaWeights(nFrames, nOut) {
    const outputs = new Uint32Array(2 * nFrames);
    const weights = new Float32Array(2 * nFrames);
    const counts = new Uint8Array(nFrames);
    const add = (frame, out, weight) => {
        for (let k = counts[frame]; k < 2; k++) {
            outputs[2 * frame + k] = out;
        }
        weights[2 * frame + counts[frame]] = weight;
        counts[frame]++;
    };
    const scale = 1 / (nOut / nFrames);
    const integerScale = roundHalfEven(scale);
    if (Math.abs(scale - integerScale) < Number.EPSILON) {
        const weight = Math.fround(1 / integerScale);
        for (let frame = 0; frame < Math.min(nFrames, nOut * integerScale); frame++) {
            add(frame, Math.floor(frame / integerScale), weight);
        }
        return { outputs, weights };
    }
    for (let out = 0; out < nOut; out++) {
        const start = out * scale;
        const stop = start + scale;
        const cellWidth = Math.min(scale, nFrames - start);
        const last = Math.min(Math.floor(stop), nFrames - 1);
        const first = Math.min(Math.ceil(start), last);
        if (first - start > 1e-3) {
            add(first - 1, out, (first - start) / cellWidth);
        }
        for (let frame = first; frame < last; frame++) {
            add(frame, out, 1 / cellWidth);
        }
        if (stop - last > 1e-3) {
            add(last, out, Math.min(Math.min(stop - last, 1), cellWidth) / cellWidth);
        }
    }
    return { outputs, weights };
}

/** the averaged frames of a group of flows: as many as the buffers of FarnebackFlow hold in FLOW_GROUP_BYTES */
export function getFlowGroup(nPixels, nFlow) {
    return Math.max(1, Math.min(nFlow, Math.floor(FLOW_GROUP_BYTES / (4 * IMAGE_FLOATS * nPixels))));
}

/**
 * The metrics of a motion correction of the NoRMCorre paper of the nFrames reference frames of a movie, raw and motion
 * corrected, with the template [height * width] of the motion corrector, on the crop without border[0] rows and
 * border[1] columns at each edge: the correlation of each frame with the template (scipy.stats.pearsonr), the mean
 * image and the correlation image (8 neighbours, the maximum over chunks of 1,500 frames above 3,000 frames), their
 * crispness, see motion_metrics.wgsl, and the residual optical flow from the template to each frame of the frames
 * averaged over time to a fifth of their number with OpenCV's INTER_AREA, see FarnebackFlow. The reference frames are
 * integers of rawBits bits, unsigned if rawUnsigned, or float32 if rawFloat (the highpassed frames of a motion
 * corrector). The motion corrector adds the frames of each batch as it estimates their shifts, in the order of the
 * frames: prepareBatch, then encodePart for each part. A group of averaged frames (getFlowGroup) gets its flows once its last frame is added, in
 * submissions of their own (getSubmissionUnits), the last group in finish. finish returns the results, see there. As
 * MotionCorrectionMetrics of the Python version.
 */
export class MotionCorrectionMetrics extends GPUComputation {
    /** a MotionCorrectionMetrics with the flow of its template, see the constructor */
    static async create(template, height, width, border, nFrames, rawUnsigned, rawBits, rawFloat) {
        const metrics = new MotionCorrectionMetrics(
            template,
            height,
            width,
            border,
            nFrames,
            rawUnsigned,
            rawBits,
            rawFloat
        );
        const shape = [metrics._nRows, metrics._nCols];
        metrics._flow = await FarnebackFlow.create(metrics._template, shape, metrics._flowGroup);
        return metrics;
    }

    constructor(template, height, width, border, nFrames, rawUnsigned, rawBits, rawFloat) {
        super();
        const nRows = height - 2 * border[0];
        const nCols = width - 2 * border[1];
        if (nRows < 2 || nCols < 2) {
            throw new Error(`the border ${border} leaves no crop of the frames of ${height} x ${width} pixels`);
        }
        this._nFrames = nFrames;
        this._nRows = nRows;
        this._nCols = nCols;
        this._border = border;
        this._nPixels = nRows * nCols;
        this._nSquares = Math.ceil(nRows / 16) * Math.ceil(nCols / 16);
        const crop = new Float32Array(this._nPixels);
        for (let r = 0; r < nRows; r++) {
            const first = (border[0] + r) * width + border[1];
            crop.set(template.subarray(first, first + nCols), r * nCols);
        }
        const mean = pairwiseSum(Float64Array.from(crop)) / this._nPixels;
        const centered = Float32Array.from(crop, (value) => value - mean);
        this._template = crop;
        // the sum of the squares of the centered template, as the GPU holds it
        this._templateSquares = pairwiseSum(Float64Array.from(centered, (value) => value * value));
        this._buffers.set("template", createBuffer(crop));
        this._buffers.set("centered_template", createBuffer(centered));
        // the averaged frames of the flow, their groups, and the frame after the last frame of each group of flowGroup
        // averaged frames, by group; a smaller last group gets its flows in finish
        this._nFlow = getFlowFrames(nFrames);
        this._flowGroup = getFlowGroup(this._nPixels, this._nFlow);
        const { outputs, weights } = getAreaWeights(nFrames, this._nFlow);
        const areaWeights = new Uint32Array(4 * nFrames);
        const weightBits = new Uint32Array(weights.buffer);
        const lastFrames = new Array(this._nFlow).fill(0);
        for (let frame = 0; frame < nFrames; frame++) {
            areaWeights.set(
                [outputs[2 * frame], weightBits[2 * frame], outputs[2 * frame + 1], weightBits[2 * frame + 1]],
                4 * frame
            );
            for (let k = 0; k < 2; k++) {
                if (weights[2 * frame + k] > 0) {
                    lastFrames[outputs[2 * frame + k]] = Math.max(lastFrames[outputs[2 * frame + k]], frame);
                }
            }
        }
        this._buffers.set("area_weights", createBuffer(areaWeights));
        const group = this._flowGroup;
        this._groupEnds = new Map();
        for (let g = 0; g < Math.floor(this._nFlow / group); g++) {
            this._groupEnds.set(lastFrames[(g + 1) * group - 1] + 1, g);
        }
        this._constants = {
            height,
            width,
            first_row: border[0],
            first_col: border[1],
            n_rows: nRows,
            n_cols: nCols,
            raw_unsigned: rawUnsigned,
            raw_bits: rawBits,
            raw_float: rawFloat,
            flow_group: group,
        };
        this._chunkEnds = getChunkEnds(nFrames);
        const flowPartials = this._buffer("flow_partials", 16 * group * this._nSquares);
        for (const version of [RAW, CORRECTED]) {
            for (const name of ["image", "movie_sums", "magnitude_sums"]) {
                this._buffer(`${name} ${version}`, 4 * this._nPixels);
            }
            this._buffer(`pixel_sums ${version}`, 4 * 6 * this._nPixels);
            this._buffer(`frame_sums ${version}`, 16 * nFrames);
            this._buffer(`flow_sums ${version}`, 16 * this._nFlow);
            for (const half of [0, 1]) {
                this._buffer(`flow_frames ${version} ${half}`, 4 * group * this._nPixels);
            }
            const correlation = this._shader("motion_metrics", version, { entryPoint: "correlation_image" });
            setConstantsAndResources(
                correlation,
                { ...this._constants, tiled: version === CORRECTED },
                {
                    4: this._buffers.get(`pixel_sums ${version}`),
                    6: this._buffers.get(`image ${version}`),
                    7: this._buffers.get(`movie_sums ${version}`),
                }
            );
            // one row per chunk: its frames, 1 for the first chunk
            const starts = [0, ...this._chunkEnds.slice(0, -1)];
            correlation.setUniform(
                8,
                starts.map((start, i) => new Uint32Array([this._chunkEnds[i] - start, start === 0 ? 1 : 0, 0, 0]))
            );
            const statistics = this._shader("motion_metrics", `flow ${version}`, { entryPoint: "flow_statistics" });
            setConstantsAndResources(
                statistics,
                { ...this._constants, tiled: false },
                { 3: flowPartials, 13: this._buffers.get(`magnitude_sums ${version}`) }
            );
            const reduce = this._shader("motion_metrics", `flow ${version}`, { entryPoint: "frame_statistics_reduce" });
            setConstantsAndResources(
                reduce,
                { ...this._constants, tiled: false },
                { 3: flowPartials, 5: this._buffers.get(`flow_sums ${version}`) }
            );
        }
        // the pieces of each part of the current batch: [row of the uniforms, frames, index of the chunk of the
        // correlation image that ends with it or -1, index of the group of averaged frames that ends with it or -1],
        // see prepareBatch
        this._pieces = [];
        this._flow = null;
    }

    /**
     * the pieces of the parts of the batch of the n frames firstFrame:firstFrame + n in parts of partFrames frames,
     * each part split at the ends of the chunks of the correlation image and of the groups of averaged frames, and
     * their uniforms. referenceHoldsBatch: whether the reference frames of the parts are those of the batch, else those
     * of each part
     */
    prepareBatch(firstFrame, n, partFrames, referenceHoldsBatch) {
        const ends = [...new Set([...this._chunkEnds, ...this._groupEnds.keys()])].sort((a, b) => a - b);
        this._pieces = [];
        const rows = [];
        for (let start = 0; start < n; start += partFrames) {
            const stop = Math.min(start + partFrames, n);
            const pieces = [];
            let first = start;
            while (first < stop) {
                const end = ends.find((value) => value > firstFrame + first);
                const last = Math.min(stop, end - firstFrame);
                const endsHere = firstFrame + last === end;
                const chunk = endsHere ? this._chunkEnds.indexOf(end) : -1;
                const group = endsHere && this._groupEnds.has(end) ? this._groupEnds.get(end) : -1;
                const referenceFirst = referenceHoldsBatch ? first : first - start;
                pieces.push([rows.length, last - first, chunk, group]);
                rows.push([last - first, referenceFirst, first - start, firstFrame + first]);
                first = last;
            }
            this._pieces.push(pieces);
        }
        for (const version of [RAW, CORRECTED]) {
            const statistics = this._shader("motion_metrics", version, { entryPoint: "frame_statistics" });
            const constants = { ...this._constants, tiled: version === CORRECTED, tile_frames: partFrames };
            const partials = this._buffer(`partials ${version}`, 16 * partFrames * this._nSquares);
            setConstantsAndResources(statistics, constants, {
                1: this._buffers.get("template"),
                2: this._buffers.get("centered_template"),
                3: partials,
                4: this._buffers.get(`pixel_sums ${version}`),
                9: this._buffers.get(`flow_frames ${version} 0`),
                10: this._buffers.get(`flow_frames ${version} 1`),
                11: this._buffers.get("area_weights"),
            });
            // x frames, y first frame in the reference frames, z first frame in the tiles, w first frame in the movie
            statistics.setUniform(8, rows.map((row) => new Uint32Array(row)));
            const reduce = this._shader("motion_metrics", version, { entryPoint: "frame_statistics_reduce" });
            setConstantsAndResources(reduce, constants, { 3: partials, 5: this._buffers.get(`frame_sums ${version}`) });
            // x frames, y first frame in the movie
            reduce.setUniform(8, rows.map(([frames, , , movieFirst]) => new Uint32Array([frames, movieFirst, 0, 0])));
        }
    }

    /**
     * the statistics of part i of the batch (see prepareBatch) into encoder: its raw reference frames in reference, its
     * motion corrected frames in tiles; the correlation images of the chunks that end with it, and the flows of the
     * groups of averaged frames that end with it, which submit encoder first. Returns the encoder of the commands after
     * it: encoder, or a new one after the flows.
     */
    async encodePart(encoder, i, reference, tiles) {
        let current = encoder;
        for (const [row, n, chunk, group] of this._pieces[i]) {
            for (const [version, frames] of [
                [RAW, reference],
                [CORRECTED, tiles],
            ]) {
                const statistics = this._shader("motion_metrics", version, { entryPoint: "frame_statistics" });
                statistics.setResource(0, frames);
                statistics.encode(current, ...dispatchGrid(this._nSquares), 1, row);
                const reduce = this._shader("motion_metrics", version, { entryPoint: "frame_statistics_reduce" });
                reduce.encode(current, ...dispatchGrid(n), 1, row);
            }
            if (chunk >= 0) {
                for (const version of [RAW, CORRECTED]) {
                    const correlation = this._shader("motion_metrics", version, { entryPoint: "correlation_image" });
                    correlation.encode(current, ...dispatchGrid(Math.ceil(this._nPixels / 256)), 1, chunk);
                    current.clearBuffer(this._buffers.get(`pixel_sums ${version}`));
                }
            }
            if (group >= 0) {
                await this._submitAndWait(current);
                await this._encodeFlows(group);
                current = this._newEncoder();
            }
        }
        return current;
    }

    /**
     * the flows of the last group of averaged frames if it is smaller than the others, then the results, read back;
     * then the buffers are freed. Returns { nFrames, nFlow, rows, cols, border, correlations [2 * nFrames], meanImages
     * [2 * rows * cols], correlationImages [2 * rows * cols], crispness [2 * 2], flowNorms [2 * nFlow], flowMagnitudes
     * [2 * nFlow], flowMagnitudeImages [2 * rows * cols] }, rows and cols those of the crop, with the raw frames first
     * and the motion corrected frames second, the crispness of the mean image first and that of the correlation image
     * second, and for the nFlow averaged frames the Frobenius norm of each flow, the mean magnitude of
     * its displacements, and the mean over the flows of the magnitude of the displacement of each pixel. Float64Arrays,
     * correlationImages a Float32Array.
     */
    async finish() {
        if (this._nFlow % this._flowGroup !== 0) {
            await this._encodeFlows(Math.floor(this._nFlow / this._flowGroup));
        }
        const n = this._nPixels;
        const nFrames = this._nFrames;
        const nFlow = this._nFlow;
        const reads = [RAW, CORRECTED].flatMap((version) => [
            [this._buffers.get(`frame_sums ${version}`), Float32Array, 4 * nFrames],
            [this._buffers.get(`movie_sums ${version}`), Float32Array, n],
            [this._buffers.get(`image ${version}`), Float32Array, n],
            [this._buffers.get(`flow_sums ${version}`), Float32Array, 4 * nFlow],
            [this._buffers.get(`magnitude_sums ${version}`), Float32Array, n],
        ]);
        const values = await readBuffers(reads);
        const q = this._templateSquares;
        const results = {
            nFrames,
            nFlow,
            rows: this._nRows,
            cols: this._nCols,
            border: this._border,
            correlations: new Float64Array(2 * nFrames),
            meanImages: new Float64Array(2 * n),
            correlationImages: new Float32Array(2 * n),
            crispness: new Float64Array(4),
            flowNorms: new Float64Array(2 * nFlow),
            flowMagnitudes: new Float64Array(2 * nFlow),
            flowMagnitudeImages: new Float64Array(2 * n),
        };
        for (const version of [RAW, CORRECTED]) {
            const [sums, movieSums, image, flowSums, magnitudeSums] = values.slice(5 * version, 5 * version + 5);
            for (let t = 0; t < nFrames; t++) {
                const [value, squares, products] = [sums[4 * t], sums[4 * t + 1], sums[4 * t + 2]];
                const covariance = products + q;
                const variance = squares - (value * value) / n + 2 * products + q;
                results.correlations[version * nFrames + t] = covariance / Math.sqrt(variance * q);
            }
            const meanImage = results.meanImages.subarray(version * n, (version + 1) * n);
            meanImage.set(Float64Array.from(movieSums, (sum, i) => this._template[i] + sum / nFrames));
            results.correlationImages.set(image, version * n);
            results.crispness[2 * version] = getCrispness(meanImage, this._nRows, this._nCols);
            results.crispness[2 * version + 1] = getCrispness(image, this._nRows, this._nCols);
            for (let t = 0; t < nFlow; t++) {
                results.flowNorms[version * nFlow + t] = Math.sqrt(flowSums[4 * t]);
                results.flowMagnitudes[version * nFlow + t] = flowSums[4 * t + 1] / n;
            }
            results.flowMagnitudeImages.set(Float64Array.from(magnitudeSums, (sum) => sum / nFlow), version * n);
        }
        this.destroy();
        return results;
    }

    /** frees the buffers by name and those of the flow now, see GPUComputation.destroy */
    destroy() {
        this._flow?.destroy();
        super.destroy();
    }

    /**
     * the flows from the template to the averaged frames of a group, then their sums of squared magnitudes and of
     * magnitudes into flow_sums and magnitude_sums, for each version in submissions of getSubmissionUnits flows; then
     * the buffer of the averaged frames of the group is cleared for the group after the next one
     */
    async _encodeFlows(group) {
        const n = Math.min(this._flowGroup, this._nFlow - group * this._flowGroup);
        for (const version of [RAW, CORRECTED]) {
            const frames = this._buffers.get(`flow_frames ${version} ${group % 2}`);
            const statistics = this._shader("motion_metrics", `flow ${version}`, { entryPoint: "flow_statistics" });
            const reduce = this._shader("motion_metrics", `flow ${version}`, { entryPoint: "frame_statistics_reduce" });
            for (let first = 0; first < n; ) {
                const m = Math.min(n - first, getSubmissionUnits("motion correction flows", n));
                const encoder = this._newEncoder();
                const flows = this._flow.encode(encoder, frames, m, first);
                // x flows, y the first of them in flow_sums
                const params = new Uint32Array([m, group * this._flowGroup + first, 0, 0]);
                statistics.setResource(12, flows);
                statistics.setUniform(8, params);
                statistics.encode(encoder, ...dispatchGrid(this._nSquares));
                reduce.setUniform(8, params);
                reduce.encode(encoder, ...dispatchGrid(m));
                first += m;
                if (first === n) {
                    encoder.clearBuffer(frames);
                }
                await this._submitAndWait(encoder, ["motion correction flows", m]);
            }
        }
    }
}
