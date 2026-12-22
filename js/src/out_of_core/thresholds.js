// masknmf's noise thresholds of the rank selection (threshold_heuristic) for the out-of-core compression
// (docs/out_of_core/out_of_core_svd.pdf), see getRoughnessStatistics, as python/w_fastophys/out_of_core/_thresholds.py.

import { GPUComputation, createBuffer, dispatchGrid, roundUp, setConstantsAndResources } from "../core/gpu.js";
import { N_SIMULATIONS, getSeeds, getSpatialRoughness } from "../compress/compressor.js";
import { FirstRead } from "./first_read.js";
import { GramDecomposition } from "./gram_decomposition.js";
import { SecondRead, TemporalSums } from "./second_read.js";

// the columns of the start sketches of the simulated blocks: masknmf's rank 1 and 5 more, rounded up to 4, the columns
// of the random matrices of the simulated blocks of the compressor in VRAM
export const SIMULATION_COLUMNS = 8;

// the WGSL files of the noise of the thresholds, for preloadShaders
export const THRESHOLD_SHADERS = ["out_of_core/noise_frames.wgsl", "random.wgsl"];

/**
 * The frames of the blocks of standard normal noise of the compressor in VRAM for the seeds noiseSeeds
 * (noise_frames.wgsl): block b in the columns b blockWidth:(b + 1) blockWidth of frames of blockHeight rows, origins
 * [nBlocks, 2] the first row and column of each block in them. As NoiseFrames of the Python version.
 */
export class NoiseFrames extends GPUComputation {
    constructor(nFrames, blockShape, noiseSeeds) {
        super();
        this._seeds = createBuffer(Uint32Array.from(noiseSeeds));
        this._nFrames = nFrames;
        this._blockShape = blockShape;
        this.nBlocks = noiseSeeds.length;
        this.fovShape = [blockShape[0], this.nBlocks * blockShape[1]];
        this.origins = Uint32Array.from({ length: 2 * this.nBlocks }, (_, i) =>
            i % 2 === 0 ? 0 : ((i - 1) / 2) * blockShape[1]
        );
    }

    /** frees the GPU buffers now, instead of when they are collected */
    destroy() {
        super.destroy();
        this._seeds.destroy();
    }

    /** writes the n frames from firstFrame on to the FrameBands frames, from its slot slot on, modulo its slots */
    write(frames, firstFrame, n, slot) {
        const shader = this._shader("out_of_core/noise_frames", null, { random: true });
        setConstantsAndResources(
            shader,
            {
                block_width: this._blockShape[1],
                n_blocks: this.nBlocks,
                n_frames_padded: roundUp(this._nFrames, 4),
                ring_frames: frames.nSlots,
            },
            { 0: this._seeds, 1: frames.buffers }
        );
        shader.setUniform(2, new Uint32Array([firstFrame, n, slot, 0]));
        shader.setUniform(3, frames.getPixelBands());
        const encoder = this._newEncoder();
        for (let band = 0; band < frames.nBands; band++) {
            shader.encode(encoder, ...dispatchGrid(Math.ceil((n * frames.getBandPixels(band)) / 256)), 1, band);
        }
        this._submit(encoder);
    }
}

/**
 * masknmf's threshold_heuristic up to its percentiles, out of core: the spatial and temporal roughness statistics of
 * the rank 1 decompositions of N_SIMULATIONS blocks of standard normal noise of nFrames frames, the noise and the
 * random matrices of the compressor in VRAM for seed (getSeeds). The frames of the noise are generated in chunks of
 * chunkFrames frames, twice: for the sums of the first read (FirstRead, with gramBufferBytes) and the decompositions
 * (GramDecomposition), then for the temporal components (SecondRead) and their roughness. A block without components
 * has masknmf's one component of zeros, as in the compressor in VRAM. Returns [spatial, temporal] statistics, as
 * get_roughness_statistics of the Python version.
 */
export async function getRoughnessStatistics(nFrames, blockShape, seed, chunkFrames, gramBufferBytes = null) {
    const [, omegaSeed, noiseSeeds] = getSeeds(seed);
    const noise = new NoiseFrames(nFrames, blockShape, noiseSeeds.slice(0, N_SIMULATIONS));
    const nPixels = blockShape[0] * blockShape[1];
    const zeros = new Float32Array(noise.fovShape[0] * noise.fovShape[1]);
    const first = new FirstRead(nFrames, noise.fovShape, blockShape, zeros, omegaSeed, chunkFrames, {
        nColumns: SIMULATION_COLUMNS,
        origins: noise.origins,
        gramBufferBytes,
    });
    for (let start = 0; start < nFrames; start += chunkFrames) {
        const n = Math.min(chunkFrames, nFrames - start);
        noise.write(first.ring, start, n, start % first.ringFrames);
        await first.addRingFrames(n);
    }
    // the sums of the pixels of each block, its columns of the frames
    const pixelSums = await first.readPixelSums();
    const [height, width] = noise.fovShape;
    const blockSums = new Float64Array(noise.nBlocks * nPixels);
    for (let b = 0; b < noise.nBlocks; b++) {
        for (let p = 0; p < nPixels; p++) {
            const row = Math.floor(p / blockShape[1]);
            blockSums[b * nPixels + p] = pixelSums[row * width + b * blockShape[1] + (p % blockShape[1])];
        }
    }
    const ones = new Float64Array(noise.nBlocks * nPixels).fill(1);
    const decompositions = await new GramDecomposition().decompose(
        first,
        await first.readSketches(),
        await first.readOmegaSums(),
        blockSums,
        new Float64Array(noise.nBlocks * nPixels),
        ones,
        ones,
        nFrames,
        1
    );
    first.destroy();

    // the temporal components of the blocks, with the means of their rows removed, and their roughness sums
    const projections = decompositions.map(({ e }) => e);
    const second = new SecondRead(
        noise.fovShape,
        blockShape,
        noise.origins,
        zeros,
        zeros,
        new Float32Array(height * width).fill(1),
        projections
    );
    const offsets = Float32Array.from(decompositions.flatMap(({ c }) => Array.from(c)));
    const temporalSums = new TemporalSums(second.nRows);
    const frames = second.getChunkFrames(chunkFrames);
    for (let start = 0; start < nFrames; start += chunkFrames) {
        const n = Math.min(chunkFrames, nFrames - start);
        noise.write(frames, start, n, 0);
        const v = await second.project(n, start);
        for (let i = 0; i < v.length; i++) {
            v[i] -= offsets[i % second.nRows];
        }
        temporalSums.addChunk(v);
    }
    second.destroy();
    noise.destroy();

    // the statistics of the component of each block, float32 as the compressor in VRAM stores it
    const temporalRoughness = temporalSums.getRoughness();
    const spatialStatistics = [];
    const temporalStatistics = [];
    decompositions.forEach(({ spatial }, b) => {
        const k = spatial.length / nPixels;
        if (k === 0) {
            spatialStatistics.push(...getSpatialRoughness(new Float64Array(nPixels), 1, blockShape));
            temporalStatistics.push(0);
        } else {
            spatialStatistics.push(...getSpatialRoughness(spatial, k, blockShape));
            temporalStatistics.push(...temporalRoughness.subarray(second.rowPtr[b], second.rowPtr[b] + k));
        }
    });
    return [Float64Array.from(spatialStatistics), Float64Array.from(temporalStatistics)];
}
