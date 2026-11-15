// The compressed frames of the viewer, as project/_compression.py and project/_viewer.py compute them: U stored as one
// dense tile per cell (computeCellTiles, CompressionBuffers) and frame t of masknmf's PMD array without rescaling,
// U V[:, t], computed by demixing_frames.wgsl into a texture (DemixingFrames). Without signals, so its AC and residual
// textures are not shown.

import { createBuffer, createEmptyBuffer, getDevice, loadShader, roundUp, setConstantsAndResources } from "./gpu.js";

// the WGSL files of DemixingFrames, for preloadShaders
export const FRAMES_SHADERS = ["demixing_frames.wgsl"];

function gcd(a, b) {
    while (b !== 0) {
        [a, b] = [b, a % b];
    }
    return a;
}

/**
 * The sparse spatial matrix U [n_pixels, rank] (coalesced COO, pixels row-major, see Compressor.compress) as one dense
 * tile per cell. Each column of U is supported on one block of pixels and the blocks overlap. Every pixel of a cell, a
 * square whose side is the gcd of the block starts, block sizes and fov dimensions, lies in the same set of blocks, so
 * all pixels of a cell are supported on the same columns of U.
 *
 * Returns the side of a cell in pixels, cellColPtr [n_cells + 1] the start of each cell's columns in cellCols,
 * cellCols [n_tile_cols] the column of U of each tile column, and tiles [n_tile_cols * cell_size**2], the values of
 * each tile column contiguous, the pixels of a cell in row-major order
 */
export function computeCellTiles({ rows, cols, values }, rank, [height, width]) {
    // the block (row, col, row_end, col_end) that supports each column of U, ends exclusive
    const rects = new Int32Array(4 * rank);
    for (let c = 0; c < rank; c++) {
        rects.set([height, width, 0, 0], 4 * c);
    }
    for (let entry = 0; entry < rows.length; entry++) {
        const y = Math.floor(rows[entry] / width);
        const x = rows[entry] % width;
        const r = 4 * cols[entry];
        rects[r] = Math.min(rects[r], y);
        rects[r + 1] = Math.min(rects[r + 1], x);
        rects[r + 2] = Math.max(rects[r + 2], y + 1);
        rects[r + 3] = Math.max(rects[r + 3], x + 1);
    }
    let cellSize = gcd(height, width);
    for (let c = 0; c < rank; c++) {
        const [y, x, yEnd, xEnd] = rects.subarray(4 * c, 4 * c + 4);
        cellSize = [y, x, yEnd - y, xEnd - x].reduce(gcd, cellSize);
    }

    const nCellsX = width / cellSize;
    const nCells = (height / cellSize) * nCellsX;
    const nCellPixels = cellSize ** 2;

    // one tile column for each (cell, column of U) pair, sorted by cell, then column
    const keys = new Uint32Array(rows.length);
    for (let entry = 0; entry < rows.length; entry++) {
        const y = Math.floor(rows[entry] / width);
        const x = rows[entry] % width;
        keys[entry] = (Math.floor(y / cellSize) * nCellsX + Math.floor(x / cellSize)) * rank + cols[entry];
    }
    const sorted = keys.slice().sort();
    const tileKeys = [];
    for (let i = 0; i < sorted.length; i += nCellPixels) {
        if (sorted[i] !== sorted[i + nCellPixels - 1] || sorted[i + nCellPixels] === sorted[i]) {
            throw new Error("the pixels of a cell are not supported on the same set of columns of U");
        }
        tileKeys.push(sorted[i]);
    }

    const cellColPtr = new Uint32Array(nCells + 1);
    const cellCols = new Uint32Array(tileKeys.length);
    tileKeys.forEach((key, tile) => {
        cellColPtr[Math.floor(key / rank) + 1]++;
        cellCols[tile] = key % rank;
    });
    for (let cell = 0; cell < nCells; cell++) {
        cellColPtr[cell + 1] += cellColPtr[cell];
    }

    // the tile column of each entry, by binary search of its key
    const tiles = new Float32Array(tileKeys.length * nCellPixels);
    for (let entry = 0; entry < rows.length; entry++) {
        let low = 0;
        let high = tileKeys.length - 1;
        while (low < high) {
            const middle = (low + high) >> 1;
            if (tileKeys[middle] < keys[entry]) {
                low = middle + 1;
            } else {
                high = middle;
            }
        }
        const y = Math.floor(rows[entry] / width);
        const x = rows[entry] % width;
        tiles[low * nCellPixels + (y % cellSize) * cellSize + (x % cellSize)] = values[entry];
    }
    return { cellSize, cellColPtr, cellCols, tiles };
}

/** The buffers of the compression that the frames read: U as cell tiles (see computeCellTiles) and V */
export class CompressionBuffers {
    /** compression: the result of Compressor.compress */
    constructor(compression) {
        const [nFrames, height, width] = compression.shape;
        this.fovShape = [height, width];
        this.nFrames = nFrames;
        this.rank = compression.rank;

        const { cellSize, cellColPtr, cellCols, tiles } = computeCellTiles(compression.u, this.rank, this.fovShape);
        // the kernels process 4 horizontally adjacent pixels of a cell per invocation
        if (cellSize % 4 !== 0) {
            throw new Error(`cell size must be a multiple of 4, got: ${cellSize}`);
        }
        this.cellSize = cellSize;
        // number of cells along (height, width)
        this.nCells = [height / cellSize, width / cellSize];
        let maxCellCols = 0;
        for (let cell = 0; cell + 1 < cellColPtr.length; cell++) {
            maxCellCols = Math.max(maxCellCols, cellColPtr[cell + 1] - cellColPtr[cell]);
        }
        // max number of columns of U that support a cell
        this.maxCellCols = maxCellCols;
        this.cellColPtr = createBuffer(cellColPtr);
        this.cellCols = createBuffer(cellCols);
        this.tiles = createBuffer(tiles);

        // time padded to a multiple of 4 so rows of V can be read with vec4 loads
        this.nFramesPadded = roundUp(nFrames, 4);
        const v = new Float32Array(this.rank * this.nFramesPadded);
        for (let k = 0; k < this.rank; k++) {
            v.set(compression.v.subarray(k * nFrames, (k + 1) * nFrames), k * this.nFramesPadded);
        }
        // V, [rank, n_frames_padded]
        this.temporalCompressed = createBuffer(v);
    }
}

/**
 * Frame t of masknmf's PMD array without rescaling, U V[:, t], computed by demixing_frames.wgsl into the r32float
 * texture pmd, which the viewer shows. The kernel also writes the AC and residual frames, a c[t] and
 * U V[:, t] - U x - a c[t] - b, into textures of their own; without signals they are 0 and the PMD frame.
 */
export class DemixingFrames {
    constructor(compression) {
        const device = getDevice();
        const [height, width] = compression.fovShape;
        this._compression = compression;
        const [pmd, ac, residual] = [0, 1, 2].map(() =>
            device.createTexture({
                size: [width, height],
                format: "r32float",
                usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC,
            })
        );
        this.pmd = pmd;

        this._demixingFrames = loadShader("demixing_frames.wgsl");
        setConstantsAndResources(
            this._demixingFrames,
            {
                cell_size: compression.cellSize,
                n_cells_x: compression.nCells[1],
                n_frames_padded: compression.nFramesPadded,
                max_cell_cols: compression.maxCellCols,
            },
            {
                0: compression.cellColPtr,
                1: compression.cellCols,
                2: compression.tiles,
                3: compression.temporalCompressed,
                // the ring term of the frame on the columns of U, 0 without a ring term
                5: createEmptyBuffer(4 * compression.rank),
                // a without entries and b = 0, the buffers for no signals
                6: createEmptyBuffer(4 * (height * width + 1)),
                7: createEmptyBuffer(0),
                8: createEmptyBuffer(0),
                9: createEmptyBuffer(0),
                10: createEmptyBuffer(0),
                11: createEmptyBuffer(4 * height * width),
                12: pmd,
                13: ac,
                14: residual,
            }
        );
        this._t = 0;
        this._computeFrame();
    }

    /** get or set the frame index */
    get t() {
        return this._t;
    }

    set t(value) {
        this._t = value;
        this._computeFrame();
    }

    /** min and max of the PMD frames over nSamples frames spread across the movie, then frame 0 again */
    async computeVminVmax(nSamples = 10) {
        let vmin = Infinity;
        let vmax = -Infinity;
        const nFrames = this._compression.nFrames;
        for (let i = 0; i < nSamples; i++) {
            this.t = Math.trunc(i * ((nFrames - 1) / (nSamples - 1)));
            for (const value of await this.getFrame()) {
                vmin = Math.min(vmin, value);
                vmax = Math.max(vmax, value);
            }
        }
        this.t = 0;
        return [vmin, vmax];
    }

    /** frame t into the textures */
    _computeFrame() {
        const device = getDevice();
        const [nCellsY, nCellsX] = this._compression.nCells;
        this._demixingFrames.setUniform(4, new Uint32Array([this._t]));
        const encoder = device.createCommandEncoder();
        this._demixingFrames.encode(encoder, nCellsX, nCellsY);
        device.queue.submit([encoder.finish()]);
    }

    /** the current PMD frame [height * width], copied back from the GPU */
    async getFrame() {
        const device = getDevice();
        const [height, width] = this._compression.fovShape;
        // rows of the copy at a multiple of 256 bytes
        const bytesPerRow = roundUp(4 * width, 256);
        const staging = device.createBuffer({
            size: bytesPerRow * height,
            usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
        });
        const encoder = device.createCommandEncoder();
        encoder.copyTextureToBuffer({ texture: this.pmd }, { buffer: staging, bytesPerRow }, [width, height]);
        device.queue.submit([encoder.finish()]);
        await staging.mapAsync(GPUMapMode.READ);
        const mapped = new Float32Array(staging.getMappedRange());
        const frame = new Float32Array(height * width);
        for (let y = 0; y < height; y++) {
            frame.set(mapped.subarray((y * bytesPerRow) / 4, (y * bytesPerRow) / 4 + width), y * width);
        }
        staging.destroy();
        return frame;
    }
}
