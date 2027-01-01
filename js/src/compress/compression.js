// The compression on the GPU, as python/w_fastophys/compress/_buffers.py: U and its local projector as one dense tile
// per cell (computeCellTiles), the blocks of pixels that support the columns of U (computeBlocks), and V and the images
// (CompressionBuffers).

import { createBuffer, getDevice, roundUp } from "../core/gpu.js";
import { bincount, getLargestGroup, getPointers } from "../core/arrays.js";

// the side of a cell in pixels, see computeCellTiles: the kernels of the cells (the *_bounds.wgsl kernels) take 4
// horizontally adjacent pixels of a cell per invocation
export const CELL_SIZE = 16;

/**
 * the block (row, col, row_end, col_end), ends exclusive, that supports each column of U [rank * 4], from the entries
 * of U, pixels in row-major order
 */
export function getColumnBlocks({ rows, cols }, rank, [height, width]) {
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
    return rects;
}

/** callback(cell) for each cell that the block of column c touches, its block in rects (getColumnBlocks) */
function forEachColumnCell(rects, c, nCellsX, callback) {
    const [y, x, yEnd, xEnd] = rects.subarray(4 * c, 4 * c + 4);
    for (let cellY = Math.floor(y / CELL_SIZE); cellY <= Math.floor((yEnd - 1) / CELL_SIZE); cellY++) {
        for (let cellX = Math.floor(x / CELL_SIZE); cellX <= Math.floor((xEnd - 1) / CELL_SIZE); cellX++) {
            callback(cellY * nCellsX + cellX);
        }
    }
}

/**
 * the number of columns of U of each cell [n_cells], those whose block touches it, the block of each column in rects
 * (getColumnBlocks), the cells of computeCellTiles
 */
export function getCellColumnCounts(rects, rank, [height, width]) {
    const nCellsX = Math.ceil(width / CELL_SIZE);
    const counts = new Uint32Array(Math.ceil(height / CELL_SIZE) * nCellsX);
    for (let c = 0; c < rank; c++) {
        forEachColumnCell(rects, c, nCellsX, (cell) => counts[cell]++);
    }
    return counts;
}

/**
 * Sparse matrices with the entries of U [n_pixels, rank] (coalesced COO, pixels row-major, see Compressor.compress) as
 * one dense tile per cell, for each array of valueArrays the values of the entries (U and its local projector). The
 * cells are squares of CELL_SIZE pixels from the top left pixel of the field of view, and the last row and column of
 * cells extend past it, so that the cells of any field of view have this size. The Python version takes the gcd of the
 * block starts, block sizes and fov dimensions instead, whose cells lie in the same blocks. Each column of U is
 * supported on one block of pixels, and the columns of a cell are all columns of each block that touches it, in order.
 * A tile column holds the values of its column at the pixels of the cell, 0 outside its block and outside the field of
 * view. On a field of view whose Python cells have CELL_SIZE pixels, the tiles are the same.
 *
 * Returns cellColPtr [n_cells + 1] the start of each cell's columns in cellCols, cellCols [n_tile_cols] the column of U
 * of each tile column, and tiles, for each array of valueArrays [n_tile_cols * CELL_SIZE**2], the values of each tile
 * column contiguous, the pixels of a cell in row-major order
 */
export function computeCellTiles({ rows, cols }, valueArrays, rank, [height, width]) {
    const rects = getColumnBlocks({ rows, cols }, rank, [height, width]);
    const nCellsX = Math.ceil(width / CELL_SIZE);
    const nCells = Math.ceil(height / CELL_SIZE) * nCellsX;
    const nCellPixels = CELL_SIZE ** 2;

    // the columns of each cell, those whose block touches it, in order
    const counts = getCellColumnCounts(rects, rank, [height, width]);
    const cellColPtr = getPointers(counts);
    const cellCols = new Uint32Array(cellColPtr[nCells]);
    const next = cellColPtr.slice(0, -1);
    for (let c = 0; c < rank; c++) {
        forEachColumnCell(rects, c, nCellsX, (cell) => {
            cellCols[next[cell]++] = c;
        });
    }

    // the tile column of each entry, by binary search of its column among those of its cell
    const tiles = valueArrays.map(() => new Float32Array(cellCols.length * nCellPixels));
    for (let entry = 0; entry < rows.length; entry++) {
        const y = Math.floor(rows[entry] / width);
        const x = rows[entry] % width;
        const cell = Math.floor(y / CELL_SIZE) * nCellsX + Math.floor(x / CELL_SIZE);
        let low = cellColPtr[cell];
        let high = cellColPtr[cell + 1] - 1;
        while (low < high) {
            const middle = (low + high) >> 1;
            if (cellCols[middle] < cols[entry]) {
                low = middle + 1;
            } else {
                high = middle;
            }
        }
        const index = low * nCellPixels + (y % CELL_SIZE) * CELL_SIZE + (x % CELL_SIZE);
        valueArrays.forEach((values, m) => {
            tiles[m][index] = values[entry];
        });
    }
    return { cellColPtr, cellCols, tiles };
}

/**
 * The columns of U grouped by the block that supports them, blocks numbered in the order of their first column, the
 * columns of a block consecutive. Returns blockColPtr [n_blocks + 1] (the columns of block b are
 * blockColPtr[b]:blockColPtr[b + 1]), colBlock [rank] the block of each column, and blockRects [n_blocks * 4], the
 * (row, col, row_end, col_end) of each block, ends exclusive
 */
export function computeBlocks(u, rank, fovShape) {
    const rects = getColumnBlocks(u, rank, fovShape);
    const blocks = new Map();
    const colBlock = new Uint32Array(rank);
    for (let c = 0; c < rank; c++) {
        const key = rects.subarray(4 * c, 4 * c + 4).join(",");
        if (!blocks.has(key)) {
            blocks.set(key, blocks.size);
        }
        colBlock[c] = blocks.get(key);
        if (c > 0 && colBlock[c] < colBlock[c - 1]) {
            throw new Error("the columns of U that belong to one block must be contiguous");
        }
    }
    const blockColPtr = getPointers(bincount(colBlock, blocks.size));
    const blockRects = new Uint32Array(4 * blocks.size);
    for (let b = 0; b < blocks.size; b++) {
        blockRects.set(rects.subarray(4 * blockColPtr[b], 4 * blockColPtr[b] + 4), 4 * b);
    }
    return { blockColPtr, colBlock, blockRects };
}

/**
 * V [rank, n_frames] row-major on the GPU, [rank, n_frames_padded] with each row padded with zeros to n_frames_padded
 * values, a multiple of 4, so that rows of V can be read with vec4 loads. Throws if V does not fit in one buffer of the
 * device, whose kernels bind it whole
 */
export function createTemporalBuffer(v, rank, nFrames) {
    const nFramesPadded = roundUp(nFrames, 4);
    const { maxBufferSize, maxStorageBufferBindingSize } = getDevice().limits;
    const [bytes, limit] = [4 * rank * nFramesPadded, Math.min(maxBufferSize, maxStorageBufferBindingSize)];
    if (bytes > limit) {
        const gib = (n) => `${(n / 2 ** 30).toFixed(2)} GiB`;
        throw new Error(
            `V of rank ${rank} and ${nFrames} frames needs ${gib(bytes)} in one buffer, this browser allows ` +
                `${gib(limit)}: compress fewer frames or with fewer components`
        );
    }
    const padded = new Float32Array(rank * nFramesPadded);
    for (let k = 0; k < rank; k++) {
        padded.set(v.subarray(k * nFrames, (k + 1) * nFrames), k * nFramesPadded);
    }
    return createBuffer(padded);
}

/**
 * The compression on the GPU: U and its local projector as cell tiles (spatialCompressed,
 * spatialCompressedLocalProjector: { cellColPtr, cellCols, tiles }, see computeCellTiles), the blocks of the columns of
 * U (see computeBlocks), V [rank, n_frames_padded] (temporalCompressed), the mean image and the noise image
 * (noiseVarianceImage, masknmf's name for the noise std image), as CompressionBuffers of
 * python/w_fastophys/compress/_buffers.py
 */
export class CompressionBuffers {
    /** compression: the result of Compressor.compress, or with v null for U alone (temporalCompressed null) */
    constructor(compression) {
        const [nFrames, height, width] = compression.shape;
        // (height, width) of the field of view
        this.fovShape = [height, width];
        this.nFrames = nFrames;
        // the number of columns of U
        this.rank = compression.rank;

        const { cellColPtr, cellCols, tiles } = computeCellTiles(
            compression.u,
            [compression.u.values, compression.uLocalProjector],
            this.rank,
            this.fovShape
        );
        this.cellSize = CELL_SIZE;
        // the number of cells along (height, width), the last ones extending past the field of view
        this.nCells = [Math.ceil(height / CELL_SIZE), Math.ceil(width / CELL_SIZE)];
        // the largest number of columns of U that support a cell
        this.maxCellCols = getLargestGroup(cellColPtr);
        // the length of the rows of values of the pixels, n_pixels rounded up to a multiple of 4 for the kernels that
        // read them as vec4s (gemm_nt.wgsl), the values past the pixels 0
        this.nPixelsPadded = roundUp(height * width, 4);

        const { blockColPtr, colBlock, blockRects } = computeBlocks(compression.u, this.rank, this.fovShape);
        // the columns of a cell are all columns of each block that touches the cell, a block's columns consecutive and
        // in order: spatial_hals_bounds.wgsl walks the columns of a cell one block at a time,
        // temporal_hals_w_bounds.wgsl reads a block's columns from where the first one is
        for (let cell = 0; cell + 1 < cellColPtr.length; cell++) {
            let k = cellColPtr[cell];
            while (k < cellColPtr[cell + 1]) {
                const block = colBlock[cellCols[k]];
                for (let c = blockColPtr[block]; c < blockColPtr[block + 1]; c++, k++) {
                    if (k >= cellColPtr[cell + 1] || cellCols[k] !== c) {
                        throw new Error("the columns of U of a block must all be columns of each cell of the block");
                    }
                }
            }
        }
        // kept on the host to build the signal structures, see getCellStructure and getBlockStructure
        this._cellStructure = [cellColPtr, cellCols];
        this._blockStructure = [blockColPtr, colBlock, blockRects];
        // the number of blocks, the largest number of columns of U of a block and of cells that a block touches
        this.nBlocks = blockRects.length / 4;
        this.maxBlockCols = getLargestGroup(blockColPtr);
        let maxBlockCells = 0;
        for (let b = 0; b < this.nBlocks; b++) {
            const [row, col, rowEnd, colEnd] = blockRects.subarray(4 * b, 4 * b + 4);
            const cellRows = Math.floor((rowEnd - 1) / CELL_SIZE) - Math.floor(row / CELL_SIZE) + 1;
            const cellCols = Math.floor((colEnd - 1) / CELL_SIZE) - Math.floor(col / CELL_SIZE) + 1;
            maxBlockCells = Math.max(maxBlockCells, cellRows * cellCols);
        }
        this.maxBlockCells = maxBlockCells;

        this.blockColPtr = createBuffer(blockColPtr);
        this.colBlock = createBuffer(colBlock);
        this.blockRects = createBuffer(blockRects);
        // both matrices share the cell structure
        const cellColPtrBuffer = createBuffer(cellColPtr);
        const cellColsBuffer = createBuffer(cellCols);
        this.spatialCompressed = { cellColPtr: cellColPtrBuffer, cellCols: cellColsBuffer, tiles: createBuffer(tiles[0]) };
        this.spatialCompressedLocalProjector = {
            cellColPtr: cellColPtrBuffer,
            cellCols: cellColsBuffer,
            tiles: createBuffer(tiles[1]),
        };

        // time padded to a multiple of 4 so rows of V can be read with vec4 loads; no V for an out-of-core compression
        this.nFramesPadded = roundUp(nFrames, 4);
        this.temporalCompressed =
            compression.v === null ? null : createTemporalBuffer(compression.v, this.rank, nFrames);
        this.meanImage = createBuffer(compression.meanImage);
        this.noiseVarianceImage = createBuffer(compression.noiseStdImage);
    }

    /** host copies of [cellColPtr, cellCols], see computeCellTiles */
    getCellStructure() {
        return this._cellStructure;
    }

    /** host copies of [blockColPtr, colBlock, blockRects], see computeBlocks */
    getBlockStructure() {
        return this._blockStructure;
    }

    /**
     * the compression with U, its local projector and their structures of this one, the temporal buffer
     * temporalCompressed [rank, n_frames_padded] and the images meanImage and noiseImage [height * width], as the
     * filters of a compression make them (filters.js), of nFrames frames if given, else of the frames of this one
     */
    withTemporal(temporalCompressed, meanImage, noiseImage, nFrames = null) {
        const compression = Object.assign(Object.create(CompressionBuffers.prototype), this);
        compression.temporalCompressed = temporalCompressed;
        if (nFrames !== null) {
            compression.nFrames = nFrames;
            compression.nFramesPadded = roundUp(nFrames, 4);
        }
        compression.meanImage = createBuffer(meanImage);
        compression.noiseVarianceImage = createBuffer(noiseImage);
        return compression;
    }
}
