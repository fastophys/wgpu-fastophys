// The compression on the GPU, as python/w_uphoria/compress/_buffers.py: U and its local projector as one dense tile
// per cell (computeCellTiles), the blocks of pixels that support the columns of U (computeBlocks), and V and the images
// (CompressionBuffers).

import { createBuffer, roundUp } from "../core/gpu.js";
import { bincount, gcd, getLargestGroup, getPointers } from "../core/arrays.js";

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

/**
 * Sparse matrices with the entries of U [n_pixels, rank] (coalesced COO, pixels row-major, see Compressor.compress) as
 * one dense tile per cell, for each array of valueArrays the values of the entries (U and its local projector). Each
 * column of U is supported on one block of pixels and the blocks overlap. Every pixel of a cell, a square whose side is
 * the gcd of the block starts, block sizes and fov dimensions, lies in the same set of blocks, so all pixels of a cell
 * are supported on the same columns of U.
 *
 * Returns the side of a cell in pixels, cellColPtr [n_cells + 1] the start of each cell's columns in cellCols,
 * cellCols [n_tile_cols] the column of U of each tile column, and tiles, for each array of valueArrays
 * [n_tile_cols * cell_size**2], the values of each tile column contiguous, the pixels of a cell in row-major order
 */
export function computeCellTiles({ rows, cols }, valueArrays, rank, [height, width]) {
    const rects = getColumnBlocks({ rows, cols }, rank, [height, width]);
    let cellSize = gcd(height, width);
    for (let c = 0; c < rank; c++) {
        const [y, x, yEnd, xEnd] = rects.subarray(4 * c, 4 * c + 4);
        cellSize = [y, x, yEnd - y, xEnd - x].reduce(gcd, cellSize);
    }

    const nCellsX = width / cellSize;
    const nCells = (height / cellSize) * nCellsX;
    const nCellPixels = cellSize ** 2;

    // one tile column for each (cell, column of U) pair, sorted by cell, then column
    const keys = new Float64Array(rows.length);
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
    const tiles = valueArrays.map(() => new Float32Array(tileKeys.length * nCellPixels));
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
        const index = low * nCellPixels + (y % cellSize) * cellSize + (x % cellSize);
        valueArrays.forEach((values, m) => {
            tiles[m][index] = values[entry];
        });
    }
    return { cellSize, cellColPtr, cellCols, tiles };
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
 * The compression on the GPU: U and its local projector as cell tiles (spatialCompressed,
 * spatialCompressedLocalProjector: { cellColPtr, cellCols, tiles }, see computeCellTiles), the blocks of the columns of
 * U (see computeBlocks), V [rank, n_frames_padded] (temporalCompressed), the mean image and the noise image
 * (noiseVarianceImage, masknmf's name for the noise std image), as CompressionBuffers of
 * python/w_uphoria/compress/_buffers.py
 */
export class CompressionBuffers {
    /** compression: the result of Compressor.compress */
    constructor(compression) {
        const [nFrames, height, width] = compression.shape;
        // (height, width) of the field of view
        this.fovShape = [height, width];
        this.nFrames = nFrames;
        // the number of columns of U
        this.rank = compression.rank;

        const { cellSize, cellColPtr, cellCols, tiles } = computeCellTiles(
            compression.u,
            [compression.u.values, compression.uLocalProjector],
            this.rank,
            this.fovShape
        );
        // the kernels process 4 horizontally adjacent pixels of a cell per invocation
        if (cellSize % 4 !== 0) {
            throw new Error(`cell size must be a multiple of 4, got: ${cellSize}`);
        }
        this.cellSize = cellSize;
        // the number of cells along (height, width)
        this.nCells = [height / cellSize, width / cellSize];
        // the largest number of columns of U that support a cell
        this.maxCellCols = getLargestGroup(cellColPtr);

        const { blockColPtr, colBlock, blockRects } = computeBlocks(compression.u, this.rank, this.fovShape);
        // the columns of a cell are all columns of each block that contains the cell, a block's columns consecutive
        // and in order: spatial_hals.wgsl walks the columns of a cell one block at a time, temporal_hals_w.wgsl reads a
        // block's columns from where the first one is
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
        // the number of blocks, the largest number of columns of U of a block and of cells of a block
        this.nBlocks = blockRects.length / 4;
        this.maxBlockCols = getLargestGroup(blockColPtr);
        let maxBlockCells = 0;
        for (let b = 0; b < this.nBlocks; b++) {
            const [row, col, rowEnd, colEnd] = blockRects.subarray(4 * b, 4 * b + 4);
            maxBlockCells = Math.max(
                maxBlockCells,
                Math.floor((rowEnd - row) / cellSize) * Math.floor((colEnd - col) / cellSize)
            );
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

        // time padded to a multiple of 4 so rows of V can be read with vec4 loads
        this.nFramesPadded = roundUp(nFrames, 4);
        const v = new Float32Array(this.rank * this.nFramesPadded);
        for (let k = 0; k < this.rank; k++) {
            v.set(compression.v.subarray(k * nFrames, (k + 1) * nFrames), k * this.nFramesPadded);
        }
        this.temporalCompressed = createBuffer(v);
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
}
