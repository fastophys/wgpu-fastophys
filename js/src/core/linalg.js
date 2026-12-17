// Factorizations of one dense matrix at a time on the GPU, as python/w_fastophys/core/_linalg.py, for the ring model of
// the demixer: the Q of a QR (qr.wgsl) and the eigendecomposition of a symmetric matrix (jacobi_eigh.wgsl). Each is set
// up with setArguments and recorded with encode, as GEMM.

import { createEmptyBuffer, dispatchGrid, loadShader, setConstantsAndResources } from "./gpu.js";

// the WGSL files of QR and BlockJacobiEigh, for preloadShaders
export const LINALG_SHADERS = ["jacobi_eigh.wgsl", "qr.wgsl"];

/**
 * Q of the reduced QR of Y [n_cols, n_rows] in place, given as x = Y^T [n_rows, stride] whose row j is column j of Y,
 * by block classical Gram-Schmidt run twice (qr.wgsl): one dispatch per panel of 8 rows. The rows from
 * min(n_rows, n_cols) on are set to 0. stride is a multiple of 4 and the columns of x from n_cols on are 0. n_cols and
 * stride are pipeline constants, n_rows a uniform: a matrix with another number of rows only rewrites the uniform,
 * which the queue writes at once, so the commands of encode must be submitted before the next setArguments.
 */
export class QR {
    static panelRows = 8;

    constructor(label = "qr") {
        this._shader = loadShader("qr.wgsl", { label });
        this._x = null;
    }

    setArguments(x, nRows, nCols, stride) {
        if (stride % 4) {
            throw new Error(`the stride of x must be a multiple of 4, got ${stride}`);
        }
        const panelRows = QR.panelRows;
        const nUsed = Math.min(nRows, nCols);
        setConstantsAndResources(this._shader, { n_cols4: Math.ceil(nCols / 4), stride4: stride / 4 }, { 0: x });
        this._nPanels = Math.ceil(nUsed / panelRows);
        // a row for each panel that nCols rows have, the same number for every nRows
        const nPanelRows = Math.ceil(nCols / panelRows);
        this._shader.setUniform(
            1,
            Array.from({ length: nPanelRows }, (_, p) => new Uint32Array([panelRows * p, nUsed, 0, 0]))
        );
        this._x = x;
        // the bytes of the rows from nUsed on
        this._cleared = [4 * nUsed * stride, 4 * (nRows - nUsed) * stride];
    }

    encode(encoder) {
        for (let p = 0; p < this._nPanels; p++) {
            this._shader.encode(encoder, 1, 1, 1, p);
        }
        if (this._cleared[1] > 0) {
            encoder.clearBuffer(this._x, ...this._cleared);
        }
    }
}

/**
 * The eigenvalues, descending, and the eigenvectors of a symmetric matrix A [n, n], the top left of a buffer of row
 * stride aStride, by two-sided block Jacobi (jacobi_eigh.wgsl): the eigenvalues into values [n], the eigenvectors as
 * the rows of vectors [n, vectorsStride]. A sweep is n_blocks - 1 rounds of a dispatch of jacobi_local and one of
 * jacobi_update; the dispatches of the sweeps after the first sweep without a rotation do nothing, at most maxSweeps.
 * The sizes are uniforms and the buffers of the iteration have the size of the largest matrix: a matrix of another
 * size only rewrites the uniforms, which the queue writes at once, so the commands of encode must be submitted before
 * the next setArguments.
 *
 * maxSweeps: sweeps recorded by encode, localSweeps: Jacobi sweeps over the submatrix of a pair in each round
 */
export class BlockJacobiEigh {
    static entryPoints = ["jacobi_init", "jacobi_local", "jacobi_update", "jacobi_sort"];
    // the bindings of each entry point
    static bindings = {
        jacobi_init: [0, 1, 2, 4, 7],
        jacobi_local: [1, 3, 4, 7],
        jacobi_update: [1, 2, 3, 4, 7],
        jacobi_sort: [1, 2, 5, 6, 7],
    };

    // the rows of a block, and the rows of the largest matrix with its padding, as jacobi_eigh.wgsl
    static blockSize = 32;
    static maxNPad = 512;
    // rounds of a sweep of the largest matrix: the uniform row of round t of a sweep is at maxRounds sweep + t
    static maxRounds = this.maxNPad / this.blockSize - 1;

    constructor({ maxSweeps = 12, localSweeps = 1, label = "eigh" } = {}) {
        this._maxSweeps = maxSweeps;
        this._localSweeps = localSweeps;
        this._shaders = Object.fromEntries(
            BlockJacobiEigh.entryPoints.map((name) => [
                name,
                loadShader("jacobi_eigh.wgsl", { entryPoint: name, label: `${label} ${name}` }),
            ])
        );
        this._n = null;
        this._buffers = new Map();
    }

    _buffer(name, nbytes) {
        let buffer = this._buffers.get(name);
        if (buffer === undefined || buffer.size < nbytes) {
            buffer = createEmptyBuffer(nbytes);
            this._buffers.set(name, buffer);
        }
        return buffer;
    }

    setArguments(a, n, aStride, values, vectors, vectorsStride) {
        const { blockSize, maxNPad, maxRounds } = BlockJacobiEigh;
        const nBlocks = 2 * Math.ceil(n / (2 * blockSize));
        const nPad = nBlocks * blockSize;
        if (nPad > maxNPad) {
            throw new Error(`jacobi_eigh.wgsl sorts at most ${maxNPad} eigenvalues, got ${nPad} rows with the padding`);
        }
        this._nBlocks = nBlocks;
        this._nPad = nPad;
        const resources = {
            0: a,
            1: this._buffer("a", 4 * maxNPad ** 2),
            2: this._buffer("vt", 4 * maxNPad ** 2),
            3: this._buffer("rotations", 4 * (maxNPad / (2 * blockSize)) * (2 * blockSize) ** 2),
            4: this._buffer("state", 4 * (1 + this._maxSweeps)),
            5: values,
            6: vectors,
        };
        const sizes = [n, nBlocks, aStride, vectorsStride, 0, 0];
        const steps = [];
        for (let sweep = 0; sweep < this._maxSweeps; sweep++) {
            for (let t = 0; t < maxRounds; t++) {
                steps.push(new Uint32Array([sweep, t, ...sizes]));
            }
        }
        for (const [name, shader] of Object.entries(this._shaders)) {
            const bindings = BlockJacobiEigh.bindings[name].filter((i) => i < 7);
            setConstantsAndResources(
                shader,
                { local_sweeps: this._localSweeps },
                Object.fromEntries(bindings.map((i) => [i, resources[i]]))
            );
            // the rounds, or one row for jacobi_init and jacobi_sort
            shader.setUniform(7, name === "jacobi_local" || name === "jacobi_update" ? steps : steps[0]);
        }
        this._state = resources[4];
        this._n = n;
    }

    encode(encoder) {
        const nPairs = this._nBlocks / 2;
        encoder.clearBuffer(this._state);
        // one compute pass for the hundreds of dispatches
        const computePass = encoder.beginComputePass({ label: "eigh" });
        const nInitWorkgroups = Math.ceil((this._nPad * this._nPad) / 256);
        this._shaders.jacobi_init.encodeInPass(computePass, ...dispatchGrid(nInitWorkgroups));
        for (let sweep = 0; sweep < this._maxSweeps; sweep++) {
            for (let t = 0; t < this._nBlocks - 1; t++) {
                const entry = BlockJacobiEigh.maxRounds * sweep + t;
                this._shaders.jacobi_local.encodeInPass(computePass, nPairs, 1, 1, entry);
                this._shaders.jacobi_update.encodeInPass(computePass, 2 * nPairs * nPairs, 1, 1, entry);
            }
        }
        this._shaders.jacobi_sort.encodeInPass(computePass, 1);
        computePass.end();
    }

    /**
     * [1 + max_sweeps] u32: the bits of the largest diagonal entry of A, then whether each sweep of the last encode
     * rotated
     */
    get state() {
        return this._state;
    }
}
