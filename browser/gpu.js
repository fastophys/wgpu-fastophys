// The WebGPU helpers of project/_hals.py and project/_spmv.py for the ported computations: the shared device, buffers,
// shaders from the WGSL files of project/, ComputeShader, GPUComputation and GEMM

let device = null;

/** the device that the computations and three.js share, set once before any computation */
export function setDevice(value) {
    device = value;
}

export function getDevice() {
    return device;
}

const shaderSources = new Map();

/** fetches the WGSL files of project/ that loadShader takes, so that loadShader is synchronous like the Python one */
export async function preloadShaders(filenames) {
    await Promise.all(
        filenames
            .filter((filename) => !shaderSources.has(filename))
            .map(async (filename) => {
                const response = await fetch(new URL(`../project/${filename}`, import.meta.url));
                if (!response.ok) {
                    throw new Error(`could not load ${filename}: ${response.status}`);
                }
                shaderSources.set(filename, await response.text());
            })
    );
}

function getShaderSource(filename) {
    const source = shaderSources.get(filename);
    if (source === undefined) {
        throw new Error(`${filename} was not preloaded, see preloadShaders`);
    }
    return source;
}

/** n rounded up to a multiple of m */
export function roundUp(n, m) {
    return Math.ceil(n / m) * m;
}

// the movie is stored in tiles of TILE_WIDTH pixels of a row, see project/_motion_correction.py
export const TILE_WIDTH = 16;

/** the pixels of a row of a movie in tiles, width rounded up to a multiple of TILE_WIDTH */
export function getTiledWidth(width) {
    return roundUp(width, TILE_WIDTH);
}

/** 2D dispatch for n workgroups, index them with wid.y * nwg.x + wid.x */
export function dispatchGrid(n, limit = 65535) {
    const nx = Math.min(n, limit);
    return [nx, Math.ceil(n / nx)];
}

/** zero-initialized storage buffer that can also be read back and copied to, at least 16 bytes so empty arrays can be bound */
export function createEmptyBuffer(nbytes) {
    return device.createBuffer({
        size: Math.max(roundUp(nbytes, 16), 16),
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
    });
}

/** storage buffer with the data of a typed array, see createEmptyBuffer */
export function createBuffer(data) {
    const buffer = createEmptyBuffer(data.byteLength);
    if (data.byteLength > 0) {
        device.queue.writeBuffer(buffer, 0, data);
    }
    return buffer;
}

/**
 * buffer if it has at least nbytes, otherwise a new empty buffer: of nbytes if buffer is null, otherwise of
 * 1.5 * nbytes so that a buffer whose size changes often is not reallocated every time, at most the storage binding
 * size, since buffers are bound whole
 */
export function checkBufferSize(buffer, nbytes) {
    if (buffer && buffer.size >= nbytes) {
        return buffer;
    }
    const grown = Math.min(Math.floor((3 * nbytes) / 2), device.limits.maxStorageBufferBindingSize);
    return createEmptyBuffer(buffer ? Math.max(grown, nbytes) : nbytes);
}

/** the first length values of buffer as an arrayType (Float32Array, Uint32Array, ...), copied back from the GPU */
export async function readBuffer(buffer, arrayType, length) {
    if (length === 0) {
        return new arrayType(0);
    }
    const nbytes = roundUp(length * arrayType.BYTES_PER_ELEMENT, 4);
    const staging = device.createBuffer({ size: nbytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const encoder = device.createCommandEncoder();
    encoder.copyBufferToBuffer(buffer, 0, staging, 0, nbytes);
    device.queue.submit([encoder.finish()]);
    await staging.mapAsync(GPUMapMode.READ);
    const data = new arrayType(staging.getMappedRange().slice(0), 0, length);
    staging.destroy();
    return data;
}

/**
 * the first length values of each [buffer, arrayType, length] of reads, copied back from the GPU through one buffer, the
 * copies submitted before the first await, so that they follow the commands submitted before the call
 */
export async function readBuffers(reads) {
    const sizes = reads.map(([, arrayType, length]) => roundUp(length * arrayType.BYTES_PER_ELEMENT, 4));
    const offsets = sizes.map((_, i) => sizes.slice(0, i).reduce((total, size) => total + size, 0));
    const total = offsets.at(-1) + sizes.at(-1);
    const staging = device.createBuffer({ size: Math.max(total, 4), usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const encoder = device.createCommandEncoder();
    reads.forEach(([buffer], i) => {
        if (sizes[i] > 0) {
            encoder.copyBufferToBuffer(buffer, 0, staging, offsets[i], sizes[i]);
        }
    });
    device.queue.submit([encoder.finish()]);
    await staging.mapAsync(GPUMapMode.READ);
    const mapped = staging.getMappedRange();
    const data = reads.map(
        ([, arrayType, length], i) =>
            new arrayType(mapped.slice(offsets[i], offsets[i] + length * arrayType.BYTES_PER_ELEMENT))
    );
    staging.destroy();
    return data;
}

/**
 * ComputeShader from a wgsl file of project/, optionally with the workgroup_sum and workgroup_max helpers of
 * reductions.wgsl and with the standard_normal generator of random.wgsl
 */
export function loadShader(filename, { entryPoint = null, reductions = false, label = null, random = false } = {}) {
    let wgsl = getShaderSource(filename);
    if (reductions) {
        wgsl = getShaderSource("reductions.wgsl") + wgsl;
    }
    if (random) {
        wgsl = getShaderSource("random.wgsl") + wgsl;
    }
    return new ComputeShader(wgsl, { entryPoint: entryPoint ?? filename.replace(/\.wgsl$/, ""), label });
}

/** the pipeline is only recreated if a constant changed, the bind group if a resource changed */
export function setConstantsAndResources(shader, constants, resources) {
    for (const [name, value] of Object.entries(constants)) {
        shader.setConstant(name, value);
    }
    for (const [index, resource] of Object.entries(resources)) {
        shader.setResource(Number(index), resource);
    }
}

// size and alignment of the WGSL types of workgroup variables other than arrays
const TYPE_SIZE_AND_ALIGNMENT = {
    f32: [4, 4],
    u32: [4, 4],
    i32: [4, 4],
    "atomic<u32>": [4, 4],
    "atomic<i32>": [4, 4],
    "vec2<f32>": [8, 8],
    "vec4<f32>": [16, 16],
    "vec4<u32>": [16, 16],
};

/**
 * workgroup memory of a shader module with the given override constants, in bytes, counted as the WebGPU spec does:
 * the size of each var<workgroup> rounded up to 16, for all of them, whether the entry point uses them or not
 */
export function getWorkgroupStorageSize(wgsl, constants) {
    const code = wgsl.replace(/\/\/.*/g, "");
    const expressions = new Map(
        [...code.matchAll(/\b(?:const|override)\s+(\w+)[^=;]*=([^;]*);/g)].map((match) => [match[1], match[2]])
    );
    const values = new Map(Object.entries(constants).map(([name, value]) => [name, Number(value)]));

    // the integer expressions of array sizes: + - * /, parentheses, max, min, constants and integer literals
    const evaluate = (expression) => {
        const tokens = expression.match(/\d+[iu]?|\w+|[-+*/(),]/g);
        let position = 0;
        const parseSum = () => {
            let value = parseProduct();
            while (tokens[position] === "+" || tokens[position] === "-") {
                value = tokens[position++] === "+" ? value + parseProduct() : value - parseProduct();
            }
            return value;
        };
        const parseProduct = () => {
            let value = parseFactor();
            while (tokens[position] === "*" || tokens[position] === "/") {
                value = tokens[position++] === "*" ? value * parseFactor() : Math.trunc(value / parseFactor());
            }
            return value;
        };
        const parseFactor = () => {
            const token = tokens[position++];
            if (token === "(") {
                const value = parseSum();
                position++;
                return value;
            }
            if (/^\d/.test(token)) {
                return parseInt(token, 10);
            }
            if (token === "max" || token === "min") {
                position++;
                const first = parseSum();
                position++;
                const second = parseSum();
                position++;
                return Math[token](first, second);
            }
            if (!values.has(token)) {
                if (!expressions.has(token)) {
                    throw new Error(`the array size uses ${token}, which is not a constant`);
                }
                values.set(token, evaluate(expressions.get(token)));
            }
            return values.get(token);
        };
        return parseSum();
    };

    const getSizeAndAlignment = (type) => {
        if (!type.startsWith("array<")) {
            if (!(type in TYPE_SIZE_AND_ALIGNMENT)) {
                throw new Error(`unknown workgroup variable type ${type}`);
            }
            return TYPE_SIZE_AND_ALIGNMENT[type];
        }
        // array<element, count>, split at the first comma outside of brackets
        const inner = type.slice("array<".length, -1);
        let depth = 0;
        let split = 0;
        for (; split < inner.length; split++) {
            depth += ("<(".includes(inner[split]) ? 1 : 0) - (">)".includes(inner[split]) ? 1 : 0);
            if (inner[split] === "," && depth === 0) {
                break;
            }
        }
        const [size, alignment] = getSizeAndAlignment(inner.slice(0, split).trim());
        return [roundUp(size, alignment) * evaluate(inner.slice(split + 1)), alignment];
    };

    let total = 0;
    for (const match of code.matchAll(/var<workgroup>\s+\w+\s*:([^;]+);/g)) {
        total += roundUp(getSizeAndAlignment(match[1].trim())[0], 16);
    }
    return total;
}

/** a compute shader, its pipeline created when a constant changed, its bind groups when a resource changed */
export class ComputeShader {
    constructor(wgsl, { entryPoint = null, label = null } = {}) {
        this._wgsl = wgsl;
        this._entryPoint = entryPoint;
        this._label = label ?? entryPoint ?? "";
        // binding index -> { resource, clear, kind }
        this._resources = new Map();
        this._constants = {};
        // binding index -> { nRows, stride, rowSize } of each uniform, stride and rowSize in bytes
        this._uniformRows = new Map();
        this._shaderModule = null;
        this._pipeline = null;
        // one bind group per row of the uniforms that have a row per dispatch
        this._bindGroups = null;
    }

    /** a GPUBuffer or GPUTexture at a binding of group 0, a buffer with clear cleared to zeros before each encode */
    setResource(index, resource, { clear = false } = {}) {
        const old = this._resources.get(index);
        if (old?.kind === "uniform") {
            throw new Error(`binding index ${index} is already used as a uniform, choose a different index`);
        }
        if (clear && !(resource instanceof GPUBuffer)) {
            throw new Error("can only clear a buffer, not a texture");
        }
        if (old?.resource === resource && old?.clear === clear) {
            return;
        }
        if (resource == null) {
            this._resources.delete(index);
        } else {
            this._resources.set(index, { resource, clear, kind: "resource" });
        }
        this._bindGroups = null;
    }

    /**
     * a uniform buffer from a typed array, or from an array of typed arrays with one row per dispatch: encode binds
     * the row given by uniformEntry
     */
    setUniform(index, data) {
        const rows = ArrayBuffer.isView(data) ? [data] : data;
        const nRows = rows.length;

        // rows of at least 16 bytes, at offsets that are multiples of the uniform buffer offset alignment
        const rowSize = Math.max(roundUp(rows[0].byteLength, 16), 16);
        const stride = roundUp(rowSize, device.limits.minUniformBufferOffsetAlignment);
        const size = (nRows - 1) * stride + rowSize;

        const old = this._resources.get(index);
        if (old && old.kind !== "uniform") {
            throw new Error(`binding index ${index} is already used as a resource, choose a different index`);
        }
        const layout = this._uniformRows.get(index);
        let buffer;
        if (!old || layout.nRows !== nRows || layout.stride !== stride || layout.rowSize !== rowSize) {
            buffer = device.createBuffer({ size, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
            this._resources.set(index, { resource: buffer, clear: false, kind: "uniform" });
            this._uniformRows.set(index, { nRows, stride, rowSize });
            this._bindGroups = null;
        } else {
            buffer = old.resource;
        }

        const padded = new Uint8Array(size);
        rows.forEach((row, i) => padded.set(new Uint8Array(row.buffer, row.byteOffset, row.byteLength), i * stride));
        device.queue.writeBuffer(buffer, 0, padded);
    }

    /** an override constant: changing it recreates the pipeline, not the shader module */
    setConstant(name, value) {
        if (this._constants[name] === value) {
            return;
        }
        if (value == null) {
            delete this._constants[name];
        } else {
            this._constants[name] = value;
        }
        this._pipeline = null;
    }

    _getBindings(entry) {
        const bindings = [];
        for (const [index, { resource, kind }] of this._resources) {
            if (kind === "uniform") {
                // row `entry` of a uniform with a row per dispatch, otherwise its only row
                const { nRows, stride, rowSize } = this._uniformRows.get(index);
                bindings.push({
                    binding: index,
                    resource: { buffer: resource, offset: nRows > 1 ? stride * entry : 0, size: rowSize },
                });
            } else if (resource instanceof GPUBuffer) {
                bindings.push({ binding: index, resource: { buffer: resource, offset: 0, size: resource.size } });
            } else if (resource instanceof GPUTexture) {
                bindings.push({ binding: index, resource: resource.createView() });
            } else {
                throw new Error(`unexpected resource at binding ${index}: ${resource}`);
            }
        }
        return bindings;
    }

    /** compile the shader, create the pipeline and the bind groups if needed */
    _checkBindGroups() {
        if (this._shaderModule === null) {
            this._pipeline = null;
            this._shaderModule = device.createShaderModule({ label: this._label, code: this._wgsl });
        }

        if (this._pipeline === null) {
            this._bindGroups = null;
            const size = getWorkgroupStorageSize(this._wgsl, this._constants);
            const limit = device.limits.maxComputeWorkgroupStorageSize;
            if (size > limit) {
                throw new Error(`${this._label} needs ${size} bytes of workgroup memory, the device allows ${limit}`);
            }
            this._pipeline = device.createComputePipeline({
                label: this._label,
                layout: "auto",
                compute: {
                    module: this._shaderModule,
                    entryPoint: this._entryPoint,
                    // booleans as numbers
                    constants: Object.fromEntries(
                        Object.entries(this._constants).map(([name, value]) => [name, Number(value)])
                    ),
                },
            });
        }

        // one bind group per row of the uniforms that have a row per dispatch
        if (this._bindGroups === null) {
            const nEntries = new Set([...this._uniformRows.values()].map(({ nRows }) => nRows).filter((n) => n > 1));
            if (nEntries.size > 1) {
                throw new Error("uniforms with a row per dispatch must have the same number of rows");
            }
            const layout = this._pipeline.getBindGroupLayout(0);
            this._bindGroups = Array.from({ length: nEntries.size === 0 ? 1 : [...nEntries][0] }, (_, entry) =>
                device.createBindGroup({ label: this._label, layout, entries: this._getBindings(entry) })
            );
        }
        return this._bindGroups;
    }

    /**
     * record the dispatch into a command encoder as one compute pass, so that several dispatches can be submitted
     * together. uniformEntry is the row of the uniforms that have a row per dispatch.
     */
    encode(encoder, nx, ny = 1, nz = 1, uniformEntry = 0) {
        const bindGroup = this._checkBindGroups()[uniformEntry];
        for (const { resource, clear } of this._resources.values()) {
            if (clear) {
                encoder.clearBuffer(resource);
            }
        }
        const pass = encoder.beginComputePass({ label: this._label });
        pass.setPipeline(this._pipeline);
        pass.setBindGroup(0, bindGroup);
        pass.dispatchWorkgroups(nx, ny, nz);
        pass.end();
    }
}

/**
 * GEMM's split of k for out [m, n]: nSplits, or as many as give about targetWorkgroups workgroups of 128 x 128, of at
 * least 256 columns each. Returns the number of splits and the columns per split, a multiple of 32
 */
export function computeSplitK(m, n, k, targetWorkgroups = 512, nSplits = null) {
    const tiles = Math.ceil(m / 128) * Math.ceil(n / 128);
    let splits = nSplits ?? Math.floor(targetWorkgroups / tiles);
    splits = Math.min(Math.max(1, splits), Math.max(1, Math.floor(k / 256)));
    const kPerSplit = roundUp(Math.ceil(k / splits), 32);
    return [Math.ceil(k / kPerSplit), kPerSplit];
}

/**
 * out = a @ b^T with gemm_nt.wgsl, a is [m, k] and b is [n, k], both row-major. Split-K is chosen to reach
 * targetWorkgroups, or nSplits if given (shorter sums in each split, for accuracy), gemm_nt_reduce sums the partial
 * products of the splits. With accumulateSplits the splits are dispatched one after another and each adds its partial
 * product into out, the same additions in the same order, without the buffer of partial products.
 */
export class GEMM {
    constructor(label, { targetWorkgroups = 512, nSplits = null, accumulateSplits = false } = {}) {
        this._targetWorkgroups = targetWorkgroups;
        this._nSplits = nSplits;
        this._accumulateSplits = accumulateSplits;

        this._gemm = loadShader("gemm_nt.wgsl", { entryPoint: "gemm_nt", label: `gemm_nt ${label}` });
        this._gemm.setConstant("accumulate", accumulateSplits);
        this._reduce = loadShader("gemm_nt.wgsl", { entryPoint: "gemm_nt_reduce", label: `gemm_nt_reduce ${label}` });

        // partial products of the splits
        this._partial = null;
        this._gemmGrid = null;
        this._nDispatches = 1;
        this._reduceGrid = null;
    }

    /** n and k must be multiples of 4 */
    setArguments(a, b, out, m, n, k) {
        const [nSplits, kPerSplit] = computeSplitK(m, n, k, this._targetWorkgroups, this._nSplits);

        // consecutive workgroups use the same tile of the larger operand, so that each of its tiles is read from
        // memory once instead of once per workgroup
        const mFastest = n > m;

        // M, N, K, lda, ldb, ldc, k_per_split, n_splits, m_fastest, first_split: one row, or with accumulateSplits one
        // row per split and dispatch
        this._nDispatches = this._accumulateSplits ? nSplits : 1;
        const params = Array.from(
            { length: this._nDispatches },
            (_, split) => new Uint32Array([m, n, k, k, k, n, kPerSplit, nSplits, Number(mFastest), split])
        );
        this._gemm.setUniform(4, params);

        this._gemm.setResource(0, a);
        this._gemm.setResource(1, b);
        const mTiles = Math.ceil(m / 128);
        const nTiles = Math.ceil(n / 128);
        const nZ = this._accumulateSplits ? 1 : nSplits;
        this._gemmGrid = mFastest ? [mTiles, nTiles, nZ] : [nTiles, mTiles, nZ];

        if (nSplits === 1 || this._accumulateSplits) {
            this._gemm.setResource(2, out);
            this._reduceGrid = null;
            return;
        }

        this._partial = checkBufferSize(this._partial, 4 * nSplits * m * n);
        this._gemm.setResource(2, this._partial);
        this._reduce.setUniform(4, params);
        this._reduce.setResource(2, this._partial);
        this._reduce.setResource(3, out);
        this._reduceGrid = [...dispatchGrid(Math.ceil(Math.floor((m * n) / 4) / 256)), 1];
    }

    encode(encoder) {
        for (let split = 0; split < this._nDispatches; split++) {
            this._gemm.encode(encoder, ...this._gemmGrid, split);
        }
        if (this._reduceGrid !== null) {
            this._reduce.encode(encoder, ...this._reduceGrid);
        }
    }
}

/**
 * base of the computations of several kernels: their shaders, GEMMs and buffers by name, created when first used, the
 * command encoders they record into, and the small kernels they share
 */
export class GPUComputation {
    constructor() {
        this._shaders = new Map();
        this._gemms = new Map();
        this._buffers = new Map();
    }

    /**
     * one shader object per kernel and key, so that sets of constants that alternate (e.g. for the sketch and the
     * rank of the background) do not recreate each other's pipelines
     */
    _shader(name, key = null, { reductions = false, random = false } = {}) {
        const id = `${name}|${key}`;
        if (!this._shaders.has(id)) {
            this._shaders.set(id, loadShader(`${name}.wgsl`, { reductions, random }));
        }
        return this._shaders.get(id);
    }

    _gemm(name, { targetWorkgroups = 512, nSplits = null, accumulateSplits = false } = {}) {
        if (!this._gemms.has(name)) {
            this._gemms.set(name, new GEMM(name, { targetWorkgroups, nSplits, accumulateSplits }));
        }
        return this._gemms.get(name);
    }

    _buffer(name, nbytes) {
        this._buffers.set(name, checkBufferSize(this._buffers.get(name), nbytes));
        return this._buffers.get(name);
    }

    /** out [nRows] = sums of the rows of x [nRows, stride] over the columns first:last, see row_sums.wgsl */
    _encodeRowSums(encoder, key, x, stride, first, last, out, nRows) {
        const shader = this._shader("row_sums", key, { reductions: true });
        setConstantsAndResources(shader, { x_stride4: stride / 4, first, last }, { 0: x, 1: out });
        shader.setUniform(2, new Uint32Array([nRows, 0, 0, 0]));
        shader.encode(encoder, ...dispatchGrid(nRows));
    }

    _newEncoder() {
        return device.createCommandEncoder();
    }

    _submit(encoder) {
        device.queue.submit([encoder.finish()]);
    }
}
