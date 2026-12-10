// The capture of dispatches of ../kernel_capture.mjs, which appends this text to the text of js/src/core/gpu.js that
// the page loads: it runs in the scope of that module, with its ComputeShader, loadShader, getKernelConfig and device,
// and is not a module of its own. It changes nothing while globalThis.kernelCapture.enabled is false.
//
// loadShader records the composition of its kernel on the shader, as store.py names it. ComputeShader.encode counts
// the dispatches of each kernel of kernelCapture.names and, unless kernelCapture.counting, captures the dispatch of
// index kernelCapture.targets[name] of each kernel, of kernelCapture.totals[name] dispatches in the run that counted
// them: copies of its bindings into MAP_READ buffers just before and just after its compute pass, in the same command
// encoder, as make_kernel_files.py does. Its buffers have COPY_SRC
// from the init script of kernel_capture.mjs. After the submit of the command buffer, the copies are read into
// kernelCapture.records; kernelCapture.pending counts the readbacks in flight. encodeInPass is not captured.

// the bytes of a texel of each format of the storage textures (store.TEXEL_FORMATS)
const CAPTURE_TEXEL_BYTES = { r32float: 4, r32uint: 4, rgba8unorm: 4, rgba16float: 8, rgba32float: 16 };

const loadShaderWithoutCapture = loadShader;

loadShader = function (filename, options = {}) {
    const shader = loadShaderWithoutCapture(filename, options);
    const variant = getKernelConfig().shaders[filename] ?? filename;
    const { random = false, reductions = false, fft = false } = options;
    shader._capture = {
        file: filename,
        variant,
        // the text of loadShader: random.wgsl, then reductions.wgsl, before the file, fft.wgsl after it
        composition: [
            ...(random ? ["random.wgsl"] : []),
            ...(reductions ? ["reductions.wgsl"] : []),
            variant,
            ...(fft ? ["fft.wgsl"] : []),
        ],
    };
    return shader;
};

/** the name and the kind of each binding of group 0 of WGSL code, by binding index, as store.parse_bindings */
function parseCaptureBindings(wgsl) {
    const code = wgsl.replace(/\/\/.*/g, "");
    const pattern = /@group\(\s*0\s*\)\s*@binding\(\s*(\d+)\s*\)\s*var\s*(<[^>]*>)?\s*(\w+)\s*:\s*([^;]+);/g;
    const bindings = new Map();
    for (const [, index, space = "", name, type] of code.matchAll(pattern)) {
        const access = space.replace(/\s/g, "");
        let kind = "texture";
        if (access === "<uniform>") {
            kind = "uniform";
        } else if (access === "<storage,read_write>") {
            kind = "storage";
        } else if (access.startsWith("<storage")) {
            kind = "read-only storage";
        } else if (type.trim().startsWith("texture_storage")) {
            kind = "storage texture";
        }
        bindings.set(Number(index), { name, type: type.trim().split(/\s+/).join(" "), kind });
    }
    return bindings;
}

/** the call of the page that encodes a dispatch: the first frame of the stack outside of gpu.js, path:line function */
function getCaptureSite() {
    for (const line of new Error().stack.split("\n")) {
        const match = /^(.*)@.*?\/(js\/src\/[^:]+):(\d+):\d+$/.exec(line);
        if (match !== null && !match[2].endsWith("core/gpu.js")) {
            return `${match[2]}:${match[3]} ${match[1]}`;
        }
    }
    return "";
}

/** a MAP_READ buffer of nbytes that a copy writes */
function createCaptureCopy(nbytes) {
    const usage = GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ;
    return device.createBuffer({ size: Math.max(roundUp(nbytes, 4), 4), usage });
}

// the records of the dispatches captured in a command encoder, then in its command buffer, until the submit
const encoderCaptures = new WeakMap();
const commandBufferCaptures = new WeakMap();

const encodeWithoutCapture = ComputeShader.prototype.encode;

ComputeShader.prototype.encode = function (encoder, nx, ny = 1, nz = 1, uniformEntry = 0) {
    const capture = globalThis.kernelCapture;
    const name = this._capture && `${this._capture.file.replace(/\.wgsl$/, "")}.${this._entryPoint}`;
    if (!capture?.enabled || name === undefined || !capture.names.has(name)) {
        return encodeWithoutCapture.call(this, encoder, nx, ny, nz, uniformEntry);
    }
    const index = capture.counts[name] ?? 0;
    capture.counts[name] = index + 1;
    if (capture.counting || capture.captured.has(name) || index !== (capture.targets[name] ?? 0)) {
        return encodeWithoutCapture.call(this, encoder, nx, ny, nz, uniformEntry);
    }
    capture.captured.add(name);

    // the pipeline and the bind groups before the copies, as encode creates them
    this._checkBindGroups();
    const declarations = parseCaptureBindings(this._wgsl);
    // the bindings with the copies of their values before and after the pass, an alias for a buffer that a lower
    // binding holds too
    const bindings = [];
    const sources = new Map();
    for (const [binding, { resource, clear, kind }] of [...this._resources].sort(([a], [b]) => a - b)) {
        const declaration = declarations.get(binding) ?? { name: `binding_${binding}`, type: "", kind: "storage" };
        const record = { index: binding, name: declaration.name, type: declaration.type, clear, copies: {} };
        if (resource instanceof GPUTexture) {
            const { width, height, depthOrArrayLayers: layers, format } = resource;
            // a sampled texture, which the kernel cannot write, is not copied
            const textureKind = declaration.kind === "storage texture" ? "storage texture" : "texture";
            Object.assign(record, { kind: textureKind, format, textureSize: [width, height, layers], resource });
            record.nbytes = CAPTURE_TEXEL_BYTES[format] * width * height * layers;
        } else if (kind === "uniform") {
            const { nRows, stride, rowSize } = this._uniformRows.get(binding);
            record.kind = "uniform";
            record.nbytes = rowSize;
            record.copies.before = { copy: createCaptureCopy(rowSize), offset: nRows > 1 ? stride * uniformEntry : 0 };
            encoder.copyBufferToBuffer(resource, record.copies.before.offset, record.copies.before.copy, 0, rowSize);
        } else {
            Object.assign(record, { kind: declaration.kind, nbytes: resource.size, resource });
            if (!clear && sources.has(resource)) {
                record.alias = sources.get(resource);
            } else if (!clear) {
                sources.set(resource, binding);
                record.copies.before = { copy: createCaptureCopy(resource.size), offset: 0 };
                encoder.copyBufferToBuffer(resource, 0, record.copies.before.copy, 0, resource.size);
            }
        }
        bindings.push(record);
    }
    encodeWithoutCapture.call(this, encoder, nx, ny, nz, uniformEntry);
    for (const record of bindings) {
        if (record.kind === "storage texture") {
            const [width, height, layers] = record.textureSize;
            const bytesPerRow = roundUp(width * CAPTURE_TEXEL_BYTES[record.format], 256);
            record.copies.after = { copy: createCaptureCopy(bytesPerRow * height * layers), bytesPerRow };
            encoder.copyTextureToBuffer(
                { texture: record.resource },
                { buffer: record.copies.after.copy, bytesPerRow, rowsPerImage: height },
                [width, height, layers]
            );
        } else if (record.kind === "storage") {
            record.copies.after = { copy: createCaptureCopy(record.nbytes) };
            encoder.copyBufferToBuffer(record.resource, 0, record.copies.after.copy, 0, record.nbytes);
        }
        delete record.resource;
    }
    const dispatch = {
        name,
        kernel: { ...this._capture, entry_point: this._entryPoint, label: this._label, wgsl: this._wgsl },
        grid: [nx, ny, nz],
        uniformEntry,
        constants: { ...this._constants },
        site: getCaptureSite(),
        index,
        nDispatches: capture.totals?.[name] ?? 0,
        bindings,
    };
    encoderCaptures.set(encoder, [...(encoderCaptures.get(encoder) ?? []), dispatch]);
};

const finishWithoutCapture = GPUCommandEncoder.prototype.finish;

GPUCommandEncoder.prototype.finish = function (descriptor) {
    const commandBuffer = finishWithoutCapture.call(this, descriptor);
    if (encoderCaptures.has(this)) {
        commandBufferCaptures.set(commandBuffer, encoderCaptures.get(this));
        encoderCaptures.delete(this);
    }
    return commandBuffer;
};

const submitWithoutCapture = GPUQueue.prototype.submit;

GPUQueue.prototype.submit = function (commandBuffers) {
    submitWithoutCapture.call(this, commandBuffers);
    for (const commandBuffer of commandBuffers) {
        for (const dispatch of commandBufferCaptures.get(commandBuffer) ?? []) {
            readCaptureCopies(dispatch);
        }
    }
};

/**
 * the values of the copies of a submitted dispatch into the arrays of its bindings, as ArrayBuffers (the rows of a
 * texture without their padding), and the dispatch into kernelCapture.records
 */
async function readCaptureCopies(dispatch) {
    const capture = globalThis.kernelCapture;
    capture.pending += 1;
    try {
        for (const record of dispatch.bindings) {
            for (const [which, { copy, bytesPerRow }] of Object.entries(record.copies)) {
                await copy.mapAsync(GPUMapMode.READ);
                let bytes = new Uint8Array(copy.getMappedRange().slice(0));
                copy.destroy();
                if (bytesPerRow !== undefined) {
                    const [width, height, layers] = record.textureSize;
                    const rowBytes = width * CAPTURE_TEXEL_BYTES[record.format];
                    const rows = new Uint8Array(rowBytes * height * layers);
                    for (let row = 0; row < height * layers; row++) {
                        rows.set(bytes.subarray(row * bytesPerRow, row * bytesPerRow + rowBytes), row * rowBytes);
                    }
                    bytes = rows;
                }
                record[which] = bytes.buffer;
            }
            delete record.copies;
        }
        capture.records.push(dispatch);
    } catch (error) {
        capture.errors.push(`${dispatch.name}: ${error.message}`);
    } finally {
        capture.pending -= 1;
    }
}
