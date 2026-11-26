// A movie [n_frames, height, width] whose frames are stored one after another in a TIFF file, as tifffile and ImageJ
// write them, read lazily from the dropped File with File.slice: the float32 frames of a motion corrected movie, or the
// 8-bit or 16-bit integer frames of a raw movie. geotiff.js, loaded by index.html as the global GeoTIFF, reads the
// metadata of the first two pages.

import { DTYPES } from "./scanimage_tiff.js";

export class TiffMovie {
    /** see TiffMovie.open */
    constructor(file, layout) {
        this.file = file;
        this.nFrames = layout.nFrames;
        this.height = layout.height;
        this.width = layout.width;
        // "float32" for a motion corrected movie, "uint8", "int8", "uint16" or "int16" for a raw movie
        this.dtype = layout.dtype;
        // the first byte of the first frame
        this.dataOffset = layout.dataOffset;
        // from ImageJ's finterval, null if the file has none
        this.frameRate = layout.frameRate;
        this._arrayType = layout.arrayType;
        this._littleEndian = layout.littleEndian;
        this._frameBytes = this._arrayType.BYTES_PER_ELEMENT * this.height * this.width;
        // the reads of getRows of float32 frames, in a worker, and the requests it has not answered yet by id
        this._worker = null;
        if (this.dtype === "float32") {
            this._worker = new Worker(new URL("./tiff_rows_worker.js", import.meta.url));
            this._worker.postMessage({
                file,
                dataOffset: this.dataOffset,
                frameBytes: this._frameBytes,
                width: this.width,
            });
            this._requests = new Map();
            this._nextRequest = 0;
            this._worker.onmessage = ({ data: { id, rows } }) => {
                this._requests.get(id)(rows.map((buffer) => new Float32Array(buffer)));
                this._requests.delete(id);
            };
        }
    }

    /**
     * the movie in a TIFF file: one sample per pixel, uncompressed, the frames one after another, the number of frames
     * in the description of the first page as tifffile ({"shape": [n_frames, height, width]}) or ImageJ
     * (images=n_frames) write it. float32 frames must be little-endian. ImageJ writes the IFD of the first page only
     * into files of more than 4 GiB.
     */
    static async open(file) {
        const tiff = await globalThis.GeoTIFF.fromBlob(file);
        const first = await tiff.getImage(0);
        const directory = first.getFileDirectory();
        const height = first.getHeight();
        const width = first.getWidth();
        const [bits, sampleFormat] = [first.getBitsPerSample(), first.getSampleFormat()];
        const format =
            bits === 32 && sampleFormat === 3 ? ["float32", Float32Array] : DTYPES[`${bits},${sampleFormat}`];
        if (first.getSamplesPerPixel() !== 1 || format === undefined) {
            throw new Error("the frames must have one sample per pixel, float32 or an 8-bit or 16-bit integer");
        }
        const [dtype, arrayType] = format;
        if (dtype === "float32" && !tiff.littleEndian) {
            throw new Error("the TIFF file of float32 frames is big-endian, only little-endian ones are supported");
        }
        if ((directory.getValue("Compression") ?? 1) !== 1) {
            throw new Error("the frames must be uncompressed");
        }

        // the strips of the first page one after another, a whole frame
        const offsets = asArray(await directory.loadValue("StripOffsets"));
        const byteCounts = asArray(await directory.loadValue("StripByteCounts"));
        const frameBytes = arrayType.BYTES_PER_ELEMENT * height * width;
        const dataOffset = offsets[0];
        let end = dataOffset;
        for (let i = 0; i < offsets.length; i++) {
            if (offsets[i] !== end) {
                throw new Error("the strips of a frame must be stored one after another");
            }
            end += byteCounts[i];
        }
        if (end - dataOffset !== frameBytes) {
            throw new Error(`the strips of a frame have ${end - dataOffset} bytes, not ${frameBytes}`);
        }

        // without the NUL that ends ASCII values in TIFF files, which geotiff keeps
        const description = directory.hasTag("ImageDescription")
            ? (await directory.loadValue("ImageDescription")).replace(/\0+$/, "")
            : "";
        const { nFrames, frameRate } = parseDescription(description, height, width);
        // the second frame right after the first if the file has a second IFD, the last one inside the file
        if (nFrames > 1 && (await getSecondIfdOffset(file, tiff.littleEndian)) !== 0) {
            const second = (await tiff.getImage(1)).getFileDirectory();
            if (Number(await second.loadValueIndexed("StripOffsets", 0)) !== dataOffset + frameBytes) {
                throw new Error("the frames must be stored one after another");
            }
        }
        if (dataOffset + nFrames * frameBytes > file.size) {
            throw new Error(`the file is shorter than its ${nFrames} frames`);
        }
        const littleEndian = tiff.littleEndian;
        return new TiffMovie(file, { nFrames, height, width, dtype, arrayType, littleEndian, dataOffset, frameRate });
    }

    /** stops the worker of getRows */
    destroy() {
        this._worker?.terminate();
    }

    /** frame t, [height * width] row-major float32 values */
    async getFrame(t) {
        const [frame] = await this.readRowsPerFrame(t, t + 1, 0, this.height);
        return this.dtype === "float32" ? frame : Float32Array.from(frame);
    }

    /**
     * the rows firstRow:lastRow of each frame start:stop, [lastRow - firstRow, width] row-major in a typed array of the
     * dtype each, one read per frame, all in parallel, as ScanImageTiff.readRowsPerFrame. The 16-bit values of a
     * big-endian file are swapped into the byte order of typed arrays.
     */
    async readRowsPerFrame(start, stop, firstRow, lastRow) {
        const rowBytes = this._frameBytes / this.height;
        const nBytes = (lastRow - firstRow) * rowBytes;
        const readFrame = async (frame) => {
            const offset = this.dataOffset + frame * this._frameBytes + firstRow * rowBytes;
            const values = new this._arrayType(await this.file.slice(offset, offset + nBytes).arrayBuffer());
            if (!this._littleEndian && values.BYTES_PER_ELEMENT === 2) {
                swapBytes(values);
            }
            return values;
        };
        return Promise.all(Array.from({ length: stop - start }, (_, i) => readFrame(start + i)));
    }

    /**
     * the rows firstRow:lastRow of the float32 frames start:stop, one Float32Array [lastRow - firstRow, width] per
     * frame, read in a worker (tiff_rows_worker.js)
     */
    getRows(start, stop, firstRow, lastRow) {
        return new Promise((resolve) => {
            const id = this._nextRequest++;
            this._requests.set(id, resolve);
            this._worker.postMessage({ id, start, stop, firstRow, lastRow });
        });
    }
}

/** a tag value of one or more integers as an array of numbers */
function asArray(value) {
    return typeof value === "number" || typeof value === "bigint" ? [Number(value)] : Array.from(value, Number);
}

/** the unsigned integer of nBytes bytes (2, 4 or 8) at position of a file */
async function readUnsigned(file, position, nBytes, littleEndian) {
    const view = new DataView(await file.slice(position, position + nBytes).arrayBuffer());
    if (nBytes === 2) {
        return view.getUint16(0, littleEndian);
    }
    return nBytes === 4 ? view.getUint32(0, littleEndian) : Number(view.getBigUint64(0, littleEndian));
}

/** the offset of the second IFD of a TIFF or BigTIFF file, which the first IFD ends with: 0 if there is none */
async function getSecondIfdOffset(file, littleEndian) {
    const bigTiff = (await readUnsigned(file, 2, 2, littleEndian)) === 43;
    // the bytes of the number of entries of an IFD, of an entry and of an offset
    const [countBytes, entryBytes, offsetBytes] = bigTiff ? [8, 20, 8] : [2, 12, 4];
    const firstIfd = await readUnsigned(file, bigTiff ? 8 : 4, offsetBytes, littleEndian);
    const nEntries = await readUnsigned(file, firstIfd, countBytes, littleEndian);
    return readUnsigned(file, firstIfd + countBytes + nEntries * entryBytes, offsetBytes, littleEndian);
}

/** swaps the two bytes of each 16-bit value in place, values a typed array from the first byte of its buffer */
function swapBytes(values) {
    // two values per 32-bit word, then the last of an odd number of values
    const words = new Uint32Array(values.buffer, 0, values.length >> 1);
    for (let i = 0; i < words.length; i++) {
        const word = words[i];
        words[i] = ((word >>> 8) & 0x00ff00ff) | ((word & 0x00ff00ff) << 8);
    }
    if (values.length % 2 === 1) {
        new Uint8Array(values.buffer, values.byteLength - 2, 2).reverse();
    }
}

/** the number of frames and the frame rate in the description of the first page, see TiffMovie.open */
function parseDescription(description, height, width) {
    // tifffile's shaped series, a description that is not JSON is not one
    try {
        const { shape } = JSON.parse(description);
        if (shape?.length === 3 && shape[1] === height && shape[2] === width) {
            return { nFrames: shape[0], frameRate: null };
        }
    } catch {}
    // ImageJ's hyperstack, finterval in seconds
    const fields = Object.fromEntries(
        description.split("\n").map((line) => line.split("=")).filter((field) => field.length === 2)
    );
    if (fields.images !== undefined) {
        if (Number(fields.channels ?? 1) !== 1) {
            throw new Error(`the ImageJ hyperstack has ${fields.channels} channels, TiffMovie reads one`);
        }
        const interval = Number(fields.finterval);
        return { nFrames: Number(fields.images), frameRate: interval > 0 ? 1 / interval : null };
    }
    throw new Error("the description of the first page has no number of frames (tifffile's shape or ImageJ's images)");
}
