// A ScanImage BigTIFF file of raw frames, read lazily from a File with File.slice, as
// python/w_fastophys/io/_scanimage_tiff.py: the frames of one channel, [nFrames, height, width] 8-bit or 16-bit
// integers. ScanImage writes the IFD and the description of each page in a fixed size, so the pages follow each other
// at a constant stride. open checks the IFDs of the second and the last page against the first, readFrames the IFD of
// each page that it reads. Files of one plane and one scan field only. With several saved channels, the pages of the
// channels alternate.

// the number after the header of ScanImage's BigTIFF files, followed by the version of ScanImage's header, the length
// of the frame-invariant metadata (from byte 32 on) and the length of the ROI group (JSON, after the metadata)
const SCANIMAGE_MAGIC = 117637889;

// the TIFF tags that ScanImageTiff reads
const IMAGE_WIDTH = 256;
const IMAGE_LENGTH = 257;
const BITS_PER_SAMPLE = 258;
const COMPRESSION = 259;
const IMAGE_DESCRIPTION = 270;
const STRIP_OFFSETS = 273;
const SAMPLES_PER_PIXEL = 277;
const STRIP_BYTE_COUNTS = 279;
const PLANAR_CONFIGURATION = 284;
const SAMPLE_FORMAT = 339;

// the bytes of the values of the TIFF types: BYTE, ASCII, SHORT, LONG, RATIONAL, ..., LONG8
const TYPE_BYTES = { 1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 6: 1, 7: 1, 8: 2, 9: 4, 10: 8, 11: 4, 12: 8, 16: 8, 17: 8, 18: 8 };

// the dtype of `${BitsPerSample},${SampleFormat}`: unsigned or signed integers of 8 or 16 bits, and its typed array
export const DTYPES = {
    "8,1": ["uint8", Uint8Array],
    "8,2": ["int8", Int8Array],
    "16,1": ["uint16", Uint16Array],
    "16,2": ["int16", Int16Array],
};

/** the frame-invariant metadata of a ScanImage file, lines 'SI.key = value', as the value text of each key */
export function parseScanimageMetadata(text) {
    const metadata = {};
    for (const line of text.split(/\r\n|\r|\n/)) {
        const separator = line.indexOf(" = ");
        if (separator >= 0) {
            metadata[line.slice(0, separator).trim()] = line.slice(separator + 3).trim();
        }
    }
    return metadata;
}

/** the numbers of a MATLAB scalar, vector or logical of ScanImage's metadata: '2', '[1 2]', '[1;2]', 'true' */
export function readMatlabNumbers(value) {
    const special = { true: 1, false: 0, inf: Infinity, "+inf": Infinity, "-inf": -Infinity, nan: NaN };
    return value
        .split(/[\s,;[\]]+/)
        .filter((word) => word.length > 0)
        .map((word) => {
            const number = special[word.toLowerCase()] ?? Number(word);
            if (Number.isNaN(number) && word.toLowerCase() !== "nan") {
                throw new Error(`'${word}' of '${value}' is not a number`);
            }
            return number;
        });
}

/** bytes start:stop of a file */
async function readBytes(file, start, stop) {
    return new Uint8Array(await file.slice(start, stop).arrayBuffer());
}

/** whether a File starts with the header of ScanImage's BigTIFF files, which ScanImageTiff.open reads */
export async function isScanImageTiff(file) {
    if (file.size < 20) {
        return false;
    }
    const view = new DataView((await readBytes(file, 0, 20)).buffer);
    const bigTiff = view.getUint16(0, true) === 0x4949 && view.getUint16(2, true) === 43;
    return bigTiff && view.getUint32(16, true) === SCANIMAGE_MAGIC;
}

export class ScanImageTiff {
    /** see ScanImageTiff.open */
    constructor(file, layout) {
        this.file = file;
        this.nFrames = layout.nFrames;
        this.height = layout.height;
        this.width = layout.width;
        // "uint8", "int8", "uint16" or "int16"
        this.dtype = layout.dtype;
        this.channel = layout.channel;
        // the saved channels
        this.nChannels = layout.nChannels;
        // ScanImage's frame-invariant metadata, the value text of each key, and its ROI group
        this.metadata = layout.metadata;
        this.roiGroup = layout.roiGroup;
        this._arrayType = layout.arrayType;
        this._firstIfd = layout.firstIfd;
        this._firstData = layout.firstData;
        this._stride = layout.stride;
        this._nPages = layout.nPages;
        this._frameBytes = layout.frameBytes;
        // the bytes of the first IFD, and the offsets in it that differ between the pages: [position, first value, the
        // pointer to the next IFD], and whether each byte is the same in all IFDs
        this._ifd = layout.ifd;
        this._offsets = layout.offsets;
        this._fixed = new Uint8Array(layout.ifd.length).fill(1);
        for (const [position] of layout.offsets) {
            this._fixed.fill(0, position, position + 8);
        }
    }

    /** frames per second: SI.hRoiManager.scanFrameRate over SI.hScan2D.logAverageFactor, null if not in the file */
    get frameRate() {
        const rate = this.metadata["SI.hRoiManager.scanFrameRate"];
        if (rate === undefined) {
            return null;
        }
        return readMatlabNumbers(rate)[0] / readMatlabNumbers(this.metadata["SI.hScan2D.logAverageFactor"] ?? "1")[0];
    }

    /** the frames of the channel channel (an index into SI.hChannels.channelSave) of a ScanImage BigTIFF File */
    static async open(file, { channel = 0 } = {}) {
        const name = file.name;
        const header = await readBytes(file, 0, 32);
        const view = new DataView(header.buffer);
        if (view.getUint16(0, true) !== 0x4949 || view.getUint16(2, true) !== 43 || view.getUint16(4, true) !== 8) {
            throw new Error(`${name} is not a little-endian BigTIFF file`);
        }
        if (view.getUint32(16, true) !== SCANIMAGE_MAGIC) {
            throw new Error(`${name} is not a ScanImage BigTIFF file: it has no ScanImage header`);
        }
        const metadataEnd = 32 + view.getUint32(24, true);
        const texts = await readBytes(file, 32, metadataEnd + view.getUint32(28, true));
        const decoder = new TextDecoder("utf-8");
        const metadata = parseScanimageMetadata(decoder.decode(texts.subarray(0, metadataEnd - 32)));
        const roiGroupText = decoder.decode(texts.subarray(metadataEnd - 32)).replace(/\0+$/, "");
        const roiGroup = roiGroupText.length > 0 ? JSON.parse(roiGroupText) : {};
        checkMetadata(name, metadata, roiGroup);

        // the first IFD, entries of tag, type, count, value or offset
        const firstIfd = Number(view.getBigUint64(8, true));
        const count = await readBytes(file, firstIfd, firstIfd + 8);
        const nEntries = Number(new DataView(count.buffer).getBigUint64(0, true));
        const ifdBytes = 8 + 20 * nEntries + 8;
        const ifd = await readBytes(file, firstIfd, firstIfd + ifdBytes);
        const ifdView = new DataView(ifd.buffer);
        const entries = new Map();
        for (let i = 0; i < nEntries; i++) {
            const position = 8 + 20 * i;
            const type = ifdView.getUint16(position + 2, true);
            const count = Number(ifdView.getBigUint64(position + 4, true));
            const field = ifdView.getBigUint64(position + 12, true);
            const valueBytes = count * (TYPE_BYTES[type] ?? 8);
            // a value of up to 8 bytes is in the field, from its first byte on
            const value = valueBytes <= 8 ? Number(field & ((1n << BigInt(8 * valueBytes)) - 1n)) : null;
            const tag = ifdView.getUint16(position, true);
            entries.set(tag, { count, value, field: Number(field), position: position + 12 });
        }
        const getValue = (tag, fallback = null) => {
            const entry = entries.get(tag);
            if (entry === undefined) {
                if (fallback === null) {
                    throw new Error(`${name}: the first page has no TIFF tag ${tag}`);
                }
                return fallback;
            }
            if (entry.count !== 1 || entry.value === null) {
                throw new Error(`${name}: TIFF tag ${tag} of the first page has ${entry.count} values, not one`);
            }
            return entry.value;
        };

        const height = getValue(IMAGE_LENGTH);
        const width = getValue(IMAGE_WIDTH);
        const bits = getValue(BITS_PER_SAMPLE);
        const sampleFormat = getValue(SAMPLE_FORMAT, 1);
        const format = DTYPES[`${bits},${sampleFormat}`];
        if (format === undefined) {
            throw new Error(`${name} has ${bits}-bit samples of format ${sampleFormat}, not 8 or 16-bit integers`);
        }
        const storage = [getValue(COMPRESSION), getValue(SAMPLES_PER_PIXEL, 1), getValue(PLANAR_CONFIGURATION, 1)];
        if (storage.some((value) => value !== 1)) {
            throw new Error(`${name} must be uncompressed, with one sample per pixel`);
        }
        const [dtype, arrayType] = format;
        const frameBytes = height * width * arrayType.BYTES_PER_ELEMENT;
        const firstData = getValue(STRIP_OFFSETS);
        if (getValue(STRIP_BYTE_COUNTS) !== frameBytes) {
            throw new Error(`${name}: the strip of the first page has not the ${frameBytes} bytes of a frame`);
        }

        // the pages at a constant stride: the IFD of page k at firstIfd + k stride, its frame at firstData + k stride,
        // the last frame at the end of the file
        const secondIfd = Number(ifdView.getBigUint64(ifdBytes - 8, true));
        let stride = frameBytes;
        let nPages = 1;
        let remainder = file.size - firstData - frameBytes;
        if (secondIfd !== 0) {
            stride = secondIfd - firstIfd;
            nPages = Math.floor((file.size - firstData - frameBytes) / Math.max(stride, 1)) + 1;
            remainder = (file.size - firstData - frameBytes) % Math.max(stride, 1);
        }
        const lastIfdEnd = firstIfd + (nPages - 1) * stride + ifdBytes;
        if (stride < frameBytes || remainder !== 0 || nPages < 1 || lastIfdEnd > file.size) {
            throw new Error(`${name}: the pages do not follow each other at the stride of the first two`);
        }
        // the offsets that differ between the IFDs: the strip, the description and the next IFD
        const offsets = [[entries.get(STRIP_OFFSETS).position, firstData, false]];
        const description = entries.get(IMAGE_DESCRIPTION);
        if (description !== undefined && description.value === null) {
            offsets.push([description.position, description.field, false]);
        }
        offsets.push([ifdBytes - 8, firstIfd + stride, true]);

        const channels = readMatlabNumbers(metadata["SI.hChannels.channelSave"] ?? "1");
        const nChannels = channels.length;
        if (!(channel >= 0 && channel < nChannels)) {
            throw new Error(`${name} has ${nChannels} saved channels, there is no channel ${channel}`);
        }
        if (nPages % nChannels !== 0) {
            throw new Error(`${name} has ${nPages} pages, not a multiple of its ${nChannels} channels`);
        }
        const movie = new ScanImageTiff(file, {
            nFrames: nPages / nChannels,
            height,
            width,
            dtype,
            arrayType,
            channel,
            nChannels,
            metadata,
            roiGroup,
            firstIfd,
            firstData,
            stride,
            nPages,
            frameBytes,
            ifd,
            offsets,
        });
        for (const page of new Set([1, nPages - 1].filter((page) => page > 0))) {
            const start = firstIfd + page * stride;
            movie._checkIfd(await readBytes(file, start, start + ifdBytes), 0, page);
        }
        return movie;
    }

    /** raises if the IFD of page page, at offset of bytes, differs from the first IFD but in its offsets */
    _checkIfd(bytes, offset, page) {
        const view = new DataView(bytes.buffer, bytes.byteOffset);
        for (const [position, first, isNext] of this._offsets) {
            const expected = isNext && page === this._nPages - 1 ? 0 : first + page * this._stride;
            if (Number(view.getBigUint64(offset + position, true)) !== expected) {
                throw new Error(`${this.file.name}: page ${page} is not at the stride of the first two pages`);
            }
        }
        for (let i = 0; i < this._ifd.length; i++) {
            if (this._fixed[i] === 1 && bytes[offset + i] !== this._ifd[i]) {
                throw new Error(`${this.file.name}: the IFD of page ${page} differs from the first`);
            }
        }
    }

    /** frame t, [height * width] row-major float32 values, as TiffMovie.getFrame */
    async getFrame(t) {
        const [frame] = await this.readRowsPerFrame(t, t + 1, 0, this.height);
        return Float32Array.from(frame);
    }

    /** the frames start:stop, [stop - start, height, width] row-major in the typed array of the dtype, see readRows */
    async readFrames(start, stop) {
        return this.readRows(start, stop, 0, this.height);
    }

    /**
     * the rows firstRow:lastRow of the frames start:stop, [stop - start, lastRow - firstRow, width] row-major in the
     * typed array of the dtype: the frames of readRowsPerFrame in one array
     */
    async readRows(start, stop, firstRow, lastRow) {
        const frames = await this.readRowsPerFrame(start, stop, firstRow, lastRow);
        const rows = new this._arrayType(frames.reduce((total, frame) => total + frame.length, 0));
        frames.forEach((frame, i) => rows.set(frame, i * frame.length));
        return rows;
    }

    /**
     * the rows firstRow:lastRow of each frame start:stop, [lastRow - firstRow, width] row-major in a typed array of the
     * dtype each: for all rows one read of the IFD and the data of each page, else one read of its rows and one of its
     * IFD, all in parallel, the IFDs checked. Firefox read one File.slice of many pages at about 0.9 GB/s, and one per
     * page in parallel at about 1.4 GB/s. The frames stay in the arrays of their reads, which saves a copy of the
     * frames into one array: the motion correction uploads them as they are.
     */
    async readRowsPerFrame(start, stop, firstRow, lastRow) {
        const rowBytes = this._frameBytes / this.height;
        const bandBytes = (lastRow - firstRow) * rowBytes;
        const bytesPerValue = this._arrayType.BYTES_PER_ELEMENT;
        // the values of bytes from offset on: a view, or a copy where the offset does not fit the values
        const getValues = (bytes, offset) =>
            (bytes.byteOffset + offset) % bytesPerValue === 0
                ? new this._arrayType(bytes.buffer, bytes.byteOffset + offset, bandBytes / bytesPerValue)
                : new this._arrayType(bytes.slice(offset, offset + bandBytes).buffer);
        // the first and the last byte of the IFD and the data of page 0
        const spanStart = Math.min(this._firstIfd, this._firstData);
        const spanEnd = Math.max(this._firstIfd + this._ifd.length, this._firstData + this._frameBytes);
        const readFrame = async (frame) => {
            const page = frame * this.nChannels + this.channel;
            if (firstRow === 0 && lastRow === this.height) {
                const pageOffset = page * this._stride;
                const bytes = await readBytes(this.file, spanStart + pageOffset, spanEnd + pageOffset);
                this._checkIfd(bytes, this._firstIfd - spanStart, page);
                return getValues(bytes, this._firstData - spanStart);
            }
            const ifd = this._firstIfd + page * this._stride;
            const data = this._firstData + page * this._stride + firstRow * rowBytes;
            const [ifdBytes, bytes] = await Promise.all([
                readBytes(this.file, ifd, ifd + this._ifd.length),
                readBytes(this.file, data, data + bandBytes),
            ]);
            this._checkIfd(ifdBytes, 0, page);
            return getValues(bytes, 0);
        };
        return Promise.all(Array.from({ length: stop - start }, (_, i) => readFrame(start + i)));
    }

    /**
     * the rows firstRow:lastRow of the frames start:stop in float32, one Float32Array [lastRow - firstRow, width] per
     * frame, as TiffMovie.getRows: for the compression without a motion correction
     */
    async getRows(start, stop, firstRow, lastRow) {
        const frames = await this.readRowsPerFrame(start, stop, firstRow, lastRow);
        return frames.map((rows) => Float32Array.from(rows));
    }
}

/** throws for the files that ScanImageTiff does not read: several planes or several scan fields */
function checkMetadata(name, metadata, roiGroup) {
    const planes =
        metadata["SI.hStackManager.actualNumSlices"] ?? metadata["SI.hStackManager.numSlices"] ?? "1";
    if (readMatlabNumbers(planes)[0] > 1) {
        throw new Error(`${name} has several planes, ScanImageTiff reads files of one plane only`);
    }
    const rois = roiGroup.RoiGroups?.imagingRoiGroup?.rois ?? {};
    const mroi = readMatlabNumbers(metadata["SI.hRoiManager.mroiEnable"] ?? "false")[0] === 1;
    if (mroi && Array.isArray(rois) && rois.length > 1) {
        throw new Error(`${name} has ${rois.length} scan fields, ScanImageTiff reads files of one only`);
    }
}
