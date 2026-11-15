// The motion corrected movie [n_frames, height, width]: float32 frames stored one after another in a TIFF file, as
// tifffile writes them, read lazily from the dropped File with File.slice. geotiff.js, loaded by index.html as the
// global GeoTIFF, reads the metadata of the first two pages.

export class TiffMovie {
    /** see TiffMovie.open */
    constructor(file, nFrames, height, width, dataOffset, frameRate) {
        this.file = file;
        this.nFrames = nFrames;
        this.height = height;
        this.width = width;
        // the first byte of the first frame
        this.dataOffset = dataOffset;
        // from ImageJ's finterval, null if the file has none
        this.frameRate = frameRate;
        this._frameBytes = 4 * height * width;
        // the reads of getRows, in a worker, and the requests it has not answered yet by id
        this._worker = new Worker(new URL("./tiff_rows_worker.js", import.meta.url));
        this._worker.postMessage({ file, dataOffset, frameBytes: this._frameBytes, width });
        this._requests = new Map();
        this._nextRequest = 0;
        this._worker.onmessage = ({ data: { id, rows } }) => {
            this._requests.get(id)(rows.map((buffer) => new Float32Array(buffer)));
            this._requests.delete(id);
        };
    }

    /**
     * the movie in a TIFF file: little-endian, one float32 sample per pixel, uncompressed, the frames one after another,
     * the number of frames in the description of the first page as tifffile ({"shape": [n_frames, height, width]}) or
     * ImageJ (images=n_frames) write it
     */
    static async open(file) {
        const tiff = await globalThis.GeoTIFF.fromBlob(file);
        const first = await tiff.getImage(0);
        const directory = first.getFileDirectory();
        const height = first.getHeight();
        const width = first.getWidth();
        if (!tiff.littleEndian) {
            throw new Error("the TIFF file is big-endian, only little-endian files are supported");
        }
        if (first.getSamplesPerPixel() !== 1 || first.getBitsPerSample() !== 32 || first.getSampleFormat() !== 3) {
            throw new Error("the frames must have one float32 sample per pixel");
        }
        if ((directory.getValue("Compression") ?? 1) !== 1) {
            throw new Error("the frames must be uncompressed");
        }

        // the strips of the first page one after another, a whole frame
        const offsets = asArray(await directory.loadValue("StripOffsets"));
        const byteCounts = asArray(await directory.loadValue("StripByteCounts"));
        const frameBytes = 4 * height * width;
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
        // the second frame right after the first, the last one inside the file
        if (nFrames > 1) {
            const second = (await tiff.getImage(1)).getFileDirectory();
            if (Number(await second.loadValueIndexed("StripOffsets", 0)) !== dataOffset + frameBytes) {
                throw new Error("the frames must be stored one after another");
            }
        }
        if (dataOffset + nFrames * frameBytes > file.size) {
            throw new Error(`the file is shorter than its ${nFrames} frames`);
        }
        return new TiffMovie(file, nFrames, height, width, dataOffset, frameRate);
    }

    /** frame t, [height * width] row-major */
    async getFrame(t) {
        const start = this.dataOffset + t * this._frameBytes;
        return new Float32Array(await this.file.slice(start, start + this._frameBytes).arrayBuffer());
    }

    /**
     * the rows firstRow:lastRow of the frames start:stop, one Float32Array [lastRow - firstRow, width] per frame, read
     * in a worker (tiff_rows_worker.js)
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
        const interval = Number(fields.finterval);
        return { nFrames: Number(fields.images), frameRate: interval > 0 ? 1 / interval : null };
    }
    throw new Error("the description of the first page has no number of frames (tifffile's shape or ImageJ's images)");
}
