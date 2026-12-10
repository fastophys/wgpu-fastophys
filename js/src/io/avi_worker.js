// A reader of the AVI files of a folder for ArrayMovie (array_movie.js), in a module worker: the AVI files of
// uncompressed 8-bit grayscale frames (the FourCC GREY, Y800 or Y8) of a folder, as a Miniscope writes them (0.avi,
// 1.avi, ... or msCam1.avi, msCam2.avi, ...), are one movie, the files in the order of the numbers in their names. The
// idx1 index of a file gives the position of each frame in it, so that the read of rows of a frame is one File.slice,
// without decoding. The rows keep their order in the file. The messages are those of hdf5_worker.js, with source
// { files }, the Files of the folder by their paths in it, [path, File] each, as for zarr_worker.js:
//
//     list { source }:        the folders with AVI files, an array each, at the path "/<folder>", "/" for the folder
//                             itself
//     open { source, path }:  also frameRate, the frameRate of the metaData.json of the folder, as a Miniscope writes
//                             it ("20FPS"), null without one

// the FourCCs of uncompressed 8-bit grayscale frames
const GRAYSCALE_CODECS = new Set(["GREY", "Y800", "Y8  "]);
// the order of the AVI files of a folder: 2.avi before 10.avi
const collator = new Intl.Collator("en", { numeric: true });

// the open movie, see openFolder
let movie = null;

/** the bytes start:stop of file, fewer at its end */
async function readBytes(file, start, stop) {
    return new DataView(await file.slice(start, stop).arrayBuffer());
}

/** the four characters at offset of view, a FourCC */
function getTag(view, offset) {
    return String.fromCharCode(...new Uint8Array(view.buffer, view.byteOffset + offset, 4));
}

/** the folder of a path in the dropped folder, "" for the folder itself */
function getFolder(path) {
    return path.includes("/") ? path.slice(0, path.lastIndexOf("/")) : "";
}

/**
 * the video stream of the list strl of an AVI file, its chunks in view, from its strh and the BITMAPINFOHEADER of its
 * strf: { width, height, bitCount, codec }, codec the FourCC of its frames or "BI_RGB" for uncompressed RGB; null for
 * another stream
 */
function parseStreamList(view) {
    let isVideo = false;
    for (let position = 0; position + 8 <= view.byteLength; ) {
        const [tag, size] = [getTag(view, position), view.getUint32(position + 4, true)];
        if (tag === "strh" && size >= 4) {
            isVideo = getTag(view, position + 8) === "vids";
        } else if (tag === "strf" && isVideo && size >= 20) {
            const compression = view.getUint32(position + 24, true);
            return {
                width: view.getInt32(position + 12, true),
                height: Math.abs(view.getInt32(position + 16, true)),
                bitCount: view.getUint16(position + 22, true),
                codec: compression === 0 ? "BI_RGB" : getTag(view, position + 24),
            };
        }
        position += 8 + size + (size % 2);
    }
    return null;
}

/**
 * the first video stream of the list hdrl of an AVI file, its chunks in view: the stream of parseStreamList with its
 * index, the number of the stream in the tags of its chunks ("00dc" of stream 0); null without one
 */
function parseHeaderList(view) {
    let index = 0;
    for (let position = 0; position + 12 <= view.byteLength; ) {
        const size = view.getUint32(position + 4, true);
        if (getTag(view, position) === "LIST" && getTag(view, position + 8) === "strl") {
            const length = Math.min(size - 4, view.byteLength - position - 12);
            const stream = parseStreamList(new DataView(view.buffer, view.byteOffset + position + 12, length));
            if (stream !== null) {
                return { index, ...stream };
            }
            index++;
        }
        position += 8 + size + (size % 2);
    }
    return null;
}

/**
 * the frames of an AVI file of uncompressed 8-bit grayscale frames: { width, height, rowBytes, offsets }, rowBytes the
 * bytes of a row with its padding, offsets the byte offsets of the frames in the file, from its idx1 index
 */
async function parseAviFile(file) {
    const header = await readBytes(file, 0, 12);
    if (header.byteLength < 12 || getTag(header, 0) !== "RIFF" || getTag(header, 8) !== "AVI ") {
        throw new Error(`${file.name} is not an AVI file`);
    }
    const riffEnd = Math.min(8 + header.getUint32(4, true), file.size);
    // the video stream, the offset of the type "movi" of the list of the frames, from which idx1 counts the offsets of
    // the frames, and the entries of idx1, 16 bytes each
    let stream = null;
    let movi = null;
    let index = null;
    for (let position = 12; position + 12 <= riffEnd && index === null; ) {
        const chunk = await readBytes(file, position, position + 12);
        const [tag, size, listType] = [getTag(chunk, 0), chunk.getUint32(4, true), getTag(chunk, 8)];
        if (tag === "LIST" && listType === "hdrl") {
            stream = parseHeaderList(await readBytes(file, position + 12, position + 8 + size));
        } else if (tag === "LIST" && listType === "movi") {
            movi = position + 8;
        } else if (tag === "idx1") {
            index = await readBytes(file, position + 8, position + 8 + size);
        }
        position += 8 + size + (size % 2);
    }
    // a file of more than about 1 GB continues in more RIFF chunks, of the form AVIX, which idx1 does not index
    if (riffEnd + 12 <= file.size && getTag(await readBytes(file, riffEnd, riffEnd + 12), 8) === "AVIX") {
        throw new Error(`${file.name} is an AVI file of more than 1 GB (OpenDML), which AviMovie does not read`);
    }
    if (stream === null) {
        throw new Error(`${file.name} has no video stream`);
    }
    if (!GRAYSCALE_CODECS.has(stream.codec) || stream.bitCount !== 8) {
        throw new Error(
            `${file.name} holds frames of the codec ${stream.codec.trim()} with ${stream.bitCount} bits per pixel: ` +
                "AviMovie reads uncompressed 8-bit grayscale frames, of the codec GREY, Y800 or Y8"
        );
    }
    if (movi === null || index === null) {
        throw new Error(`${file.name} has no idx1 index of its frames`);
    }

    // the frames: the chunks of the stream in idx1, without those of size 0, of frames that the writer dropped
    const tags = new Set(["db", "dc"].map((type) => `${String(stream.index).padStart(2, "0")}${type}`));
    const offsets = [];
    let frameBytes = null;
    for (let entry = 0; entry + 16 <= index.byteLength; entry += 16) {
        const size = index.getUint32(entry + 12, true);
        if (!tags.has(getTag(index, entry)) || size === 0) {
            continue;
        }
        frameBytes ??= size;
        if (size !== frameBytes) {
            throw new Error(`${file.name} holds frames of ${frameBytes} and of ${size} bytes`);
        }
        offsets.push(index.getUint32(entry + 8, true));
    }
    if (offsets.length === 0) {
        throw new Error(`${file.name} has no frames in its idx1 index`);
    }
    const rowBytes = frameBytes / stream.height;
    if (!Number.isInteger(rowBytes) || rowBytes < stream.width) {
        throw new Error(`${file.name} holds frames of ${frameBytes} bytes, not of ${stream.height} x ${stream.width}`);
    }
    // idx1 counts the offsets of the chunks from the type "movi", or from the start of the file
    const isChunkAt = async (position) =>
        position + 4 <= file.size && tags.has(getTag(await readBytes(file, position, position + 4), 0));
    const base = (await isChunkAt(movi + offsets[0])) ? movi : (await isChunkAt(offsets[0])) ? 0 : null;
    if (base === null || base + offsets.at(-1) + 8 + frameBytes > file.size) {
        throw new Error(`${file.name}: its idx1 index does not give the positions of its frames`);
    }
    // the values of a frame follow the 8 bytes of the tag and the size of its chunk
    const frameOffsets = Float64Array.from(offsets, (offset) => base + offset + 8);
    return { width: stream.width, height: stream.height, rowBytes, offsets: frameOffsets };
}

/**
 * the AVI files of a folder, its Files by their paths in it ([path, File] each), by the folders that hold them: a Map
 * from the path of a folder to its AVI files, [path, File] each, in the order of the numbers in their names. Hidden
 * files, such as the ._0.avi that macOS writes, are not AVI files.
 */
function getAviFolders(files) {
    const folders = new Map();
    for (const [path, file] of files) {
        if (/\.avi$/i.test(path) && !file.name.startsWith(".")) {
            const folder = getFolder(path);
            if (!folders.has(folder)) {
                folders.set(folder, []);
            }
            folders.get(folder).push([path, file]);
        }
    }
    for (const entries of folders.values()) {
        entries.sort(([a], [b]) => collator.compare(a, b));
    }
    return folders;
}

/**
 * the movie of AVI files, [path, File] each, in their order in the movie: { files, offsets, starts, nFrames, height,
 * width, rowBytes }, offsets the byte offsets of the frames of each file, starts the first frame of each file in the
 * movie
 */
async function openFolder(entries) {
    const avis = await Promise.all(entries.map(([, file]) => parseAviFile(file)));
    const [{ width, height, rowBytes }] = avis;
    const starts = [];
    let nFrames = 0;
    avis.forEach((avi, i) => {
        if (avi.width !== width || avi.height !== height || avi.rowBytes !== rowBytes) {
            const [name, firstName] = [entries[i][1].name, entries[0][1].name];
            const sizes = `${avi.height} x ${avi.width}, ${firstName} of ${height} x ${width}`;
            throw new Error(`${name} holds frames of ${sizes}`);
        }
        starts.push(nFrames);
        nFrames += avi.offsets.length;
    });
    const files = entries.map(([, file]) => file);
    return { files, offsets: avis.map((avi) => avi.offsets), starts, nFrames, height, width, rowBytes };
}

/**
 * the frame rate of the metaData.json of folder, as a Miniscope writes it ("frameRate": "20FPS"), null without one: of
 * the file metaData.json, else of the only file whose name ends with metaData.json, such as neural_metaData.json
 */
async function readFrameRate(files, folder) {
    const candidates = files.filter(([path]) => getFolder(path) === folder && /metadata\.json$/i.test(path));
    const exact = candidates.filter(([path]) => /(^|\/)metadata\.json$/i.test(path));
    const [entry] = exact.length > 0 ? exact : candidates.length === 1 ? candidates : [];
    if (entry === undefined) {
        return null;
    }
    try {
        const frameRate = parseFloat(JSON.parse(await entry[1].text()).frameRate);
        return frameRate > 0 ? frameRate : null;
    } catch {
        return null;
    }
}

/** the File of frame t of the open movie, and the byte offset of the frame in it */
function locateFrame(t) {
    let [low, high] = [0, movie.starts.length - 1];
    while (low < high) {
        const middle = (low + high + 1) >> 1;
        if (movie.starts[middle] <= t) {
            low = middle;
        } else {
            high = middle - 1;
        }
    }
    return [movie.files[low], movie.offsets[low][t - movie.starts[low]]];
}

const handlers = {
    async list({ source }) {
        const arrays = [];
        let error = null;
        for (const [folder, entries] of getAviFolders(source.files)) {
            try {
                const { nFrames, height, width } = await openFolder(entries);
                arrays.push({ path: `/${folder}`, shape: [nFrames, height, width], dtype: "uint8" });
            } catch (folderError) {
                error ??= folderError;
            }
        }
        // AVI files that AviMovie does not read, and no others: why
        if (arrays.length === 0 && error !== null) {
            throw error;
        }
        return { arrays, motionCorrection: false };
    },
    async open({ source, path }) {
        const entries = getAviFolders(source.files).get(path.slice(1));
        if (entries === undefined) {
            throw new Error(`the folder ${path} holds no AVI files`);
        }
        movie = await openFolder(entries);
        const shape = [movie.nFrames, movie.height, movie.width];
        const frameRate = await readFrameRate(source.files, path.slice(1));
        return { shape, dtype: "uint8", chunkFrames: null, frameRate };
    },
    async read({ start, stop, firstRow, lastRow }) {
        const { width, rowBytes } = movie;
        const nRows = lastRow - firstRow;
        const values = new Uint8Array((stop - start) * nRows * width);
        await Promise.all(
            Array.from({ length: stop - start }, async (_, i) => {
                const [file, offset] = locateFrame(start + i);
                const first = offset + firstRow * rowBytes;
                const bytes = new Uint8Array(await file.slice(first, first + nRows * rowBytes).arrayBuffer());
                const target = i * nRows * width;
                if (rowBytes === width) {
                    values.set(bytes, target);
                    return;
                }
                // without the padding of the rows to multiples of 4 bytes
                for (let row = 0; row < nRows; row++) {
                    values.set(bytes.subarray(row * rowBytes, row * rowBytes + width), target + row * width);
                }
            })
        );
        return { buffer: values.buffer, transfer: [values.buffer] };
    },
};

onmessage = async ({ data }) => {
    try {
        const { transfer = [], ...reply } = await handlers[data.type](data);
        postMessage({ id: data.id, ...reply }, transfer);
    } catch (error) {
        postMessage({ id: data.id, error: error.message });
    }
};
