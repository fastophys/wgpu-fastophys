// The rows of frames of a TiffMovie in float32, read in a worker so that the reads of the compression overlap the
// uploads and the GPU work of the main thread: first a message with the file, where its frames are, their dtype and
// byte order, then requests { id, start, stop, firstRow, lastRow }, each answered with { id, rows }, rows the
// ArrayBuffers of the rows firstRow:lastRow of each frame start:stop, one read per frame. The float32 rows of a movie
// are transferred as read: copying them into one array costs Firefox about 9% of the throughput of reads of 128 KB. The
// integers of a raw movie are converted to float32, as the Python version reads them. A movie with a frame per page in
// strips is read from them (tiff_strips.js). A module worker.

import { readStripRows } from "./tiff_strips.js";

// the typed array of each dtype of a TiffMovie
const ARRAY_TYPES = {
    uint8: Uint8Array,
    int8: Int8Array,
    uint16: Uint16Array,
    int16: Int16Array,
    float32: Float32Array,
};

let movie = null;

onmessage = async ({ data }) => {
    if (data.file !== undefined) {
        movie = data;
        return;
    }
    const { file, dataOffset, frameBytes, width, dtype, littleEndian, strips } = movie;
    const { id, start, stop, firstRow, lastRow } = data;
    const arrayType = ARRAY_TYPES[dtype];
    const rowBytes = arrayType.BYTES_PER_ELEMENT * width;
    const nBytes = (lastRow - firstRow) * rowBytes;
    const rows = await Promise.all(
        Array.from({ length: stop - start }, async (_, i) => {
            const offset = dataOffset + (start + i) * frameBytes + firstRow * rowBytes;
            const buffer =
                strips === null
                    ? await file.slice(offset, offset + nBytes).arrayBuffer()
                    : await readStripRows(file, strips, start + i, firstRow, lastRow);
            return dtype === "float32" ? buffer : convertToFloat32(buffer, arrayType, littleEndian);
        })
    );
    postMessage({ id, rows }, rows);
};

/**
 * the float32 values of the integers of arrayType in buffer, as an ArrayBuffer. The 16-bit values of a big-endian file
 * are swapped first into the byte order of typed arrays, as swapBytes of tiff.js does.
 */
function convertToFloat32(buffer, arrayType, littleEndian) {
    if (!littleEndian && arrayType.BYTES_PER_ELEMENT === 2) {
        const words = new Uint16Array(buffer);
        for (let i = 0; i < words.length; i++) {
            words[i] = (words[i] >> 8) | ((words[i] & 0xff) << 8);
        }
    }
    return Float32Array.from(new arrayType(buffer)).buffer;
}
