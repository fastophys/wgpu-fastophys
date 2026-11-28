// The frames of a TIFF file whose pages hold one frame each in strips, uncompressed or compressed with PackBits (TIFF
// compression 32773): the strips of every page from the chain of IFDs, and the rows of a frame read from its strips,
// for TiffMovie (tiff.js) and its worker (tiff_rows_worker.js). tifffile.imwrite(..., compression="packbits") writes
// such files.

const STRIP_OFFSETS = 273;
const STRIP_BYTE_COUNTS = 279;
// the TIFF compression of PackBits
export const PACKBITS = 32773;
// the bytes of the TIFF types of the strip tags: SHORT, LONG, LONG8
const TYPE_BYTES = { 3: 2, 4: 4, 16: 8 };

/** the unsigned integer of the TIFF type at position of a DataView */
function getUnsigned(view, position, type, littleEndian) {
    if (type === 3) {
        return view.getUint16(position, littleEndian);
    }
    return type === 4 ? view.getUint32(position, littleEndian) : Number(view.getBigUint64(position, littleEndian));
}

/**
 * The strips of each page of a TIFF or BigTIFF file, from the chain of its IFDs: { offsets, byteCounts }, Float64Arrays
 * [n_pages * stripsPerPage], the strips of page i from i * stripsPerPage. Throws if a page has another number of strips.
 */
export async function readStripTables(file, littleEndian, stripsPerPage) {
    const header = new DataView(await file.slice(0, 16).arrayBuffer());
    const bigTiff = header.getUint16(2, littleEndian) === 43;
    // the bytes of the number of entries of an IFD, of an entry and of an offset, and the type of an offset
    const [countBytes, entryBytes, offsetBytes, offsetType] = bigTiff ? [8, 20, 8, 16] : [2, 12, 4, 4];
    let ifd = getUnsigned(header, bigTiff ? 8 : 4, offsetType, littleEndian);
    const offsets = [];
    const byteCounts = [];
    while (ifd !== 0) {
        // the IFD, whose entries the first 4 KiB usually hold
        let view = new DataView(await file.slice(ifd, ifd + 4096).arrayBuffer());
        const nEntries = getUnsigned(view, 0, bigTiff ? 16 : 3, littleEndian);
        const ifdBytes = countBytes + nEntries * entryBytes + offsetBytes;
        if (ifdBytes > view.byteLength) {
            view = new DataView(await file.slice(ifd, ifd + ifdBytes).arrayBuffer());
        }
        const tables = {};
        for (let e = 0; e < nEntries; e++) {
            const entry = countBytes + e * entryBytes;
            const tag = view.getUint16(entry, littleEndian);
            if (tag !== STRIP_OFFSETS && tag !== STRIP_BYTE_COUNTS) {
                continue;
            }
            const type = view.getUint16(entry + 2, littleEndian);
            const size = TYPE_BYTES[type];
            if (size === undefined) {
                throw new Error(`the strips of a page have values of the TIFF type ${type}`);
            }
            const count = getUnsigned(view, entry + 4, offsetType, littleEndian);
            // the values in the entry, or at the offset that it holds
            let values = view;
            let position = entry + 4 + offsetBytes;
            if (count * size > offsetBytes) {
                const at = getUnsigned(view, position, offsetType, littleEndian);
                values = new DataView(await file.slice(at, at + count * size).arrayBuffer());
                position = 0;
            }
            tables[tag] = Array.from({ length: count }, (_, i) =>
                getUnsigned(values, position + i * size, type, littleEndian)
            );
        }
        if (tables[STRIP_OFFSETS]?.length !== stripsPerPage || tables[STRIP_BYTE_COUNTS]?.length !== stripsPerPage) {
            throw new Error(`page ${offsets.length / stripsPerPage} has other strips than the first page`);
        }
        offsets.push(...tables[STRIP_OFFSETS]);
        byteCounts.push(...tables[STRIP_BYTE_COUNTS]);
        ifd = getUnsigned(view, countBytes + nEntries * entryBytes, offsetType, littleEndian);
    }
    return { offsets: Float64Array.from(offsets), byteCounts: Float64Array.from(byteCounts) };
}

/** the bytes of compressed decoded with PackBits into out, from its start until it is full */
export function decodePackBits(compressed, out) {
    let i = 0;
    let o = 0;
    while (o < out.length && i < compressed.length) {
        // a header byte n, signed: n + 1 literal bytes, 1 - n copies of the next byte, or nothing for -128
        const n = (compressed[i++] << 24) >> 24;
        if (n >= 0) {
            out.set(compressed.subarray(i, i + n + 1), o);
            i += n + 1;
            o += n + 1;
        } else if (n !== -128) {
            out.fill(compressed[i++], o, o + 1 - n);
            o += 1 - n;
        }
    }
    if (o < out.length) {
        throw new Error("a PackBits strip has fewer bytes than its rows");
    }
}

/**
 * The bytes of the rows firstRow:lastRow of a frame of a movie in strips, as an ArrayBuffer: read from file and decoded,
 * the strips of the rows read in parallel. layout: { offsets, byteCounts } of readStripTables, stripsPerPage,
 * rowsPerStrip, rowBytes, height and compression, 1 or PACKBITS.
 */
export async function readStripRows(file, layout, frame, firstRow, lastRow) {
    const { offsets, byteCounts, stripsPerPage, rowsPerStrip, rowBytes, height, compression } = layout;
    const out = new Uint8Array((lastRow - firstRow) * rowBytes);
    const firstStrip = Math.floor(firstRow / rowsPerStrip);
    const lastStrip = Math.floor((lastRow - 1) / rowsPerStrip);
    await Promise.all(
        Array.from({ length: lastStrip - firstStrip + 1 }, async (_, k) => {
            const strip = firstStrip + k;
            const index = frame * stripsPerPage + strip;
            const bytes = new Uint8Array(
                await file.slice(offsets[index], offsets[index] + byteCounts[index]).arrayBuffer()
            );
            const firstStripRow = strip * rowsPerStrip;
            let rows = bytes;
            if (compression === PACKBITS) {
                rows = new Uint8Array(Math.min(rowsPerStrip, height - firstStripRow) * rowBytes);
                decodePackBits(bytes, rows);
            }
            // the rows of the strip in firstRow:lastRow
            const from = Math.max(firstRow, firstStripRow);
            const to = Math.min(lastRow, firstStripRow + rowsPerStrip, height);
            out.set(
                rows.subarray((from - firstStripRow) * rowBytes, (to - firstStripRow) * rowBytes),
                (from - firstRow) * rowBytes
            );
        })
    );
    return out.buffer;
}
