// An HDF5 file written from its start to its end (writeHdf5), for files larger than the memory of WebAssembly, where
// h5wasm builds a file: the page streams the bytes to a download (download.js). No Python version: h5py writes the
// files of the Python version. The file has the format of h5py's libver="latest": a superblock of version 3, object
// headers of version 2 whose groups hold their links in the header, the strings of the attributes in one global heap
// collection, then the data of the datasets. A dataset is contiguous, or chunked by columns with the implicit chunk
// index (HDF5 1.10 and later), the chunks one after the other, so that the page writes a large matrix block by block.

// the address of nothing, and the signatures
const UNDEFINED = 0xffffffffffffffffn;
const SIGNATURE = [0x89, 0x48, 0x44, 0x46, 0x0d, 0x0a, 0x1a, 0x0a];
// the smallest size of a global heap collection
const MIN_COLLECTION_BYTES = 4096;
// the bytes of a write of the data of a contiguous dataset
const WRITE_BYTES = 2 ** 24;

/** Jenkins' lookup3 hash of bytes, hashlittle with an initial value of 0, the checksum of HDF5 */
export function lookup3(bytes) {
    const rotate = (x, k) => (x << k) | (x >>> (32 - k));
    let length = bytes.length;
    let a = (0xdeadbeef + length) >>> 0;
    let b = a;
    let c = a;
    const word = (i) => bytes[i] | (bytes[i + 1] << 8) | (bytes[i + 2] << 16) | (bytes[i + 3] << 24);
    let i = 0;
    while (length > 12) {
        a = (a + word(i)) | 0;
        b = (b + word(i + 4)) | 0;
        c = (c + word(i + 8)) | 0;
        // mix
        a = (a - c) | 0;
        a ^= rotate(c, 4);
        c = (c + b) | 0;
        b = (b - a) | 0;
        b ^= rotate(a, 6);
        a = (a + c) | 0;
        c = (c - b) | 0;
        c ^= rotate(b, 8);
        b = (b + a) | 0;
        a = (a - c) | 0;
        a ^= rotate(c, 16);
        c = (c + b) | 0;
        b = (b - a) | 0;
        b ^= rotate(a, 19);
        a = (a + c) | 0;
        c = (c - b) | 0;
        c ^= rotate(b, 4);
        b = (b + a) | 0;
        length -= 12;
        i += 12;
    }
    if (length === 0) {
        return c >>> 0;
    }
    // the last bytes, the missing ones 0
    const tail = new Uint8Array(12);
    tail.set(bytes.subarray(i, i + length));
    a = (a + (tail[0] | (tail[1] << 8) | (tail[2] << 16) | (tail[3] << 24))) | 0;
    b = (b + (tail[4] | (tail[5] << 8) | (tail[6] << 16) | (tail[7] << 24))) | 0;
    c = (c + (tail[8] | (tail[9] << 8) | (tail[10] << 16) | (tail[11] << 24))) | 0;
    // final
    c ^= b;
    c = (c - rotate(b, 14)) | 0;
    a ^= c;
    a = (a - rotate(c, 11)) | 0;
    b ^= a;
    b = (b - rotate(a, 25)) | 0;
    c ^= b;
    c = (c - rotate(b, 16)) | 0;
    a ^= c;
    a = (a - rotate(c, 4)) | 0;
    b ^= a;
    b = (b - rotate(a, 14)) | 0;
    c ^= b;
    c = (c - rotate(b, 24)) | 0;
    return c >>> 0;
}

/** Bytes of little-endian fields, appended in order */
class ByteWriter {
    constructor() {
        this._bytes = [];
    }

    u8(...values) {
        this._bytes.push(...values);
        return this;
    }

    u16(value) {
        return this.u8(value & 0xff, (value >>> 8) & 0xff);
    }

    u32(value) {
        return this.u8(value & 0xff, (value >>> 8) & 0xff, (value >>> 16) & 0xff, (value >>> 24) & 0xff);
    }

    /** an address or a length of 8 bytes, a number or a BigInt */
    u64(value) {
        let big = BigInt(value);
        for (let i = 0; i < 8; i++) {
            this._bytes.push(Number(big & 0xffn));
            big >>= 8n;
        }
        return this;
    }

    /** the value in n bytes */
    uint(value, n) {
        for (let i = 0; i < n; i++) {
            this._bytes.push(Math.floor(value / 2 ** (8 * i)) & 0xff);
        }
        return this;
    }

    ascii(text) {
        for (let i = 0; i < text.length; i++) {
            this._bytes.push(text.charCodeAt(i));
        }
        return this;
    }

    bytes(values) {
        this._bytes.push(...values);
        return this;
    }

    get length() {
        return this._bytes.length;
    }

    toArray() {
        return Uint8Array.from(this._bytes);
    }
}

/** the Datatype message of a dtype: "<f4" float32 or "<i8" int64, little-endian */
function encodeDatatype(dtype) {
    const out = new ByteWriter();
    if (dtype === "<f4") {
        // IEEE float: implied mantissa MSB, the sign bit at 31; 32 bits, exponent at 23 of 8 bits, mantissa at 0 of 23
        // bits, exponent bias 127
        out.u8(0x11, 0x20, 0x1f, 0x00).u32(4).u16(0).u16(32).u8(23, 8, 0, 23).u32(127);
    } else if (dtype === "<i8") {
        // signed fixed point of 64 bits
        out.u8(0x10, 0x08, 0x00, 0x00).u32(8).u16(0).u16(64);
    } else {
        throw new Error(`no HDF5 datatype for ${dtype}`);
    }
    return out.toArray();
}

/** the bytes of an element of dtype */
function getItemSize(dtype) {
    return { "<f4": 4, "<i8": 8 }[dtype];
}

/** the Datatype message of a variable-length UTF-8 string, null terminated, as h5py writes a str */
function encodeStringDatatype() {
    // its base type: unsigned fixed point of 8 bits
    const out = new ByteWriter().u8(0x19, 0x01, 0x01, 0x00).u32(16);
    return out.u8(0x10, 0x00, 0x00, 0x00).u32(1).u16(0).u16(8).toArray();
}

/** the Dataspace message of shape: simple, its largest dimensions those of shape; scalar for [] */
function encodeDataspace(shape) {
    const out = new ByteWriter().u8(2, shape.length, shape.length > 0 ? 1 : 0, shape.length > 0 ? 1 : 0);
    for (let pass = 0; pass < (shape.length > 0 ? 2 : 0); pass++) {
        shape.forEach((size) => out.u64(size));
    }
    return out.toArray();
}

/** an object header message of type, data and flags */
function encodeMessage(type, data, flags = 0) {
    return new ByteWriter().u8(type).u16(data.length).u8(flags).bytes(data).toArray();
}

/**
 * The object header of version 2 of messages, at most 2^16 bytes of messages: OHDR, the size of its messages in 2
 * bytes, the messages and the checksum
 */
function encodeObjectHeader(messages) {
    const size = messages.reduce((total, message) => total + message.length, 0);
    const out = new ByteWriter().ascii("OHDR").u8(2);
    if (size < 256) {
        out.u8(0x00, size);
    } else {
        out.u8(0x01).u16(size);
    }
    messages.forEach((message) => out.bytes(message));
    const bytes = out.toArray();
    const header = new Uint8Array(bytes.length + 4);
    header.set(bytes);
    new DataView(header.buffer).setUint32(bytes.length, lookup3(bytes), true);
    return header;
}

/** the Link Info message of a group whose links are in its header */
function encodeLinkInfo() {
    return encodeMessage(0x02, new ByteWriter().u8(0, 0).u64(UNDEFINED).u64(UNDEFINED).toArray());
}

/** the Group Info message: up to 65535 links in the header */
function encodeGroupInfo() {
    return encodeMessage(0x0a, new ByteWriter().u8(0, 1).u16(65535).u16(65534).toArray(), 0x01);
}

/** the Attribute Info message of an object whose attributes are in its header */
function encodeAttributeInfo() {
    return encodeMessage(0x15, new ByteWriter().u8(0, 0).u64(UNDEFINED).u64(UNDEFINED).toArray(), 0x04);
}

/** the Link message of a hard link name to the object header at address */
function encodeLink(name, address) {
    const nameBytes = new TextEncoder().encode(name);
    if (nameBytes.length > 255) {
        throw new Error(`the link name ${name} is too long`);
    }
    return encodeMessage(0x06, new ByteWriter().u8(1, 0, nameBytes.length).bytes(nameBytes).u64(address).toArray());
}

/**
 * the Attribute message of name with a string value, scalar, its bytes the object index of the global heap collection
 * at collection
 */
function encodeStringAttribute(name, length, collection, index) {
    const datatype = encodeStringDatatype();
    const dataspace = encodeDataspace([]);
    const out = new ByteWriter()
        .u8(3, 0)
        .u16(name.length + 1)
        .u16(datatype.length)
        .u16(dataspace.length)
        .u8(0)
        .ascii(name)
        .u8(0)
        .bytes(datatype)
        .bytes(dataspace)
        .u32(length)
        .u64(collection)
        .u32(index);
    return encodeMessage(0x0c, out.toArray());
}

/** the bytes of the length of the largest of values, at least 1 */
function getEncodedLength(values) {
    const largest = Math.max(...values);
    let n = 1;
    while (largest >= 2 ** (8 * n)) {
        n++;
    }
    return n;
}

/**
 * Writes an HDF5 file of root from its start to its end, each part through await write(bytes), bytes a Uint8Array that
 * write may keep. root is a group: { type: "group", attributes, children }, children by name, each a group or a
 * dataset: { type: "dataset", dtype, shape, attributes, data }, data a typed array of the values of shape in C order,
 * or for a chunked dataset of 2 dimensions [rows, columns], { chunkColumns, getChunk }, await getChunk(i) the values
 * [rows, chunkColumns] in C order of the columns from i chunkColumns on, the columns beyond the last 0. attributes are
 * strings by name, as h5py writes a str, or absent. dtype is "<f4" (float32) or "<i8" (int64, a BigInt64Array, or an
 * Int32Array of the two 32-bit halves of each value).
 */
export async function writeHdf5(root, write) {
    // the objects in the order of their headers: depth first, the children of a group in their order
    const objects = [];
    const visit = (node, name) => {
        const object = { node, name, children: [] };
        objects.push(object);
        if (node.type === "group") {
            for (const [childName, child] of Object.entries(node.children)) {
                object.children.push(visit(child, childName));
            }
        }
        return object;
    };
    visit(root, "/");

    // the strings of the attributes in one global heap collection, objects from index 1 on
    const strings = [];
    for (const { node } of objects) {
        for (const value of Object.values(node.attributes ?? {})) {
            if (!strings.includes(value)) {
                strings.push(value);
            }
        }
    }
    const encodedStrings = strings.map((value) => new TextEncoder().encode(value));
    const heapObjectBytes = encodedStrings.reduce((total, bytes) => total + 16 + Math.ceil(bytes.length / 8) * 8, 0);
    const collectionBytes = strings.length === 0 ? 0 : Math.max(MIN_COLLECTION_BYTES, 16 + heapObjectBytes + 16);
    const collectionAddress = 48;

    // the bytes of each header: its messages with the addresses 0, which have the same size
    const encodeHeader = (object, addressOf, dataAddress) => {
        const { node } = object;
        const messages = [];
        if (node.type === "group") {
            messages.push(encodeLinkInfo(), encodeGroupInfo());
            for (const child of object.children) {
                messages.push(encodeLink(child.name, addressOf(child)));
            }
        } else {
            const { dtype, shape } = node;
            const chunked = node.data.getChunk !== undefined;
            messages.push(encodeMessage(0x01, encodeDataspace(shape)));
            messages.push(encodeMessage(0x03, encodeDatatype(dtype), 0x01));
            // the fill value: allocated late and contiguous, or early for the implicit chunk index, written if set
            messages.push(encodeMessage(0x05, new ByteWriter().u8(3, chunked ? 0x09 : 0x0a).toArray(), 0x01));
            const layout = new ByteWriter();
            if (chunked) {
                const dimensions = [shape[0], node.data.chunkColumns, getItemSize(dtype)];
                const n = getEncodedLength(dimensions);
                layout.u8(4, 2, 0, 3, n);
                dimensions.forEach((size) => layout.uint(size, n));
                layout.u8(2).u64(dataAddress);
                messages.push(encodeMessage(0x08, layout.toArray(), 0x01));
            } else {
                const bytes = object.dataBytes;
                layout.u8(3, 1).u64(bytes === 0 ? UNDEFINED : dataAddress).u64(bytes);
                messages.push(encodeMessage(0x08, layout.toArray()));
            }
        }
        const attributes = Object.entries(node.attributes ?? {});
        if (attributes.length > 0) {
            messages.push(encodeAttributeInfo());
            for (const [name, value] of attributes) {
                const index = strings.indexOf(value);
                messages.push(encodeStringAttribute(name, encodedStrings[index].length, collectionAddress, index + 1));
            }
        }
        return encodeObjectHeader(messages);
    };

    // the bytes of the data of each dataset
    for (const object of objects) {
        const { node } = object;
        if (node.type === "dataset") {
            const itemSize = getItemSize(node.dtype);
            if (node.data.getChunk !== undefined) {
                const [rows, columns] = node.shape;
                const nChunks = Math.ceil(columns / node.data.chunkColumns);
                object.dataBytes = nChunks * rows * node.data.chunkColumns * itemSize;
            } else {
                object.dataBytes = node.shape.reduce((total, size) => total * size, 1) * itemSize;
            }
        }
    }
    // the addresses: the superblock, the collection, the headers, then the data at multiples of 8
    let address = collectionAddress + collectionBytes;
    for (const object of objects) {
        object.headerBytes = encodeHeader(object, () => 0, 0).length;
        object.address = address;
        address += object.headerBytes;
    }
    for (const object of objects) {
        if (object.node.type === "dataset") {
            address = Math.ceil(address / 8) * 8;
            object.dataAddress = address;
            address += object.dataBytes;
        }
    }
    const endOfFile = address;

    // the superblock
    const superblock = new ByteWriter()
        .bytes(SIGNATURE)
        .u8(3, 8, 8, 0)
        .u64(0)
        .u64(UNDEFINED)
        .u64(endOfFile)
        .u64(objects[0].address);
    const superblockBytes = superblock.toArray();
    const superblockOut = new Uint8Array(48);
    superblockOut.set(superblockBytes);
    new DataView(superblockOut.buffer).setUint32(44, lookup3(superblockBytes), true);
    await write(superblockOut);

    // the global heap collection: its objects, then the free space
    if (collectionBytes > 0) {
        const collection = new ByteWriter().ascii("GCOL").u8(1, 0, 0, 0).u64(collectionBytes);
        encodedStrings.forEach((bytes, i) => {
            collection.u16(i + 1).u16(0).u32(0).u64(bytes.length).bytes(bytes);
            collection.bytes(new Uint8Array(Math.ceil(bytes.length / 8) * 8 - bytes.length));
        });
        const free = collectionBytes - collection.length;
        collection.u16(0).u16(0).u32(0).u64(free);
        const bytes = new Uint8Array(collectionBytes);
        bytes.set(collection.toArray());
        await write(bytes);
    }

    // the headers, then the data; a write can take the buffer of its bytes
    let position = collectionAddress + collectionBytes;
    for (const object of objects) {
        const header = encodeHeader(object, (child) => child.address, object.dataAddress ?? 0);
        position += header.length;
        await write(header);
    }
    for (const object of objects) {
        const { node } = object;
        if (node.type !== "dataset") {
            continue;
        }
        if (object.dataAddress > position) {
            await write(new Uint8Array(object.dataAddress - position));
            position = object.dataAddress;
        }
        if (node.data.getChunk !== undefined) {
            const [rows, columns] = node.shape;
            const chunkBytes = rows * node.data.chunkColumns * getItemSize(node.dtype);
            for (let i = 0; i < Math.ceil(columns / node.data.chunkColumns); i++) {
                const chunk = await node.data.getChunk(i);
                if (chunk.byteLength !== chunkBytes) {
                    throw new Error(`chunk ${i} of a dataset has ${chunk.byteLength} bytes, not ${chunkBytes}`);
                }
                await write(new Uint8Array(chunk.buffer, chunk.byteOffset, chunk.byteLength));
            }
        } else {
            const bytes = new Uint8Array(node.data.buffer, node.data.byteOffset, node.data.byteLength);
            if (bytes.length !== object.dataBytes) {
                throw new Error(`a dataset of shape [${node.shape}] has ${bytes.length} bytes of data`);
            }
            for (let start = 0; start < bytes.length; start += WRITE_BYTES) {
                await write(bytes.slice(start, Math.min(start + WRITE_BYTES, bytes.length)));
            }
        }
        position += object.dataBytes;
    }
    if (position !== endOfFile) {
        throw new Error(`the HDF5 writer wrote ${position} bytes, not the ${endOfFile} of its layout`);
    }
}
