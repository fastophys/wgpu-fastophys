// The rows of frames of a TiffMovie, read in a worker so that the reads of the compression overlap the uploads and the
// GPU work of the main thread: first a message with the file and where its frames are, then requests
// { id, start, stop, firstRow, lastRow }, each answered with { id, rows }, rows the ArrayBuffers of the rows
// firstRow:lastRow of each frame start:stop, one read per frame, transferred as read: copying them into one array costs
// Firefox about 9% of the throughput of reads of 128 KB

let movie = null;

onmessage = async ({ data }) => {
    if (data.file !== undefined) {
        movie = data;
        return;
    }
    const { file, dataOffset, frameBytes, width } = movie;
    const { id, start, stop, firstRow, lastRow } = data;
    const nBytes = 4 * (lastRow - firstRow) * width;
    const rows = await Promise.all(
        Array.from({ length: stop - start }, (_, i) => {
            const offset = dataOffset + (start + i) * frameBytes + 4 * firstRow * width;
            return file.slice(offset, offset + nBytes).arrayBuffer();
        })
    );
    postMessage({ id, rows }, rows);
};
