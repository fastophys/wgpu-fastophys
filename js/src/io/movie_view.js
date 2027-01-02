// The spatial crop and the temporal subset of a movie, which the buttons "Spatial crop" and "Temporal subset" of the
// card of the motion correction choose for all steps (main.js): MovieView.

/**
 * The frames first:stop of movie, a TiffMovie, a ScanImageTiff or an ArrayMovie, each cropped to its rows top:top +
 * height and its columns left:left + width, with the readers and the fields of the movie classes for these frames and
 * pixels: getFrame, readRowsPerFrame and getRows, nFrames, height, width, dtype, frameRate, path and file. The steps
 * read it as they read a movie of a file. The Python version has no such class: its scripts slice their arrays.
 */
export class MovieView {
    constructor(
        movie,
        { first = 0, stop = movie.nFrames, top = 0, left = 0, height = movie.height, width = movie.width } = {}
    ) {
        this.source = movie;
        this._first = first;
        this._top = top;
        this._left = left;
        this.nFrames = stop - first;
        this.height = height;
        this.width = width;
        this.dtype = movie.dtype;
        this.frameRate = movie.frameRate;
        this.path = movie.path;
        this.file = movie.file;
    }

    /** frame t, [height * width] row-major float32 values, as TiffMovie.getFrame */
    async getFrame(t) {
        const frame = await this.source.getFrame(this._first + t);
        const sourceWidth = this.source.width;
        return this._cropColumns(frame.subarray(this._top * sourceWidth, (this._top + this.height) * sourceWidth));
    }

    /**
     * the rows firstRow:lastRow of each frame start:stop, [lastRow - firstRow, width] row-major in a typed array of
     * the dtype each, as TiffMovie.readRowsPerFrame
     */
    async readRowsPerFrame(start, stop, firstRow, lastRow) {
        const [first, top] = [this._first, this._top];
        const frames = await this.source.readRowsPerFrame(first + start, first + stop, top + firstRow, top + lastRow);
        return frames.map((rows) => this._cropColumns(rows));
    }

    /**
     * the rows firstRow:lastRow of the frames start:stop in float32, one Float32Array [lastRow - firstRow, width] per
     * frame, as TiffMovie.getRows
     */
    async getRows(start, stop, firstRow, lastRow) {
        const [first, top] = [this._first, this._top];
        const frames = await this.source.getRows(first + start, first + stop, top + firstRow, top + lastRow);
        return frames.map((rows) => this._cropColumns(rows));
    }

    /**
     * the columns left:left + width of rows, whole rows of the movie row-major in a typed array, in a new typed array
     * of the same type; rows itself without a crop of the columns
     */
    _cropColumns(rows) {
        const sourceWidth = this.source.width;
        if (this._left === 0 && this.width === sourceWidth) {
            return rows;
        }
        const nRows = rows.length / sourceWidth;
        const cropped = new rows.constructor(nRows * this.width);
        for (let r = 0; r < nRows; r++) {
            const start = r * sourceWidth + this._left;
            cropped.set(rows.subarray(start, start + this.width), r * this.width);
        }
        return cropped;
    }
}
