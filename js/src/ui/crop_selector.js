// The rectangle of the spatial crop of a movie over its full frames, in a canvas over the images, while the button
// "Spatial crop" of the card of the motion correction is on (main.js): CropSelector.

// the alpha of the black over the pixels outside the rectangle
const OUTSIDE_ALPHA = 0.55;
// the side of the square handle at each corner of the rectangle, and the distance from a corner in each direction at
// which a press takes its handle, in CSS pixels
const HANDLE_SIZE = 9;
const HANDLE_REACH = 9;
// the cursors over the handles of the corners: top left, top right, bottom left, bottom right
const HANDLE_CURSORS = ["nwse-resize", "nesw-resize", "nesw-resize", "nwse-resize"];

/** value within min and max */
function clamp(value, min, max) {
    return Math.min(Math.max(value, min), max);
}

/**
 * [first, size]: the pixels of a drag along one side of the frame, from anchor to current, both in it, at least
 * minSize pixels that grow away from the anchor, within 0:length
 */
function getSpan(anchor, current, length, minSize) {
    let first = Math.min(anchor, current);
    let size = Math.abs(current - anchor) + 1;
    if (size < minSize) {
        size = minSize;
        first = current < anchor ? anchor - minSize + 1 : anchor;
    }
    return [clamp(first, 0, length - size), size];
}

/**
 * The rectangle { top, left, height, width } of the spatial crop over the frames [height, width] of a movie in canvas,
 * which covers the images, or null for none. show(frame, colors, [vmin, vmax]) draws a frame, [height * width] values,
 * with the 256 RGBA colors of a colormap over [vmin, vmax], fitted to the canvas, the pixels outside the rectangle
 * darker, and the outline of the rectangle with a square handle at each corner. A drag of a handle moves its corner,
 * the opposite corner fixed. A drag outside the rectangle, or without one, or over a rectangle of the whole frame,
 * draws a new one from the pixel where it starts; a drag inside a smaller rectangle moves it. In whole pixels within
 * the frame, at least [minHeight, minWidth] pixels. destroy hides the canvas.
 */
export class CropSelector {
    constructor(canvas, [height, width], rectangle, [minHeight, minWidth]) {
        this._canvas = canvas;
        this._height = height;
        this._width = width;
        this._minHeight = Math.min(minHeight, height);
        this._minWidth = Math.min(minWidth, width);
        this.rectangle = rectangle === null ? null : { ...rectangle };
        // the last frame at its size, and the drag of the pointer: { move, row, col, top, left } for a move of the
        // rectangle, { move, row, col } for a new rectangle from the fixed pixel [row, col], or null
        this._frame = null;
        this._drag = null;
        this._listeners = new AbortController();
        const { signal } = this._listeners;
        canvas.addEventListener("pointerdown", (event) => this._startDrag(event), { signal });
        canvas.addEventListener("pointermove", (event) => this._moveDrag(event), { signal });
        for (const type of ["pointerup", "pointercancel"]) {
            canvas.addEventListener(type, () => (this._drag = null), { signal });
        }
        canvas.hidden = false;
    }

    /** draws frame, [height * width] values, with the 256 RGBA colors over [vmin, vmax], and the rectangle */
    show(frame, colors, [vmin, vmax]) {
        const image = new ImageData(this._width, this._height);
        const scale = 255 / Math.max(vmax - vmin, Number.MIN_VALUE);
        for (let p = 0; p < frame.length; p++) {
            const color = 4 * clamp(Math.round((frame[p] - vmin) * scale), 0, 255);
            image.data[4 * p] = colors[color];
            image.data[4 * p + 1] = colors[color + 1];
            image.data[4 * p + 2] = colors[color + 2];
            image.data[4 * p + 3] = 255;
        }
        this._frame ??= new OffscreenCanvas(this._width, this._height);
        this._frame.getContext("2d").putImageData(image, 0, 0);
        this.draw();
    }

    /**
     * the last frame fitted to the canvas, at the size of the canvas on the page, the pixels outside the rectangle
     * darker, and the outline of the rectangle with the handles of its corners
     */
    draw() {
        const canvas = this._canvas;
        canvas.width = Math.round(canvas.clientWidth * window.devicePixelRatio);
        canvas.height = Math.round(canvas.clientHeight * window.devicePixelRatio);
        const context = canvas.getContext("2d");
        context.clearRect(0, 0, canvas.width, canvas.height);
        if (this._frame === null) {
            return;
        }
        const { scale, x, y } = this._getFit();
        const [frameWidth, frameHeight] = [this._width * scale, this._height * scale];
        context.imageSmoothingEnabled = false;
        context.drawImage(this._frame, x, y, frameWidth, frameHeight);
        if (this.rectangle === null) {
            return;
        }
        const { top, left, height, width } = this.rectangle;
        const [rx, ry, rw, rh] = [x + left * scale, y + top * scale, width * scale, height * scale];
        // the frame above, below, left and right of the rectangle
        context.fillStyle = `rgba(0, 0, 0, ${OUTSIDE_ALPHA})`;
        context.fillRect(x, y, frameWidth, ry - y);
        context.fillRect(x, ry + rh, frameWidth, y + frameHeight - ry - rh);
        context.fillRect(x, ry, rx - x, rh);
        context.fillRect(rx + rw, ry, x + frameWidth - rx - rw, rh);
        context.strokeStyle = "#ffffff";
        context.lineWidth = Math.max(1, Math.round(window.devicePixelRatio));
        context.strokeRect(rx, ry, rw, rh);
        // the handles, white squares with a dark outline
        const side = HANDLE_SIZE * window.devicePixelRatio;
        context.fillStyle = "#ffffff";
        context.strokeStyle = "#0e1014";
        for (const [cx, cy] of this._getCorners()) {
            context.fillRect(cx - side / 2, cy - side / 2, side, side);
            context.strokeRect(cx - side / 2, cy - side / 2, side, side);
        }
    }

    /** hides the canvas and stops its drags */
    destroy() {
        this._listeners.abort();
        this._canvas.hidden = true;
    }

    /** the scale of the frame fitted to the canvas and the position of its top left corner, in pixels of the canvas */
    _getFit() {
        const { width, height } = this._canvas;
        const scale = Math.min(width / this._width, height / this._height);
        return { scale, x: (width - this._width * scale) / 2, y: (height - this._height * scale) / 2 };
    }

    /**
     * the corners of the rectangle in pixels of the canvas: top left, top right, bottom left and bottom right, [x, y]
     * each; none without a rectangle
     */
    _getCorners() {
        if (this.rectangle === null) {
            return [];
        }
        const { scale, x, y } = this._getFit();
        const { top, left, height, width } = this.rectangle;
        const [x0, y0] = [x + left * scale, y + top * scale];
        const [x1, y1] = [x0 + width * scale, y0 + height * scale];
        return [
            [x0, y0],
            [x1, y0],
            [x0, y1],
            [x1, y1],
        ];
    }

    /** the index of the corner whose handle is under the pointer of event (_getCorners), -1 for none */
    _getCorner(event) {
        const bounds = this._canvas.getBoundingClientRect();
        const ratio = this._canvas.width / bounds.width;
        const [px, py] = [(event.clientX - bounds.left) * ratio, (event.clientY - bounds.top) * ratio];
        const reach = HANDLE_REACH * ratio;
        return this._getCorners().findIndex(([cx, cy]) => Math.abs(px - cx) <= reach && Math.abs(py - cy) <= reach);
    }

    /** [row, col]: the pixel of the frame under the pointer of event, the nearest pixel of the frame outside it */
    _getPixel(event) {
        const bounds = this._canvas.getBoundingClientRect();
        const ratio = this._canvas.width / bounds.width;
        const { scale, x, y } = this._getFit();
        const col = Math.floor(((event.clientX - bounds.left) * ratio - x) / scale);
        const row = Math.floor(((event.clientY - bounds.top) * ratio - y) / scale);
        return [clamp(row, 0, this._height - 1), clamp(col, 0, this._width - 1)];
    }

    /** whether the pixel [row, col] is in the rectangle, which does not cover the whole frame */
    _isInside([row, col]) {
        if (this.rectangle === null) {
            return false;
        }
        const { top, left, height, width } = this.rectangle;
        const whole = height === this._height && width === this._width;
        return !whole && row >= top && row < top + height && col >= left && col < left + width;
    }

    /**
     * a drag from the pointer: from a handle the corner of the rectangle, from the pixel of the opposite corner; from
     * inside the rectangle (_isInside) a move of it; else a new rectangle from the pixel under the pointer
     */
    _startDrag(event) {
        const [row, col] = this._getPixel(event);
        const corner = this._getCorner(event);
        if (corner >= 0) {
            const { top, left, height, width } = this.rectangle;
            // the opposite corner: the last row for a corner at the top, the last column for one at the left
            const fixedRow = corner < 2 ? top + height - 1 : top;
            const fixedCol = corner % 2 === 0 ? left + width - 1 : left;
            this._drag = { move: false, row: fixedRow, col: fixedCol };
        } else if (this._isInside([row, col])) {
            const { top, left } = this.rectangle;
            this._drag = { move: true, row, col, top, left };
        } else {
            this._drag = { move: false, row, col };
        }
        this._canvas.setPointerCapture(event.pointerId);
        this._moveDrag(event);
    }

    /**
     * the rectangle of the drag to the pixel under the pointer, drawn; without a drag the cursor over a handle, inside
     * the rectangle or elsewhere
     */
    _moveDrag(event) {
        const pixel = this._getPixel(event);
        const drag = this._drag;
        if (drag === null) {
            const corner = this._getCorner(event);
            const cursor = this._isInside(pixel) ? "move" : "crosshair";
            this._canvas.style.cursor = corner >= 0 ? HANDLE_CURSORS[corner] : cursor;
            return;
        }
        const [row, col] = pixel;
        if (drag.move) {
            const { height, width } = this.rectangle;
            this.rectangle.top = clamp(drag.top + row - drag.row, 0, this._height - height);
            this.rectangle.left = clamp(drag.left + col - drag.col, 0, this._width - width);
        } else {
            const [top, newHeight] = getSpan(drag.row, row, this._height, this._minHeight);
            const [left, newWidth] = getSpan(drag.col, col, this._width, this._minWidth);
            this.rectangle = { top, left, height: newHeight, width: newWidth };
        }
        this.draw();
    }
}
