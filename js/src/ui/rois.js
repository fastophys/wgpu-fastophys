// masknmf's contours, centers and picking of the signals for the viewer, as masknmf's SignalsArray (contours, centers,
// compute_contours) and component_at_pixel. The footprints a are given as their entries sorted by (signal, pixel): the
// pixels, the signals and the float32 values.

import { componentLabels } from "../core/arrays.js";

// the neighbors (dy, dx) for 8-connectivity
const DY = [-1, -1, -1, 0, 0, 1, 1, 1];
const DX = [-1, 0, 1, -1, 1, -1, 0, 1];

/**
 * A set of pixels of one signal in a box of the field of view, for masknmf's PixelSet morphology: in[k] for the pixel
 * (top + k / boxWidth, left + k % boxWidth). The box has a margin that the operations below do not reach, except at the
 * borders of the field of view.
 */
class BoxSet {
    constructor(top, left, boxHeight, boxWidth, [height, width], members = null) {
        Object.assign(this, { top, left, boxHeight, boxWidth, height, width });
        this.members = members ?? new Uint8Array(boxHeight * boxWidth);
    }

    _like(members) {
        return new BoxSet(this.top, this.left, this.boxHeight, this.boxWidth, [this.height, this.width], members);
    }

    /**
     * the box index of neighbor n (of DY and DX) of the box pixel at (y, x): -1 for a pixel of the field of view
     * beyond the box, -2 beyond the field of view
     */
    _neighbor(y, x, n) {
        const [yy, xx] = [y + DY[n], x + DX[n]];
        const [row, col] = [this.top + yy, this.left + xx];
        if (row < 0 || row >= this.height || col < 0 || col >= this.width) {
            return -2;
        }
        return yy >= 0 && yy < this.boxHeight && xx >= 0 && xx < this.boxWidth ? yy * this.boxWidth + xx : -1;
    }

    /** the members and their neighbors in the field of view */
    dilate() {
        const out = this.members.slice();
        for (let y = 0; y < this.boxHeight; y++) {
            for (let x = 0; x < this.boxWidth; x++) {
                if (this.members[y * this.boxWidth + x]) {
                    for (let n = 0; n < 8; n++) {
                        const j = this._neighbor(y, x, n);
                        if (j >= 0) {
                            out[j] = 1;
                        }
                    }
                }
            }
        }
        return this._like(out);
    }

    /** the members whose neighbors in the field of view are all members: the border of the field of view is inside */
    erode() {
        const out = new Uint8Array(this.members.length);
        for (let y = 0; y < this.boxHeight; y++) {
            for (let x = 0; x < this.boxWidth; x++) {
                const k = y * this.boxWidth + x;
                if (this.members[k]) {
                    let all = 1;
                    for (let n = 0; n < 8 && all; n++) {
                        const j = this._neighbor(y, x, n);
                        all = j === -2 || (j >= 0 && this.members[j]) ? 1 : 0;
                    }
                    out[k] = all;
                }
            }
        }
        return this._like(out);
    }

    /** close, then open, then the majority filter, masknmf's PixelSet.smooth for one pass */
    smooth() {
        const closed = this.dilate().erode().union(this);
        const opened = closed.erode().dilate().intersection(closed);
        // a pixel of the dilated set with at least 5 of the 9 pixels of its neighborhood in the set
        const candidates = opened.dilate();
        const out = new Uint8Array(this.members.length);
        for (let y = 0; y < this.boxHeight; y++) {
            for (let x = 0; x < this.boxWidth; x++) {
                const k = y * this.boxWidth + x;
                if (candidates.members[k]) {
                    let count = opened.members[k];
                    for (let n = 0; n < 8; n++) {
                        const j = this._neighbor(y, x, n);
                        count += j >= 0 ? opened.members[j] : 0;
                    }
                    out[k] = count >= 5 ? 1 : 0;
                }
            }
        }
        return this._like(out);
    }

    union(other) {
        return this._like(this.members.map((member, k) => member | other.members[k]));
    }

    intersection(other) {
        return this._like(this.members.map((member, k) => member & other.members[k]));
    }

    /** the members that touch the outside, masknmf's PixelSet.inner_boundary */
    innerBoundary() {
        const eroded = this.erode();
        return this._like(this.members.map((member, k) => member & (1 - eroded.members[k])));
    }

    /** the pixels of the members, in order */
    pixels() {
        const out = [];
        this.members.forEach((member, k) => {
            if (member) {
                out.push((this.top + Math.floor(k / this.boxWidth)) * this.width + this.left + (k % this.boxWidth));
            }
        });
        return out;
    }
}

/**
 * masknmf's contours of the footprints (compute_contours with its defaults): the pixels with |value| of at least
 * relThreshold times the peak of their footprint, of them the island with the most mass (8-connectivity), smoothed by
 * a closing, an opening and a majority filter, and of that the inner boundary.
 *
 * Returns the contour pixels of each signal, an array of arrays
 */
export function computeContours(pixels, signals, values, nSignals, [height, width], relThreshold = 0.1) {
    const contours = Array.from({ length: nSignals }, () => []);
    const ptr = new Uint32Array(nSignals + 1);
    signals.forEach((signal) => ptr[signal + 1]++);
    for (let s = 0; s < nSignals; s++) {
        ptr[s + 1] += ptr[s];
    }
    for (let s = 0; s < nSignals; s++) {
        // the pixels with |value| > 0 and of at least relThreshold of the peak, in float32 as torch compares them
        let peak = 0;
        for (let e = ptr[s]; e < ptr[s + 1]; e++) {
            peak = Math.max(peak, Math.abs(values[e]));
        }
        const threshold = Math.fround(Math.fround(relThreshold) * peak);
        const kept = [];
        for (let e = ptr[s]; e < ptr[s + 1]; e++) {
            const magnitude = Math.abs(values[e]);
            if (magnitude > 0 && magnitude >= threshold) {
                kept.push(e);
            }
        }
        if (kept.length === 0) {
            continue;
        }

        // a box of the kept pixels with a margin of 2 for the smoothing, in the field of view
        let [top, left, bottom, right] = [height, width, 0, 0];
        for (const e of kept) {
            const [row, col] = [Math.floor(pixels[e] / width), pixels[e] % width];
            [top, left, bottom, right] = [
                Math.min(top, row),
                Math.min(left, col),
                Math.max(bottom, row + 1),
                Math.max(right, col + 1),
            ];
        }
        [top, left] = [Math.max(0, top - 2), Math.max(0, left - 2)];
        [bottom, right] = [Math.min(height, bottom + 2), Math.min(width, right + 2)];
        const set = new BoxSet(top, left, bottom - top, right - left, [height, width]);
        const boxIndex = (pixel) => (Math.floor(pixel / width) - top) * set.boxWidth + (pixel % width) - left;

        // masknmf's largest_component_only: the islands with the most mass, sum |value|
        const at = new Map(kept.map((e, i) => [boxIndex(pixels[e]), i]));
        const edgesI = [];
        const edgesJ = [];
        kept.forEach((e, i) => {
            const k = boxIndex(pixels[e]);
            for (let n = 0; n < 8; n++) {
                const j = set._neighbor(Math.floor(k / set.boxWidth), k % set.boxWidth, n);
                if (j >= 0 && at.has(j)) {
                    edgesI.push(i);
                    edgesJ.push(at.get(j));
                }
            }
        });
        const labels = componentLabels(kept.length, edgesI, edgesJ);
        const mass = new Float64Array(kept.length);
        kept.forEach((e, i) => {
            mass[labels[i]] += Math.abs(values[e]);
        });
        let best = 0;
        labels.forEach((label) => {
            best = Math.max(best, mass[label]);
        });
        kept.forEach((e, i) => {
            if (mass[labels[i]] >= best) {
                set.members[boxIndex(pixels[e])] = 1;
            }
        });
        contours[s] = set.smooth().innerBoundary().pixels();
    }
    return contours;
}

/**
 * masknmf's centers of the footprints: the center of mass (row, col) of each over its nonzero values, 0 without them.
 * Returns [n_signals * 2] Float64Array
 */
export function computeCenters(pixels, signals, values, nSignals, width) {
    const sums = new Float64Array(3 * nSignals);
    values.forEach((value, e) => {
        if (value !== 0) {
            const s = signals[e];
            sums[3 * s] += Math.floor(pixels[e] / width) * value;
            sums[3 * s + 1] += (pixels[e] % width) * value;
            sums[3 * s + 2] += value;
        }
    });
    const centers = new Float64Array(2 * nSignals);
    for (let s = 0; s < nSignals; s++) {
        if (sums[3 * s + 2] !== 0) {
            centers[2 * s] = sums[3 * s] / sums[3 * s + 2];
            centers[2 * s + 1] = sums[3 * s + 1] / sums[3 * s + 2];
        }
    }
    return centers;
}

/**
 * masknmf's component_at_pixel: of the signals whose footprint has a positive value at the pixel [col, row], the one
 * whose center is nearest, null if there is none. structures: the pixel-major view of a, see computeSignalStructures
 */
export function componentAtPixel(structures, values, centers, [height, width], [col, row]) {
    if (!(row >= 0 && row < height && col >= 0 && col < width)) {
        return null;
    }
    const pixel = row * width + col;
    let best = null;
    let bestDistance = Infinity;
    for (let q = structures.pixelPtr[pixel]; q < structures.pixelPtr[pixel + 1]; q++) {
        const signal = structures.pixelSignals[q];
        if (values[structures.pixelEntries[q]] > 0) {
            const distance = Math.hypot(centers[2 * signal] - row, centers[2 * signal + 1] - col);
            if (distance < bestDistance) {
                [best, bestDistance] = [signal, distance];
            }
        }
    }
    return best;
}
