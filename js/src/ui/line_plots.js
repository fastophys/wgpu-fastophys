// Line plots that three.js draws with a WebGPURenderer of its own, on the device of the computations: subplots one
// below the other, each with one or more series of one value per frame, a white line at the frame, and an HTML label in
// a band at its top that the lines stay below (LABEL_HEIGHT): the title, the name of each series with its value at the
// frame, and the range. A series holds its values
// on the CPU, or in a storage buffer of the computations on the GPU, which the lines read where it is: setSubplots puts
// that buffer into the slot of a StorageBufferAttribute in the backend of three.js. The vertex shader of a line reads
// its values from that buffer, or from a storage buffer of the values of the CPU series, and a compute pass finds the
// range of each subplot, so that the lines follow the values of the buffer after each change (refresh) without a copy
// back to the CPU. For each column of device pixels, a line has two vertices, the minimum and the maximum of its frames
// in that column, in the order of their frames, because NVIDIA leaves gaps between line segments shorter than a pixel.
// A click or a drag sets the frame (onFrame), and the subplot or the name of a series under the pointer goes to
// onHover. main.js draws the shifts of the motion correction, the traces of the chosen signals and the traces of a
// region with it.

import * as THREE from "three/webgpu";
import {
    Fn,
    If,
    Loop,
    float,
    instanceIndex,
    max,
    min,
    select,
    storage,
    uint,
    uniform,
    vec3,
    vertexIndex,
} from "three/tsl";

// the height of a subplot unless setSubplots gives another one, and the margin around its lines, in CSS pixels
export const SUBPLOT_HEIGHT = 110;
const MARGIN = 8;
// the band at the top of each subplot for its label, which the lines stay below, in CSS pixels: the padding and the
// line height of .line-plot-label in theme.css, 6 and 14, and a gap of 4
const LABEL_HEIGHT = 24;
// the frames of each partial range of the compute pass of the ranges
const RANGE_CHUNK = 64;
// the share of the background in the color of a dimmed series
const DIMMING = 0.7;

/** an element of tag with the class name and the children */
function create(tag, className = "", ...children) {
    const element = document.createElement(tag);
    if (className !== "") {
        element.className = className;
    }
    element.append(...children);
    return element;
}

/** removes object from scene and disposes of its geometry and material */
function removeObject(scene, object) {
    scene.remove(object);
    object.geometry.dispose();
    object.material.dispose();
}

/**
 * The positions of the vertices of a line, the values of a series at offset in the storage node values, in subplot:
 * the frames of the vertices from the vertex index, x from their fraction of the frames, y from their value in the
 * range of the subplot in ranges [low, high] per subplot. The uniforms of all lines: width, the CSS width; nColumns,
 * the columns of device pixels; nFrames; height, the CSS height of a subplot.
 */
function getLinePosition(values, offset, subplot, ranges, { width, nColumns, nFrames, height }) {
    const value = (frame) => values.element(offset.add(frame));
    return Fn(() => {
        const frame = uint(0).toVar();
        const fraction = float(0.5).toVar();
        If(nFrames.lessThanEqual(nColumns.mul(2)), () => {
            // a vertex per frame
            frame.assign(vertexIndex);
            If(nFrames.greaterThan(1), () => {
                fraction.assign(float(vertexIndex).div(float(nFrames.sub(1))));
            });
        }).Else(() => {
            // two vertices per column, at the frames of its lowest and highest value of the frames [first, last) of
            // the column: the floor of column * nFrames / nColumns, from nFrames = q nColumns + r without an overflow
            const column = vertexIndex.div(2);
            const q = nFrames.div(nColumns);
            const r = nFrames.mod(nColumns);
            const first = column.mul(q).add(column.mul(r).div(nColumns));
            const next = column.add(1);
            const last = next.mul(q).add(next.mul(r).div(nColumns));
            const lowFrame = first.toVar();
            const highFrame = first.toVar();
            const lowValue = value(first).toVar();
            const highValue = value(first).toVar();
            Loop({ start: first.add(1), end: last, type: "uint", condition: "<" }, ({ i }) => {
                const current = value(i).toVar();
                If(current.lessThan(lowValue), () => {
                    lowValue.assign(current);
                    lowFrame.assign(i);
                });
                If(current.greaterThan(highValue), () => {
                    highValue.assign(current);
                    highFrame.assign(i);
                });
            });
            // the first vertex of the column at the earlier frame of the two
            frame.assign(select(vertexIndex.mod(2).equal(0), min(lowFrame, highFrame), max(lowFrame, highFrame)));
            fraction.assign(float(column).add(0.5).div(float(nColumns)));
        });
        const low = ranges.element(subplot.mul(2));
        const high = ranges.element(subplot.mul(2).add(1));
        const x = fraction.mul(width.sub(2 * MARGIN)).add(MARGIN);
        const scaled = value(frame).sub(low).div(high.sub(low));
        const span = height.sub(LABEL_HEIGHT + MARGIN);
        const y = float(subplot).mul(height).add(LABEL_HEIGHT).add(float(1).sub(scaled).mul(span));
        return vec3(x, y.negate(), 0);
    })();
}

/**
 * The compute passes of the ranges of the subplots: the lowest and the highest value of each RANGE_CHUNK frames of
 * each series into partials [low, high] per chunk of each series, then those of the chunks of the series of each
 * subplot into ranges [low, high] per subplot, one unit below and above a flat range. series: [gpu, offset] per series,
 * the values at offset in gpuValues for gpu 1, else in cpuValues; subplotSeries: [first, last) of the series of each
 * subplot. The uniforms: nFrames, nChunks (the chunks of a series), nSeries and nSubplots.
 */
function createRangePasses(storages, { nFrames, nChunks, nSeries, nSubplots }) {
    const { cpuValues, gpuValues, series, subplotSeries, partials, ranges } = storages;
    const partialPass = Fn(() => {
        const index = instanceIndex;
        If(index.lessThan(nSeries.mul(nChunks)), () => {
            const at = index.div(nChunks).mul(2);
            const gpu = series.element(at);
            const offset = series.element(at.add(1));
            const first = index.mod(nChunks).mul(RANGE_CHUNK);
            const last = min(first.add(RANGE_CHUNK), nFrames);
            const low = float(0).toVar();
            const high = float(0).toVar();
            Loop({ start: first, end: last, type: "uint", condition: "<" }, ({ i }) => {
                const value = float(0).toVar();
                If(gpu.equal(1), () => {
                    value.assign(gpuValues.element(offset.add(i)));
                }).Else(() => {
                    value.assign(cpuValues.element(offset.add(i)));
                });
                If(i.equal(first).or(value.lessThan(low)), () => {
                    low.assign(value);
                });
                If(i.equal(first).or(value.greaterThan(high)), () => {
                    high.assign(value);
                });
            });
            partials.element(index.mul(2)).assign(low);
            partials.element(index.mul(2).add(1)).assign(high);
        });
    })().compute(Math.max(1, nSeries.value * nChunks.value));
    const rangePass = Fn(() => {
        const subplot = instanceIndex;
        If(subplot.lessThan(nSubplots), () => {
            // the chunks of the series of the subplot, one after the other
            const first = subplotSeries.element(subplot.mul(2)).mul(nChunks);
            const last = subplotSeries.element(subplot.mul(2).add(1)).mul(nChunks);
            const low = float(0).toVar();
            const high = float(0).toVar();
            Loop({ start: first, end: last, type: "uint", condition: "<" }, ({ i }) => {
                const chunkLow = partials.element(i.mul(2));
                const chunkHigh = partials.element(i.mul(2).add(1));
                If(i.equal(first).or(chunkLow.lessThan(low)), () => {
                    low.assign(chunkLow);
                });
                If(i.equal(first).or(chunkHigh.greaterThan(high)), () => {
                    high.assign(chunkHigh);
                });
            });
            If(high.lessThanEqual(low), () => {
                high.assign(low.add(1));
                low.assign(low.sub(1));
            });
            ranges.element(subplot.mul(2)).assign(low);
            ranges.element(subplot.mul(2).add(1)).assign(high);
        });
    })().compute(Math.max(1, nSubplots.value));
    return [partialPass, rangePass];
}

export class LinePlots {
    /**
     * The plots at the end of container, a canvas and the labels over it, drawn on device. background: the color behind
     * the lines; highlight: the color behind a highlighted subplot; unit: the text after each value. onFrame(t) runs
     * when a click or a drag on a subplot sets frame t, onHover(key) when the pointer enters the subplot of key or the
     * name of a series of key, with null when it leaves them.
     */
    static async create(container, device, options) {
        const plots = new LinePlots(container, device, options);
        await plots._renderer.init();
        return plots;
    }

    /** see create, which also initializes the renderer */
    constructor(container, device, { background, highlight, unit = "", onFrame, onHover }) {
        this._canvas = create("canvas");
        this._labels = create("div", "line-plot-labels");
        this.element = create("div", "line-plots", this._canvas, this._labels);
        this.element.dataset.highlighted = "";
        container.append(this.element);
        this._device = device;
        this._renderer = new THREE.WebGPURenderer({ canvas: this._canvas, device, antialias: false });
        this._scene = new THREE.Scene();
        this._scene.background = new THREE.Color(background);
        this._camera = new THREE.OrthographicCamera(0, 1, 0, -1, -1, 1);
        this._highlightColor = new THREE.Color(highlight);
        this._unit = unit;
        // the CSS width of the canvas, the frames of the series, the frame of the white lines, and the CSS height of a
        // subplot
        this._width = 0;
        this._nFrames = 0;
        this._t = 0;
        this._subplotHeight = SUBPLOT_HEIGHT;
        // the uniforms of the lines, see getLinePosition, and of the compute passes, see createRangePasses
        this._uniforms = {
            width: uniform(0),
            nColumns: uniform(1, "uint"),
            nFrames: uniform(0, "uint"),
            height: uniform(SUBPLOT_HEIGHT),
            nChunks: uniform(1, "uint"),
            nSeries: uniform(0, "uint"),
            nSubplots: uniform(0, "uint"),
        };
        // { key, series, range, background, lines, label } of each subplot, from the top: series with the offset of
        // their values in their storage buffer (at) and their elements in the label (see _createLabel), range [low,
        // high] if all its series are on the CPU, else null. The key of the highlighted subplot or series, and the
        // white lines at the frame
        this._subplots = [];
        this._highlighted = null;
        this._frameLines = null;
        // the storage buffers of the values and the ranges (see createRangePasses), the attribute whose slot holds the
        // buffer of the GPU series, the compute passes of the ranges, and the geometry of the lines
        this._storages = null;
        this._gpuAttribute = null;
        this._rangePasses = null;
        this._lineGeometry = null;
        // the key of the subplot or the series under the pointer
        this._hovered = null;
        this._onFrame = onFrame;
        this._onHover = onHover;
        this._canvas.addEventListener("pointerdown", (event) => {
            if (event.button === 0 && this._subplots.length > 0) {
                this._canvas.setPointerCapture(event.pointerId);
                this._onFrame(this._getFrameAt(event));
            }
        });
        this._canvas.addEventListener("pointermove", (event) => {
            if (this._canvas.hasPointerCapture(event.pointerId)) {
                this._onFrame(this._getFrameAt(event));
            }
            this._hover(this._getSubplotAt(event)?.key ?? null);
        });
        this._canvas.addEventListener("pointerleave", () => this._hover(null));
    }

    /** the keys of the subplots, from the top */
    get keys() {
        return this._subplots.map(({ key }) => key);
    }

    /**
     * The subplots from the top, in place of the subplots before: { key, title, series, legend, unit } each, unit the
     * text after its values, by default the unit of the plots, series [{ key,
     * name, color, values }] with a CSS color and their values on the CPU, one per frame, or [{ key, name, color,
     * offset, getValue }] with the values of the frames from offset on in buffer, a storage buffer of f32 of the
     * computations, and getValue(t), if given, the value at frame t for the label. The key of a series is optional: the
     * pointer over its name goes to onHover with it. A series with underlay true draws under the other series and has
     * no name in the label; setHighlighted marks it with the series of its key. With legend true, the names of the
     * series of a subplot are in a legend at its top right, in place of the row of its title. nFrames: the frames of
     * the series, by default the values of the first one; subplotHeight: the CSS height of each subplot. The range of a
     * subplot spans the values of its series. The plots read buffer until the next call: setSubplots([]) before the
     * buffer is destroyed.
     */
    setSubplots(subplots, { buffer = null, nFrames = null, subplotHeight = SUBPLOT_HEIGHT } = {}) {
        this._removeSubplots();
        this._nFrames = nFrames ?? subplots[0]?.series[0]?.values?.length ?? 0;
        this._t = Math.min(this._t, Math.max(this._nFrames - 1, 0));
        this._subplotHeight = subplotHeight;
        // the offsets of the CPU series in their storage buffer, one after the other
        let cpuOffset = 0;
        this._subplots = subplots.map(({ key, title, series, legend = false, unit = this._unit }, index) => {
            const placed = series.map((item) => {
                if (item.values === undefined) {
                    return { ...item, at: item.offset };
                }
                cpuOffset += this._nFrames;
                return { ...item, at: cpuOffset - this._nFrames };
            });
            let range = null;
            if (series.every(({ values }) => values !== undefined)) {
                let [low, high] = [Infinity, -Infinity];
                for (const { values } of series) {
                    for (const value of values) {
                        [low, high] = [Math.min(low, value), Math.max(high, value)];
                    }
                }
                range = high > low ? [low, high] : [low - 1, low + 1];
            }
            const label = this._createLabel(key, title, placed, range, index, legend, unit);
            return { key, series: placed, range, background: null, lines: [], label, unit };
        });
        if (this._subplots.length > 0) {
            this._createStorages(buffer, cpuOffset);
            this._runRangePasses();
        }
        this._build();
    }

    /** the ranges and the lines again after the values of the buffer of the GPU series changed */
    refresh() {
        this._runRangePasses();
        this._updateFrame();
        this._render();
    }

    /** the white line of each subplot and the values of the labels at frame t */
    setFrame(t) {
        this._t = t;
        this._updateFrame();
        this._render();
    }

    /**
     * the subplot or the series of key highlighted, or none for null: the color behind a subplot, the other series of
     * the subplot of the series of key dimmed and these series drawn over them
     */
    setHighlighted(key) {
        this._highlighted = key;
        this.element.dataset.highlighted = key ?? "";
        for (const { key: subplotKey, series, background, lines, label } of this._subplots) {
            if (background !== null) {
                background.visible = subplotKey === key;
            }
            label.classList.toggle("highlighted", subplotKey === key);
            const chosen = series.map((item) => key !== null && item.key === key);
            const dim = chosen.includes(true);
            lines.forEach((line, i) => {
                const { color, dimmed, order } = line.userData;
                line.material.color.copy(dim && !chosen[i] ? dimmed : color);
                line.renderOrder = order + (chosen[i] ? 1 : 0);
            });
            series.forEach((item, i) => item.element?.classList.toggle("highlighted", chosen[i]));
        }
        this._render();
    }

    /** the CSS width of the plots; their height is that of a subplot for each subplot */
    resize(width) {
        if (width !== this._width) {
            this._width = width;
            this._build();
        }
    }

    /**
     * The label of a subplot at index from the top: its title, the name of each series of series but the underlays,
     * with its value at the frame for a series with values or getValue (see _updateFrame), and the range if not null,
     * in one row in the band above the lines, the range at its right end. The names are in the colors of their series
     * in the row of the title, or with legend in a legend at the top right, each after a line in the color of its
     * series. Each named series gets its name (nameElement) and the element that setHighlighted marks (element), and
     * the pointer over the element of a series with a key goes to onHover with it.
     */
    _createLabel(key, title, series, range, index, legend, unit) {
        const named = series.filter(({ underlay }) => !underlay);
        for (const item of named) {
            item.nameElement = create("span", "line-plot-value", item.name);
            if (legend) {
                const swatch = create("span", "line-plot-swatch");
                swatch.style.background = item.color;
                item.element = create("div", "line-plot-legend-item", swatch, item.nameElement);
            } else {
                item.nameElement.style.color = item.color;
                item.element = item.nameElement;
            }
            if (item.key !== undefined) {
                item.element.dataset.key = item.key;
                item.element.addEventListener("pointerenter", () => this._hover(item.key));
                item.element.addEventListener("pointerleave", () => this._hover(null));
            }
        }
        const elements = named.map(({ element }) => element);
        const titleSpan = create("span", "line-plot-title", title);
        const label = create("div", "line-plot-label", titleSpan, ...(legend ? [] : elements));
        if (range !== null) {
            label.append(create("span", "line-plot-range", `${range[0].toFixed(2)} to ${range[1].toFixed(2)}${unit}`));
        }
        if (legend) {
            const box = create("div", "line-plot-legend", ...elements);
            // below the high end of the range
            box.classList.toggle("below-range", range !== null);
            label.append(box);
        }
        label.style.top = `${index * this._subplotHeight}px`;
        label.style.height = `${this._subplotHeight}px`;
        label.dataset.key = key;
        label.classList.toggle("highlighted", key === this._highlighted);
        this._labels.append(label);
        return label;
    }

    /**
     * The storage buffers of the subplots (see createRangePasses): the values of the CPU series, nCpuValues in all, the
     * slot of an attribute with buffer for the GPU series, or an attribute of its own without one, the series of each
     * subplot and the ranges; then the compute passes of the ranges and the material of each line
     */
    _createStorages(buffer, nCpuValues) {
        const series = this._subplots.flatMap((subplot) => subplot.series);
        const cpuValues = new Float32Array(Math.max(4, nCpuValues));
        const seriesInfo = new Uint32Array(2 * series.length);
        series.forEach(({ values, at }, i) => {
            if (values !== undefined) {
                cpuValues.set(values, at);
            }
            seriesInfo.set([values === undefined ? 1 : 0, at], 2 * i);
        });
        const subplotSeries = new Uint32Array(2 * this._subplots.length);
        let first = 0;
        this._subplots.forEach((subplot, i) => {
            subplotSeries.set([first, first + subplot.series.length], 2 * i);
            first += subplot.series.length;
        });
        const nChunks = Math.max(1, Math.ceil(this._nFrames / RANGE_CHUNK));
        this._uniforms.nFrames.value = this._nFrames;
        this._uniforms.height.value = this._subplotHeight;
        this._uniforms.nChunks.value = nChunks;
        this._uniforms.nSeries.value = series.length;
        this._uniforms.nSubplots.value = this._subplots.length;
        this._gpuAttribute = new THREE.StorageBufferAttribute(new Float32Array(4), 1);
        if (buffer !== null) {
            // never updated, so that three.js writes nothing into buffer, see _removeSubplots
            this._renderer.backend.get(this._gpuAttribute).buffer = buffer;
        }
        const attributes = {
            cpuValues: new THREE.StorageBufferAttribute(cpuValues, 1),
            gpuValues: this._gpuAttribute,
            series: new THREE.StorageBufferAttribute(seriesInfo, 1),
            subplotSeries: new THREE.StorageBufferAttribute(subplotSeries, 1),
            partials: new THREE.StorageBufferAttribute(new Float32Array(2 * series.length * nChunks), 1),
            ranges: new THREE.StorageBufferAttribute(new Float32Array(2 * this._subplots.length), 1),
        };
        const read = (name, type = "float") => storage(attributes[name], type).toReadOnly();
        this._storages = { attributes, ranges: read("ranges") };
        this._rangePasses = createRangePasses(
            {
                cpuValues: read("cpuValues"),
                gpuValues: read("gpuValues"),
                series: read("series", "uint"),
                subplotSeries: read("subplotSeries", "uint"),
                partials: storage(attributes.partials, "float"),
                ranges: storage(attributes.ranges, "float"),
            },
            this._uniforms
        );
        const values = { cpu: read("cpuValues"), gpu: read("gpuValues") };
        this._subplots.forEach((subplot, index) => {
            subplot.lines = subplot.series.map(({ values: cpuSeries, at, color, underlay }) => {
                const material = new THREE.LineBasicNodeMaterial({ color: new THREE.Color(color) });
                material.positionNode = getLinePosition(
                    cpuSeries === undefined ? values.gpu : values.cpu,
                    uniform(at, "uint"),
                    uniform(index, "uint"),
                    this._storages.ranges,
                    this._uniforms
                );
                const line = new THREE.Line(new THREE.BufferGeometry(), material);
                line.frustumCulled = false;
                const lineColor = new THREE.Color(color);
                const dimmed = lineColor.clone().lerp(this._scene.background, DIMMING);
                // the underlays under the other series, see setHighlighted
                line.userData = { color: lineColor, dimmed, order: underlay ? 0 : 0.5 };
                line.renderOrder = line.userData.order;
                return line;
            });
        });
    }

    /** the compute passes of the ranges of the subplots, if any */
    _runRangePasses() {
        if (this._rangePasses !== null) {
            this._renderer.compute(this._rangePasses);
        }
    }

    /**
     * Removes the lines and the labels of the subplots, and the storage buffers. The attribute of the GPU series gets a
     * buffer of its own in its slot, so that three.js never destroys the buffer of the computations.
     */
    _removeSubplots() {
        for (const { background, lines, label } of this._subplots) {
            if (background !== null) {
                removeObject(this._scene, background);
            }
            for (const line of lines) {
                this._scene.remove(line);
                line.material.dispose();
            }
            label.remove();
        }
        this._subplots = [];
        this._lineGeometry?.dispose();
        this._lineGeometry = null;
        this._rangePasses?.forEach((pass) => pass.dispose());
        this._rangePasses = null;
        if (this._gpuAttribute !== null) {
            const usage = GPUBufferUsage.STORAGE;
            this._renderer.backend.get(this._gpuAttribute).buffer = this._device.createBuffer({ size: 16, usage });
            this._gpuAttribute = null;
        }
        this._storages = null;
    }

    /**
     * the objects of the subplots for the width: the background of the highlight, the geometry of the lines, whose
     * vertices getLinePosition places, and the white lines
     */
    _build() {
        const width = this._width;
        const height = this._subplots.length * this._subplotHeight;
        this.element.style.width = `${width}px`;
        this.element.style.height = `${height}px`;
        if (width <= 0 || height <= 0) {
            return;
        }
        this._canvas.style.width = `${width}px`;
        this._canvas.style.height = `${height}px`;
        this._renderer.setPixelRatio(window.devicePixelRatio);
        this._renderer.setSize(width, height, false);
        Object.assign(this._camera, { right: width, bottom: -height });
        this._camera.updateProjectionMatrix();
        const nColumns = Math.max(1, Math.round((width - 2 * MARGIN) * window.devicePixelRatio));
        this._uniforms.width.value = width;
        this._uniforms.nColumns.value = nColumns;
        // a vertex per frame, or two per column; their positions come from getLinePosition
        const nVertices = this._nFrames <= 2 * nColumns ? this._nFrames : 2 * nColumns;
        this._lineGeometry?.dispose();
        this._lineGeometry = new THREE.BufferGeometry();
        this._lineGeometry.setAttribute("position", new THREE.BufferAttribute(new Float32Array(3 * nVertices), 3));
        this._subplots.forEach((subplot, index) => {
            if (subplot.background !== null) {
                removeObject(this._scene, subplot.background);
            }
            subplot.background = new THREE.Mesh(
                new THREE.PlaneGeometry(width, this._subplotHeight),
                new THREE.MeshBasicNodeMaterial({ color: this._highlightColor })
            );
            subplot.background.position.set(width / 2, -(index + 0.5) * this._subplotHeight, 0);
            subplot.background.visible = subplot.key === this._highlighted;
            // behind the lines: three.js sorts objects of the same render order by their materials, and the materials
            // of the lines are older
            subplot.background.renderOrder = -1;
            for (const line of subplot.lines) {
                line.geometry = this._lineGeometry;
            }
            this._scene.add(subplot.background, ...subplot.lines);
        });
        if (this._frameLines !== null) {
            removeObject(this._scene, this._frameLines);
        }
        const geometry = new THREE.BufferGeometry();
        geometry.setAttribute("position", new THREE.BufferAttribute(new Float32Array(6 * this._subplots.length), 3));
        this._frameLines = new THREE.LineSegments(geometry, new THREE.LineBasicNodeMaterial({ color: 0xffffff }));
        this._frameLines.frustumCulled = false;
        // over the lines, also over a highlighted series (setHighlighted)
        this._frameLines.renderOrder = 2;
        this._scene.add(this._frameLines);
        this._updateFrame();
        this._render();
    }

    /**
     * the white lines at frame t, and the values of the series at frame t in the labels: of the values of a CPU series,
     * or of getValue of a GPU series; a series without a value shows its name only
     */
    _updateFrame() {
        if (this._subplots.length === 0) {
            return;
        }
        this._subplots.forEach(({ series, unit }) => {
            for (const { name, values, getValue, nameElement } of series) {
                if (nameElement !== undefined) {
                    const value = values?.[this._t] ?? getValue?.(this._t);
                    nameElement.textContent = value === undefined ? name : `${name} ${value.toFixed(2)}${unit}`;
                }
            }
        });
        if (this._frameLines === null) {
            return;
        }
        const x = MARGIN + (this._nFrames > 1 ? this._t / (this._nFrames - 1) : 0.5) * (this._width - 2 * MARGIN);
        const positions = this._frameLines.geometry.attributes.position;
        for (let index = 0; index < this._subplots.length; index++) {
            const top = index * this._subplotHeight;
            positions.setXYZ(2 * index, x, -(top + LABEL_HEIGHT), 0);
            positions.setXYZ(2 * index + 1, x, -(top + this._subplotHeight - MARGIN), 0);
        }
        positions.needsUpdate = true;
    }

    _render() {
        if (this._width > 0 && this._subplots.length > 0) {
            this._renderer.render(this._scene, this._camera);
        }
    }

    /** the frame at the horizontal position of a pointer event */
    _getFrameAt(event) {
        const box = this._canvas.getBoundingClientRect();
        const fraction = (event.clientX - box.left - MARGIN) / (box.width - 2 * MARGIN);
        return Math.round(Math.min(Math.max(fraction, 0), 1) * Math.max(this._nFrames - 1, 0));
    }

    /** the subplot under a pointer event, or undefined */
    _getSubplotAt(event) {
        const box = this._canvas.getBoundingClientRect();
        return this._subplots[Math.floor((event.clientY - box.top) / this._subplotHeight)];
    }

    /** onHover with the key of the subplot or the series under the pointer, when it changes */
    _hover(key) {
        if (key !== this._hovered) {
            this._hovered = key;
            this._onHover(key);
        }
    }
}
