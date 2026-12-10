// The viewer of the kernel tests in the browser (viewer.html): the kernel files of the file input
// (python/tests/kernels/store.py), with each binding of the dispatch of a file before the dispatch and, for an output,
// its expected values after it, in the view of its attribute "view" (write_views.py writes the View of
// references/common.py into the file), and after a run of the kernel on this GPU, its values after the run and their
// difference from the expected ones. The images have the colormaps and the colorbar of the page (colormaps.js,
// colorbar.js), the lines its line plots (line_plots.js). The device is that of the adapter of the URL parameter power,
// "high-performance" by default.

import { COLORMAPS } from "../../src/ui/colormaps.js";
import { Colorbar } from "../../src/ui/colorbar.js";
import { LinePlots } from "../../src/ui/line_plots.js";
import { compareValues, createDevice, KernelFile, RELATIVE_TOLERANCE, replayDispatch } from "./captures.js";

// the lines of a view of the layout "lines" that the line plots show, at most: more lines are an image, a row per line
const MAX_LINES = 16;
// the values of a line at most, the first ones of a longer binding without a view
const MAX_LINE_VALUES = 2 ** 22;
// the CSS size of an image at most, and the CSS height of a subplot of several lines
const IMAGE_SIZE = 340;
// the pixels of a side of the canvas of an image at most: Firefox draws no canvas with a side above 32,767 pixels
const MAX_CANVAS_SIDE = 4096;
const SUBPLOT_HEIGHT = 48;
// the line plots in the colors of the theme of the page, without frames to choose
const PLOT_OPTIONS = { background: "#15171c", highlight: "#22262e", onFrame: () => {}, onHover: () => {} };

const power = new URLSearchParams(location.search).get("power") ?? "high-performance";
const { device } = await createDevice(power);
const input = document.getElementById("kernel-files");
const kernelMenu = document.getElementById("kernel");
const dispatchMenu = document.getElementById("dispatch");
const status = document.getElementById("viewer-status");
const bindingsBox = document.getElementById("bindings");

// the File of each kernel of the file input, by kernel name, the open kernel file and its kernel
const sources = new Map();
let file = null;
let kernel = null;
// the shown dispatch: its bindings, and the panels of each binding by index
let shown = null;

/** an element of tag with a class and children */
function create(tag, className = "", ...children) {
    const element = document.createElement(tag);
    element.className = className;
    element.append(...children);
    return element;
}

/** the View of a binding (references/common.py), a line of its values without one, the words of a uniform as text */
function getView(binding) {
    if (binding.attrs.view !== undefined) {
        return { offset: 0, complex: false, dtype: null, ...JSON.parse(binding.attrs.view) };
    }
    const length = Math.min((binding.before ?? binding.after).length, MAX_LINE_VALUES);
    const layout = binding.attrs.kind === "uniform" ? "values" : "line";
    return { layout, shape: [length], offset: 0, complex: false, dtype: null };
}

/**
 * the values of view in the values of a binding: { shape, values }, the typed array of its dtype from its offset on,
 * as many as its shape holds; for a complex view the magnitudes, and the shape without its last axis
 */
function getViewData(values, view) {
    let typed = values;
    if (view.dtype === "int16" && !(values instanceof Float32Array)) {
        typed = new Int16Array(values.buffer, values.byteOffset, values.byteLength / 2);
    } else if (view.dtype === "float32" && !(values instanceof Float32Array)) {
        typed = new Float32Array(values.buffer, values.byteOffset, values.byteLength / 4);
    }
    const size = view.shape.reduce((product, n) => product * n, 1);
    const flat = typed.subarray(view.offset, view.offset + size);
    if (!view.complex) {
        return { shape: view.shape, values: flat };
    }
    const magnitudes = new Float32Array(flat.length / 2);
    for (let i = 0; i < magnitudes.length; i++) {
        magnitudes[i] = Math.hypot(flat[2 * i], flat[2 * i + 1]);
    }
    return { shape: view.shape.slice(0, -1), values: magnitudes };
}

/** the smallest and the largest finite value of values, apart by at least 1 */
function getRange(values) {
    let [min, max] = [Infinity, -Infinity];
    for (const value of values) {
        if (Number.isFinite(value)) {
            min = Math.min(min, value);
            max = Math.max(max, value);
        }
    }
    if (min > max) {
        return [0, 1];
    }
    return max > min ? [min, max] : [min - 0.5, max + 0.5];
}

/**
 * the image of values of width columns in the canvas, the value of every step[0]-th row and step[1]-th column a pixel,
 * in the gray colormap from vmin to vmax; black for values that are not finite
 */
function drawImage(canvas, values, width, [rowStep, columnStep], vmin, vmax) {
    const context = canvas.getContext("2d");
    const image = context.createImageData(canvas.width, canvas.height);
    const colormap = COLORMAPS.gray;
    const scale = 255 / (vmax - vmin);
    for (let row = 0; row < canvas.height; row++) {
        for (let column = 0; column < canvas.width; column++) {
            const value = Number(values[row * rowStep * width + column * columnStep]);
            const k = Number.isFinite(value) ? Math.min(255, Math.max(0, Math.round((value - vmin) * scale))) : 0;
            image.data.set(colormap.subarray(4 * k, 4 * k + 4), 4 * (row * canvas.width + column));
        }
    }
    context.putImageData(image, 0, 0);
}

/**
 * images [n, height, width] of values in panel, with a colorbar, and a slider over the images for n above 1. A side
 * above MAX_CANVAS_SIDE shows every step-th row or column
 */
function addImages(panel, [n, height, width], values) {
    const canvas = create("canvas", "image");
    const bar = create("canvas", "bar");
    const steps = [Math.ceil(height / MAX_CANVAS_SIDE), Math.ceil(width / MAX_CANVAS_SIDE)];
    [canvas.width, canvas.height] = [Math.ceil(width / steps[1]), Math.ceil(height / steps[0])];
    // the proportions of the image, or a square for a matrix of other proportions than a field of view
    const scale = IMAGE_SIZE / Math.max(width, height);
    const proportional = Math.max(width, height) <= 4 * Math.min(width, height);
    canvas.style.width = `${proportional ? width * scale : IMAGE_SIZE}px`;
    canvas.style.height = `${proportional ? height * scale : IMAGE_SIZE}px`;
    bar.style.height = canvas.style.height;
    panel.append(create("div", "viewer-image", canvas, bar));
    const skipping = [
        ["row", steps[0]],
        ["column", steps[1]],
    ].filter(([, step]) => step > 1);
    if (skipping.length > 0) {
        const shown = skipping.map(([side, step]) => `one ${side} in ${step}`).join(" and ");
        panel.append(create("div", "viewer-panel-title", `shows ${shown}`));
    }
    let [vmin, vmax] = getRange(values);
    let image = 0;
    const size = height * width;
    const draw = () => drawImage(canvas, values.subarray(image * size, (image + 1) * size), width, steps, vmin, vmax);
    const colorbar = new Colorbar(bar, COLORMAPS.gray, [vmin, vmax], (low, high) => {
        [vmin, vmax] = [low, high];
        draw();
    });
    if (n > 1) {
        const label = create("div", "viewer-panel-title", `image 0 of ${n}`);
        const slider = Object.assign(create("input"), { type: "range", min: 0, max: n - 1, value: 0 });
        slider.addEventListener("input", () => {
            image = Number(slider.value);
            label.textContent = `image ${image} of ${n}`;
            draw();
        });
        panel.append(slider, label);
    }
    draw();
    colorbar.draw();
}

/** the line or the lines [n, length] of values in panel, with the line plots of the page */
async function addLines(panel, shape, values) {
    const plots = await LinePlots.create(panel, device, PLOT_OPTIONS);
    const [n, length] = shape.length === 1 ? [1, shape[0]] : shape;
    const subplots = Array.from({ length: n }, (_, i) => {
        const line = Float32Array.from(values.subarray(i * length, (i + 1) * length));
        const series = [{ name: "", color: "#e6e6e6", values: line }];
        return { key: String(i), title: n === 1 ? "" : `line ${i}`, series };
    });
    plots.setSubplots(subplots, { nFrames: length, subplotHeight: n === 1 ? 2 * SUBPLOT_HEIGHT : SUBPLOT_HEIGHT });
    plots.resize(panel.clientWidth);
}

/** a panel of title in container with the values of a view: { shape, values } of getViewData */
async function addPanel(container, title, { shape, values }, layout) {
    const panel = create("div", "viewer-panel", create("div", "viewer-panel-title", title));
    container.append(panel);
    if (layout === "values") {
        panel.append(create("pre", "", Array.from(values.subarray(0, 64), String).join(" ")));
    } else if (layout === "line" || (layout === "lines" && shape[0] <= MAX_LINES)) {
        await addLines(panel, shape, values);
    } else if (layout === "images") {
        addImages(panel, shape, values);
    } else {
        addImages(panel, [1, ...(shape.length === 1 ? [1, shape[0]] : shape)], values);
    }
}

/** the bindings of the shown dispatch: a section per binding, with a panel before and a panel of the expected values */
async function showBindings() {
    bindingsBox.replaceChildren();
    shown.panels = new Map();
    for (const binding of shown.dispatch.bindings) {
        const { name, kind, type } = binding.attrs;
        // a cleared binding that the kernel only reads has no values in the file
        if (binding.before === null && binding.after === null) {
            const title = create("div", "viewer-title", `${name}: no values`);
            bindingsBox.append(create("section", "viewer-binding", title));
            continue;
        }
        const view = getView(binding);
        const title = `${name}: binding ${binding.index}, ${kind}, ${type}; ${view.layout} [${view.shape.join(", ")}]`;
        const panels = create("div", "viewer-panels");
        bindingsBox.append(create("section", "viewer-binding", create("div", "viewer-title", title), panels));
        shown.panels.set(binding.index, { panels, view });
        if (binding.before !== null) {
            await addPanel(panels, "before", getViewData(binding.before, view), view.layout);
        }
        if (binding.after !== null) {
            await addPanel(panels, `expected (${kernel.attrs.gpu})`, getViewData(binding.after, view), view.layout);
        }
    }
}

/**
 * the kernel run on this GPU on the inputs of the shown dispatch: the values of each output after the run and their
 * difference from the expected ones; returns the comparison of each output as text
 */
async function runShown() {
    const outputs = await replayDispatch(kernel.attrs, shown.dispatch);
    const tolerance = kernel.attrs.tolerance ?? RELATIVE_TOLERANCE;
    const results = [];
    for (const binding of shown.dispatch.bindings) {
        const bytes = outputs.get(binding.index);
        if (bytes === undefined || binding.after === null) {
            continue;
        }
        const comparison = compareValues(bytes, binding.after, tolerance);
        const values = new binding.after.constructor(bytes.slice(0, binding.after.byteLength).buffer);
        const { panels, view } = shown.panels.get(binding.index);
        const output = getViewData(values, view);
        const expected = getViewData(binding.after, view).values;
        const difference = Float32Array.from(output.values, (value, i) => Number(value) - Number(expected[i]));
        const largest = `largest difference ${comparison.relative.toExponential(2)} of the largest value`;
        const text = `${comparison.within ? "within float error" : "outside float error"}, ${largest}`;
        await addPanel(panels, "this GPU", output, view.layout);
        const differenceTitle = `this GPU minus expected: ${text}`;
        await addPanel(panels, differenceTitle, { shape: output.shape, values: difference }, view.layout);
        results.push(`${binding.attrs.name}: ${text}`);
    }
    return results.join("; ");
}

/** the dispatch of the menus, read from the file, shown, and run on this GPU */
async function showDispatch() {
    status.textContent = `reading ${kernel.name} ${dispatchMenu.value}`;
    const dispatch = await file.readDispatch(kernel.name, dispatchMenu.value);
    shown = { dispatch };
    await showBindings();
    const { grid, constants, site, index, n_dispatches: nDispatches = 0 } = dispatch.attrs;
    const position = `dispatch ${index} of ${nDispatches}, grid ${grid.join(" x ")}, constants ${constants}, ${site}`;
    status.textContent = `${position}; running the kernel on this GPU`;
    try {
        status.textContent = `${position}; this GPU: ${await runShown()}`;
    } catch (error) {
        status.textContent = `${position}; the run failed: ${error.message}`;
    }
}

/** the kernel of the menu: its file opened, its dispatches in the dispatch menu, and the first one shown */
async function showKernel() {
    file?.close();
    file = new KernelFile(sources.get(kernelMenu.value));
    [kernel] = await file.open();
    dispatchMenu.replaceChildren(...kernel.dispatches.map((name) => Object.assign(create("option"), { text: name })));
    await showDispatch();
}

/** runs show, a function of the viewer, and puts its error into the status */
async function runWithStatus(show) {
    try {
        await show();
    } catch (error) {
        status.textContent = `error: ${error.message}`;
    }
}

input.addEventListener("change", () =>
    runWithStatus(async () => {
        sources.clear();
        for (const source of [...input.files].sort((a, b) => a.name.localeCompare(b.name))) {
            sources.set(source.name.replace(/\.h5$/, ""), source);
        }
        const options = [...sources.keys()].map((name) => Object.assign(create("option"), { text: name }));
        kernelMenu.replaceChildren(...options);
        await showKernel();
    })
);
kernelMenu.addEventListener("change", () => runWithStatus(showKernel));
dispatchMenu.addEventListener("change", () => runWithStatus(showDispatch));
window.viewerReady = true;
