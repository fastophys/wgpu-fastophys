// The colorbar of an image of main.js, as fastplotlib's ImguiColorbar in run_pipeline_2p.py without a histogram, for
// the contrast limits only: the colormap over the value range of the image, flanked by 10% of it on each side, white
// lines at the ends of the range, and the vmin and vmax handles. A drag of a handle moves it, a drag between them moves
// both, and a double click on the value of a handle opens an input for it. Drawn on a 2D canvas.

// the layout in CSS pixels, as ImguiColorbar's in imgui's default style
const BAR_WIDTH = 16;
const HANDLE_HEIGHT = 8;
// how far a handle extends past the bar on each side
const HANDLE_OVERHANG = 3;
// imgui's window padding, the height of a text line and of a line with the spacing after it
const PADDING = 8;
const TEXT_HEIGHT = 13;
const LINE_HEIGHT = 17;
const FONT = `${TEXT_HEIGHT}px system-ui, sans-serif`;
// the rows of colors of the bar
const BAR_ROWS = 256;

/** printf's %.4g: 4 significant digits without trailing zeros, exponential below 1e-4 and from 1e4 */
function formatValue(value) {
    if (value === 0 || !Number.isFinite(value)) {
        return String(value);
    }
    // the zeros at the end of a fraction, and its point if only zeros follow it
    const trimZeros = (text) => (text.includes(".") ? text.replace(/\.?0+$/, "") : text);
    const exponent = Math.floor(Math.log10(Math.abs(Number(value.toPrecision(4)))));
    if (exponent < -4 || exponent >= 4) {
        const [mantissa, power] = value.toExponential(3).split("e");
        const sign = power.startsWith("-") ? "-" : "+";
        return `${trimZeros(mantissa)}e${sign}${power.replace(/^[+-]/, "").padStart(2, "0")}`;
    }
    return trimZeros(value.toFixed(3 - exponent));
}

export class Colorbar {
    /**
     * canvas: the 2D canvas of the colorbar, sized by CSS. colormap: RGBA bytes [256, 4]. range: [min, max] of the
     * values that the bar spans, the first vmin and vmax. onChange(vmin, vmax): called when the user changes them
     */
    constructor(canvas, colormap, [min, max], onChange) {
        this.canvas = canvas;
        this._colormap = colormap;
        [this._min, this._max] = [min, max];
        [this._vmin, this._vmax] = [min, max];
        this._onChange = onChange;
        // "vmin", "vmax" or "region" between them, under the pointer and dragged, null for none
        this._hovered = null;
        this._dragged = null;
        // the dragged value minus the value at the pointer, from the start of the drag
        this._grabOffset = 0;
        // "vmin" or "vmax" while its input is open, null otherwise
        this._edited = null;
        canvas.addEventListener("pointerdown", (event) => this._startDrag(event));
        canvas.addEventListener("pointermove", (event) => this._move(event));
        canvas.addEventListener("pointerup", () => this._endDrag());
        canvas.addEventListener("pointerleave", () => this._leave());
        canvas.addEventListener("dblclick", (event) => this._edit(event));
    }

    /** the colormap of the bar, RGBA bytes [256, 4], drawn at once */
    setColormap(colormap) {
        this._colormap = colormap;
        this.draw();
    }

    /** the range [min, max] of the values that the bar spans */
    get range() {
        return [this._min, this._max];
    }

    /**
     * a new range [min, max] of the values that the bar spans, with the contrast limits [vmin, vmax], by default the
     * range; drawn at once, without onChange
     */
    setRange([min, max], [vmin, vmax] = [min, max]) {
        [this._min, this._max] = [min, max];
        [this._vmin, this._vmax] = [vmin, vmax];
        this.draw();
    }

    /** the lower contrast limit, at least the bottom of the axis */
    get vmin() {
        return Math.max(this._vmin, this._axis()[0]);
    }

    /** the upper contrast limit, at most the top of the axis */
    get vmax() {
        return Math.min(this._vmax, this._axis()[1]);
    }

    /** the value axis of the bar: the range flanked by 10% of it on each side, so that the handles can move past it */
    _axis() {
        const flank = 0.1 * (this._max - this._min);
        return [this._min - flank, this._max + flank];
    }

    /** the left edge, top and height of the bar, and the left and right edges of the handles, in CSS pixels */
    _layout() {
        const barX = this.canvas.clientWidth - PADDING - HANDLE_OVERHANG - BAR_WIDTH;
        return {
            barX,
            barY: PADDING + LINE_HEIGHT,
            barHeight: Math.max(50, this.canvas.clientHeight - 2 * PADDING - 2 * LINE_HEIGHT),
            left: barX - HANDLE_OVERHANG,
            right: barX + BAR_WIDTH + HANDLE_OVERHANG,
        };
    }

    _valueToY(value, { barY, barHeight }) {
        const [axisMin, axisMax] = this._axis();
        return barY + (1 - (value - axisMin) / (axisMax - axisMin)) * barHeight;
    }

    /** the value at the height of a pointer event */
    _pointerValue(event) {
        const { barY, barHeight } = this._layout();
        const [axisMin, axisMax] = this._axis();
        const y = event.clientY - this.canvas.getBoundingClientRect().top;
        return axisMin + (1 - (y - barY) / barHeight) * (axisMax - axisMin);
    }

    /** the top of the value of a handle: vmax above its handle, vmin below */
    _valueTop(name, layout) {
        const y = this._valueToY(this[name], layout);
        return name === "vmax" ? y - TEXT_HEIGHT : y;
    }

    /** draws the colorbar at the size of its canvas */
    draw() {
        const canvas = this.canvas;
        const ratio = window.devicePixelRatio;
        canvas.width = Math.round(canvas.clientWidth * ratio);
        canvas.height = Math.round(canvas.clientHeight * ratio);
        const context = canvas.getContext("2d");
        context.setTransform(ratio, 0, 0, ratio, 0, 0);
        const layout = this._layout();
        const { barX, barY, barHeight, left, right } = layout;

        // the bar, from the top of the axis down: the colormap from vmin to vmax, its end colors beyond them
        const [axisMin, axisMax] = this._axis();
        const low = (this.vmin - axisMin) / (axisMax - axisMin);
        const high = (this.vmax - axisMin) / (axisMax - axisMin);
        const colors = new ImageData(1, BAR_ROWS);
        for (let row = 0; row < BAR_ROWS; row++) {
            const fraction = Math.min(Math.max((1 - row / (BAR_ROWS - 1) - low) / (high - low), 0), 1);
            const color = 4 * Math.round(255 * fraction);
            colors.data.set(this._colormap.subarray(color, color + 4), 4 * row);
        }
        const bar = new OffscreenCanvas(1, BAR_ROWS);
        bar.getContext("2d").putImageData(colors, 0, 0);
        context.imageSmoothingEnabled = true;
        context.drawImage(bar, barX + 1, barY + 1, BAR_WIDTH - 2, barHeight);
        context.strokeStyle = "#ffffff";
        context.lineWidth = 1;
        context.strokeRect(barX + 0.5, barY + 0.5, BAR_WIDTH - 1, barHeight + 1);

        // lines at the ends of the range
        for (const value of [this._min, this._max]) {
            const y = Math.round(this._valueToY(value, layout)) + 0.5;
            context.beginPath();
            context.moveTo(left, y);
            context.lineTo(right, y);
            context.stroke();
        }

        // the handles, yellow while hovered or dragged, and their values left of the bar
        context.font = FONT;
        context.textAlign = "right";
        context.textBaseline = "top";
        for (const name of ["vmax", "vmin"]) {
            const y = this._valueToY(this[name], layout);
            context.fillStyle = name === (this._dragged ?? this._hovered) ? "#ffff00" : "#ffffff";
            context.fillRect(left, y - HANDLE_HEIGHT / 2, right - left, HANDLE_HEIGHT);
            context.strokeStyle = "#000000";
            context.strokeRect(left + 0.5, y - HANDLE_HEIGHT / 2 + 0.5, right - left - 1, HANDLE_HEIGHT - 1);
            if (name !== this._edited) {
                // a value wider than the space left of the handles in a smaller font
                const text = formatValue(this[name]);
                const textWidth = context.measureText(text).width;
                if (textWidth > left - 3) {
                    context.font = `${Math.floor((TEXT_HEIGHT * (left - 3)) / textWidth)}px system-ui, sans-serif`;
                }
                context.fillStyle = "#ffffff";
                context.fillText(text, left - 3, this._valueTop(name, layout));
                context.font = FONT;
            }
        }
    }

    /** the part of the colorbar at a pointer event: "vmax", "vmin", "region" between them, or null */
    _target(event) {
        const layout = this._layout();
        const box = this.canvas.getBoundingClientRect();
        const [x, y] = [event.clientX - box.left, event.clientY - box.top];
        if (x < layout.left || x >= layout.right) {
            return null;
        }
        const yMax = this._valueToY(this.vmax, layout);
        const yMin = this._valueToY(this.vmin, layout);
        if (Math.abs(y - yMax) <= HANDLE_HEIGHT / 2) {
            return "vmax";
        }
        if (Math.abs(y - yMin) <= HANDLE_HEIGHT / 2) {
            return "vmin";
        }
        return y > yMax + HANDLE_HEIGHT / 2 && y < yMin - HANDLE_HEIGHT / 2 ? "region" : null;
    }

    _startDrag(event) {
        const target = event.button === 0 ? this._target(event) : null;
        if (target === null) {
            return;
        }
        this.canvas.setPointerCapture(event.pointerId);
        this._dragged = target;
        const value = target === "region" ? (this.vmin + this.vmax) / 2 : this[target];
        this._grabOffset = value - this._pointerValue(event);
        this.draw();
    }

    /**
     * a drag moves its handle, the handles a handle height apart and in the axis, or both, by their center. Without a
     * drag, the handle under the pointer is highlighted
     */
    _move(event) {
        if (this._dragged === null) {
            const target = this._target(event);
            this.canvas.style.cursor = target === "vmin" || target === "vmax" ? "ns-resize" : "default";
            if (target !== this._hovered) {
                this._hovered = target;
                this.draw();
            }
            return;
        }
        const [axisMin, axisMax] = this._axis();
        const separation = (HANDLE_HEIGHT / this._layout().barHeight) * (axisMax - axisMin);
        const value = this._pointerValue(event) + this._grabOffset;
        if (this._dragged === "vmax") {
            this._vmax = Math.max(this.vmin + separation, Math.min(axisMax, value));
        } else if (this._dragged === "vmin") {
            this._vmin = Math.max(axisMin, Math.min(this.vmax - separation, value));
        } else {
            const half = (this.vmax - this.vmin) / 2;
            const center = Math.max(axisMin + half, Math.min(axisMax - half, value));
            [this._vmin, this._vmax] = [center - half, center + half];
        }
        this.draw();
        this._onChange(this._vmin, this._vmax);
    }

    _endDrag() {
        this._dragged = null;
        this.draw();
    }

    _leave() {
        if (this._dragged === null && this._hovered !== null) {
            this._hovered = null;
            this.canvas.style.cursor = "default";
            this.draw();
        }
    }

    /**
     * a double click on the value of a handle replaces it by an input from the left of the colorbar to the end of the
     * value: Enter sets the value typed in, Enter, Escape or a click elsewhere closes the input
     */
    _edit(event) {
        const layout = this._layout();
        const box = this.canvas.getBoundingClientRect();
        const [x, y] = [event.clientX - box.left, event.clientY - box.top];
        const context = this.canvas.getContext("2d");
        context.font = FONT;
        const name = ["vmax", "vmin"].find((n) => {
            const top = this._valueTop(n, layout);
            const width = context.measureText(formatValue(this[n])).width;
            return x >= layout.left - 3 - width && x < layout.left - 3 && y >= top && y < top + TEXT_HEIGHT;
        });
        if (name === undefined) {
            return;
        }
        const input = document.createElement("input");
        input.className = "colorbar-input";
        input.value = formatValue(this[name]);
        Object.assign(input.style, {
            left: `${this.canvas.offsetLeft + PADDING}px`,
            top: `${this.canvas.offsetTop + this._valueTop(name, layout)}px`,
            width: `${layout.left - 3 - PADDING}px`,
        });
        this.canvas.after(input);
        this._edited = name;
        this.draw();
        input.focus();
        input.select();
        input.addEventListener("keydown", (keyEvent) => {
            if (keyEvent.key === "Enter") {
                const value = Number(input.value);
                if (input.value.trim() !== "" && Number.isFinite(value)) {
                    if (name === "vmin") {
                        this._vmin = value;
                    } else {
                        this._vmax = value;
                    }
                    this._onChange(this._vmin, this._vmax);
                }
                input.blur();
            } else if (keyEvent.key === "Escape") {
                input.blur();
            }
        });
        input.addEventListener("blur", () => {
            input.remove();
            this._edited = null;
            this.draw();
        });
    }
}
