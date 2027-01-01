// The temporal subset of a movie below the time slider, while the button "Temporal subset" of the card of the motion
// correction is on (main.js): SubsetSelector.

/**
 * The temporal subset [start, stop] of a movie of nFrames frames in bar, below the time slider: a range selector of two
 * handles (the range inputs subset-start-handle and subset-stop-handle of index.html) and the spinboxes start and stop
 * (subset-start, subset-stop), the frames start:stop, stop excluded as in a Python slice, at least minFrames of them.
 * A handle stops at minFrames from the other one, and a spinbox takes the nearest value that fits. The handles and the
 * spinboxes always show the same values, and the range between the handles shows in the colors of the bar. destroy
 * hides the bar.
 */
export class SubsetSelector {
    constructor(bar, nFrames, [start, stop], minFrames) {
        this._bar = bar;
        this._nFrames = nFrames;
        this._minFrames = Math.min(minFrames, nFrames);
        this._handles = [bar.querySelector("#subset-start-handle"), bar.querySelector("#subset-stop-handle")];
        this._spinboxes = [bar.querySelector("#subset-start"), bar.querySelector("#subset-stop")];
        for (const input of [...this._handles, ...this._spinboxes]) {
            Object.assign(input, { min: 0, max: nFrames, step: 1 });
        }
        this._listeners = new AbortController();
        const { signal } = this._listeners;
        this._handles.forEach((handle, end) =>
            handle.addEventListener("input", () => this._setEnd(end, Number(handle.value)), { signal })
        );
        this._spinboxes.forEach((spinbox, end) =>
            spinbox.addEventListener("change", () => this._setEnd(end, Math.round(Number(spinbox.value))), { signal })
        );
        this.subset = [start, stop];
        this._show();
        bar.hidden = false;
    }

    /** hides the bar and stops its inputs */
    destroy() {
        this._listeners.abort();
        this._bar.hidden = true;
    }

    /**
     * the end (0 the start, 1 the stop) of the subset at value, the nearest frame that leaves at least minFrames frames
     * between the ends within the movie; a value that is not a number leaves it, and the inputs show it again
     */
    _setEnd(end, value) {
        const [start, stop] = this.subset;
        if (Number.isFinite(value)) {
            this.subset =
                end === 0
                    ? [Math.min(Math.max(value, 0), stop - this._minFrames), stop]
                    : [start, Math.max(Math.min(value, this._nFrames), start + this._minFrames)];
        }
        this._show();
    }

    /** the subset in the handles, in the spinboxes and in the colors of the range between the handles */
    _show() {
        this.subset.forEach((frame, end) => {
            this._handles[end].value = String(frame);
            this._spinboxes[end].value = String(frame);
        });
        const [start, stop] = this.subset.map((frame) => `${(100 * frame) / Math.max(this._nFrames, 1)}%`);
        this._bar.style.setProperty("--subset-start", start);
        this._bar.style.setProperty("--subset-stop", stop);
    }
}
