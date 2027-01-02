// The tutorial of the Tutorial button (main.js): a walk through the two-photon pipeline on the example movie, in the
// steps of TUTORIAL_STEPS. Each step puts a ring around an element of the page, which dims the rest of the page, and
// its text in a box next to it. A step goes on with its Next button, or by itself once the page reaches its state
// (waitFor): the start dialog opens after the drop of the movie, the card of a step is done after its run, a signal is
// chosen. An optional step has both. Previous shows the last step that showed before, and if the page is in its state,
// the step waits for Next. The steps read the page only through its DOM, the ids of its controls and the statuses of
// the cards of the steps (data-status of steps.js), not the state of main.js. Over an open modal dialog, such as the
// start dialog, the tutorial moves into the dialog: a modal dialog makes the rest of the page inert, so the buttons of
// the box would not respond outside it.

/** the example movie: the first 10,000 frames of a raw two-photon movie of 512 x 512 pixels at 30.02 Hz */
export const EXAMPLE_MOVIE_URL = "https://users.flatironinstitute.org/~kkolar/yu_xin_2p.tif";
// the time between two checks of the page in ms: the state of the step and the place of its element
const TICK_MS = 150;
// the space between the element of a step and its ring, and between the ring, the box and the edges of the window, in
// CSS pixels
const RING_PADDING = 6;
const GAP = 12;

/** an element of tag with the class name and the children */
function create(tag, className = "", ...children) {
    const element = document.createElement(tag);
    if (className !== "") {
        element.className = className;
    }
    element.append(...children);
    return element;
}

/** the status of the card of step, "done" for example, or undefined without the card */
function getStatus(step) {
    return document.querySelector(`.step[data-step="${step}"]`)?.dataset.status;
}

/** a function that gives the element of id */
function byId(id) {
    return () => document.getElementById(id);
}

/** a function that gives the option of the row of the options of the tabs with the control of id, its label */
function byOption(id) {
    return () => {
        const control = document.getElementById(id);
        return control?.closest(".tab-option") ?? control;
    };
}

/** a function that gives the row of the field of a card with the control of id */
function byField(id) {
    return () => document.getElementById(id)?.closest(".field") ?? null;
}

/** the step of a run of the card of step, at its run button runId: it goes on once the card is done */
function getRunStep(step, runId, html) {
    return {
        target: byId(runId),
        html,
        waitFor: () => getStatus(step) === "done",
        failed: () => ["error", "aborted"].includes(getStatus(step)),
    };
}

/**
 * The steps of the tutorial, { target, html, waitFor, optional, failed } each. target() gives the element of the step,
 * none or null for a box at the center of the window, and html is the text of the step. waitFor(), if given, tells
 * whether the page reached the state of the step: the step then goes on by itself, and it has no Next button unless it
 * is optional. failed() tells whether the run of the step stopped.
 */
export const TUTORIAL_STEPS = [
    {
        html:
            "This tutorial walks you through the two-photon pipeline on an example movie: the motion correction, the " +
            "compression, the initialization, the demixing and the deconvolution.",
    },
    {
        html:
            `First, download the example movie, <a href="${EXAMPLE_MOVIE_URL}" target="_blank" rel="noopener">` +
            "yu_xin_2p.tif</a> (5.2 GB): 10,000 frames of a raw two-photon movie, 512 x 512 pixels at 30 Hz. Keep " +
            "this page open, and click <b>Next</b> once the download has finished.",
    },
    {
        // the drop zone, or the main area when a movie is open: a drop anywhere on the page opens a movie
        target: () => {
            const drop = document.getElementById("drop");
            return drop.getBoundingClientRect().width > 0 ? drop : document.getElementById("main");
        },
        html: "Drag <b>yu_xin_2p.tif</b> from your downloads and drop it here.",
        waitFor: () => document.getElementById("start-dialog").open,
    },
    {
        target: byId("start-two-photon"),
        html: "Choose the <b>Two-photon</b> pipeline.",
        waitFor: () => document.getElementById("start-two-photon")?.getAttribute("aria-pressed") === "true",
    },
    {
        target: byId("start"),
        html:
            "Keep the <b>Two-photon</b> pipeline, and <b>Motion correction</b> as the first step: this movie is raw, " +
            "as the microscope saved it. The frame rate, 30.02 Hz, comes from the file. Click <b>Start</b>.",
        waitFor: () =>
            !document.getElementById("start-dialog").open &&
            document.getElementById("motion-correct")?.disabled === false,
    },
    {
        target: () => document.querySelector('.step[data-step="motionCorrection"]'),
        html:
            "This card holds the parameters of the motion correction. Point at the name of a parameter to see what " +
            "it does.",
    },
    {
        target: byField("motion-correction"),
        html:
            "Set <b>kind</b> to <b>piecewise rigid</b>. Rigid motion correction shifts each frame as a whole. " +
            "Piecewise rigid shifts each patch of a frame separately, for motion that differs across the field " +
            "of view.",
        waitFor: () =>
            document.querySelector('#motion-correction [aria-pressed="true"]')?.dataset.value === "piecewise rigid",
    },
    {
        target: byField("show-patches"),
        html:
            "Turn on <b>show patches</b> to see the patches over the movie, brighter where they overlap. They follow " +
            "the <b>minimum patch sizes</b> and the <b>overlaps</b> as you change them.",
    },
    getRunStep(
        "motionCorrection",
        "motion-correct",
        "Click <b>Run</b>. The motion correction computes a template, then the shifts that move each frame onto it. " +
            "The card shows the progress."
    ),
    {
        target: byId("images"),
        html: "Left: the raw movie. Right: the motion corrected movie.",
    },
    {
        target: () => document.querySelector(".frame-controls"),
        html: "Play the movie, step through its frames, or drag the slider.",
    },
    {
        target: byOption("rolling-window"),
        html:
            "A rolling mean over a few frames, 5 for example, reduces the noise, so that the motion is easier to see.",
    },
    {
        target: byId("image-titles"),
        html:
            "<b>mean</b> and <b>max</b> show the mean and the max projection of each movie over all frames. The mean " +
            "of the motion corrected movie is sharper than that of the raw movie.",
    },
    {
        target: byOption("show-template"),
        html: "<b>template</b> shows the reference image onto which each frame moves.",
    },
    {
        target: byId("shift-plots"),
        html:
            "The mean row and column shift of the patches in each frame. The white line marks the frame that the " +
            "images show.",
    },
    {
        target: byId("images"),
        html:
            "The white arrows on the raw movie show the shift of each patch relative to the mean shift of its frame. " +
            "Click a patch to plot its shifts below.",
        waitFor: () =>
            [...document.querySelectorAll("#shift-plots .line-plot-title")].some((title) =>
                title.textContent.startsWith("patch:")
            ),
        optional: true,
    },
    {
        target: byId("shift-plots"),
        html:
            "Each chosen patch has a plot of its shifts. <b>Shift+Click</b> adds more patches. Point at a plot, or " +
            "at its patch, to highlight both.",
    },
    {
        target: byOption("crosshair"),
        html:
            "Turn on the <b>crosshair</b>: it marks the pixel under the pointer in every image, with its row and " +
            "column.",
    },
    {
        target: byId("images"),
        html: "Scroll over an image to zoom in, and drag to pan. All images show the same region.",
    },
    getRunStep(
        "compression",
        "compress",
        "Next, the compression. Click <b>Run</b>: it reads the movie again, corrects its motion, and compresses it " +
            "into a denoised, low-rank form (PMD)."
    ),
    {
        target: byId("images"),
        html:
            "Left: the motion corrected movie that the compression read. Right: the compressed movie, with less " +
            "noise.",
    },
    {
        target: byId("images"),
        html: "Click on a cell in either image. The plot below shows its trace before and after the compression.",
        waitFor: () => document.querySelectorAll("#region-plots .line-plot-value").length >= 2,
        optional: true,
    },
    {
        target: byId("region-plots"),
        html:
            "<b>Shift+Click</b> adds pixels to the region, and the <b>lasso</b> switch draws a region with the " +
            "mouse.",
    },
    {
        target: byId("projection-max-compressed"),
        html: "<b>max</b> shows the max projection of the compressed movie: the cells that fire stand out.",
    },
    getRunStep(
        "initialization",
        "initialize",
        "The initialization finds the seeds of the signals. Click <b>Run</b>."
    ),
    {
        target: byId("images"),
        html:
            "The local correlation image: bright where neighboring pixels fire together. The red squares are the " +
            "superpixels, and the green ones are the pure superpixels that seed the demixing.",
    },
    {
        target: byOption("superpixel-radius"),
        html: "These sliders set the size and the opacity of the squares.",
    },
    getRunStep(
        "demixing",
        "demix",
        "The demixing extracts the signals: the footprint and the trace of each cell. Click <b>Run</b>."
    ),
    {
        target: byId("images"),
        html:
            "From left to right: the compressed movie, the demixed reconstruction (the sum of all signals) and the " +
            "residual. The outlines are the contours of the signals.",
    },
    {
        target: byId("images"),
        html: "Double-click a cell to plot its trace below. <b>Shift+double-click</b> adds more cells.",
        waitFor: () => document.querySelectorAll("#signal-plots .line-plot-label").length >= 1,
        optional: true,
    },
    {
        target: byId("signal-plots"),
        html: "Each chosen cell has a plot of its trace. Point at a plot, or at its cell, to highlight both.",
    },
    {
        target: byOption("overlay-signals"),
        html:
            "<b>overlay</b> draws the traces in one plot, <b>compressed</b> adds the mean of the compressed movie " +
            "under each trace, and <b>contours</b> shows or hides the outlines.",
    },
    {
        target: byId("movie-options-button"),
        html: "<b>movie options</b> chooses the images, for example the fluctuating background.",
    },
    {
        target: byId("projection-max-residual"),
        html: "<b>max</b> shows the max projection of the residual: cells that the demixing missed stand out.",
    },
    {
        target: byId("export-demixing"),
        html: "<b>Export</b> downloads the results as an HDF5 file.",
    },
    getRunStep(
        "deconvolution",
        "deconvolve",
        "Last, the deconvolution estimates the spikes of each signal. Click <b>Run</b>."
    ),
    {
        target: byId("signal-plots"),
        html: "The plots now show the fit and the spikes of each chosen cell.",
    },
    {
        html:
            "That's the whole pipeline. Drop your own movie to analyze it the same way. <b>About</b> lists what the " +
            "web app cannot do yet.",
    },
];

/** the tutorial: start() shows its first step, end() removes it */
export class Tutorial {
    constructor(steps = TUTORIAL_STEPS) {
        this._steps = steps;
        // the index of the step that shows, -1 without the tutorial, the timer of the checks of the page, and whether
        // the element of the step scrolled into view
        this._index = -1;
        this._timer = null;
        this._scrolled = false;
        // the indices of the steps that showed before this one, for Previous; whether Previous showed this step with
        // its state reached, so that it waits for Next; and whether this step showed, for _history
        this._history = [];
        this._stay = false;
        this._displayed = false;

        this._ring = create("div", "tutorial-ring");
        this._text = create("div", "tutorial-text");
        this._hint = create(
            "div",
            "tutorial-hint",
            "The run stopped. Its card says why: change its values and run it again, or end the tutorial."
        );
        this._counter = create("span", "tutorial-counter");
        this._endButton = create("button", "quiet", "End tutorial");
        this._previousButton = create("button", "", "Previous");
        this._nextButton = create("button", "primary", "Next");
        Object.assign(this._endButton, { type: "button", id: "tutorial-end" });
        Object.assign(this._previousButton, { type: "button", id: "tutorial-previous" });
        Object.assign(this._nextButton, { type: "button", id: "tutorial-next" });
        this._endButton.addEventListener("click", () => this.end());
        this._previousButton.addEventListener("click", () => this._back());
        this._nextButton.addEventListener("click", () => this._forward());
        this._box = create(
            "div",
            "tutorial-box",
            this._text,
            this._hint,
            create("div", "tutorial-actions", this._counter, this._endButton, this._previousButton, this._nextButton)
        );
        this._layer = create("div", "tutorial", this._ring, this._box);
        this._layer.id = "tutorial";
    }

    /** shows the first step, also while the tutorial runs, and checks the page every TICK_MS */
    start() {
        this._history = [];
        this._show(0);
        this._timer ??= setInterval(() => this._update(), TICK_MS);
    }

    /** removes the tutorial from the page */
    end() {
        clearInterval(this._timer);
        this._timer = null;
        this._index = -1;
        this._layer.remove();
    }

    /** the next step, after this one in _history if it showed */
    _forward() {
        if (this._displayed) {
            this._history.push(this._index);
        }
        this._show(this._index + 1);
    }

    /** the last step that showed before this one, which waits for Next while the page is in its state */
    _back() {
        const index = this._history.pop();
        if (index !== undefined) {
            this._show(index, true);
        }
    }

    /** shows step index, which waits for Next with stay, or ends the tutorial after its last step */
    _show(index, stay = false) {
        if (index >= this._steps.length) {
            this.end();
            return;
        }
        this._index = index;
        this._stay = stay;
        this._displayed = false;
        this._scrolled = false;
        this._text.innerHTML = this._steps[index].html;
        this._counter.textContent = `${index + 1} of ${this._steps.length}`;
        this._nextButton.textContent = index === this._steps.length - 1 ? "Done" : "Next";
        this._update();
    }

    /**
     * the next step once the page reached the state of this one, unless Previous showed it in this state; else the
     * layer in the open modal dialog on top, or in the page, the Previous and Next buttons, the hint of a stopped run,
     * and the places of the ring and the box
     */
    _update() {
        const step = this._steps[this._index];
        if (step === undefined) {
            return;
        }
        const reached = step.waitFor?.() ?? false;
        // out of its state, a step of Previous goes on by itself again once the page reaches it
        this._stay &&= reached;
        if (reached && !this._stay) {
            this._forward();
            return;
        }
        const modals = [...document.querySelectorAll("dialog[open]")].filter((dialog) => dialog.matches(":modal"));
        const parent = modals.at(-1) ?? document.body;
        if (this._layer.parentElement !== parent) {
            parent.append(this._layer);
        }
        this._previousButton.hidden = this._history.length === 0;
        this._nextButton.hidden = !this._stay && step.waitFor !== undefined && !step.optional;
        this._hint.hidden = !(step.failed?.() ?? false);
        this._place(step.target?.() ?? null);
        this._displayed = true;
    }

    /**
     * the ring around element, scrolled into view once, and the box below it, else above, right or left of it, else at
     * the bottom of the window; the box at the center of the window, without a ring, for no element or a hidden one
     */
    _place(element) {
        const rect = element?.getBoundingClientRect();
        const shown = rect !== undefined && rect.width > 0 && rect.height > 0;
        this._ring.hidden = !shown;
        const box = this._box.getBoundingClientRect();
        const [width, height] = [innerWidth, innerHeight];
        let [left, top] = [(width - box.width) / 2, (height - box.height) / 2];
        if (shown) {
            if (!this._scrolled) {
                this._scrolled = true;
                element.scrollIntoView({ block: "nearest" });
            }
            Object.assign(this._ring.style, {
                left: `${rect.left - RING_PADDING}px`,
                top: `${rect.top - RING_PADDING}px`,
                width: `${rect.width + 2 * RING_PADDING}px`,
                height: `${rect.height + 2 * RING_PADDING}px`,
            });
            const [outerTop, outerBottom] = [rect.top - RING_PADDING, rect.bottom + RING_PADDING];
            const [outerLeft, outerRight] = [rect.left - RING_PADDING, rect.right + RING_PADDING];
            if (outerBottom + GAP + box.height <= height - GAP) {
                [left, top] = [outerLeft, outerBottom + GAP];
            } else if (outerTop - GAP - box.height >= GAP) {
                [left, top] = [outerLeft, outerTop - GAP - box.height];
            } else if (outerRight + GAP + box.width <= width - GAP) {
                [left, top] = [outerRight + GAP, outerTop];
            } else if (outerLeft - GAP - box.width >= GAP) {
                [left, top] = [outerLeft - GAP - box.width, outerTop];
            } else {
                [left, top] = [rect.left + (rect.width - box.width) / 2, height - GAP - box.height];
            }
        }
        const clamp = (value, max) => Math.min(Math.max(value, GAP), Math.max(GAP, max));
        this._box.style.left = `${clamp(left, width - GAP - box.width)}px`;
        this._box.style.top = `${clamp(top, height - GAP - box.height)}px`;
    }
}
