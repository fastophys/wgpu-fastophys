// The start dialog, a modal dialog after a drop: first the array of an HDF5 file or a zarr folder with several arrays,
// then the movie, its frame rate, the pipeline (masknmf's two-photon or one-photon pipeline, see PIPELINES of
// parameters.js) and its first step: the motion correction of a raw movie, or the compression of a motion corrected
// movie. Only a movie of 8-bit or 16-bit integers can start with the motion correction.

/** an element of tag with the class name and the children */
function create(tag, className = "", ...children) {
    const element = document.createElement(tag);
    if (className !== "") {
        element.className = className;
    }
    element.append(...children);
    return element;
}

/** a button of the choice of the first step, with its id, title and text */
function createChoice(id, title, text) {
    const titleSpan = create("span", "choice-title", title);
    const button = create("button", "choice", titleSpan, create("span", "choice-text", text));
    button.type = "button";
    button.id = id;
    return button;
}

export class StartDialog {
    /** the dialog element, which the class fills */
    constructor(dialog) {
        this._dialog = dialog;
        // a modal dialog that only the start button closes
        dialog.addEventListener("cancel", (event) => event.preventDefault());

        this._datasetMenu = create("select");
        this._datasetMenu.id = "dataset";
        this._datasetName = create("div", "dialog-note");
        this._datasetSection = create("label", "field", create("span", "field-label", "dataset"), this._datasetMenu);
        this._datasetSection.style.gridTemplateColumns = "auto 1fr";

        this._summary = create("dl", "movie-summary");
        this._frameRateInput = create("input");
        Object.assign(this._frameRateInput, { type: "number", min: "0", step: "any", id: "start-frame-rate" });
        const frameRate = create(
            "div",
            "field",
            create("span", "field-label", "frame rate"),
            create("span", "field-control", this._frameRateInput, create("span", "unit", "Hz"))
        );
        this._pipelines = {
            twoPhoton: createChoice("start-two-photon", "Two-photon", "Superpixels, then one demixing pass"),
            onePhoton: createChoice(
                "start-one-photon",
                "One-photon",
                "Filters remove the background for the initialization, then filtered and unfiltered passes"
            ),
        };
        this._choices = {
            motionCorrection: createChoice(
                "start-motion-correction",
                "Motion correction",
                "Estimate the shifts of the raw movie, correct them, then compress it"
            ),
            compression: createChoice("start-compression", "Compression", "The movie is motion corrected already"),
        };
        this._note = create("div", "dialog-note");
        this._movieSection = create(
            "div",
            "dialog-body",
            this._summary,
            frameRate,
            create("div", "field-label", "pipeline"),
            create("div", "choices", this._pipelines.twoPhoton, this._pipelines.onePhoton),
            create("div", "field-label", "start with"),
            create("div", "choices", this._choices.motionCorrection, this._choices.compression),
            this._note
        );
        this._movieSection.style.padding = "0";

        this._title = create("div", "dialog-title");
        this._startButton = create("button", "primary", "Start");
        this._startButton.id = "start";
        this._footer = create("div", "dialog-footer", this._startButton);
        const body = create("div", "dialog-body", this._datasetName, this._datasetSection, this._movieSection);
        dialog.append(this._title, body, this._footer);

        this._start = null;
        for (const [start, button] of Object.entries(this._choices)) {
            button.addEventListener("click", () => this._choose(start));
        }
        this._pipeline = null;
        for (const [pipeline, button] of Object.entries(this._pipelines)) {
            button.addEventListener("click", () => this._choosePipeline(pipeline));
        }
        this._frameRateInput.addEventListener("input", () => this._updateStart());
    }

    /**
     * the path of the array of the file or folder name that the user chooses: arrays as ZarrMovie.list and
     * Hdf5Movie.list give them, { path, shape, dtype } each
     */
    chooseArray(name, arrays) {
        this._title.textContent = "Choose the dataset";
        this._datasetName.textContent = `${name} holds ${arrays.length} arrays of 3 dimensions.`;
        this._datasetMenu.replaceChildren(
            new Option("choose", "", true, true),
            ...arrays.map(({ path, shape, dtype }) => new Option(`${path}: ${shape.join(" x ")} ${dtype}`, path))
        );
        this._datasetMenu.options[0].disabled = true;
        this._show("dataset");
        return new Promise((resolve) => {
            this._datasetMenu.onchange = () => {
                this._datasetMenu.onchange = null;
                this._dialog.close();
                resolve(this._datasetMenu.value);
            };
        });
    }

    /**
     * the start of the pipeline for movie of the file or folder name: the promise of { start, frameRate, pipeline },
     * start "motionCorrection" or "compression", frameRate the frames per second, pipeline "twoPhoton" or "onePhoton",
     * first the given one. raw: whether the movie has 8-bit or 16-bit integers
     */
    chooseStart(name, movie, raw, pipeline) {
        this._title.textContent = "Start the pipeline";
        const where = movie.path === undefined ? name : `${name} ${movie.path}`;
        const bytesPerValue = { uint8: 1, int8: 1, uint16: 2, int16: 2, float32: 4 }[movie.dtype];
        const bytes = movie.nFrames * movie.height * movie.width * bytesPerValue;
        const size = bytes < 2 ** 30 ? `${(bytes / 2 ** 20).toFixed(1)} MiB` : `${(bytes / 2 ** 30).toFixed(1)} GiB`;
        const rows = [
            ["movie", where],
            ["frames", movie.nFrames.toLocaleString("en-US")],
            ["frame size", `${movie.height} x ${movie.width} pixels`],
            ["values", `${movie.dtype}, ${size}`],
        ];
        const items = rows.flatMap(([term, value]) => [create("dt", "", term), create("dd", "", value)]);
        this._summary.replaceChildren(...items);
        this._frameRateInput.value = movie.frameRate === null ? "" : String(movie.frameRate);
        this._choices.motionCorrection.disabled = !raw;
        this._note.textContent = raw ? "" : "Motion correction needs a movie of 8-bit or 16-bit integers.";
        this._choose(raw ? "motionCorrection" : "compression");
        this._choosePipeline(pipeline);
        this._show("movie");
        return new Promise((resolve) => {
            this._startButton.onclick = () => {
                this._startButton.onclick = null;
                this._dialog.close();
                resolve({
                    start: this._start,
                    frameRate: Number(this._frameRateInput.value),
                    pipeline: this._pipeline,
                });
            };
        });
    }

    /** closes the dialog without a choice, for example when a new drop replaces the movie */
    close() {
        this._datasetMenu.onchange = null;
        this._startButton.onclick = null;
        if (this._dialog.open) {
            this._dialog.close();
        }
    }

    /** shows the section of the dataset or of the movie */
    _show(section) {
        this._datasetName.hidden = this._datasetSection.hidden = section !== "dataset";
        this._movieSection.hidden = this._footer.hidden = section !== "movie";
        if (!this._dialog.open) {
            this._dialog.showModal();
        }
    }

    _choose(start) {
        this._start = start;
        for (const [key, button] of Object.entries(this._choices)) {
            button.setAttribute("aria-pressed", String(key === start));
        }
        this._updateStart();
    }

    _choosePipeline(pipeline) {
        this._pipeline = pipeline;
        for (const [key, button] of Object.entries(this._pipelines)) {
            button.setAttribute("aria-pressed", String(key === pipeline));
        }
    }

    /** the start button: enabled with a frame rate above 0 */
    _updateStart() {
        this._startButton.disabled = !(Number(this._frameRateInput.value) > 0);
    }
}
