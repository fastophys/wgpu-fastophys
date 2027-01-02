// The card of a step of the pipeline in the panel of the steps: its number, title and status in its header, its form
// (form.js) with the basic fields and an advanced section, a line for messages, a progress bar while it runs, its run
// button and a reset to the defaults. main.js decides when a step can run and what a run does.
//
// The status of a step is one of these:
// - "not run": no result
// - "running": the step runs, with its progress bar
// - "done": the result of the values of its last run
// - "out of date": a value changed after the run, the result is of the values before
// - "skipped": the pipeline starts after the step

import { Form } from "./form.js";
import { checkStep, getDefaults, getFields } from "./parameters.js";

/** an element of tag with the class name and the children */
function create(tag, className = "", ...children) {
    const element = document.createElement(tag);
    if (className !== "") {
        element.className = className;
    }
    element.append(...children);
    return element;
}

export class StepCard {
    /**
     * The card of step (a key of STEP_FIELDS) of pipeline (a key of PIPELINES) at the end of container: number and
     * title in its header, runId the id of its run button, values the first values of its form, getMovie() the movie of
     * the checks of the step (checkStep) or null, onRun() when the run button is clicked, onAbort() when it is clicked
     * as the abort button of a running step, onChange(values, key) after each change of a value by the user.
     */
    constructor(container, { step, pipeline, number, title, runId, values, getMovie, onRun, onAbort, onChange }) {
        this.step = step;
        this._pipeline = pipeline;
        this._getMovie = getMovie;
        this._status = "not run";
        this._detail = "";
        // whether an abort of the run waits for the GPU work that the run submitted
        this._aborting = false;
        this._chip = create("span", "chip");
        const header = create(
            "div",
            "step-header",
            create("span", "step-number", String(number)),
            create("span", "step-title", title),
            this._chip
        );
        const basic = create("div", "fields");
        this._basic = basic;
        const advancedFields = create("div", "fields");
        this._advanced = create("details", "advanced", create("summary", "", "advanced"), advancedFields);
        this._message = create("div", "step-message");
        this._progress = create("progress");
        this._progress.hidden = true;
        this._runButton = create("button", "primary", "Run");
        this._runButton.id = runId;
        this._runButton.addEventListener("click", () => (this._status === "running" ? onAbort() : onRun()));
        const resetButton = create("button", "quiet", "defaults");
        resetButton.title = "set the values of the step to the defaults";
        resetButton.addEventListener("click", () => this._reset());
        this._actions = create("div", "step-actions", this._runButton, resetButton);
        this._resetButton = resetButton;
        const body = create("div", "step-body", basic, this._advanced, this._message, this._progress, this._actions);
        this.element = create("section", "step", header, body);
        this.element.dataset.step = step;
        container.append(this.element);

        this._onChange = onChange;
        const fields = getFields(step, pipeline);
        this._form = new Form(fields, { basic, advanced: advancedFields }, values, (newValues, key) => {
            this.refreshChecks();
            onChange(newValues, key);
        });
        this.refreshChecks();
        this.setStatus("not run");
    }

    /** the values of the form by key, null for a value with an error or an optional value that is off */
    get values() {
        return this._form.values;
    }

    /** the values of the form as the user set them, for the stored values: a locked field gives the user's value */
    get userValues() {
        return this._form.userValues;
    }

    /** whether the values have no error */
    get valid() {
        return this._form.valid;
    }

    get status() {
        return this._status;
    }

    /** sets the values of the form by key, as the user does */
    setValues(values) {
        this._form.setValues(values);
        this.refreshChecks();
    }

    /** the checks of the step against the movie again (checkStep), and the advanced section only with shown fields */
    refreshChecks() {
        this._form.setStepErrors(checkStep(this.step, this._form.values, this._getMovie()));
        this._advanced.hidden = this._advanced.querySelector(".field:not([hidden])") === null;
    }

    /**
     * the status of the step and a detail after it in the chip, for example the seconds of a run. A running step has the
     * red abort button in place of its run button, with a spinner and "Aborting..." once an abort waits (setAborting).
     */
    setStatus(status, detail = "") {
        this._status = status;
        this._detail = detail;
        this.element.dataset.status = status;
        this._chip.textContent = detail === "" ? status : `${status} · ${detail}`;
        if (status !== "running") {
            this._aborting = false;
        }
        this._runButton.classList.toggle("danger", status === "running");
        if (this._aborting) {
            this._runButton.replaceChildren(create("span", "spinner"), "Aborting...");
        } else if (status === "running") {
            this._runButton.textContent = "Abort";
        } else {
            this._runButton.textContent = status === "done" || status === "out of date" ? "Run again" : "Run";
        }
    }

    /** whether the run button is enabled; the abort button of a running step is, until an abort waits */
    setRunnable(runnable) {
        this._runButton.disabled = this._aborting || (!runnable && this._status !== "running");
    }

    /** the abort of the running step waits for the GPU work that it submitted: a spinner and "Aborting..." */
    setAborting() {
        this._aborting = true;
        this._runButton.disabled = true;
        this.setStatus(this._status, this._detail);
    }

    /** disables or enables the controls of the form and the reset */
    setDisabled(disabled) {
        this._form.setDisabled(disabled);
        this._resetButton.disabled = disabled;
    }

    /**
     * locks the field of key at value, its control disabled with note below it, or with value undefined unlocks it
     * (Form.setLock), then the checks of the step again
     */
    setLock(key, value, note = "") {
        this._form.setLock(key, value, note);
        this.refreshChecks();
    }

    /** a message below the form, in red for an error; an empty text hides it */
    setMessage(text = "", error = false) {
        this._message.textContent = text;
        this._message.hidden = text === "";
        this._message.classList.toggle("error", error);
    }

    /** the progress bar at value of max, moving without a value for a null value */
    showProgress(value, max) {
        this._progress.hidden = false;
        if (value === null) {
            this._progress.removeAttribute("value");
        } else {
            this._progress.max = max;
            this._progress.value = value;
        }
    }

    hideProgress() {
        this._progress.hidden = true;
    }

    /**
     * a switch of the view after the basic fields, with the id, the label and the help text: not a value of the step,
     * so it changes neither the status of the step nor the stored values. onChange(checked) runs at each change.
     * Returns its row and its input
     */
    addOption({ id, label, help, onChange }) {
        const input = create("input", "switch");
        input.type = "checkbox";
        input.id = id;
        input.addEventListener("change", () => onChange(input.checked));
        const labelSpan = create("span", "field-label", label);
        labelSpan.title = help;
        const row = create("label", "field option", labelSpan, create("span", "field-control", input));
        this._basic.append(row);
        return { row, input };
    }

    /** a button after the run button, with the id, the label and the click handler */
    addButton({ id, label, onClick }) {
        const button = create("button", "", label);
        button.id = id;
        button.addEventListener("click", onClick);
        this._actions.insertBefore(button, this._resetButton);
        return button;
    }

    /** removes the card from its container */
    remove() {
        this.element.remove();
    }

    /** the defaults of the step in the form; a value that the user must give, such as the frame rate, stays */
    _reset() {
        const required = getFields(this.step, this._pipeline)
            .filter((field) => field.defaultValue === null && field.optional === undefined)
            .map((field) => field.key);
        const values = getDefaults(this.step, this._pipeline);
        for (const key of required) {
            delete values[key];
        }
        this._form.setValues(values);
        this.refreshChecks();
        this._onChange(this._form.values, null);
    }
}
