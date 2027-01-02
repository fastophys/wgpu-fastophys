// The form of the fields of a step (see parameters.js): a control for each type of value, the checks of each value,
// and its error below it. A whole number and a number with an increment have a minus and a plus button, a fraction a
// slider and its number, a pair two numbers (rows and columns with a link that keeps them equal), a toggle a switch,
// and a choice a segmented control. An optional value has a switch that turns it off (null). The form keeps the text
// of each number as the user typed it: a wrong text keeps its error until the user changes it, and the value of its
// field is null. A value without a default, such as the frame rate, shows "required" in its empty input instead of an
// error. A locked field (setLock) shows its locked value with its control disabled and a note below it, and keeps the
// value of the user for the end of the lock.

/** the value of the text of a number of a field, or its error: { value, error } */
function parseNumber(text, element, field) {
    if (text.trim() === "") {
        return { value: null, error: "enter a number" };
    }
    const value = Number(text);
    if (!Number.isFinite(value)) {
        return { value: null, error: "enter a number" };
    }
    if (element === "integer" && !Number.isInteger(value)) {
        return { value: null, error: "enter a whole number" };
    }
    if (field.even && value % 2 !== 0) {
        return { value: null, error: "enter an even number" };
    }
    if (element === "fraction" && (value < 0 || value > 1)) {
        return { value: null, error: "from 0 to 1" };
    }
    if (field.min !== undefined && (field.minExclusive ? value <= field.min : value < field.min)) {
        return { value: null, error: field.minExclusive ? `above ${field.min}` : `at least ${field.min}` };
    }
    if (field.max !== undefined && value > field.max) {
        return { value: null, error: `at most ${field.max}` };
    }
    return { value, error: null };
}

/** an element of tag with the class name and the children */
function create(tag, className = "", ...children) {
    const element = document.createElement(tag);
    if (className !== "") {
        element.className = className;
    }
    element.append(...children);
    return element;
}

/** a number input of an element type, "integer", "fraction" or "number" */
function createNumberInput(element) {
    const input = create("input");
    input.type = "number";
    input.step = element === "integer" ? "1" : element === "fraction" ? "0.01" : "any";
    return input;
}

/** the text of a number in an input: fractions with at most 4 digits after the point */
function formatNumber(value) {
    return value === null || value === undefined ? "" : String(Math.round(value * 1e4) / 1e4);
}

/**
 * The form of the fields of a step: the basic fields in basic, the advanced ones in advanced, with the first values
 * by key. onChange(values, key) runs after each change of a value by the user.
 */
export class Form {
    constructor(fields, { basic, advanced }, values, onChange) {
        this._onChange = onChange;
        // by key: { field, row, error, note, value, fieldError, stepError, lock, setControls(value),
        // setDisabled(disabled) }, lock { userValue } while the field is locked, else null
        this._entries = new Map();
        // whether setDisabled disabled all controls
        this._disabled = false;
        for (const field of fields) {
            const entry = this._createEntry(field);
            (field.advanced ? advanced : basic).append(entry.row);
            this._entries.set(field.key, entry);
        }
        this.setValues(values);
    }

    /** the values by key, null for a value with an error, and for an optional value that is off */
    get values() {
        return Object.fromEntries([...this._entries].map(([key, entry]) => [key, entry.value]));
    }

    /** the values by key as the user set them: a locked field gives the value of the user, not its locked value */
    get userValues() {
        return Object.fromEntries(
            [...this._entries].map(([key, entry]) => [key, entry.lock === null ? entry.value : entry.lock.userValue])
        );
    }

    /** whether no shown field has an error of its own or of the checks of its step */
    get valid() {
        return [...this._entries.values()].every(
            (entry) => entry.row.hidden || (entry.fieldError === null && entry.stepError === undefined)
        );
    }

    /**
     * sets the controls to the values by key: a missing key keeps its value, and a locked field keeps its locked value
     * and takes the value as the value of the user
     */
    setValues(values) {
        for (const [key, entry] of this._entries) {
            if (!(key in values)) {
                continue;
            }
            if (entry.lock === null) {
                entry.setControls(values[key]);
            } else {
                entry.lock.userValue = values[key];
            }
        }
        this._update();
    }

    /** disables or enables all controls; the controls of locked fields stay disabled */
    setDisabled(disabled) {
        this._disabled = disabled;
        this._entries.forEach((entry) => entry.setDisabled(disabled || entry.lock !== null));
    }

    /**
     * locks the field of key at value, its control disabled and note below it, or with value undefined unlocks it: the
     * field then shows the value of the user again, its value before the lock or the last value of setValues
     */
    setLock(key, value, note = "") {
        const entry = this._entries.get(key);
        if (value !== undefined) {
            entry.lock ??= { userValue: entry.value };
            entry.setControls(value);
        } else if (entry.lock !== null) {
            entry.setControls(entry.lock.userValue);
            entry.lock = null;
        }
        entry.note.textContent = entry.lock === null ? "" : note;
        entry.note.hidden = entry.note.textContent === "";
        entry.setDisabled(this._disabled || entry.lock !== null);
        this._update();
    }

    /** the errors of the checks of the step (checkStep), shown under their fields */
    setStepErrors(errors) {
        this._entries.forEach((entry, key) => {
            entry.stepError = errors[key];
            this._showError(entry);
        });
    }

    /** the visibility of the fields by their when, and the error of each */
    _update() {
        const values = this.values;
        for (const entry of this._entries.values()) {
            entry.row.hidden = entry.field.when !== undefined && !entry.field.when(values);
            this._showError(entry);
        }
    }

    _showError(entry) {
        const message = entry.quiet ? "" : (entry.fieldError ?? entry.stepError ?? "");
        entry.error.textContent = message;
        entry.error.hidden = message === "";
        entry.row.classList.toggle("invalid", message !== "");
    }

    /** a change by the user of the value of the field of entry */
    _changed(entry) {
        this._update();
        this._onChange(this.values, entry.field.key);
    }

    /** the row of a field: its label, its control, its error and the note of its lock */
    _createEntry(field) {
        const label = create("span", "field-label", field.label);
        label.title = field.help ?? "";
        const control = create("span", "field-control");
        const error = create("span", "field-error");
        const note = create("span", "field-note");
        note.hidden = true;
        const row = create("div", "field", label, control, error, note);
        row.dataset.key = field.key;
        // quiet: a value that the user must give, with an empty input, whose error is not shown
        const entry = {
            field,
            row,
            error,
            note,
            value: null,
            fieldError: null,
            stepError: undefined,
            quiet: false,
            lock: null,
        };
        const builders = {
            integer: () => this._buildNumber(entry, control, "integer"),
            number: () => this._buildNumber(entry, control, "number"),
            fraction: () => this._buildFraction(entry, control),
            pair: () => this._buildPair(entry, control),
            toggle: () => this._buildToggle(entry, control),
            choice: () => this._buildChoice(entry, control),
        };
        builders[field.type]();
        if (field.unit !== undefined) {
            control.append(create("span", "unit", field.unit));
        }
        if (field.optional !== undefined) {
            this._wrapOptional(entry, control);
        }
        return entry;
    }

    /** a number, with a minus and a plus button for a whole number and for a number with an increment */
    _buildNumber(entry, control, element) {
        const { field } = entry;
        const input = createNumberInput(element);
        if (field.id !== undefined) {
            input.id = field.id;
        }
        // a value that the user must give shows its placeholder, not its error, while its input is empty
        if (field.defaultValue === null) {
            input.placeholder = "required";
        }
        const parse = () => {
            ({ value: entry.value, error: entry.fieldError } = parseNumber(input.value, element, field));
            entry.quiet = field.defaultValue === null && input.value.trim() === "";
        };
        input.addEventListener("input", () => {
            parse();
            this._changed(entry);
        });
        const buttons = [];
        const increment = element === "integer" ? 1 : field.increment;
        if (increment !== undefined) {
            // one increment more or less, within the limits; a value above an exclusive min stays above it
            const step = (delta) => {
                const current = Number(input.value);
                const valid = element === "integer" ? Number.isInteger(current) : Number.isFinite(current);
                let next = valid ? current + delta * increment : (field.defaultValue ?? field.min ?? 0);
                next = Math.min(next, field.max ?? Infinity);
                if (field.min !== undefined) {
                    next = field.minExclusive && next <= field.min ? current : Math.max(next, field.min);
                }
                input.value = String(next);
                parse();
                this._changed(entry);
            };
            for (const [text, delta] of [
                ["−", -1],
                ["+", 1],
            ]) {
                const button = create("button", "", text);
                button.type = "button";
                button.tabIndex = -1;
                button.addEventListener("click", () => step(delta));
                buttons.push(button);
            }
            control.append(create("span", "stepper", buttons[0], input, buttons[1]));
        } else {
            control.append(input);
        }
        entry.setControls = (value) => {
            input.value = formatNumber(value);
            parse();
        };
        entry.setDisabled = (disabled) => {
            input.disabled = disabled;
            buttons.forEach((button) => (button.disabled = disabled));
        };
    }

    /** a fraction: a slider and its number */
    _buildFraction(entry, control) {
        const { field } = entry;
        const slider = create("input");
        Object.assign(slider, { type: "range", min: "0", max: "1", step: "0.01" });
        const input = createNumberInput("fraction");
        if (field.id !== undefined) {
            input.id = field.id;
        }
        const parse = () => {
            ({ value: entry.value, error: entry.fieldError } = parseNumber(input.value, "fraction", field));
            if (entry.value !== null) {
                slider.value = String(entry.value);
            }
        };
        slider.addEventListener("input", () => {
            input.value = slider.value;
            parse();
            this._changed(entry);
        });
        input.addEventListener("input", () => {
            parse();
            this._changed(entry);
        });
        control.append(create("span", "fraction", slider, input));
        entry.setControls = (value) => {
            input.value = formatNumber(value);
            parse();
        };
        entry.setDisabled = (disabled) => {
            slider.disabled = disabled;
            input.disabled = disabled;
        };
    }

    /** two numbers, with a link that keeps whole numbers equal */
    _buildPair(entry, control) {
        const { field } = entry;
        const inputs = [createNumberInput(field.element), createNumberInput(field.element)];
        field.pairLabels?.forEach((text, i) => (inputs[i].title = text));
        const linkable = field.element === "integer";
        const link = create("button", "link", "=");
        link.type = "button";
        link.title = "keep both values equal";
        let linked = false;
        const parse = () => {
            const parsed = inputs.map((input) => parseNumber(input.value, field.element, field));
            const failed = parsed.find(({ error }) => error !== null);
            entry.fieldError = failed?.error ?? null;
            entry.value = failed === undefined ? parsed.map(({ value }) => value) : null;
            link.setAttribute("aria-pressed", String(linked));
        };
        inputs.forEach((input, i) => {
            input.addEventListener("input", () => {
                if (linked) {
                    inputs[1 - i].value = input.value;
                }
                parse();
                this._changed(entry);
            });
        });
        link.addEventListener("click", () => {
            linked = !linked;
            if (linked) {
                inputs[1].value = inputs[0].value;
            }
            parse();
            this._changed(entry);
        });
        // rows × columns; the first and the last value of a schedule side by side, their names in their tooltips
        if (linkable) {
            control.append(inputs[0], create("span", "pair-times", "×"), inputs[1], link);
        } else {
            control.append(inputs[0], inputs[1]);
        }
        entry.setControls = (value) => {
            inputs.forEach((input, i) => (input.value = formatNumber(value?.[i])));
            linked = linkable && value !== null && value !== undefined && value[0] === value[1];
            parse();
        };
        entry.setDisabled = (disabled) => {
            inputs.forEach((input) => (input.disabled = disabled));
            link.disabled = disabled;
        };
    }

    /** a switch */
    _buildToggle(entry, control) {
        const toggle = create("input", "switch");
        toggle.type = "checkbox";
        if (entry.field.id !== undefined) {
            toggle.id = entry.field.id;
        }
        toggle.addEventListener("change", () => {
            entry.value = toggle.checked;
            this._changed(entry);
        });
        control.append(toggle);
        entry.setControls = (value) => {
            toggle.checked = Boolean(value);
            entry.value = toggle.checked;
        };
        entry.setDisabled = (disabled) => (toggle.disabled = disabled);
    }

    /** a segmented control, one button for each choice */
    _buildChoice(entry, control) {
        const { field } = entry;
        const group = create("span", "segmented");
        if (field.id !== undefined) {
            group.id = field.id;
        }
        const buttons = field.choices.map((choice) => {
            const button = create("button", "", String(choice));
            button.type = "button";
            button.dataset.value = String(choice);
            button.addEventListener("click", () => {
                entry.setControls(choice);
                this._changed(entry);
            });
            return button;
        });
        group.append(...buttons);
        control.append(group);
        entry.setControls = (value) => {
            entry.value = field.choices.includes(value) ? value : field.defaultValue;
            for (const button of buttons) {
                button.setAttribute("aria-pressed", String(button.dataset.value === String(entry.value)));
            }
        };
        entry.setDisabled = (disabled) => buttons.forEach((button) => (button.disabled = disabled));
    }

    /**
     * a switch before the control of an optional value: off, the value is null, and the control shows the last value,
     * disabled
     */
    _wrapOptional(entry, control) {
        const toggle = create("input", "switch");
        toggle.type = "checkbox";
        toggle.title = entry.field.optional;
        control.prepend(toggle);
        const { setControls, setDisabled } = entry;
        // the value before the switch turned off, which it shows again when it turns on
        let lastValue = entry.field.defaultValue;
        let disabled = false;
        const apply = () => {
            setDisabled(disabled || !toggle.checked);
            if (!toggle.checked) {
                entry.value = null;
                entry.fieldError = null;
            }
        };
        toggle.addEventListener("change", () => {
            if (toggle.checked) {
                setControls(lastValue);
            } else if (entry.value !== null) {
                lastValue = entry.value;
            }
            apply();
            this._changed(entry);
        });
        entry.setControls = (value) => {
            toggle.checked = value !== null;
            if (value !== null) {
                lastValue = value;
            }
            setControls(lastValue);
            apply();
        };
        entry.setDisabled = (value) => {
            disabled = value;
            toggle.disabled = value;
            apply();
        };
    }
}
