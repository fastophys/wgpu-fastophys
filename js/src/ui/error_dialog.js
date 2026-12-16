// The errors of the page in a modal dialog, so that the user sees them without the console of the browser: for each
// error, what failed, and the error with its stack trace and those of the errors that caused it, with a button that
// copies them all. An error while the dialog is open adds a section below the others, and the same error again counts
// its repeats. After MAX_SECTIONS sections, the dialog only counts the other errors.

// the sections of the dialog at most
const MAX_SECTIONS = 20;
// the time in ms that the copy button shows the result of a copy
const COPY_LABEL_MS = 2000;

/** an element of tag with the class name and the children */
function create(tag, className = "", ...children) {
    const element = document.createElement(tag);
    if (className !== "") {
        element.className = className;
    }
    element.append(...children);
    return element;
}

/**
 * the text of an error: its name, its message and its stack trace, then those of the errors of its cause, each after
 * "Caused by: ". An error without a stack, such as a GPUError, gives its name and its message, and a value that is not
 * an error its text
 */
export function getErrorText(error) {
    const parts = [];
    const seen = new Set();
    for (let current = error; current != null && !seen.has(current); current = current.cause) {
        seen.add(current);
        if (typeof current !== "object" || !("message" in current)) {
            parts.push(String(current));
            break;
        }
        const header = `${current.name ?? current.constructor?.name ?? "Error"}: ${current.message}`;
        const stack = typeof current.stack === "string" ? current.stack.trimEnd() : "";
        // the stacks of Chrome start with the name and the message, those of Firefox with the first frame
        parts.push(stack.startsWith(header) ? stack : [header, stack].filter((part) => part !== "").join("\n"));
    }
    return parts.join("\nCaused by: ");
}

export class ErrorDialog {
    /** the dialog element, which the class fills */
    constructor(dialog) {
        this._dialog = dialog;
        // the errors of the open dialog, { title, note, text, count, countLabel } each, and the errors after the
        // MAX_SECTIONS sections
        this._errors = [];
        this._omitted = 0;
        this._labelTimer = null;
        this._title = create("div", "dialog-title");
        this._list = create("div", "error-list");
        this._omittedLabel = create("p", "error-omitted");
        this._omittedLabel.hidden = true;
        this._copyButton = create("button", "", "Copy");
        this._copyButton.type = "button";
        this._copyButton.id = "copy-error";
        this._closeButton = create("button", "primary", "Close");
        this._closeButton.type = "button";
        this._closeButton.id = "close-error";
        dialog.replaceChildren(
            this._title,
            create("div", "dialog-body", this._list, this._omittedLabel),
            create("div", "dialog-footer", this._copyButton, this._closeButton)
        );
        this._copyButton.addEventListener("click", () => this._copy());
        this._closeButton.addEventListener("click", () => {
            dialog.close();
            this._clear();
        });
        // Escape closes the dialog
        dialog.addEventListener("cancel", () => this._clear());
    }

    /**
     * the errors of the dialog removed when the user closes it, so that an error after it starts a new list, with the
     * copy button not yet used. Not at each close: show closes the dialog to open it again on top
     */
    _clear() {
        this._errors = [];
        this._omitted = 0;
        this._list.replaceChildren();
        this._omittedLabel.hidden = true;
        clearTimeout(this._labelTimer);
        this._copyButton.textContent = "Copy";
    }

    /**
     * shows error under title, the name of what failed, with note below the title if it is not empty: in a new
     * section, or as a repeat of the last section if it shows the same error. An error of an empty text, such as "" for
     * a movie that is too small, has no box of its text, only the note
     */
    show(title, error, note = "") {
        const text = getErrorText(error);
        const last = this._errors.at(-1);
        if (last !== undefined && last.title === title && last.text === text && last.note === note) {
            last.count += 1;
            last.countLabel.textContent = `${last.count} times`;
        } else if (this._errors.length < MAX_SECTIONS) {
            const countLabel = create("span", "error-count");
            const heading = create("div", "error-heading", create("span", "", title), countLabel);
            const notes = note === "" ? [] : [create("p", "error-note", note)];
            const traces = text === "" ? [] : [create("pre", "error-trace", text)];
            this._list.append(create("section", "error-section", heading, ...notes, ...traces));
            this._errors.push({ title, note, text, count: 1, countLabel });
        } else {
            this._omitted += 1;
            this._omittedLabel.textContent = this._getOmittedText();
            this._omittedLabel.hidden = false;
        }
        const n = this._errors.length;
        this._title.textContent = n === 1 ? "An error occurred" : `${n} errors occurred`;
        // a modal dialog that opened after this one, such as the start dialog after a drop, has the focus and hides it:
        // a dialog shown again goes on top
        if (this._dialog.open && !this._dialog.contains(document.activeElement)) {
            this._dialog.close();
        }
        if (!this._dialog.open) {
            this._dialog.showModal();
            this._closeButton.focus();
        }
    }

    /** the text of the errors of the dialog: for each, what failed, its note and the error */
    getText() {
        const sections = this._errors.map(({ title, note, text, count }) =>
            [count > 1 ? `${title} (${count} times)` : title, note, text].filter((part) => part !== "").join("\n")
        );
        if (this._omitted > 0) {
            sections.push(this._getOmittedText());
        }
        return sections.join("\n\n");
    }

    /** the line of the errors after the MAX_SECTIONS sections */
    _getOmittedText() {
        const errors = this._omitted === 1 ? "1 more error is" : `${this._omitted} more errors are`;
        return `${errors} in the console of the browser.`;
    }

    /** copies the text of the errors; if the browser refuses, selects it, so that the user can copy it */
    async _copy() {
        clearTimeout(this._labelTimer);
        try {
            await navigator.clipboard.writeText(this.getText());
            this._copyButton.textContent = "Copied";
        } catch {
            const range = document.createRange();
            range.selectNodeContents(this._list);
            getSelection().removeAllRanges();
            getSelection().addRange(range);
            this._copyButton.textContent = "Copy failed: the text is selected";
        }
        this._labelTimer = setTimeout(() => {
            this._copyButton.textContent = "Copy";
        }, COPY_LABEL_MS);
    }
}
