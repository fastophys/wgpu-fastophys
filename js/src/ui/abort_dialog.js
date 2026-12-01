// The confirmation of the abort of a run (runStep in main.js): a modal dialog with the name of the running step, the
// abort button and the default button that keeps the run going. Escape keeps it going too. The page closes the dialog
// when the run ends before an answer.

/** an element of tag with the class name and the children */
function create(tag, className = "", ...children) {
    const element = document.createElement(tag);
    if (className !== "") {
        element.className = className;
    }
    element.append(...children);
    return element;
}

export class AbortDialog {
    /** the dialog element, which the class fills */
    constructor(dialog) {
        this._dialog = dialog;
        // the answer of the open dialog, or null
        this._resolve = null;
        dialog.addEventListener("cancel", (event) => {
            event.preventDefault();
            this.close();
        });
    }

    /** whether the user confirms the abort of the run of the step with that name: the promise of true or false */
    confirm(name) {
        this.close();
        const keepButton = create("button", "", "Keep running");
        keepButton.type = "button";
        keepButton.id = "keep-running";
        const abortButton = create("button", "danger", "Abort");
        abortButton.type = "button";
        abortButton.id = "confirm-abort";
        this._dialog.replaceChildren(
            create("div", "dialog-title", `Abort the ${name}?`),
            create("div", "dialog-body", create("p", "", "This run stops and its results are lost.")),
            create("div", "dialog-footer", keepButton, abortButton)
        );
        this._dialog.showModal();
        keepButton.focus();
        return new Promise((resolve) => {
            this._resolve = resolve;
            keepButton.addEventListener("click", () => this.close());
            abortButton.addEventListener("click", () => this.close(true));
        });
    }

    /** closes the dialog if it is open, with the answer abort (true) or keep running (false) */
    close(abort = false) {
        if (this._dialog.open) {
            this._dialog.close();
        }
        this._resolve?.(abort);
        this._resolve = null;
    }
}
