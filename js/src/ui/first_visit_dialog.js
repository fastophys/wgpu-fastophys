// The dialog of a visit with GPUs without stored kernel parameters, before their tuning (prepareTuning in main.js): it
// warns that the app can crash the browser, explains the tuning, asks the user to close the programs that use the GPU,
// recommends Firefox in other browsers except on a Mac, and asks for the default GPU, the entry that the device menu
// shows at each visit. A modal dialog that only its begin button closes.

/** an element of tag with the class name and the children */
function create(tag, className = "", ...children) {
    const element = document.createElement(tag);
    if (className !== "") {
        element.className = className;
    }
    element.append(...children);
    return element;
}

// the GPU that a power preference of the device menu usually gives
const HINTS = { "low-power": "usually the integrated GPU", "high-performance": "often the dedicated GPU" };

export class FirstVisitDialog {
    /** the dialog element, which the class fills */
    constructor(dialog) {
        this._dialog = dialog;
        dialog.addEventListener("cancel", (event) => event.preventDefault());
    }

    /**
     * The default GPU that the user chooses: the promise of the power preference of one entry of adapters, the entries
     * of the device menu ({ powerPreference, label } each), at the click on the begin button; current: the power
     * preference chosen at the start. The entries are the names of the GPUs where the browser gives them, else their
     * power preferences, as Firefox gives them, with the GPU that a preference usually gives.
     */
    chooseDefault(adapters, current) {
        let chosen = current;
        const choices = adapters.map(({ powerPreference, label }) => {
            const hint = adapters.length === 1 ? "the only GPU that this browser gives" : HINTS[powerPreference];
            const title = create("span", "choice-title", label);
            const button = create("button", "choice", title, create("span", "choice-text", hint));
            button.type = "button";
            button.dataset.power = powerPreference;
            return button;
        });
        const showChoice = () => {
            for (const button of choices) {
                button.setAttribute("aria-pressed", String(button.dataset.power === chosen));
            }
        };
        for (const button of choices) {
            button.addEventListener("click", () => {
                chosen = button.dataset.power;
                showChoice();
            });
        }
        showChoice();
        // not on a Mac, where only Safari runs the web app (the Safari notice of index.html)
        const userAgent = navigator.userAgent;
        const recommendFirefox = !userAgent.includes("Firefox") && !userAgent.includes("Macintosh");
        const beginButton = create("button", "primary", "Begin");
        beginButton.type = "button";
        beginButton.id = "begin-tuning";
        const body = create(
            "div",
            "dialog-body",
            create(
                "p",
                "dialog-warning",
                "Note: This app is unpolished and might crash your browser. If you have important unsaved work open " +
                    "in other browser windows/tabs you might lose it."
            ),
            create(
                "p",
                "",
                "GPU kernel parameters must be tuned the first time you use this web app. This determines the " +
                    "optimal performance parameters for your specific hardware. This takes about 30 seconds per GPU."
            ),
            create(
                "p",
                "",
                "Please close any programs or browser tabs that are currently using the GPU before you begin tuning."
            ),
            create("div", "field-label", "default GPU"),
            create("div", "choices", ...choices),
            create(
                "div",
                "dialog-note",
                "The device menu shows the default GPU at each visit. A change in the device menu sets a new default."
            ),
            ...(recommendFirefox
                ? [create("p", "", "We recommend Firefox: it reads movie files about 2.5 times faster than Chrome.")]
                : [])
        );
        const title = create("div", "dialog-title", "Tune the GPU kernels");
        this._dialog.replaceChildren(title, body, create("div", "dialog-footer", beginButton));
        this._dialog.showModal();
        return new Promise((resolve) => {
            beginButton.addEventListener("click", () => {
                this._dialog.close();
                resolve(chosen);
            });
        });
    }
}
