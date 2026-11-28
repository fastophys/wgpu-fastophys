// The colormap menu of the colorbars: a right click on a colorbar opens it at the pointer, with a gradient and the name
// of each colormap of colormaps.js, the colormap of the image checked. A choice, Escape or a click elsewhere closes it.

import { COLORMAPS, COLORMAP_NAMES } from "./colormaps.js";

/** the CSS gradient of the RGBA bytes [256, 4] of a colormap, with 9 stops */
function getGradient(colors) {
    const stops = Array.from({ length: 9 }, (_, i) => {
        const index = 4 * Math.round((i * 255) / 8);
        return `rgb(${colors[index]}, ${colors[index + 1]}, ${colors[index + 2]}) ${(i * 100) / 8}%`;
    });
    return `linear-gradient(to right, ${stops.join(", ")})`;
}

export class ColormapMenu {
    /** the menu, hidden, at the end of the body */
    constructor() {
        this.element = document.createElement("div");
        this.element.className = "colormap-menu";
        this.element.setAttribute("role", "menu");
        this.element.hidden = true;
        document.body.append(this.element);
        document.addEventListener("pointerdown", (event) => {
            if (!this.element.contains(event.target)) {
                this.close();
            }
        });
        document.addEventListener("keydown", (event) => {
            if (event.key === "Escape") {
                this.close();
            }
        });
    }

    /** the menu at the client position (x, y), current checked; onChoose(name) gets the colormap of the user's choice */
    open(x, y, current, onChoose) {
        const items = COLORMAP_NAMES.map((name) => {
            const strip = document.createElement("span");
            strip.className = "colormap-strip";
            strip.style.background = getGradient(COLORMAPS[name]);
            const item = document.createElement("button");
            item.type = "button";
            item.className = "colormap-item";
            item.dataset.colormap = name;
            item.setAttribute("role", "menuitemradio");
            item.setAttribute("aria-checked", String(name === current));
            item.append(strip, name);
            item.addEventListener("click", () => {
                this.close();
                onChoose(name);
            });
            return item;
        });
        this.element.replaceChildren(...items);
        this.element.hidden = false;
        // inside the window
        const { width, height } = this.element.getBoundingClientRect();
        this.element.style.left = `${Math.max(0, Math.min(x, window.innerWidth - width - 4))}px`;
        this.element.style.top = `${Math.max(0, Math.min(y, window.innerHeight - height - 4))}px`;
    }

    close() {
        this.element.hidden = true;
    }
}
