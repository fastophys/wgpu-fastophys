// The UI of the browser version on a movie, in a headed Firefox with WebGPU: the first-visit dialog and the tuning of
// the kernels, the About dialog and the start, Previous and end of the tutorial, the error dialog of an uncaught
// exception with its copy button, the drop of the movie and the start
// dialog, the playback, the cards of the steps and the checks of their
// values, the abort of a pass and of a compression of a raw movie (two-photon pipeline), the GPU memory limit, the
// out-of-core compression of a movie that the GPU memory does not hold, without the switch,
// with its file of V in the browser storage, the
// compression and its steps, the region of the compression with its traces, an initialization without signals, the
// initialization and the pass with their progress bars, the correlation window frames of the initialization, the
// switch of the max projection of the residual, the export
// of the HDF5 file of the results of the pass, a new initialization, the movie options and the crosshair of
// the demixing, the colorbars, the choice of signals and their plots, pan and zoom, a new run of the pass, the
// deconvolution with the fit and the spikes of a chosen signal, the export of its results, a new run of it with a given
// decay time and one with AR(2), a drop of the movie again, which clears the page, and the events of the usage counts
// of the page. For a raw
// movie also the spatial crop and the temporal subset of the buttons of the card of the motion correction, then the
// whole movie again, and its motion correction: its run, the motion corrected image, the mean and max switches of the
// projections of the raw and the motion corrected movie, the shifts, the export of the HDF5 file and its drop in a new
// Firefox, a
// run with the metrics switch, with the summary of the metrics, their subplots and their group in the exported file;
// the compression without a run of the motion
// correction in another new Firefox, and the compression of the raw movie as it is, a start with the compression, in a
// third one. Then, in a new Firefox, the out-of-core compression with V in its file: its compressed frames, the traces
// of a pixel, and the steps after it out of core with the export of their results; then a compression in the GPU
// memory whose later steps do not fit there, with its V written into a file. The one-photon pipeline also
// runs its filters, with their tab, and its filtered demixing before the demixing. Usage, from the root of the
// repository:
//
//     MOVIE=movie.tif [DATASET=/mov] [FRAME_RATE=20] [PIPELINE=two-photon] [POWER=low-power] \
//         [MOTION_CORRECTION=rigid] [BINDING_GIB=1] [WORKGROUP_KIB=32] [URL=url] [SMALL_MOVIE=small.tif] \
//         node js/tests/ui_test.mjs
//
// PIPELINE is the pipeline of the start dialog, "two-photon" (the default) or "one-photon".
//
// SMALL_MOVIE, dropped at the end, checks the size check of the start dialog: a raw movie too small for the one-photon
// pipeline from the motion correction (below 101 x 101 pixels), but not for the two-photon pipeline (at least 40 x 40
// pixels and 10 frames), such as data/small_movie.tif.
//
// MOVIE is a movie or a raw movie as ../CLAUDE.md describes them: a TIFF or HDF5 file, or a zarr folder. DATASET is the
// path of the array in an HDF5 file or a zarr folder with several arrays. FRAME_RATE, typed into the start dialog, is
// needed if the file gives none. POWER chooses the entry of the device menu by its value, "high-performance" or
// "low-power", the first entry by default. With one adapter, the menu has only the entry "high-performance".
// MOTION_CORRECTION chooses the kind of the motion correction of a raw movie in its card, "rigid" (the default) or
// "piecewise rigid". BINDING_GIB limits the storage bindings, 1 by default, and WORKGROUP_KIB the workgroup memory, not
// by default, see helpers.mjs. The storage buffers of a kernel are always limited to 16, as Chrome gives them. Without
// URL, the test serves the repository with Python's http.server. With URL, it opens the page there, for example on a
// site of build_site.py. On Linux without a display, run it with xvfb-run.

import { mkdtempSync, readFileSync, rmSync, statSync } from "node:fs";
import { tmpdir } from "node:os";
import { basename, join } from "node:path";
import {
    createChecks,
    dropFile,
    getStatus,
    launchFirefox,
    newPage,
    REPOSITORY,
    serve,
    waitForStatus,
} from "./helpers.mjs";

const {
    MOVIE,
    DATASET,
    FRAME_RATE,
    PIPELINE = "two-photon",
    POWER,
    MOTION_CORRECTION = "rigid",
    BINDING_GIB = "1",
    WORKGROUP_KIB = "0",
    URL: PAGE_URL,
    SMALL_MOVIE,
} = process.env;
if (MOVIE === undefined) {
    console.error("set MOVIE to the path of a movie: a TIFF or HDF5 file, or a zarr folder");
    process.exit(2);
}
// the one-photon pipeline: its filters and its filtered demixing, and their 4 images of the filtered compressions
const onePhoton = PIPELINE === "one-photon";
// the longest times of the steps, in ms
const TUNING_TIMEOUT = 5 * 60 * 1000;
const OPEN_TIMEOUT = 10 * 60 * 1000;
const MOTION_CORRECTION_TIMEOUT = 60 * 60 * 1000;
const COMPRESSION_TIMEOUT = 60 * 60 * 1000;
const DEMIXING_TIMEOUT = 60 * 60 * 1000;
// the layout of colorbar.js in CSS pixels: padding, line height, handle overhang, bar width
const [PADDING, LINE_HEIGHT, HANDLE_OVERHANG, BAR_WIDTH] = [8, 17, 3, 16];
// the first 8 bytes of an HDF5 file
const HDF5_SIGNATURE = Buffer.from([0x89, 0x48, 0x44, 0x46, 0x0d, 0x0a, 0x1a, 0x0a]);

const { check, report } = createChecks();
const server = PAGE_URL === undefined ? await serve(REPOSITORY) : null;
let browser = await launchFirefox();
const errors = [];
let page = await newPage(browser, {
    bindingGib: Number(BINDING_GIB),
    workgroupKib: Number(WORKGROUP_KIB),
    errors,
});
await page.goto(PAGE_URL ?? `${server.url}js/`);
// the footer: the copyright with the current year, the license and the link to the source code, both in a new tab
const footer = await page.evaluate(() => {
    const element = document.querySelector("footer");
    return {
        text: element.textContent.replace(/\s+/g, " ").trim(),
        links: [...element.querySelectorAll("a")].map((a) => `${a.textContent} ${a.getAttribute("href")} ${a.target}`),
    };
});
const expectedFooter =
    `© ${new Date().getFullYear()} Kushal Kolar, Amol Pasarkar · Free for noncommercial use, including academic ` +
    "research · License · Source code";
check(
    "the footer has the copyright of the current year, and links to the license and the source code",
    footer.text === expectedFooter &&
        footer.links.join() ===
            "License ../LICENSE.txt _blank,Source code https://github.com/fastophys/wgpu-fastophys _blank",
    `${footer.text}; ${footer.links.join(", ")}`
);
await page.waitForFunction(() => document.getElementById("power").options.length > 0, null, { timeout: 10000 });
check("the WebGPU notice is closed", await page.evaluate(() => !document.getElementById("no-webgpu").open));
const devices = await page.evaluate(() => [...document.getElementById("power").options].map(({ text }) => text));
check("the device menu lists each adapter once", new Set(devices).size === devices.length, devices.join(", "));

// the first visit: the dialog before the tuning, with the time of the tuning and the adapters to choose the default
// from; then the overlay of the tuning, a stored config per adapter, the panel, and no dialog and no tuning after a
// reload, which shows the default adapter in the device menu
const dialogShown = await page
    .waitForSelector("#first-visit[open]", { timeout: 10000 })
    .then(() => true)
    .catch(() => false);
const firstVisit = await page.evaluate(() => ({
    text: document.getElementById("first-visit").textContent,
    warning: document.querySelector("#first-visit .dialog-warning")?.textContent ?? "",
    choices: [...document.querySelectorAll("#first-visit .choice")].map((choice) => choice.dataset.power),
    tuning: !document.getElementById("tuning-overlay").hidden,
}));
check(
    "the first visit asks for the default adapter before the tuning, and gives the time of the tuning",
    dialogShown &&
        !firstVisit.tuning &&
        firstVisit.text.includes("This takes about 30 seconds per GPU.") &&
        firstVisit.choices.length === devices.length,
    firstVisit.choices.join(", ")
);
check(
    "the first visit warns in a box that the app can crash the browser",
    firstVisit.warning.startsWith("Note: This app is unpolished and might crash your browser."),
    firstVisit.warning
);
// the adapter of POWER, else the last entry, so that the menu after the reload shows a choice
const defaultAdapter = firstVisit.choices.includes(POWER) ? POWER : firstVisit.choices.at(-1);
await page.click(`#first-visit .choice[data-power="${defaultAdapter}"]`);
let tuningStart = Date.now();
await page.click("#begin-tuning");
const overlayShown = await page
    .waitForSelector("#tuning-overlay:not([hidden])", { timeout: 10000 })
    .then(() => true)
    .catch(() => false);
check("the overlay shows while the page tunes the kernels", overlayShown);
await page.waitForSelector("#tuning:not([disabled])", { timeout: TUNING_TIMEOUT });
const tuningSeconds = (Date.now() - tuningStart) / 1000;
check("the overlay disappears at the end of the tuning", await page.isHidden("#tuning-overlay"));
const nStored = await page.evaluate(
    () => Object.keys(localStorage).filter((key) => key.startsWith("kernel-config ")).length
);
check("the page stores a kernel config for each adapter", nStored === devices.length, `${tuningSeconds.toFixed(1)} s`);
await page.click("#tuning");
const panel = await page.evaluate(() => {
    const dialog = document.getElementById("tuning-panel");
    const nTables = [...dialog.querySelectorAll("section")].map((section) => section.querySelectorAll("table").length);
    return { open: dialog.open, nSections: nTables.length, nTables };
});
check(
    "the tuning panel shows the config of each adapter",
    panel.open && panel.nSections === devices.length && panel.nTables.every((n) => n === 2),
    `${panel.nSections} sections, tables ${panel.nTables.join(", ")}`
);
await page.click("#tuning-panel button:not(#tune-again)");
tuningStart = Date.now();
await page.reload();
await page.waitForSelector("#tuning:not([disabled])", { timeout: TUNING_TIMEOUT });
const reloadSeconds = (Date.now() - tuningStart) / 1000;
const reloaded = await page.evaluate(() => ({
    dialog: document.getElementById("first-visit").open,
    menu: document.getElementById("power").value,
}));
check(
    "a reload does not ask or tune again, and the device menu shows the default adapter",
    reloadSeconds < 5 &&
        (await page.isHidden("#tuning-overlay")) &&
        !reloaded.dialog &&
        reloaded.menu === defaultAdapter,
    `${reloadSeconds.toFixed(1)} s, ${reloaded.menu}`
);

// the About and Tutorial buttons side by side above the cards: About opens its dialog with the links to the source
// code, the PyTorch implementation, the issues and the email, and "Close" closes it; Tutorial shows the first step
// without Previous, then the download of the example movie after Next with Previous, the first step again after
// Previous, and "End tutorial" removes it
const helpButtons = await page.evaluate(() => {
    const [about, tutorial] = ["about-button", "tutorial-button"].map((id) =>
        document.getElementById(id).getBoundingClientRect()
    );
    return (
        Math.abs(about.top - tutorial.top) < 1 &&
        about.right < tutorial.left &&
        about.bottom < document.querySelector(".step").getBoundingClientRect().top
    );
});
await page.click("#about-button");
const aboutLinks = await page.evaluate(() =>
    [...document.querySelectorAll("#about[open] a")].map((link) => link.getAttribute("href"))
);
await page.click("#about .dialog-footer button");
const aboutClosed = await page.evaluate(() => !document.getElementById("about").open);
check(
    "the About button opens the About dialog with its links, and Close closes it",
    helpButtons &&
        aboutLinks.join() ===
            "https://github.com/fastophys/wgpu-fastophys,https://github.com/fastophys/fastophys," +
                "https://github.com/fastophys/wgpu-fastophys/issues,mailto:kck9126@nyu.edu" &&
        aboutClosed,
    aboutLinks.join(", ")
);
// the counter of the step that shows, with ", Previous" if its Previous button shows
const getTutorialStep = () =>
    page.evaluate(() => {
        const counter = document.querySelector("#tutorial .tutorial-counter")?.textContent ?? "";
        return document.getElementById("tutorial-previous")?.hidden === false ? `${counter}, Previous` : counter;
    });
await page.click("#tutorial-button");
const firstStep = await getTutorialStep();
await page.click("#tutorial-next");
const secondStep = await getTutorialStep();
const download = await page.evaluate(
    () => document.querySelector("#tutorial .tutorial-text a")?.getAttribute("href") ?? ""
);
await page.click("#tutorial-previous");
const previousStep = await getTutorialStep();
await page.click("#tutorial-end");
const tutorialEnded = await page.evaluate(() => document.getElementById("tutorial") === null);
check(
    "the Tutorial button starts the tutorial, Next shows the download of the example movie, Previous the first step " +
        "again, and End removes it",
    /^1 of \d+$/.test(firstStep) &&
        /^2 of \d+, Previous$/.test(secondStep) &&
        download === "https://users.flatironinstitute.org/~kkolar/yu_xin_2p.tif" &&
        previousStep === firstStep &&
        tutorialEnded,
    `${firstStep}; ${secondStep}; ${download}; ${previousStep}`
);

// the error dialog: an exception that no code of the page catches shows its stack trace, the copy button copies it, and
// "Close" closes the dialog. This exception is not an error of the page
const testError = "the exception of ui_test.mjs";
await page.evaluate((message) => {
    setTimeout(() => {
        throw new Error(message);
    });
}, testError);
await page.waitForSelector("#error-dialog[open]", { timeout: 10000 });
const errorTrace = await page.textContent("#error-dialog .error-trace");
check(
    "an exception that the page does not catch shows its stack trace in the error dialog",
    errorTrace.startsWith(`Error: ${testError}\n`) && errorTrace.trim().split("\n").length > 1,
    errorTrace.split("\n").slice(0, 2).join(" | ")
);
await page.click("#copy-error");
await page.waitForFunction(() => document.getElementById("copy-error").textContent !== "Copy");
const copyLabel = await page.textContent("#copy-error");
check("the copy button of the error dialog copies the error", copyLabel === "Copied", copyLabel);
await page.click("#close-error");
check("Close closes the error dialog", !(await page.evaluate(() => document.getElementById("error-dialog").open)));
errors.splice(0, errors.length, ...errors.filter((text) => !text.includes(testError)));

// every status and every state of the progress bar of each card, by step: moving without a value, value/max, or
// hidden; the cards of the pipeline of the start dialog replace those before it
await page.evaluate(() => {
    window.statusLog = [];
    const status = document.getElementById("status");
    const steps = document.getElementById("steps");
    const getBar = (bar) => (bar.hidden ? "hidden" : bar.hasAttribute("value") ? `${bar.value}/${bar.max}` : "moving");
    const record = () =>
        window.statusLog.push({
            status: status.textContent,
            bars: Object.fromEntries(
                [...steps.querySelectorAll(".step")].map((card) => [
                    card.dataset.step,
                    getBar(card.querySelector("progress")),
                ])
            ),
        });
    new MutationObserver(record).observe(status, { childList: true, characterData: true, subtree: true });
    // the attributes of the progress bars only: the other elements of a card change before the status of a run
    new MutationObserver((mutations) => {
        if (mutations.some(({ target }) => target.tagName === "PROGRESS")) {
            record();
        }
    }).observe(steps, { attributes: true, subtree: true });
});
// the events of the usage counts (analytics.js), which the script of Umami would send: the site of the tests has no
// such script
await page.evaluate(() => {
    window.analyticsEvents = [];
    window.umami = { track: (name, data) => window.analyticsEvents.push({ name, data }) };
});
const getLog = () => page.evaluate(() => window.statusLog);
// waits for a status that matches pattern from entry from of the log on, for a status that can be the same as before
const waitForLog = (pattern, from, timeout) =>
    page.waitForFunction(
        ([source, start]) => window.statusLog.slice(start).some(({ status }) => new RegExp(source).test(status)),
        [pattern, from],
        { timeout }
    );
// the status of each card by step, and the selector of the field of a value of a card
const getStatuses = () =>
    page.evaluate(() => {
        const cards = [...document.querySelectorAll("#steps .step")];
        return Object.fromEntries(cards.map((card) => [card.dataset.step, card.dataset.status]));
    });
const getField = (step, key) => `.step[data-step="${step}"] .field[data-key="${key}"]`;

// the movie, with the device of POWER at the first drop of a page and DATASET, then the start dialog with FRAME_RATE,
// PIPELINE and start, the id of the button of the first step, "motion-correction" or "compression", by default the
// choice of the dialog; returns the status before the dialog
const openMovie = async (start) => {
    // the device menu is disabled after the first drop of a page
    if (POWER !== undefined && (await page.isEnabled("#power"))) {
        await page.selectOption("#power", POWER);
    }
    await dropFile(page, MOVIE);
    await waitForStatus(page, "frames of|choose the dataset|error", OPEN_TIMEOUT);
    if (/choose the dataset$/.test(await getStatus(page))) {
        await page.selectOption("#dataset", DATASET);
        await waitForStatus(page, "frames of|error", OPEN_TIMEOUT);
    }
    const status = await getStatus(page);
    if (/^error/.test(status)) {
        return status;
    }
    if (FRAME_RATE !== undefined) {
        await page.fill("#start-frame-rate", FRAME_RATE);
    }
    await page.click(`#start-${PIPELINE}`);
    if (start !== undefined) {
        await page.click(`#start-${start}`);
    }
    await page.click("#start");
    return status;
};
const opened = await openMovie();
check("the movie opens", / frames of \d+ x \d+ pixels$/.test(opened), opened);
check("tune again is disabled after the first drop", await page.isDisabled("#tune-again"));
check("compress is enabled after the start dialog", await page.isEnabled("#compress"));
// the collapsed section of the start dialog with what the published site counts (start_dialog.js)
check(
    "the start dialog has the collapsed section Usage analytics",
    await page.evaluate(() => {
        const section = document.querySelector("#start-dialog #usage-analytics");
        return (
            section !== null &&
            !section.open &&
            section.querySelector("summary").textContent === "Usage analytics" &&
            section.textContent.includes("Your movie data and metadata are never transmitted.")
        );
    })
);
const [, nFramesText, dtype, heightText, widthText] = /: (\d+) (\w+) frames of (\d+) x (\d+) pixels/.exec(opened) ?? [];
const nFrames = Number(nFramesText);
const [movieHeight, movieWidth] = [Number(heightText), Number(widthText)];
const raw = dtype !== "float32";
// the playback: the frame rate of the movie in its box, a frame forward and back but none before the first, and a play
// until a pause; then frame 0 again
const getFrameIndex = async () => Number((await page.textContent("#frame")).replace("frame ", ""));
const waitForFrame = (index) =>
    page.waitForFunction((index) => document.getElementById("frame").textContent === `frame ${index}`, index);
const movieRate = Number(await page.inputValue(`${getField("compression", "frameRate")} input`));
const playbackRate = Number(await page.inputValue("#fps"));
await page.click("#step-forward");
await waitForFrame(1);
await page.click("#step-back");
await page.click("#step-back");
await waitForFrame(0);
const steppedBack = await getFrameIndex();
await page.click("#play");
const playTitle = await page.getAttribute("#play", "title");
await page.waitForTimeout(1500);
await page.click("#play");
const pauseTitle = await page.getAttribute("#play", "title");
await page.waitForTimeout(300);
const pausedAt = await getFrameIndex();
await page.waitForTimeout(500);
const stillAt = await getFrameIndex();
check(
    "the playback has the frame rate of the movie, steps a frame forward and back, and plays until a pause",
    playbackRate === Math.round(movieRate) &&
        steppedBack === 0 &&
        playTitle === "pause" &&
        pauseTitle === "play" &&
        pausedAt > 1 &&
        stillAt === pausedAt,
    `${playbackRate} fps at ${movieRate} Hz, paused at frame ${pausedAt}, then ${stillAt}`
);
await page.evaluate(() => {
    const slider = document.getElementById("slider");
    slider.value = "0";
    slider.dispatchEvent(new Event("input"));
});
await waitForFrame(0);
const startStatuses = await getStatuses();
check(
    "the start dialog starts a raw movie with the motion correction, else with the compression",
    startStatuses.motionCorrection === (raw ? "not run" : "skipped") &&
        (await page.isDisabled("#initialize")) &&
        (await page.isDisabled("#demix")),
    JSON.stringify(startStatuses)
);
// the cards and the tabs of the steps of the pipeline, and the highpass of the motion correction of its defaults: on
// with a sigma of 5 px for the one-photon pipeline, off for the two-photon one. The deconvolution has a card and shows
// its results in the tab of the demixing
const pipelineSteps = onePhoton
    ? ["motionCorrection", "compression", "filters", "initialization", "filteredDemixing", "demixing"]
    : ["motionCorrection", "compression", "initialization", "demixing"];
const pipelineCards = [...pipelineSteps, "deconvolution"];
const shownTabs = await page.evaluate(() =>
    [...document.querySelectorAll("#tabs button")]
        .filter((button) => !button.hidden || button.dataset.tab === "motionCorrection")
        .map((button) => button.dataset.tab)
);
const highpassField = getField("motionCorrection", "referenceHighpassSigma");
const highpass = {
    on: await page.isChecked(`${highpassField} input.switch`),
    sigma: await page.inputValue("#reference-highpass-sigma"),
};
check(
    `the ${PIPELINE} pipeline has the cards and the tabs of its steps and the highpass of its motion correction`,
    Object.keys(startStatuses).join() === pipelineCards.join() &&
        shownTabs.join() === pipelineSteps.join() &&
        highpass.on === onePhoton &&
        highpass.sigma === "5",
    `${Object.keys(startStatuses).join(", ")}; highpass ${highpass.on ? highpass.sigma : "off"}`
);
// the first and the last value of the support threshold side by side, without a sign between them
const supportThreshold = await page.locator(`${getField("demixing", "supportThreshold")} .field-control`);
check(
    "the support threshold shows its first and its last value without a sign between them",
    (await supportThreshold.locator("input").count()) === 2 && (await supportThreshold.textContent()).trim() === ""
);

// a right click on the colorbar of the movie opens the colormap menu; viridis changes the image and stays for the image
// of that name, also in localStorage (see the second Firefox)
const movieColorbar = await page.locator(".colorbar:not([hidden])").first().boundingBox();
const openColormapMenu = (box) =>
    page.mouse.click(box.x + box.width / 2, box.y + box.height / 2, { button: "right" });
const plasmaMovie = await page.locator("#canvas").screenshot();
await openColormapMenu(movieColorbar);
const menu = await page.evaluate(() =>
    [...document.querySelectorAll(".colormap-item")].map(
        (item) => `${item.dataset.colormap}${item.getAttribute("aria-checked") === "true" ? "*" : ""}`
    )
);
await page.click('.colormap-item[data-colormap="viridis"]');
await page.waitForTimeout(300);
const viridisMovie = await page.locator("#canvas").screenshot();
check(
    "a right click on a colorbar opens the colormap menu, and viridis changes the image",
    menu.join() === "plasma*,viridis,magma,inferno,gnuplot2,gray" &&
        !viridisMovie.equals(plasmaMovie) &&
        (await page.isHidden(".colormap-menu")),
    menu.join(", ")
);

// a value beyond its limit shows its error and disables the run of its step, until it is corrected
const maxComponents = `${getField("compression", "maxComponents")} input`;
await page.fill(maxComponents, "99");
const fieldError = await page.textContent(`${getField("compression", "maxComponents")} .field-error`);
check("a value above its limit shows an error", fieldError === "at most 23", fieldError);
check("a value with an error disables the run", await page.isDisabled("#compress"));
await page.fill(maxComponents, "20");
check("the corrected value enables the run again", await page.isEnabled("#compress"));

// the colorbars of the images of the active tab from the left, and the number of all images, shown or not
const getColorbars = () =>
    page.evaluate(() =>
        [...document.querySelectorAll(".colorbar")]
            .filter((colorbar) => !colorbar.hidden)
            .map((colorbar) => {
                const { left, top, width, height } = colorbar.getBoundingClientRect();
                return { left, top, width, height };
            })
            .sort((a, b) => a.left - b.left)
    );
const countImages = () => page.evaluate(() => document.querySelectorAll(".colorbar").length);
// the pixels of the visible colorbars, from left to right, as data URLs
const getColorbarPictures = () =>
    page.evaluate(() =>
        [...document.querySelectorAll(".colorbar")]
            .filter((colorbar) => !colorbar.hidden)
            .sort((a, b) => a.getBoundingClientRect().left - b.getBoundingClientRect().left)
            .map((colorbar) => colorbar.toDataURL())
    );
// the switch of the projection kind of the image name in the active tab: its label, whether a click changes the pixels
// of the visible colorbars, which then show the range of the projection, and whether a second click gives them back
const checkProjectionSwitch = async (kind, name) => {
    const id = `projection-${kind}-${name}`;
    const label = await page.evaluate((id) => document.getElementById(id)?.parentElement.textContent ?? null, id);
    if (label === null) {
        return { label };
    }
    const before = await getColorbarPictures();
    await page.click(`#${id}`);
    const shown = await getColorbarPictures();
    await page.click(`#${id}`);
    const after = await getColorbarPictures();
    return {
        label,
        changed: shown.some((picture, i) => picture !== before[i]),
        restored: after.every((picture, i) => picture === before[i]),
    };
};
// image i of the active tab, in the layout after two frames: the images grow or shrink when the plots of the tab change
// their height (getPlotsHeight of main.js). The images are as wide as the first one, which starts at the left of the
// canvas
const getImageRect = async (i) => {
    await page.evaluate(() => new Promise((resolve) => requestAnimationFrame(() => requestAnimationFrame(resolve))));
    const canvas = await page.locator("#canvas").boundingBox();
    const colorbars = await getColorbars();
    const width = colorbars[0].left - canvas.x;
    return { x: colorbars[i].left - width, y: canvas.y, width, height: canvas.height };
};
// the shift plots: the keys of their subplots, the highlighted one, the values of the mean shifts at the frame, and a
// screenshot of their canvas, which line_plots.js draws with SUBPLOT_HEIGHT CSS pixels for each subplot
const SUBPLOT_HEIGHT = 110;
const getShiftPlots = () =>
    page.evaluate(() => ({
        keys: [...document.querySelectorAll("#shift-plots .line-plot-label")].map((label) => label.dataset.key),
        highlighted: document.querySelector("#shift-plots .line-plots")?.dataset.highlighted ?? "",
        values: [...document.querySelectorAll('#shift-plots [data-key="mean"] .line-plot-value')].map(
            (value) => value.textContent
        ),
    }));
const getShiftsPicture = () => page.locator("#shift-plots canvas").screenshot();
const isSelected = async (tab) => (await page.getAttribute(`#tab-${tab}`, "aria-selected")) === "true";
// the kind of the motion correction in its card
const chooseKind = (kind) => page.click(`#motion-correction [data-value="${kind}"]`);
// the picture of the shift plots of the run of the motion correction at frame 0, and the folder of the HDF5 file of
// the motion correction
let correctedShifts = null;
const downloads = mkdtempSync(join(tmpdir(), "ui-test-"));
let savedPath = null;
let first = (await getLog()).length;
if (raw) {
    check(
        "a raw movie starts in the tab of the motion correction, with the movie alone",
        (await isSelected("motion-correction")) &&
            (await getColorbars()).length === 1 &&
            (await page.isHidden("#shift-plots")) &&
            (await page.isDisabled("#tab-compression")),
        `${(await getColorbars()).length} images`
    );
    // the template passes of masknmf for each kind of motion correction
    const templatePasses = [];
    for (const kind of ["piecewise rigid", "rigid", MOTION_CORRECTION]) {
        await chooseKind(kind);
        templatePasses.push(await page.inputValue("#template-passes"));
    }
    check(
        "the kind sets the template passes of masknmf: 1 piecewise rigid, 3 rigid",
        templatePasses[0] === "1" && templatePasses[1] === "3",
        templatePasses.join(", ")
    );
    if (MOTION_CORRECTION === "rigid") {
        check("rigid shifts have no switch of the patches", await page.isHidden("#show-patches"));
    } else {
        const plainMovie = await page.screenshot({ clip: await getImageRect(0) });
        await page.click("#show-patches");
        const patchesMovie = await page.screenshot({ clip: await getImageRect(0) });
        await page.click("#show-patches");
        check("the switch of the patches shows them over the movie", !patchesMovie.equals(plainMovie));
    }
    // the highpass switch: right of the raw movie, the raw movie highpassed with the sigma of the card, before a run of
    // the motion correction; a new sigma changes it. Disabled without the highpass of the card (two-photon defaults)
    const getTitles = () =>
        page.evaluate(() => [...document.querySelectorAll(".image-title")].map((title) => title.textContent).join());
    const waitForTitles = (titles) =>
        page.waitForFunction(
            (expected) =>
                [...document.querySelectorAll(".image-title")].map((title) => title.textContent).join() === expected,
            titles,
            { timeout: OPEN_TIMEOUT }
        );
    // the minus and the plus button of the window of the rolling mean, odd windows
    await page.click("#rolling-window-plus");
    const widerWindow = await page.inputValue("#rolling-window");
    await page.click("#rolling-window-minus");
    const narrowerWindow = await page.inputValue("#rolling-window");
    check(
        "the plus and the minus button of the rolling mean change its window by 2 frames",
        widerWindow === "3" && narrowerWindow === "1",
        `${widerWindow}, then ${narrowerWindow}`
    );
    if (onePhoton) {
        // the minus and the plus button of the sigma of the highpass, 1 px
        const sigmaButtons = `${getField("motionCorrection", "referenceHighpassSigma")} .stepper button`;
        await page.locator(sigmaButtons).last().click();
        const largerSigma = await page.inputValue("#reference-highpass-sigma");
        await page.locator(sigmaButtons).first().click();
        const smallerSigma = await page.inputValue("#reference-highpass-sigma");
        check(
            "the plus and the minus button of the highpass sigma change it by 1 px",
            largerSigma === "6" && smallerSigma === "5",
            `${largerSigma}, then ${smallerSigma}`
        );
        await page.click("#show-highpass");
        await waitForTitles("Raw,Highpassed");
        await page.waitForTimeout(300);
        const sigma5 = await page.screenshot({ clip: await getImageRect(1) });
        await page.fill("#reference-highpass-sigma", "3");
        await page.waitForTimeout(1500);
        const sigma3 = await page.screenshot({ clip: await getImageRect(1) });
        await page.fill("#reference-highpass-sigma", "5");
        await page.waitForTimeout(1500);
        await page.click("#show-highpass");
        await waitForTitles("Raw");
        check(
            "the highpass switch shows the raw movie highpassed right of it, another sigma changes it",
            !sigma3.equals(sigma5) && (await getTitles()) === "Raw",
            await getTitles()
        );
    } else {
        const disabled = await page.isDisabled("#show-highpass");
        check("the highpass switch is disabled without the highpass of the card", disabled);
    }
    // the spatial crop and the temporal subset of the card of the motion correction: a drag over the full frame in the
    // canvas of the crop, and the spinboxes of the subset, each applied when its button turns off; then the whole frame
    // and all frames again, so that the rest of the test runs on the whole movie
    const getMovieInfo = () => page.textContent("#movie-info");
    const waitForInfo = (text) =>
        page.waitForFunction((part) => document.getElementById("movie-info").textContent.includes(part), text, {
            timeout: OPEN_TIMEOUT,
        });
    // the canvas of the crop after the layout of the tab, for dragCrop
    const openCrop = async () => {
        await page.click("#spatial-crop");
        await page.waitForSelector("#crop-canvas:not([hidden])");
        await page.waitForTimeout(1000);
    };
    // a drag in the canvas of the crop from the point [y, x] to [y, x] of the full frame in pixels, [row + 0.5,
    // col + 0.5] the center of a pixel and [row, col] its top left corner, with the fit of CropSelector, at whole CSS
    // pixels, as the events of the page carry them
    const dragCrop = async ([fromY, fromX], [toY, toX]) => {
        const box = await page.evaluate(() => {
            const cropCanvas = document.getElementById("crop-canvas");
            const rect = cropCanvas.getBoundingClientRect();
            return { x: rect.x, y: rect.y, width: rect.width, pixels: [cropCanvas.width, cropCanvas.height] };
        });
        const [canvasWidth, canvasHeight] = box.pixels;
        const ratio = canvasWidth / box.width;
        const scale = Math.min(canvasWidth / movieWidth, canvasHeight / movieHeight);
        const [x0, y0] = [(canvasWidth - movieWidth * scale) / 2, (canvasHeight - movieHeight * scale) / 2];
        const at = (y, x) => [box.x + (x0 + x * scale) / ratio, box.y + (y0 + y * scale) / ratio].map(Math.round);
        await page.mouse.move(...at(fromY, fromX));
        await page.mouse.down();
        await page.mouse.move(...at(toY, toX), { steps: 5 });
        await page.mouse.up();
    };
    const setSubset = async (start, stop) => {
        await page.click("#temporal-subset");
        await page.waitForSelector("#subset-bar:not([hidden])");
        const sliderMax = Number(await page.getAttribute("#slider", "max"));
        for (const [id, value] of [
            ["#subset-stop", stop],
            ["#subset-start", start],
        ]) {
            await page.fill(id, String(value));
            await page.dispatchEvent(id, "change");
        }
        const handles = await page.evaluate(() =>
            ["subset-start-handle", "subset-stop-handle"].map((id) => document.getElementById(id).value).join()
        );
        await page.click("#temporal-subset");
        return { sliderMax, handles };
    };
    await openCrop();
    const cropping = await page.evaluate(() => ({
        pressed: document.getElementById("spatial-crop").getAttribute("aria-pressed"),
        label: document.getElementById("spatial-crop").textContent,
        clearShown: !document.getElementById("clear-spatial-crop").hidden,
        subsetDisabled: document.getElementById("temporal-subset").disabled,
        runDisabled: document.getElementById("motion-correct").disabled,
    }));
    const [cropHeight, cropWidth] = [movieHeight - 4, movieWidth - 4];
    await dragCrop([2.5, 2.5], [movieHeight - 2.5, movieWidth - 2.5]);
    await page.click("#spatial-crop");
    await waitForInfo(`${cropHeight} x ${cropWidth} px`);
    const afterSet = await page.evaluate(() => ({
        label: document.getElementById("spatial-crop").textContent,
        clearShown: !document.getElementById("clear-spatial-crop").hidden,
    }));
    const subsetting = await setSubset(1, nFrames - 1);
    await waitForInfo(`${nFrames - 2} frames · ${cropHeight} x ${cropWidth} px`);
    check(
        "the buttons Spatial crop and Temporal subset choose a rectangle and frames of the file for all steps: a " +
            "drag over the full frame and Set spatial crop, beside Clear spatial crop, the spinboxes with their " +
            "handles and the slider over all frames, no run while a selector is on",
        cropping.pressed === "true" &&
            cropping.label === "Set spatial crop" &&
            cropping.clearShown &&
            afterSet.label === "Spatial crop" &&
            !afterSet.clearShown &&
            cropping.subsetDisabled &&
            cropping.runDisabled &&
            subsetting.sliderMax === nFrames - 1 &&
            subsetting.handles === `1,${nFrames - 1}`,
        `${JSON.stringify({ cropping, afterSet, subsetting })}; ${await getMovieInfo()}`
    );
    // the handle of the bottom right corner of the crop to the last pixel of the frame, the top left corner fixed;
    // then "Clear spatial crop" and all frames give the movie of the file again
    await openCrop();
    await dragCrop([movieHeight - 2, movieWidth - 2], [movieHeight - 0.5, movieWidth - 0.5]);
    await page.click("#spatial-crop");
    await waitForInfo(`${nFrames - 2} frames · ${movieHeight - 2} x ${movieWidth - 2} px`);
    const resized = await getMovieInfo();
    await openCrop();
    await page.click("#clear-spatial-crop");
    await waitForInfo(`${nFrames - 2} frames · ${movieHeight} x ${movieWidth} px`);
    await setSubset(0, nFrames);
    await waitForInfo(`${nFrames} frames · ${movieHeight} x ${movieWidth} px`);
    check(
        "a handle moves its corner of the crop, and Clear spatial crop and all frames give the movie of the file again",
        resized.includes(`${movieHeight - 2} x ${movieWidth - 2} px`) &&
            (await getMovieInfo()).includes(`${nFrames} frames · ${movieHeight} x ${movieWidth} px`),
        `${resized}; ${await getMovieInfo()}`
    );
    first = (await getLog()).length;
    await page.click("#motion-correct");
    await waitForStatus(page, "^motion corrected|error", MOTION_CORRECTION_TIMEOUT);
    const motionCorrected = await getStatus(page);
    check("the motion correction ends", /^motion corrected, /.test(motionCorrected), motionCorrected);
    const correctionLog = (await getLog()).slice(first);
    const counted = correctionLog.filter(
        ({ status, bars }) =>
            /^motion correction: the shifts of \d+ of \d+ frames$/.test(status) && bars.motionCorrection !== "hidden"
    );
    const lastCount = counted.at(-1)?.bars.motionCorrection;
    check("the status and the progress bar of the card count the frames of the shifts", counted.length > 0, lastCount);
    check("the progress bar disappears at the end", correctionLog.at(-1)?.bars.motionCorrection === "hidden");
    check("the card of the motion correction is done", (await getStatuses()).motionCorrection === "done");
    const nShown = (await getColorbars()).length;
    check("after the run, the tab shows the raw and the motion corrected movie", nShown === 2, `${nShown} images`);
    const layout = await page.evaluate(() => ({
        titles: [...document.querySelectorAll(".image-title")].map((title) => title.textContent),
        viewer: document.getElementById("viewer").getBoundingClientRect().width,
        plots: document.querySelector("#shift-plots canvas").getBoundingClientRect().width,
        slider: document.getElementById("slider").getBoundingClientRect().width,
    }));
    check(
        "the images have their titles, and the shift plots and the slider are as wide as the viewer",
        layout.titles.join() === "Raw,Motion corrected" &&
            layout.plots >= layout.viewer - 20 &&
            layout.slider >= layout.viewer - 1,
        `${layout.titles.join(", ")}; ${layout.plots}, ${layout.slider} of ${layout.viewer} px`
    );
    const meanSwitch = await checkProjectionSwitch("mean", "corrected");
    check(
        "the mean switch of the motion corrected movie shows its mean projection with its range, and the frames again",
        meanSwitch.label === "mean" && meanSwitch.changed && meanSwitch.restored,
        JSON.stringify(meanSwitch)
    );
    // the max switches of the raw and the motion corrected movie, and one switch of an image at a time: the max switch
    // turns the mean switch off, and without both the colorbars show the frames again
    const maxSwitches = [await checkProjectionSwitch("max", "movie"), await checkProjectionSwitch("max", "corrected")];
    const framePictures = await getColorbarPictures();
    await page.click("#projection-mean-corrected");
    const meanPictures = await getColorbarPictures();
    await page.click("#projection-max-corrected");
    const maxPictures = await getColorbarPictures();
    const correctedSwitches = await page.evaluate(() =>
        ["mean", "max"].map((kind) => document.getElementById(`projection-${kind}-corrected`).checked)
    );
    await page.click("#projection-max-corrected");
    const backPictures = await getColorbarPictures();
    check(
        "the max switches of the raw and the motion corrected movie work, and the max switch turns the mean switch off",
        maxSwitches.every((maxSwitch) => maxSwitch.label === "max" && maxSwitch.changed && maxSwitch.restored) &&
            correctedSwitches.join() === "false,true" &&
            maxPictures[1] !== meanPictures[1] &&
            backPictures.every((picture, i) => picture === framePictures[i]),
        `${JSON.stringify(maxSwitches)}; mean, max on: ${correctedSwitches.join()}`
    );
    const plots = await getShiftPlots();
    check(
        "the shift plots show the mean row and column shift",
        plots.keys.join() === "mean" &&
            plots.values.length === 2 &&
            plots.values.every((text) => / -?\d+\.\d\d px$/.test(text)),
        plots.values.join(", ")
    );
    correctedShifts = await getShiftsPicture();
    const nVectors = Number((await page.getAttribute("#canvas", "data-vectors")) ?? 0);
    if (MOTION_CORRECTION === "rigid") {
        check("rigid shifts draw no vectors over the movie image", nVectors === 0, `${nVectors} vectors`);
    } else {
        check("the vectors of the patches show over the movie image", nVectors > 0, `${nVectors} vectors`);
    }
    // with at least 2 patches: a click chooses the nearest patch, Shift+Click adds one or removes its subplot, and the
    // pointer over a chosen patch or over its subplot highlights both
    if (nVectors >= 2) {
        // the point at the fractions fx and fy of the movie image as it shows now: each subplot of a patch makes the
        // images smaller
        const at = async (fx, fy) => {
            const movieRect = await getImageRect(0);
            return [movieRect.x + fx * movieRect.width, movieRect.y + fy * movieRect.height];
        };
        await page.mouse.click(...(await at(0.3, 0.3)));
        const one = (await getShiftPlots()).keys;
        await page.keyboard.down("Shift");
        await page.mouse.click(...(await at(0.7, 0.6)));
        await page.keyboard.up("Shift");
        const two = (await getShiftPlots()).keys;
        check(
            "a click on a patch shows its shifts below the mean, Shift+Click in one more subplot",
            one.length === 2 && two.length === 3 && two[1] === one[1],
            `${one.join()}, then ${two.join()}`
        );
        await page.mouse.move(...(await at(0.3, 0.3)));
        const overPatch = (await getShiftPlots()).highlighted;
        check("the pointer over a chosen patch highlights its subplot", overPatch === one[1], overPatch);
        const plotsBox = await page.locator("#shift-plots canvas").boundingBox();
        await page.mouse.move(plotsBox.x + plotsBox.width / 2, plotsBox.y + 2.5 * SUBPLOT_HEIGHT);
        const overSubplot = (await getShiftPlots()).highlighted;
        const highlightedMovie = await page.screenshot({ clip: await getImageRect(0) });
        await page.mouse.move(1, 1);
        const plainMovie = await page.screenshot({ clip: await getImageRect(0) });
        check(
            "the pointer over a subplot highlights it and the outline of its patch",
            overSubplot === two[2] && !highlightedMovie.equals(plainMovie),
            overSubplot
        );
        await page.keyboard.down("Shift");
        await page.mouse.click(...(await at(0.7, 0.6)));
        await page.keyboard.up("Shift");
        const removed = (await getShiftPlots()).keys;
        await page.mouse.click(...(await at(0.7, 0.6)));
        const replaced = (await getShiftPlots()).keys;
        check(
            "Shift+Click on a shown patch removes its subplot, and a click shows one patch in place of the others",
            removed.join() === one.join() && replaced.join() === ["mean", two[2]].join(),
            `${removed.join()}, then ${replaced.join()}`
        );
    }
    await page.click("#show-template");
    const withTemplate = (await getColorbars()).length;
    await page.click("#show-template");
    const withoutTemplate = (await getColorbars()).length;
    check(
        "the template switch shows the template right of the motion corrected movie",
        withTemplate === 3 && withoutTemplate === 2,
        `${withTemplate}, then ${withoutTemplate} images`
    );
    const meanBox = await page.locator("#shift-plots canvas").boundingBox();
    await page.mouse.click(meanBox.x + meanBox.width / 2, meanBox.y + SUBPLOT_HEIGHT / 2);
    await page.waitForTimeout(500);
    const frame = Number((await page.textContent("#frame")).replace("frame ", ""));
    const middle = Math.abs(frame - (nFrames - 1) / 2) <= nFrames / 100;
    check("a click on the shift plots sets the frame", middle, `${frame}`);
    // the rolling mean at this frame: 5 frames change the raw and the motion corrected movie, 4 frames become 5, and 1
    // frame shows the frame again; the pictures are read until they show the new window
    const getMoviePictures = async () => [
        await page.screenshot({ clip: await getImageRect(0) }),
        await page.screenshot({ clip: await getImageRect(1) }),
    ];
    const setRollingWindow = async (value, isShown) => {
        await page.fill("#rolling-window", String(value));
        await page.press("#rolling-window", "Enter");
        let pictures = await getMoviePictures();
        for (const start = Date.now(); !isShown(pictures) && Date.now() - start < 20000; ) {
            await page.waitForTimeout(250);
            pictures = await getMoviePictures();
        }
        return pictures;
    };
    const singleFrames = await getMoviePictures();
    const differ = (pictures) => pictures.every((picture, i) => !picture.equals(singleFrames[i]));
    const same = (pictures) => pictures.every((picture, i) => picture.equals(singleFrames[i]));
    const rolledFrames = await setRollingWindow(5, differ);
    await page.fill("#rolling-window", "4");
    await page.press("#rolling-window", "Enter");
    const evenWindow = await page.inputValue("#rolling-window");
    const singleAgain = await setRollingWindow(1, same);
    check(
        "a rolling mean of 5 frames changes both movies, 4 frames become 5, and 1 frame shows the frame again",
        differ(rolledFrames) && evenWindow === "5" && same(singleAgain),
        `${evenWindow} frames for 4`
    );
    const download = page.waitForEvent("download");
    await page.click("#export-motion-correction");
    const saved = await download;
    savedPath = join(downloads, saved.suggestedFilename());
    await saved.saveAs(savedPath);
    check(
        "export of the motion correction downloads masknmf's HDF5 file",
        savedPath.endsWith("_motion_correction.hdf5") && statSync(savedPath).size > 0,
        `${saved.suggestedFilename()}, ${statSync(savedPath).size} bytes`
    );
    // a new run with the metrics switch: the summary of the metrics in the message of the card, their subplots below
    // those of the shifts, and their group in the exported file
    await page.check("#motion-correction-metrics");
    await page.click("#motion-correct");
    await waitForStatus(page, "^motion corrected|error", MOTION_CORRECTION_TIMEOUT);
    const metricsMessage = await page.textContent('.step[data-step="motionCorrection"] .step-message');
    const metricsKeys = (await getShiftPlots()).keys;
    const metricsDownload = page.waitForEvent("download");
    await page.click("#export-motion-correction");
    const metricsPath = join(downloads, `metrics_${(await metricsDownload).suggestedFilename()}`);
    await (await metricsDownload).saveAs(metricsPath);
    const summary = new RegExp(
        "Raw → corrected: mean correlation with the template -?\\d\\.\\d{3} → -?\\d\\.\\d{3}, " +
            "crispness [\\d.,]+ → [\\d.,]+, mean flow norm [\\d.e+-]+ → [\\d.e+-]+ px$"
    );
    check(
        "the metrics switch adds the summary of the metrics to the message, their subplots and their exported group",
        summary.test(metricsMessage) &&
            metricsKeys.slice(-2).join() === "correlation,flow" &&
            readFileSync(metricsPath).includes("flow_norms"),
        `${metricsMessage}; ${metricsKeys.join()}`
    );
}

// the out-of-core compression: the switch in the first row of the card, off, with its help text, and the field of the
// chunk only with it on; a run that writes the file of V of the kept components into the browser storage, the
// compressed frames, and the step after the compression enabled
const compressionCard = '.step[data-step="compression"]';
const chunkField = getField("compression", "streamingChunkFrames");
const getCompressionMessage = () => page.textContent(`${compressionCard} .step-message`);
const [nextStep, nextRunId] = onePhoton ? ["filters", "#filter"] : ["initialization", "#initialize"];
const outOfCoreSwitch = await page.evaluate(
    ([card, field]) => ({
        key: document.querySelector(`${card} .field`).dataset.key,
        on: document.getElementById("out-of-core").checked,
        help: document.querySelector(`${card} .field .field-label`).title,
        fieldHidden: document.querySelector(field).hidden,
    }),
    [compressionCard, chunkField]
);
await page.check("#out-of-core");
const fieldShown = await page.evaluate((field) => !document.querySelector(field).hidden, chunkField);
check(
    "the out-of-core switch is the first row of the card of the compression, off, and the chunk shows with it on",
    outOfCoreSwitch.key === "outOfCore" &&
        !outOfCoreSwitch.on &&
        outOfCoreSwitch.help ===
            "Compresses the movie in chunks of frames and saves V to a file. Movies too large for the GPU memory " +
                "use it automatically; turn it on to always use it." &&
        outOfCoreSwitch.fieldHidden &&
        fieldShown,
    outOfCoreSwitch.help
);
// the out-of-core switch in the first row of the card of each step after the compression with an out-of-core version,
// off
const readsVSteps = onePhoton
    ? ["filters", "initialization", "filteredDemixing", "demixing"]
    : ["initialization", "demixing"];
const readsVSwitches = await page.evaluate(
    (steps) =>
        steps.map((step) => {
            const field = document.querySelector(`.step[data-step="${step}"] .field`);
            return { step, key: field.dataset.key, on: field.querySelector('input[type="checkbox"]').checked };
        }),
    readsVSteps
);
check(
    "each step after the compression with an out-of-core version has the out-of-core switch in its first row, off",
    readsVSwitches.every(({ key, on }) => key === "outOfCore" && !on),
    JSON.stringify(readsVSwitches)
);
// the GPU memory limit of the top bar: empty by default; a limit is stored for the adapter of the device menu, and the
// computations take it, less their buffers, in place of a measurement (measureDeviceMemory of the module of the page,
// which then allocates nothing); an empty field removes it
const setMemoryLimitField = async (text) => {
    await page.fill("#memory-limit", text);
    await page.dispatchEvent("#memory-limit", "change");
};
const getMemoryLimitState = () =>
    page.evaluate(async () => {
        const load = (path) => import(new URL(path, document.baseURI).href);
        const { getComputationBytes, getDevice, getMemoryLimit } = await load("src/core/gpu.js");
        const { measureDeviceMemory } = await load("src/compress/compressor.js");
        const limit = getMemoryLimit();
        const input = document.getElementById("memory-limit");
        return {
            field: input.value,
            placeholder: input.placeholder,
            stored: JSON.parse(localStorage.getItem("gpu-memory-limits") ?? "{}"),
            limit,
            measured: limit === null ? null : await measureDeviceMemory(getDevice(), 2 ** 28, 2 ** 40),
            computations: getComputationBytes(),
        };
    });
const noLimit = await getMemoryLimitState();
await setMemoryLimitField("1.5");
const limited = await getMemoryLimitState();
await setMemoryLimitField("");
const unlimited = await getMemoryLimitState();
check(
    "the GPU memory limit is empty by default; a limit is stored for the adapter and replaces the measurement of the " +
        "GPU memory, less the buffers of the computations, until the field is empty again",
    noLimit.field === "" &&
        noLimit.placeholder === "auto" &&
        noLimit.limit === null &&
        Object.values(limited.stored).join() === "1.5" &&
        limited.limit === 1.5 * 2 ** 30 &&
        limited.measured === Math.max(0, limited.limit - limited.computations) &&
        unlimited.field === "" &&
        Object.keys(unlimited.stored).length === 0 &&
        unlimited.limit === null,
    JSON.stringify({ noLimit, limited, unlimited })
);
// a movie that the compression in the GPU memory does not hold gets the out-of-core compression with the switch off:
// here fitsGpuMemory of the Compressor of the module of the page gives false
const setCompressionFits = (fits) =>
    page.evaluate(async (value) => {
        const { Compressor } = await import(new URL("src/compress/compressor.js", document.baseURI).href);
        window.deviceFitsGpuMemory ??= Compressor.prototype.fitsGpuMemory;
        Compressor.prototype.fitsGpuMemory = value ? window.deviceFitsGpuMemory : async () => false;
    }, fits);
await page.uncheck("#out-of-core");
await setCompressionFits(false);
// the out-of-core compression of the movie, V into its file of the browser storage; returns the status at its end
const compressOutOfCore = async () => {
    await page.click("#compress");
    await waitForStatus(page, "^compressed out of core|error", COMPRESSION_TIMEOUT);
    return getStatus(page);
};
// the files of V of the page in its origin private file system (out_of_core/v_file.js): [name, bytes] of each
const getVFiles = () =>
    page.evaluate(async () => {
        const files = [];
        const root = await navigator.storage.getDirectory();
        for await (const [folder, handle] of root.entries()) {
            if (handle.kind === "directory" && folder.startsWith("fastophys-v-")) {
                for await (const [name, file] of handle.entries()) {
                    files.push([name, (await file.getFile()).size]);
                }
            }
        }
        return files;
    });
const outOfCore = await compressOutOfCore();
await setCompressionFits(true);
const outOfCoreRank = Number(/rank (\d+)/.exec(outOfCore)?.[1]);
const vFiles = await getVFiles();
check(
    "a movie that the GPU memory does not hold gets the out-of-core compression with the switch off, which writes " +
        "the file of V of its kept components into the browser storage",
    /^compressed out of core, rank \d+$/.test(outOfCore) &&
        vFiles.length === 1 &&
        vFiles[0][0] === "v.bin" &&
        vFiles[0][1] === 4 * nFrames * outOfCoreRank,
    `${outOfCore}; ${JSON.stringify(vFiles)}`
);
check(
    "the out-of-core compression shows the compressed frames, and the step after it can run",
    (await getColorbars()).length === 2 && (await getCompressionMessage()) === `rank ${outOfCoreRank}` &&
        (await page.isEnabled(nextRunId)),
    await getCompressionMessage()
);
await page.uncheck("#out-of-core");

// the compression; its statuses from the click on, after the status of the out-of-core compression. Its tab stays
// blank while it runs: no images, titles and plots
first = (await getLog()).length;
await page.click("#compress");
await waitForLog("^compressing, step", first, COMPRESSION_TIMEOUT);
const blankTab = await page.evaluate(() => ({
    colorbars: [...document.querySelectorAll(".colorbar")].filter((colorbar) => !colorbar.hidden).length,
    titles: document.getElementById("image-titles").children.length,
    regionPlots: document.getElementById("region-plots").hidden,
}));
await waitForLog("^compressed, rank|error", first, COMPRESSION_TIMEOUT);
check(
    "the tab of the compression is blank while it runs",
    blankTab.colorbars === 0 && blankTab.titles === 0 && blankTab.regionPlots,
    JSON.stringify(blankTab)
);
const compressed = await getStatus(page);
check("the compression ends", /^compressed, rank \d+$/.test(compressed), compressed);
check("the compression in the GPU memory removes the file of V of the one before", (await getVFiles()).length === 0);
const steps = (await getLog()).slice(first).map(({ status }) => status);
const rowSteps = steps.filter((status) => /^compressing, step \d+ of \d+: rows \d+ to \d+ of \d+$/.test(status));
check("the status shows each row group of the compression", rowSteps.length > 0, `${rowSteps.length} row groups`);
check("the last step assembles U and V", steps.some((status) => / assembling U and V$/.test(status)));
check("the card of the compression is done", (await getStatuses()).compression === "done");
const compressionImages = (await getColorbars()).length;
check(
    "the compression shows its tab, with the movie that it read and the compressed frames",
    (await isSelected("compression")) && compressionImages === 2,
    `${compressionImages} images`
);
// the step after the compression: the filters of the one-photon pipeline, before which the initialization cannot run
if (onePhoton) {
    check(
        "filter is enabled, initialize is disabled before the filters",
        (await page.isEnabled("#filter")) && (await page.isDisabled("#initialize"))
    );
} else {
    check("initialize is enabled", await page.isEnabled("#initialize"));
}

// the region of the compression: a click on a pixel of the movie that it read, Shift+Click on a second pixel, and a
// square of the lasso on the compressed frames. The plot shows the traces of the region before and after the
// compression, the first one once the page has read it.
const getRegionPlot = () =>
    page.evaluate(() => {
        const label = document.querySelector("#region-plots .line-plot-label");
        return {
            title: label?.querySelector(".line-plot-title").textContent ?? null,
            values: [...(label?.querySelectorAll(".line-plot-value") ?? [])].map((value) => value.textContent),
        };
    });
const hasTraces = ({ values }) =>
    values.length === 2 && /^before compression -?\d/.test(values[0]) && /^after compression -?\d/.test(values[1]);
const chooseRegion = async (action) => {
    const from = (await getLog()).length;
    await action();
    await waitForLog("^the traces of a region|error", from, COMPRESSION_TIMEOUT);
    return getRegionPlot();
};
const inputImage = await getImageRect(0);
const inputPoint = [inputImage.x + inputImage.width / 2, inputImage.y + inputImage.height / 2];
const withoutRegion = await page.screenshot({ clip: inputImage });
const onePixel = await chooseRegion(() => page.mouse.click(...inputPoint));
// the plot of the region takes height from the images, which shrink
const regionImage = await getImageRect(0);
const withRegion = await page.screenshot({ clip: regionImage });
check(
    "a click on a pixel of the movie shows it and its traces before and after the compression",
    onePixel.title === "1 pixel" && hasTraces(onePixel) && !withRegion.equals(withoutRegion),
    `${onePixel.title}: ${onePixel.values.join(", ")}`
);
await page.keyboard.down("Shift");
const twoPixels = await chooseRegion(() =>
    page.mouse.click(regionImage.x + 0.8 * regionImage.width, regionImage.y + regionImage.height / 2)
);
await page.keyboard.up("Shift");
const addedPixel = twoPixels.title === "2 pixels" && hasTraces(twoPixels);
check("Shift+Click adds a pixel to the region", addedPixel, twoPixels.title);
// a square of side pixels at a quarter of the field of view, its corners between pixels: side * side pixels inside it,
// give or take a row or column at each side where the pointer is coarser than the pixels
await page.click("#lasso");
const compressedImage = await getImageRect(1);
const side = Math.floor(Math.min(movieHeight, movieWidth) / 4);
const toPage = ([x, y]) => [
    compressedImage.x + (x / movieWidth) * compressedImage.width,
    compressedImage.y + (y / movieHeight) * compressedImage.height,
];
const corners = [
    [side, side],
    [2 * side, side],
    [2 * side, 2 * side],
    [side, 2 * side],
    [side, side],
].map(toPage);
const lassoRegion = await chooseRegion(async () => {
    await page.mouse.move(...corners[0]);
    await page.mouse.down();
    for (const corner of corners.slice(1)) {
        await page.mouse.move(...corner, { steps: 8 });
    }
    await page.mouse.up();
});
await page.click("#lasso");
const nInside = Number(lassoRegion.title?.split(" ")[0]);
check(
    "a drag with the lasso sets the region to the pixels inside its polygon",
    Math.abs(nInside - side * side) <= 4 * side && hasTraces(lassoRegion),
    `${lassoRegion.title}, a square of ${side} x ${side} pixels`
);

// a changed value marks the step out of date, and the value of its run marks it done again
await page.fill(maxComponents, "19");
const changedStatus = (await getStatuses()).compression;
await page.fill(maxComponents, "20");
const restoredStatus = (await getStatuses()).compression;
check(
    "a changed value marks the compression out of date until it is the value of the run again",
    changedStatus === "out of date" && restoredStatus === "done",
    `${changedStatus}, then ${restoredStatus}`
);

// the filters of the one-photon pipeline, and their tab: the compressed frames, those without the global signal and
// the highpassed ones
if (onePhoton) {
    first = (await getLog()).length;
    await page.click("#filter");
    await waitForLog("^filtered the compression|error", first, COMPRESSION_TIMEOUT);
    const filteredStatus = await getStatus(page);
    check("the filters end", filteredStatus === "filtered the compression", filteredStatus);
    const filterBars = (await getLog()).slice(first).map(({ bars }) => bars.filters);
    const filterTitles = await page.evaluate(() =>
        [...document.querySelectorAll(".image-title")].map((title) => title.textContent)
    );
    check(
        "the filters show their tab, with 3 images, and their progress bar moves without a value",
        (await isSelected("filters")) &&
            (await getColorbars()).length === 3 &&
            filterTitles.join() === "Compressed,Global signal removed,Highpassed" &&
            filterBars.includes("moving") &&
            filterBars.at(-1) === "hidden",
        filterTitles.join(", ")
    );
}

// an initialization without signals shows its error; the next run frees the GPU memory first, see the initialization
const madCorrelationThreshold = `${getField("initialization", "madCorrelationThreshold")} input[type="number"]`;
// the value of the pipeline, for after the error
const madDefault = await page.inputValue(madCorrelationThreshold);
await page.fill(madCorrelationThreshold, "1");
first = (await getLog()).length;
await page.click("#initialize");
await waitForLog("^initialized|no signals|error", first, DEMIXING_TIMEOUT);
const noSignals = await getStatus(page);
const noSignalsMessage = await page.textContent('.step[data-step="initialization"] .step-message.error');
check(
    "an initialization without signals shows its error in the status and in its card",
    /^no signals: /.test(noSignals) && noSignalsMessage !== "" && (await page.isDisabled("#demix")),
    noSignals
);
await page.fill(madCorrelationThreshold, madDefault);

// the initialization, then a new one before the pass, which replaces the image and the signals of the first one
first = (await getLog()).length;
await page.click("#initialize");
await waitForLog("^initialized|no signals|error", first, DEMIXING_TIMEOUT);
const initialized = await getStatus(page);
check("the initialization ends", /^initialized, \d+ signals$/.test(initialized), initialized);
const initializationLog = (await getLog()).slice(first);
const initializationBars = initializationLog.map(({ bars }) => bars.initialization);
check("the progress bar moves without a value during the initialization", initializationBars.includes("moving"));
// the windows of the local correlation image, with the bands that the GPU has run as the value of the progress bar,
// then the pure superpixels
const windowEntries = initializationLog.filter(({ status }) =>
    /^initializing: local correlation image, window \d+ of \d+\.\.\.$/.test(status)
);
check(
    "the initialization shows the windows of the local correlation image with a value, then the pure superpixels",
    windowEntries.some(({ bars }) => /^[\d.]+\/\d+$/.test(bars.initialization)) &&
        initializationLog.some(({ status }) => status === "initializing: pure superpixels..."),
    [...new Set(initializationLog.map(({ status }) => status))].join(" / ")
);
// the run of the demixing after the initialization: the filtered demixing of the one-photon pipeline
const nextDemixing = onePhoton ? "#demix-filtered" : "#demix";
check(`${nextDemixing.slice(1)} is enabled`, await page.isEnabled(nextDemixing));
first = (await getLog()).length;
await page.click("#initialize");
await waitForLog("^initialized|no signals|error", first, DEMIXING_TIMEOUT);
const initializedAgain = await getStatus(page);
// all images: the movie, for a raw movie its motion corrected frames, the compressed, AC, residual and fluctuating
// background frames, the local correlation image of the initialization, and for the one-photon pipeline the frames
// without the global signal and the highpassed, AC, residual and fluctuating background frames of the filtered demixing
const nImages = (raw ? 7 : 6) + (onePhoton ? 5 : 0);
const nInitialized = await countImages();
check(
    "a new initialization replaces the last one",
    initializedAgain === initialized && nInitialized === nImages,
    `${initializedAgain}, ${nInitialized} images`
);
check(
    "the initialization shows its tab, with the local correlation image",
    (await isSelected("initialization")) && (await getColorbars()).length === 1
);
// the correlation window frames of the card: off, windows of 10,000 frames only for a movie of more than 20,000
// frames; on with half the frames, windows that overlap by half, with a new demixer; off again, the signals of the
// first initialization. The number of windows of getWindowStarts, and the n of "window i of n" of the last window
const countWindows = (n, window) => {
    if (n <= window) {
        return 1;
    }
    const step = Math.floor(window / 2);
    const count = Math.floor((n - window) / step) + 1;
    return (count - 1) * step + window === n ? count : count + 1;
};
const getWindowCount = (log) => {
    const statuses = log.map(({ status }) => /window \d+ of (\d+)\.\.\.$/.exec(status)).filter((match) => match);
    return statuses.length > 0 ? Number(statuses.at(-1)[1]) : 0;
};
const windowField = getField("initialization", "windowFrames");
// the initialization with the value of the field, null with its switch off: its status and its number of windows
const initializeWithWindow = async (frames) => {
    await page.evaluate(() => {
        document.querySelector('.step[data-step="initialization"] details.advanced').open = true;
    });
    if (frames === null) {
        await page.uncheck(`${windowField} input.switch`);
    } else {
        await page.check(`${windowField} input.switch`);
        await page.fill(`${windowField} input[type="number"]`, String(frames));
    }
    const start = (await getLog()).length;
    await page.click("#initialize");
    await waitForLog("^initialized|no signals|error", start, DEMIXING_TIMEOUT);
    return [await getStatus(page), getWindowCount((await getLog()).slice(start))];
};
const halfWindow = Math.max(100, Math.floor(nFrames / 2));
const [windowedStatus, windowedCount] = await initializeWithWindow(halfWindow);
const [unwindowedStatus, unwindowedCount] = await initializeWithWindow(null);
const defaultCount = nFrames > 20000 ? countWindows(nFrames, 10000) : 1;
check(
    "the correlation window frames give the windows of the local correlation image, and off its default windows",
    getWindowCount(initializationLog) === defaultCount &&
        /^initialized, \d+ signals$/.test(windowedStatus) &&
        windowedCount === countWindows(nFrames, halfWindow) &&
        unwindowedStatus === initialized &&
        unwindowedCount === defaultCount,
    `${getWindowCount(initializationLog)} windows by default; ${windowedCount} of ${halfWindow} frames, ` +
        `${windowedStatus}; ${unwindowedCount} off again, ${unwindowedStatus}`
);
// the initialization after the error freed the GPU memory and showed the compression again, with the region
await page.click("#tab-compression");
const keptRegion = await getRegionPlot();
check(
    "the region and its traces stay for a new run of a later step",
    keptRegion.title === lassoRegion.title && hasTraces(keptRegion),
    keptRegion.title
);
await page.click("#tab-initialization");
// the sliders of the squares of the superpixels: their radius, then their alpha
const smallSquares = await page.locator("#canvas").screenshot();
await page.locator("#superpixel-radius").fill("5");
await page.waitForTimeout(300);
const largeSquares = await page.locator("#canvas").screenshot();
await page.locator("#superpixel-alpha").fill("0.5");
await page.waitForTimeout(300);
const paleSquares = await page.locator("#canvas").screenshot();
check(
    "the sliders set the radius and the alpha of the squares of the superpixels",
    !largeSquares.equals(smallSquares) &&
        !paleSquares.equals(largeSquares) &&
        (await page.textContent("#superpixel-radius-value")) === "5 px",
    await page.textContent("#superpixel-alpha-value")
);

// the filtered demixing of the one-photon pipeline: its passes on the highpassed compression, and its tab with the
// highpassed, AC and residual frames
if (onePhoton) {
    first = (await getLog()).length;
    await page.click("#demix-filtered");
    await waitForLog("^filtered demixing|no signals|error", first, DEMIXING_TIMEOUT);
    const filteredDemixed = await getStatus(page);
    check("the filtered demixing ends", /^filtered demixing, \d+ signals$/.test(filteredDemixed), filteredDemixed);
    const passes = new Set(
        (await getLog())
            .slice(first)
            .map(({ status }) => /^pass (\d+ of \d+): /.exec(status)?.[1])
            .filter((pass) => pass !== undefined)
    );
    const filteredTitles = await page.evaluate(() =>
        [...document.querySelectorAll(".image-title")].map((title) => title.textContent)
    );
    check(
        "the filtered demixing shows its passes and its tab, with the highpassed, AC and residual frames",
        (await isSelected("filtered-demixing")) &&
            filteredTitles.join() === "Highpassed,Demixed reconstruction,Residual" &&
            passes.has("1 of 2"),
        `${[...passes].join(", ")}; ${filteredTitles.join(", ")}`
    );
}

// the pass, or the passes of the demixing of the one-photon pipeline. While it runs, its tab shows its frames, without
// interactions: no pointer on the images, a disabled slider
first = (await getLog()).length;
await page.click("#demix");
await waitForLog("iteration \\d+", first, DEMIXING_TIMEOUT);
const lockedTab = await page.evaluate(() => ({
    colorbars: [...document.querySelectorAll(".colorbar")].filter((colorbar) => !colorbar.hidden).length,
    locked: document.getElementById("viewer").classList.contains("locked"),
    pointer: getComputedStyle(document.getElementById("images")).pointerEvents,
    slider: document.getElementById("slider").disabled,
}));
await waitForLog("^demixed|no signals|error", first, DEMIXING_TIMEOUT);
const unlocked = await page.evaluate(() => !document.getElementById("viewer").classList.contains("locked"));
check(
    "the tab of the demixing shows its frames while it runs, without interactions, and the interactions after it",
    lockedTab.colorbars > 0 && lockedTab.locked && lockedTab.pointer === "none" && lockedTab.slider && unlocked,
    JSON.stringify({ lockedTab, unlocked })
);
const demixed = await getStatus(page);
check("the pass ends", /^demixed, \d+ signals$/.test(demixed), demixed);
const log = (await getLog()).slice(first);
const bars = log.map((entry) => entry.bars.demixing);
const counts = bars.filter((bar) => /^\d+\/\d+$/.test(bar)).map((bar) => bar.split("/").map(Number));
const last = counts.at(-1) ?? [0, 0];
check("the progress bar counts the iterations to the end", counts.length > 0 && last[0] === last[1], last.join("/"));
check("the progress bar disappears at the end", bars.at(-1) === "hidden");
check(
    "the status shows the iterations",
    log.some(({ status }) => /^(pass \d+ of \d+: )?iteration \d+, \d+ signals/.test(status))
);
check("the card of the demixing is done", (await getStatuses()).demixing === "done");
const maxSwitch = await checkProjectionSwitch("max", "residual");
check(
    "the max switch of the residual shows its max projection with its range, and the frames again",
    maxSwitch.label === "max" && maxSwitch.changed && maxSwitch.restored,
    JSON.stringify(maxSwitch)
);
const resultsDownload = page.waitForEvent("download");
await page.click("#export-demixing");
const savedResults = await resultsDownload;
const resultsPath = join(downloads, savedResults.suggestedFilename());
await savedResults.saveAs(resultsPath);
check(
    "export of the demixing downloads masknmf's HDF5 file of its results",
    resultsPath.endsWith(`_${onePhoton ? "1p" : "2p"}_results.hdf5`) &&
        readFileSync(resultsPath).subarray(0, 8).equals(HDF5_SIGNATURE),
    `${savedResults.suggestedFilename()}, ${statSync(resultsPath).size} bytes`
);

// the tab of the demixing: the compressed, AC and residual frames, each with its colorbar at its right, and the box of
// the plots of the chosen signals, empty before a choice
const colorbars = await getColorbars();
const acIndex = 1;
check(
    "the demixing shows its tab, with 3 images with a colorbar each and the signal plots",
    (await isSelected("demixing")) &&
        colorbars.length === 3 &&
        (await page.evaluate(() => !document.getElementById("signal-plots").hidden)),
    `${colorbars.length} images`
);
const demixingTitles = await page.evaluate(() =>
    [...document.querySelectorAll(".image-title")].map((title) => title.textContent)
);
// the contours over the compressed frames, the first image
const compressedRect = await getImageRect(0);
const withContours = await page.screenshot({ clip: compressedRect });
await page.click("#show-contours");
await page.waitForTimeout(300);
const withoutContours = await page.screenshot({ clip: compressedRect });
await page.click("#show-contours");
check(
    "the demixing has its titles, and the contour switch hides the contours, also over the compressed frames",
    demixingTitles.join() === "Compressed,Demixed reconstruction,Residual" && !withoutContours.equals(withContours),
    demixingTitles.join(", ")
);
// the movie options: their button opens their menu, whose switches choose the images of the demixing, the fluctuating
// background after the residual; the last switch that is on cannot be turned off; Escape closes the menu
const readTitles = () =>
    page.evaluate(() => [...document.querySelectorAll(".image-title")].map((title) => title.textContent).join());
await page.click("#movie-options-button");
const menuOpened = await page.evaluate(() => !document.getElementById("movie-options").hidden);
await page.click("#movie-background");
const withBackground = await readTitles();
for (const id of ["movie-compressed", "movie-ac", "movie-residual"]) {
    await page.click(`#${id}`);
}
const backgroundOnly = await readTitles();
const lastDisabled = await page.evaluate(() => document.getElementById("movie-background").disabled);
for (const id of ["movie-compressed", "movie-ac", "movie-residual", "movie-background"]) {
    await page.click(`#${id}`);
}
const restoredTitles = await readTitles();
await page.keyboard.press("Escape");
const menuClosed = await page.evaluate(() => document.getElementById("movie-options").hidden);
check(
    "the movie options choose the images of the demixing, with the fluctuating background, and keep one",
    menuOpened &&
        withBackground === "Compressed,Demixed reconstruction,Residual,Fluctuating background" &&
        backgroundOnly === "Fluctuating background" &&
        lastDisabled &&
        restoredTitles === "Compressed,Demixed reconstruction,Residual" &&
        menuClosed,
    `${withBackground}; ${backgroundOnly}; ${restoredTitles}`
);
// the crosshair: with its switch, the pointer over an image puts it at the pixel under the pointer in all images, give
// or take a row and a column where the pointer is coarser than the pixels, and the row and the column of the pixel in
// its label at the top right of the image under the pointer; both go when the pointer leaves the images, and without
// the switch
const getCrosshair = () => page.evaluate(() => document.getElementById("images").dataset.crosshair ?? "");
const getCrosshairLabel = () =>
    page.evaluate(() => {
        const label = document.getElementById("crosshair-pixel");
        const { left, right, top } = label.getBoundingClientRect();
        return { hidden: label.hidden, text: label.textContent, left, right, top };
    });
const crossImage = await getImageRect(1);
const [crossCol, crossRow] = [Math.floor(movieWidth / 3), Math.floor(movieHeight / 4)];
const moveToCross = () =>
    page.mouse.move(
        crossImage.x + ((crossCol + 0.5) / movieWidth) * crossImage.width,
        crossImage.y + ((crossRow + 0.5) / movieHeight) * crossImage.height
    );
await moveToCross();
const crosshairWithout = await getCrosshair();
const labelWithout = await getCrosshairLabel();
const plainCompressed = await page.screenshot({ clip: await getImageRect(0) });
await page.click("#crosshair");
await moveToCross();
const crosshairPixel = await getCrosshair();
const crossLabel = await getCrosshairLabel();
const crossedCompressed = await page.screenshot({ clip: await getImageRect(0) });
await page.mouse.move(crossImage.x + crossImage.width / 2, crossImage.y - 30);
const crosshairLeft = await getCrosshair();
const labelLeft = await getCrosshairLabel();
await page.click("#crosshair");
const [shownCol, shownRow] = crosshairPixel.split(",").map(Number);
check(
    "the crosshair follows the pointer in all images, with its switch only",
    crosshairWithout === "" &&
        Math.abs(shownCol - crossCol) <= 1 &&
        Math.abs(shownRow - crossRow) <= 1 &&
        !crossedCompressed.equals(plainCompressed) &&
        crosshairLeft === "",
    `${crosshairPixel}, expected ${crossCol},${crossRow}`
);
const crossImageRight = crossImage.x + crossImage.width;
check(
    "the label of the crosshair gives its row and column at the top right of the image under the pointer",
    labelWithout.hidden &&
        !crossLabel.hidden &&
        crossLabel.text === `row ${shownRow}, col ${shownCol}` &&
        crossLabel.left > crossImage.x &&
        crossLabel.right < crossImageRight &&
        crossLabel.right > crossImageRight - 10 &&
        crossLabel.top >= crossImage.y &&
        crossLabel.top < crossImage.y + 10 &&
        labelLeft.hidden,
    `"${crossLabel.text}", right ${crossLabel.right - crossImageRight}, top ${crossLabel.top - crossImage.y}`
);
const canvas = await page.locator("#canvas").boundingBox();
// the handles of a colorbar at the ends of the range, before any change
const barHeight = Math.max(50, canvas.height - 2 * PADDING - 2 * LINE_HEIGHT);
const getHandleX = (i) => colorbars[i].left + colorbars[i].width - PADDING - HANDLE_OVERHANG - BAR_WIDTH / 2;
const vmaxY = canvas.y + PADDING + LINE_HEIGHT + barHeight / 12;
const vminY = canvas.y + PADDING + LINE_HEIGHT + (11 / 12) * barHeight;

const movieImage = await page.screenshot({ clip: await getImageRect(0) });
await page.mouse.move(getHandleX(0), vmaxY);
await page.mouse.down();
await page.mouse.move(getHandleX(0), vmaxY + barHeight / 3, { steps: 5 });
await page.mouse.up();
await page.waitForTimeout(300);
const brighterImage = await page.screenshot({ clip: await getImageRect(0) });
check("a drag of the vmax handle changes its image", !movieImage.equals(brighterImage));

// the value of the vmin handle of the AC image is below the handle and ends 3 pixels left of it: a point 8 pixels
// into the value
await page.mouse.dblclick(getHandleX(acIndex) - BAR_WIDTH / 2 - HANDLE_OVERHANG - 3 - 8, vminY + 6);
const typed = await page.evaluate(() => {
    const input = document.querySelector(".colorbar-input");
    return input === null ? null : input.value;
});
check("a double click on a value opens an input with it", typed !== null && Number.isFinite(Number(typed)), typed);
if (typed !== null) {
    await page.keyboard.press("Control+a");
    await page.keyboard.type(String(Number(typed) - 1));
    await page.keyboard.press("Enter");
}
check("Enter closes the input", await page.evaluate(() => document.querySelector(".colorbar-input") === null));

// the choice of signals: the first point of a grid on the AC image where a double click chooses a signal, in a subplot
// of the signal plots; then the pointer over it, Shift+double click on another signal, and the overlay switch
const getSignalPlots = () =>
    page.evaluate(() => ({
        keys: [...document.querySelectorAll("#signal-plots .line-plot-label")].map((label) => label.dataset.key),
        colors: [...document.querySelectorAll("#signal-plots .line-plot-value")].map((name) => name.style.color),
        entries: document.querySelectorAll("#signal-plots .line-plot-legend-item").length,
        highlighted: document.querySelector("#signal-plots .line-plots")?.dataset.highlighted ?? "",
    }));
const chooseAt = async (x, y, shift = false) => {
    if (shift) {
        await page.keyboard.down("Shift");
    }
    await page.mouse.dblclick(x, y);
    if (shift) {
        await page.keyboard.up("Shift");
    }
    await page.waitForTimeout(300);
    return getSignalPlots();
};
// the point of the AC image at the fractions fx and fy of its width and height, as the image shows now: the images
// shrink when the subplots of the chosen signals need their height
const atAc = async ({ fx, fy }) => {
    const ac = await getImageRect(acIndex);
    return [ac.x + fx * ac.width, ac.y + fy * ac.height];
};
const grid = [];
for (let row = 1; row < 8; row++) {
    for (let col = 1; col < 8; col++) {
        grid.push({ fx: col / 8, fy: row / 8 });
    }
}
let picked = null;
for (const point of grid) {
    const { keys } = await chooseAt(...(await atAc(point)));
    if (keys.length === 1) {
        picked = { ...point, key: keys[0] };
        break;
    }
}
check("a double click on a signal of the AC image chooses it, in a subplot", picked !== null, picked?.key);

if (picked !== null) {
    // the pointer over the chosen signal, then over its subplot
    await page.mouse.move(...(await atAc(picked)));
    await page.waitForTimeout(200);
    const overSignal = (await getSignalPlots()).highlighted;
    const plotsBox = await page.locator("#signal-plots canvas").boundingBox();
    await page.mouse.move(plotsBox.x + plotsBox.width / 2, plotsBox.y + SUBPLOT_HEIGHT / 2);
    await page.waitForTimeout(200);
    const overSubplot = (await getSignalPlots()).highlighted;
    check(
        "the pointer over a chosen signal or over its subplot highlights it",
        overSignal === picked.key && overSubplot === picked.key,
        `${overSignal}, ${overSubplot}`
    );
    // Shift+double click on the points of the grid until one more signal is chosen; on the chosen one it removes it,
    // and a Shift+double click there chooses it again
    let second = null;
    for (const point of grid) {
        const plots = await chooseAt(...(await atAc(point)), true);
        if (plots.keys.length === 2) {
            second = { ...point, plots };
            break;
        }
        if (plots.keys.length === 0) {
            await chooseAt(...(await atAc(picked)), true);
        }
    }
    check(
        "Shift+double click chooses one more signal, in a subplot below, with another color",
        second !== null && second.plots.keys[0] === picked.key && second.plots.colors[0] !== second.plots.colors[1],
        second?.plots.keys.join(", ")
    );
    if (second !== null) {
        const chosen = second.plots.keys.join();
        await page.mouse.click(...(await atAc(picked)));
        await page.waitForTimeout(300);
        const afterClick = (await getSignalPlots()).keys.join();
        await page.click("#overlay-signals");
        await page.waitForTimeout(300);
        const overlay = await getSignalPlots();
        // the pointer over the entry of the second signal in the legend
        const secondKey = second.plots.keys[1];
        await page.hover(`#signal-plots .line-plot-legend-item[data-key="${secondKey}"]`);
        await page.waitForTimeout(200);
        const overEntry = (await getSignalPlots()).highlighted;
        await page.click("#overlay-signals");
        await page.waitForTimeout(300);
        const stacked = (await getSignalPlots()).keys.join();
        check(
            "the overlay switch: one subplot with a legend whose entries highlight their signals, then a subplot each",
            overlay.keys.join() === "overlay" && overlay.entries === 2 && overEntry === secondKey && stacked === chosen,
            `${overlay.keys.join(", ")}, ${overlay.entries} entries, ${overEntry} highlighted, then ${stacked}`
        );
        // the compressed switch: the mean of the compressed movie under each trace, in the same subplots
        const plotsCanvas = page.locator("#signal-plots canvas");
        const withoutMeans = await plotsCanvas.screenshot();
        await page.click("#show-compressed");
        await page.waitForTimeout(300);
        const withMeans = await plotsCanvas.screenshot();
        const meansKeys = (await getSignalPlots()).keys.join();
        await page.click("#show-compressed");
        await page.waitForTimeout(300);
        const withoutAgain = await plotsCanvas.screenshot();
        check(
            "the compressed switch draws the mean of the compressed movie under each trace, and hides it again",
            !withMeans.equals(withoutMeans) && meansKeys === chosen && withoutAgain.equals(withoutMeans),
            meansKeys
        );
        const removed = (await chooseAt(...(await atAc(second)), true)).keys.join();
        check(
            "a click does not choose a signal, and Shift+double click on a chosen signal removes it",
            afterClick === chosen && removed === picked.key,
            `${afterClick}, then ${removed}`
        );
    }

    // pan and zoom keep the signal under the pointer, and a zoom out shows the whole field of view again
    const firstImage = await getImageRect(0);
    const moviePoint = [firstImage.x + firstImage.width / 2, firstImage.y + firstImage.height / 2];
    const wholeView = await page.screenshot({ clip: firstImage });
    // the chosen signal in the layout of now: no subplot comes or goes until the zoom out
    const [pickedX, pickedY] = await atAc(picked);
    await page.mouse.move(pickedX, pickedY);
    await page.mouse.wheel(0, -600);
    await page.waitForTimeout(300);
    const zoomed = (await chooseAt(pickedX, pickedY)).keys.join();
    check("after a zoom of 4, a double click on the signal chooses it", zoomed === picked.key, zoomed);
    // a drag towards the middle of the image, which keeps the view inside the field of view
    const [dx, dy] = [picked.fx < 0.5 ? 20 : -20, picked.fy < 0.5 ? 15 : -15];
    await page.mouse.move(pickedX, pickedY);
    await page.mouse.down();
    await page.mouse.move(pickedX + dx, pickedY + dy, { steps: 5 });
    await page.mouse.up();
    await page.waitForTimeout(300);
    const panned = (await chooseAt(pickedX + dx, pickedY + dy)).keys.join();
    check("after a pan, a double click where the signal moved chooses it", panned === picked.key, panned);
    await page.mouse.move(...moviePoint);
    await page.mouse.wheel(0, 6000);
    await page.waitForTimeout(300);
    const zoomedOut = await page.screenshot({ clip: firstImage });
    check("a zoom out shows the whole field of view again", zoomedOut.equals(wholeView));
}

// each tab shows the images of its step: the tab and its number of images
const expectedTabs = [
    ...(raw ? ["motion-correction 2"] : []),
    "compression 2",
    ...(onePhoton ? ["filters 3"] : []),
    "initialization 1",
    ...(onePhoton ? ["filtered-demixing 3"] : []),
    "demixing 3",
];
const tabImages = [];
for (const tab of expectedTabs.map((entry) => entry.split(" ")[0])) {
    await page.click(`#tab-${tab}`);
    tabImages.push(`${tab} ${(await getColorbars()).length}`);
}
check("each tab shows the images of its step", tabImages.join(", ") === expectedTabs.join(", "), tabImages.join(", "));

// the abort of a pass of the two-photon pipeline (the one-photon test movie is too short): while the pass runs, its
// button aborts it after a confirmation. Keep running lets it end; a confirmed abort shows "Aborting..." on the button
// until the GPU work of the iteration ends, then "aborted"
if (!onePhoton) {
    first = (await getLog()).length;
    await page.click("#demix");
    await page.click("#demix");
    const abortTitle = await page.textContent("#abort-dialog .dialog-title");
    await page.click("#keep-running");
    await waitForLog("^demixed|no signals|error|aborted", first, DEMIXING_TIMEOUT);
    const keptRunning = await getStatus(page);
    await page.click("#demix");
    await page.click("#demix");
    await page.click("#confirm-abort");
    const abortingText = await page.textContent("#demix");
    await waitForStatus(page, "aborted$|^demixed|error", DEMIXING_TIMEOUT);
    const abortedStatus = await getStatus(page);
    check(
        "the button of a running pass aborts it after a confirmation, and keep running lets the pass end",
        abortTitle === "Abort the demixing?" &&
            keptRunning === demixed &&
            abortingText === "Aborting..." &&
            abortedStatus === "Demixing aborted" &&
            (await getStatuses()).demixing === "aborted",
        `${abortTitle}; ${keptRunning}; ${abortingText}; ${abortedStatus}`
    );
}

// a new run of the pass frees the GPU memory, shows the steps before it again, initializes again with the values of
// the last initialization and gives the same signals, also after an abort; the demixing of the one-photon pipeline
// starts again from the signals of the filtered demixing, and its initialization shows its local correlation image
// again
first = (await getLog()).length;
await page.click("#demix");
await waitForLog("^demixed|no signals|error", first, DEMIXING_TIMEOUT);
const demixedAgain = await getStatus(page);
const nAgain = await countImages();
check(
    "a new run of the pass gives the same signals",
    demixedAgain === demixed && nAgain === nImages,
    `${demixedAgain}, ${nAgain} images`
);

// the deconvolution of the signals of the pass, oasis's deconvolve, in the tab of the demixing: its card done with the
// median of the decay times that it estimates, the fit and the spikes of a chosen signal in its subplot, and the group
// of the deconvolution in the HDF5 file of the results; then a new run with a given decay time, which keeps the
// demixing, its signals and the chosen signal
first = (await getLog()).length;
await page.click("#deconvolve");
await waitForLog("^deconvolved|error", first, DEMIXING_TIMEOUT);
const deconvolved = await getStatus(page);
const decayMessage = await page.textContent('.step[data-step="deconvolution"] .step-message');
check(
    "the deconvolution ends in the tab of the demixing, with the median decay time in its card",
    deconvolved === demixed.replace("demixed", "deconvolved") &&
        (await isSelected("demixing")) &&
        (await getStatuses()).deconvolution === "done" &&
        /^median decay time \d+\.\d{2} s$/.test(decayMessage),
    `${deconvolved}; ${decayMessage}`
);
const getSeriesNames = async () =>
    (
        await page.evaluate(() =>
            [...document.querySelectorAll("#signal-plots .line-plot-value")].map((name) => name.textContent)
        )
    ).join();
let deconvolvedKey = null;
for (const point of grid) {
    const { keys } = await chooseAt(...(await atAc(point)));
    if (keys.length === 1) {
        deconvolvedKey = keys[0];
        break;
    }
}
const seriesNames = await getSeriesNames();
check(
    "the subplot of a chosen signal shows its trace, its fit and its spikes",
    deconvolvedKey !== null && seriesNames === `signal ${deconvolvedKey},fit,spikes`,
    seriesNames
);
const deconvolutionDownload = page.waitForEvent("download");
await page.click("#export-demixing");
const savedDeconvolution = await deconvolutionDownload;
const deconvolutionPath = join(downloads, `deconvolved${savedDeconvolution.suggestedFilename()}`);
await savedDeconvolution.saveAs(deconvolutionPath);
check(
    "export of the demixing after the deconvolution adds the group of the deconvolution to the HDF5 file",
    readFileSync(deconvolutionPath).includes("Deconvolution"),
    `${statSync(deconvolutionPath).size} bytes`
);
await page.click(`${getField("deconvolution", "decayTime")} input.switch`);
first = (await getLog()).length;
await page.click("#deconvolve");
await waitForLog("^deconvolved|error", first, DEMIXING_TIMEOUT);
const givenDeconvolved = await getStatus(page);
const givenStatuses = await getStatuses();
const givenKeys = (await getSignalPlots()).keys.join();
const givenNames = await getSeriesNames();
check(
    "a new deconvolution with a given decay time keeps the demixing, its signals and the chosen signal",
    givenDeconvolved === deconvolved &&
        givenStatuses.demixing === "done" &&
        givenStatuses.deconvolution === "done" &&
        (await countImages()) === nImages &&
        givenKeys === deconvolvedKey &&
        givenNames === seriesNames,
    `${givenDeconvolved}; ${givenKeys}; ${givenNames}`
);
// AR(2) with the times estimated (the WASM module in Web Workers): the rise time shows only with a given decay time
await page.click('#deconvolution-model [data-value="AR(2)"]');
const riseShown = await page.isVisible(getField("deconvolution", "riseTime"));
await page.click(`${getField("deconvolution", "decayTime")} input.switch`);
const riseHidden = await page.isHidden(getField("deconvolution", "riseTime"));
first = (await getLog()).length;
await page.click("#deconvolve");
await waitForLog("^deconvolved|error", first, DEMIXING_TIMEOUT);
const ar2Deconvolved = await getStatus(page);
const ar2Message = await page.textContent('.step[data-step="deconvolution"] .step-message');
check(
    "AR(2) deconvolves the signals with their decay and rise times estimated, in the subplot of the chosen signal",
    riseShown &&
        riseHidden &&
        ar2Deconvolved === deconvolved &&
        /^median decay time \d+\.\d{2} s, rise time \d+\.\d{2} s$/.test(ar2Message) &&
        (await getSeriesNames()) === seriesNames,
    `${ar2Deconvolved}; ${ar2Message}`
);

// a drop of a movie clears the movie before: the same movie again, after a window of the rolling mean of 5 frames,
// which the new movie sets back to 1
await page.evaluate(() => {
    document.getElementById("rolling-window").value = "5";
});
const reopened = await openMovie();
const cleared = await page.evaluate(() => ({
    colorbars: document.querySelectorAll(".colorbar").length,
    demix: document.getElementById("demix").disabled,
    statuses: [...document.querySelectorAll("#steps .step")].map((card) => card.dataset.status),
    plots: document.querySelectorAll("#region-plots .line-plot-label, #signal-plots .line-plot-label").length,
    rollingWindow: document.getElementById("rolling-window").value,
}));
check(
    "a new movie sets the window of the rolling mean back to 1",
    cleared.rollingWindow === "1",
    cleared.rollingWindow
);
check(
    "a new drop clears the movie, the region and the chosen signals, and opens the new movie",
    / frames of \d+ x \d+ pixels$/.test(reopened) &&
        cleared.colorbars === 1 &&
        cleared.demix &&
        cleared.plots === 0 &&
        cleared.statuses.every((status) => status === "not run" || status === "skipped"),
    `${reopened}, ${cleared.colorbars} colorbar, ${cleared.plots} subplots, ${cleared.statuses.join(", ")}`
);
if (raw) {
    check(
        "the shifts of the movie before are gone",
        (await isSelected("motion-correction")) && (await page.isHidden("#shift-plots"))
    );
}

// the usage counts of this page: the two drops of the movie with its kind and its rounded size, their starts, an end
// for each click on a run button, the initialization without signals and the aborted pass; no other event, and no
// name of the movie
const events = await page.evaluate(() => window.analyticsEvents);
const roundTo = (n, step) => Math.round(n / step) * step;
const movieEvent = JSON.stringify({
    movie: raw ? "raw" : "motion corrected",
    fov: `${roundTo(movieHeight, 100)} x ${roundTo(movieWidth, 100)}`,
    frames: roundTo(nFrames, 500),
});
const endNames = ["run done", "run error", "run aborted", "run no signals"];
const getEvents = (name, step) =>
    events.filter((event) => event.name === name && (step === undefined || event.data?.step === step));
const unended = [...new Set(getEvents("run").map(({ data }) => data.step))].filter(
    (step) => getEvents("run", step).length !== endNames.reduce((n, name) => n + getEvents(name, step).length, 0)
);
const pipelineName = onePhoton ? "1p" : "2p";
check(
    "the usage counts hold the movies, their starts and the end of each run, and no name of the movie",
    getEvents("movie opened").length === 2 &&
        getEvents("movie opened").every(({ data }) => JSON.stringify(data) === movieEvent) &&
        getEvents("start").length === 2 &&
        events.every(({ name, data }) => name === "movie opened" || data.pipeline === pipelineName) &&
        unended.length === 0 &&
        getEvents("run no signals", "initialization").length > 0 &&
        (onePhoton || getEvents("run aborted", "demixing").length > 0) &&
        events.every(({ name }) => ["run", ...endNames, "movie opened", "start"].includes(name)) &&
        !JSON.stringify(events).includes(basename(MOVIE)),
    `${events.length} events: ${[...new Set(events.map(({ name }) => name))].join(", ")}; unended: ${unended}`
);

// the page in a new Firefox, with the stored kernel configs of the page before, so that it does not tune again. Firefox
// frees the GPU memory of a page only when it collects the objects of the page, some time after a reload: fast reloads
// lost the device on an RTX 3080, whose MAP_WRITE heap holds about 96 MiB. A closed Firefox frees all its GPU memory.
const openNewFirefox = async () => {
    // the stored kernel configs and colormaps of the images
    const configs = await page.evaluate(() =>
        Object.entries(localStorage).filter(([key]) => key.startsWith("kernel-config ") || key === "image-colormaps")
    );
    await browser.close();
    browser = await launchFirefox();
    page = await newPage(browser, { bindingGib: Number(BINDING_GIB), workgroupKib: Number(WORKGROUP_KIB), errors });
    await page.addInitScript((entries) => {
        // a document without storage, such as about:blank, throws
        try {
            entries.forEach(([key, value]) => localStorage.setItem(key, value));
        } catch {}
    }, configs);
    const start = Date.now();
    await page.goto(PAGE_URL ?? `${server.url}js/`);
    await page.waitForSelector("#tuning:not([disabled])", { timeout: TUNING_TIMEOUT });
    return (Date.now() - start) / 1000;
};

// the status and the text after it of the card of the motion correction
const getCorrectionChip = () => page.textContent('.step[data-step="motionCorrection"] .chip');

// a raw movie in a new Firefox: the drop of the HDF5 file gives the shifts of the run of the motion correction; in
// another new Firefox, the compression without a run of the motion correction estimates them in the compression; in a
// third one, a start with the compression compresses the raw movie as it is
if (raw) {
    const loadSeconds = await openNewFirefox();
    check("a new Firefox with the stored configs does not tune", loadSeconds < 5, `${loadSeconds.toFixed(1)} s`);
    await openMovie();
    await openColormapMenu(await page.locator(".colorbar:not([hidden])").first().boundingBox());
    const storedColormap = await page.evaluate(
        () => document.querySelector('.colormap-item[aria-checked="true"]')?.dataset.colormap
    );
    await page.keyboard.press("Escape");
    check("a new Firefox shows the movie with its stored colormap", storedColormap === "viridis", storedColormap);
    await dropFile(page, savedPath);
    await waitForStatus(page, "motion correction of|error", OPEN_TIMEOUT);
    const loaded = await getStatus(page);
    check("a drop of the HDF5 file loads the motion correction", / correction of \d+ frames$/.test(loaded), loaded);
    const loadedShifts = await getShiftsPicture();
    check("the loaded shifts are those of the run", loadedShifts.equals(correctedShifts));
    const loadedChip = await getCorrectionChip();
    check("the card of the motion correction is done, loaded", loadedChip === "done · loaded", loadedChip);

    await openNewFirefox();
    await openMovie();
    await chooseKind(MOTION_CORRECTION);
    await page.click("#compress");
    await waitForStatus(page, "^compressed|error", COMPRESSION_TIMEOUT);
    const estimated = await getStatus(page);
    const estimatedEnds = /^compressed, rank \d+$/.test(estimated);
    check("the compression without a run of the motion correction ends", estimatedEnds, estimated);
    const nShown = await countImages();
    // the movie, the motion corrected frames, and the compressed, AC, residual and fluctuating background frames
    check("the motion corrected image shows after the compression", nShown === 6, `${nShown} images`);
    await page.click("#tab-motion-correction");
    const estimatedShifts = await getShiftsPicture();
    const sameShifts = estimatedShifts.equals(correctedShifts);
    check("the compression estimates the shifts of the run of the motion correction", sameShifts);
    const estimatedChip = await getCorrectionChip();
    const inCompression = estimatedChip === "done · in the compression";
    check("the card of the motion correction is done in the compression", inCompression, estimatedChip);

    await openNewFirefox();
    await openMovie("compression");
    check("a start with the compression skips the motion correction", (await getCorrectionChip()) === "skipped");
    if (!onePhoton) {
        // a confirmed abort stops the compression at its next row group; the card shows "aborted"
        await page.click("#compress");
        await page.click("#compress");
        await page.click("#confirm-abort");
        await waitForStatus(page, "aborted$|^compressed|error", COMPRESSION_TIMEOUT);
        const compressionAborted = await getStatus(page);
        check(
            "a confirmed abort stops a compression",
            compressionAborted === "Compression aborted" && (await getStatuses()).compression === "aborted",
            compressionAborted
        );
    }
    await page.click("#compress");
    await waitForStatus(page, "^compressed|error", COMPRESSION_TIMEOUT);
    const asItIs = await getStatus(page);
    check("the compression of the raw movie as it is ends", /^compressed, rank \d+$/.test(asItIs), asItIs);
    const nWithout = await countImages();
    check(
        "the compression of the raw movie as it is shows no motion correction",
        nWithout === 5 && (await page.isHidden("#tab-motion-correction")) && (await page.isHidden("#shift-plots")),
        `${nWithout} images`
    );
    // the trace before the compression from the raw rows of the file
    const rawImage = await getImageRect(0);
    await page.mouse.click(rawImage.x + rawImage.width / 2, rawImage.y + rawImage.height / 2);
    await waitForStatus(page, "^the traces of a region|error", COMPRESSION_TIMEOUT);
    const rawPixel = await getRegionPlot();
    check(
        "a pixel of the raw movie as it is has its traces before and after the compression",
        rawPixel.title === "1 pixel" && hasTraces(rawPixel),
        `${rawPixel.title}: ${rawPixel.values.join(", ")}`
    );
}
// the out-of-core compression with V in its file, in a new Firefox, with the out-of-core switches of the steps after
// it on. The compressed frames come from the file: another frame changes the compressed image, and a pixel has its
// traces before and after the compression. Then the steps after the compression run out of core, and the export of the
// results downloads their HDF5 file
await openNewFirefox();
await openMovie(raw ? "compression" : undefined);
for (const step of readsVSteps) {
    await page.check(`.step[data-step="${step}"] .field[data-key="outOfCore"] input[type="checkbox"]`);
}
await page.check("#out-of-core");
const inFile = await compressOutOfCore();
const fileImage = await getImageRect(1);
const firstFrame = await page.screenshot({ clip: fileImage });
const middleFrame = Math.floor(nFrames / 2);
await page.evaluate((index) => {
    const slider = document.getElementById("slider");
    slider.value = String(index);
    slider.dispatchEvent(new Event("input"));
}, middleFrame);
await waitForFrame(middleFrame);
const otherFrame = await page.screenshot({ clip: await getImageRect(1) });
check(
    "with V in its file, another frame changes the compressed image, and the step after the compression can run",
    /^compressed out of core, rank \d+$/.test(inFile) &&
        (await getColorbars()).length === 2 &&
        !otherFrame.equals(firstFrame) &&
        (await page.isEnabled(nextRunId)),
    inFile
);
const fileInput = await getImageRect(0);
await page.mouse.click(fileInput.x + fileInput.width / 2, fileInput.y + fileInput.height / 2);
await waitForStatus(page, "^the traces of a region|error", COMPRESSION_TIMEOUT);
const filePixel = await getRegionPlot();
check(
    "with V in its file, a pixel has its traces before and after the compression",
    filePixel.title === "1 pixel" && hasTraces(filePixel),
    `${filePixel.title}: ${filePixel.values.join(", ")}`
);
// the steps after the compression out of core, the filters writing their file of V, and the export
const runOutOfCore = async (id, pattern) => {
    await page.click(id);
    await waitForStatus(page, `${pattern}|error|no signals`, DEMIXING_TIMEOUT);
    return getStatus(page);
};
const outOfCoreStatuses = [];
if (onePhoton) {
    outOfCoreStatuses.push(await runOutOfCore("#filter", "^filtered the compression"));
}
const filesAfterFilters = (await getVFiles()).map(([name]) => name).sort();
outOfCoreStatuses.push(await runOutOfCore("#initialize", "^initialized"));
if (onePhoton) {
    outOfCoreStatuses.push(await runOutOfCore("#demix-filtered", "^filtered demixing"));
}
outOfCoreStatuses.push(await runOutOfCore("#demix", "^demixed"));
const outOfCoreDownload = page.waitForEvent("download", { timeout: DEMIXING_TIMEOUT });
await page.click("#export-demixing");
const outOfCoreResults = await outOfCoreDownload;
const outOfCoreResultsPath = join(downloads, `out_of_core_${outOfCoreResults.suggestedFilename()}`);
await outOfCoreResults.saveAs(outOfCoreResultsPath);
check(
    "with V in its file, the steps after the compression run out of core, and the export downloads their HDF5 file",
    outOfCoreStatuses.every((status) => !/^error|^no signals/.test(status)) &&
        /^demixed, \d+ signals$/.test(outOfCoreStatuses.at(-1)) &&
        JSON.stringify(filesAfterFilters) === JSON.stringify(onePhoton ? ["v.bin", "v_highpassed.bin"] : ["v.bin"]) &&
        readFileSync(outOfCoreResultsPath).subarray(0, 8).equals(HDF5_SIGNATURE),
    `${outOfCoreStatuses.join("; ")}; files ${filesAfterFilters}; ${statSync(outOfCoreResultsPath).size} bytes`
);
// with the switch of the compression off, a compression in the GPU memory whose next step runs out of core by its
// switch writes its V into the file of V (OutOfCoreCompression.fromCompression), from which another pixel has its
// traces after the compression
await page.uncheck("#out-of-core");
await page.click("#compress");
await waitForStatus(page, "^compressed, rank|error", COMPRESSION_TIMEOUT);
const converted = await getStatus(page);
const convertedRank = Number(/rank (\d+)/.exec(converted)?.[1]);
const convertedFiles = await getVFiles();
const convertedInput = await getImageRect(0);
await page.mouse.click(convertedInput.x + convertedInput.width / 3, convertedInput.y + convertedInput.height / 3);
await waitForStatus(page, "^the traces of a region|error", COMPRESSION_TIMEOUT);
const convertedPixel = await getRegionPlot();
check(
    "a compression in the GPU memory whose next step runs out of core writes its V into the file of V, from which " +
        "a pixel has its traces before and after the compression",
    /^compressed, rank \d+$/.test(converted) &&
        convertedFiles.length === 1 &&
        convertedFiles[0][0] === "v.bin" &&
        convertedFiles[0][1] === 4 * nFrames * convertedRank &&
        convertedPixel.title === "1 pixel" &&
        hasTraces(convertedPixel),
    `${converted}; ${JSON.stringify(convertedFiles)}; ${convertedPixel.title}`
);

// the size check of the start dialog on SMALL_MOVIE: the error dialog and a disabled start for the one-photon pipeline
// from the motion correction, then an enabled start for the two-photon pipeline
if (SMALL_MOVIE !== undefined) {
    await dropFile(page, SMALL_MOVIE);
    await page.waitForSelector("#start-dialog[open]", { timeout: OPEN_TIMEOUT });
    await page.fill("#start-frame-rate", "10");
    // a raw movie starts with the motion correction
    await page.click("#start-one-photon");
    // the headings of the sections of the open error dialog: the size error is the last one, after the errors of the
    // page, which the check of the errors of the page reports
    const sizeError = await page.evaluate(() => {
        const dialog = document.getElementById("error-dialog");
        const headings = [...dialog.querySelectorAll(".error-heading")].map((heading) => heading.textContent);
        return dialog.open ? (headings.at(-1) ?? "") : "";
    });
    const tooSmall = sizeError.startsWith("This movie is too small for the one-photon pipeline");
    check(
        "a movie too small for the pipeline opens the error dialog and cannot start",
        tooSmall && (await page.isDisabled("#start")),
        sizeError
    );
    await page.click("#close-error");
    await page.click("#start-two-photon");
    check("a movie large enough for the pipeline can start", await page.isEnabled("#start"));
}

rmSync(downloads, { recursive: true });

check("no errors in the page", errors.length === 0, errors.slice(0, 3).join(" | "));
await browser.close();
if (server !== null) {
    server.close();
}
report();
