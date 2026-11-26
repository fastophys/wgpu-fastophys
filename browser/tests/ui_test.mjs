// The UI of the browser version on a movie, in a headed Firefox with WebGPU: the tuning of the kernels at the first
// visit, the drop of the movie, the compression and its steps, the demixing and its progress bar, the colorbars, the
// selection of a signal, pan and zoom, and a drop of the movie again, which clears the page. For a raw movie also its
// motion correction: "motion correct", the motion corrected image, the shifts, the save of the HDF5 file and its drop
// in a new Firefox, and "compress" without "motion correct" in another new Firefox. Usage, from the root of the
// repository:
//
//     MOVIE=movie.tif [DATASET=/mov] [FRAME_RATE=20] [POWER=low-power] [MOTION_CORRECTION=rigid] [BINDING_GIB=1] \
//         [WORKGROUP_KIB=32] [URL=url] node browser/tests/ui_test.mjs
//
// MOVIE is a movie or a raw movie as ../CLAUDE.md describes them: a TIFF or HDF5 file, or a zarr folder. DATASET is the
// path of the array in an HDF5 file or a zarr folder with several arrays. FRAME_RATE is needed if the file gives none.
// POWER chooses the entry of the device menu by its value, "high-performance" or "low-power", the first entry by
// default. With one adapter, the menu has only the entry "high-performance". MOTION_CORRECTION chooses the entry of the
// motion correction menu for a raw movie, "rigid" (the default) or "piecewise rigid". BINDING_GIB limits the storage
// bindings, 1 by default, and WORKGROUP_KIB the workgroup memory, not by default, see helpers.mjs. The storage buffers
// of a kernel are always limited to 16, as Chrome gives them. Without URL, the test serves the repository with
// Python's http.server. With URL, it opens the page there, for example on a site of build_site.py. On Linux without a
// display, run it with xvfb-run.

import { mkdtempSync, rmSync, statSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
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
    POWER,
    MOTION_CORRECTION = "rigid",
    BINDING_GIB = "1",
    WORKGROUP_KIB = "0",
    URL: PAGE_URL,
} = process.env;
if (MOVIE === undefined) {
    console.error("set MOVIE to the path of a movie: a TIFF or HDF5 file, or a zarr folder");
    process.exit(2);
}
// the longest times of the steps, in ms
const TUNING_TIMEOUT = 5 * 60 * 1000;
const OPEN_TIMEOUT = 10 * 60 * 1000;
const MOTION_CORRECTION_TIMEOUT = 60 * 60 * 1000;
const COMPRESSION_TIMEOUT = 60 * 60 * 1000;
const DEMIXING_TIMEOUT = 60 * 60 * 1000;
// the layout of colorbar.js in CSS pixels: padding, line height, handle overhang, bar width
const [PADDING, LINE_HEIGHT, HANDLE_OVERHANG, BAR_WIDTH] = [8, 17, 3, 16];

const { check, report } = createChecks();
const server = PAGE_URL === undefined ? await serve(REPOSITORY) : null;
let browser = await launchFirefox();
const errors = [];
let page = await newPage(browser, {
    bindingGib: Number(BINDING_GIB),
    workgroupKib: Number(WORKGROUP_KIB),
    errors,
});
await page.goto(PAGE_URL ?? `${server.url}browser/`);
check("the WebGPU notice is hidden", await page.evaluate(() => document.getElementById("no-webgpu").hidden));
await page.waitForFunction(() => document.getElementById("power").options.length > 0, null, { timeout: 10000 });
const devices = await page.evaluate(() => [...document.getElementById("power").options].map(({ text }) => text));
check("the device menu lists each adapter once", new Set(devices).size === devices.length, devices.join(", "));

// the tuning at the first visit: the overlay, a stored config per adapter, the panel, and no tuning after a reload
let tuningStart = Date.now();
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
check(
    "a reload does not tune again",
    reloadSeconds < 5 && (await page.isHidden("#tuning-overlay")),
    `${reloadSeconds.toFixed(1)} s`
);

// every status and every state of the progress bar: moving without a value, value/max, or hidden
await page.evaluate(() => {
    window.statusLog = [];
    const status = document.getElementById("status");
    const bar = document.getElementById("progress");
    const record = () =>
        window.statusLog.push({
            status: status.textContent,
            bar: bar.hidden ? "hidden" : bar.hasAttribute("value") ? `${bar.value}/${bar.max}` : "moving",
        });
    new MutationObserver(record).observe(status, { childList: true, characterData: true, subtree: true });
    new MutationObserver(record).observe(bar, { attributes: true });
});
const getLog = () => page.evaluate(() => window.statusLog);

// the movie, with the device of POWER at the first drop of a page, DATASET and FRAME_RATE; returns the status
const openMovie = async () => {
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
    if (FRAME_RATE !== undefined) {
        await page.fill("#frame-rate", FRAME_RATE);
        await page.dispatchEvent("#frame-rate", "input");
    }
    return getStatus(page);
};
const opened = await openMovie();
check("the movie opens", / frames of \d+ x \d+ pixels$/.test(opened), opened);
check("tune again is disabled after the first drop", await page.isDisabled("#tune-again"));
check("compress is enabled", await page.isEnabled("#compress"));
const nFrames = Number(/: (\d+) \w+ frames of/.exec(opened)?.[1]);
const raw = await page.evaluate(() => !document.getElementById("motion-correction-controls").hidden);

// the motion correction of a raw movie: the shifts, their pixels in the colors of the row and the column shifts and a
// signature of their canvas; the movie image, left of the colorbar that its drop added first
const getShifts = () =>
    page.evaluate(() => {
        const shifts = document.getElementById("shifts");
        const data = shifts.getContext("2d").getImageData(0, 0, shifts.width, shifts.height).data;
        let [orange, blue, signature] = [0, 0, 0];
        for (let i = 0; i < data.length; i += 4) {
            orange += data[i] > 200 && data[i + 1] > 100 && data[i + 1] < 200 && data[i + 2] < 100 ? 1 : 0;
            blue += data[i] < 150 && data[i + 1] > 150 && data[i + 2] > 200 ? 1 : 0;
            signature = (signature * 31 + data[i] + 7 * data[i + 1] + 13 * data[i + 2]) % 1000000007;
        }
        return { orange, blue, signature };
    });
const getMovieRect = () =>
    page.evaluate(() => {
        const images = document.getElementById("canvas").getBoundingClientRect();
        const colorbar = document.querySelector(".colorbar").getBoundingClientRect();
        return { x: images.left, y: images.top, width: colorbar.left - images.left, height: images.height };
    });
// the shifts of "motion correct" at frame 0, and the folder of the HDF5 file of the motion correction
let correctedShifts = null;
const downloads = mkdtempSync(join(tmpdir(), "ui-test-"));
let savedPath = null;
let first = (await getLog()).length;
if (raw) {
    check("a raw movie shows the motion correction controls and the shifts", await page.isVisible("#shifts"));
    const movieBefore = await page.screenshot({ clip: await getMovieRect() });
    // the template passes of masknmf for each kind of motion correction
    const templatePasses = [];
    for (const kind of ["piecewise rigid", "rigid", MOTION_CORRECTION]) {
        await page.selectOption("#motion-correction", kind);
        templatePasses.push(await page.inputValue("#template-passes"));
    }
    check(
        "the menu sets the template passes of masknmf: 1 piecewise rigid, 3 rigid",
        templatePasses[0] === "1" && templatePasses[1] === "3",
        templatePasses.join(", ")
    );
    await page.click("#motion-correct");
    await waitForStatus(page, "^motion corrected|error", MOTION_CORRECTION_TIMEOUT);
    const motionCorrected = await getStatus(page);
    check("the motion correction ends", /^motion corrected, /.test(motionCorrected), motionCorrected);
    const correctionLog = (await getLog()).slice(first);
    const counted = correctionLog.filter(
        ({ status, bar }) => /^motion correction: the shifts of \d+ of \d+ frames$/.test(status) && bar !== "hidden"
    );
    check("the status and the progress bar count the frames of the shifts", counted.length > 0, counted.at(-1)?.bar);
    check("the progress bar disappears at the end", correctionLog.at(-1)?.bar === "hidden");
    const nColorbars = await page.evaluate(() => document.querySelectorAll(".colorbar").length);
    check("the motion corrected image shows with its colorbar", nColorbars === 2, `${nColorbars} colorbars`);
    correctedShifts = await getShifts();
    check(
        "the shifts show the row and the column shift of each frame",
        correctedShifts.orange > 0 && correctedShifts.blue > 0,
        `${correctedShifts.orange} orange and ${correctedShifts.blue} blue pixels`
    );
    const movieAfter = await page.screenshot({ clip: await getMovieRect() });
    if (MOTION_CORRECTION === "rigid") {
        check("rigid shifts draw no vectors over the movie image", movieAfter.equals(movieBefore));
    } else {
        check("the vectors of the patches show over the movie image", !movieAfter.equals(movieBefore));
    }
    const shiftsBox = await page.locator("#shifts").boundingBox();
    await page.mouse.click(shiftsBox.x + shiftsBox.width / 2, shiftsBox.y + shiftsBox.height / 2);
    await page.waitForTimeout(500);
    const frame = Number((await page.textContent("#frame")).replace("frame ", ""));
    check("a click on the shifts sets the frame", Math.abs(frame - (nFrames - 1) / 2) <= nFrames / 100, `${frame}`);
    const download = page.waitForEvent("download");
    await page.click("#save-motion-correction");
    const saved = await download;
    savedPath = join(downloads, saved.suggestedFilename());
    await saved.saveAs(savedPath);
    check(
        "save motion correction downloads masknmf's HDF5 file",
        savedPath.endsWith("_motion_correction.hdf5") && statSync(savedPath).size > 0,
        `${saved.suggestedFilename()}, ${statSync(savedPath).size} bytes`
    );
}

// the compression
first = (await getLog()).length;
await page.click("#compress");
await waitForStatus(page, "^compressed|error", COMPRESSION_TIMEOUT);
const compressed = await getStatus(page);
check("the compression ends", /^compressed, rank \d+$/.test(compressed), compressed);
const steps = (await getLog()).slice(first).map(({ status }) => status);
const rowSteps = steps.filter((status) => /^compressing, step \d+ of \d+: rows \d+ to \d+ of \d+$/.test(status));
check("the status shows each row group of the compression", rowSteps.length > 0, `${rowSteps.length} row groups`);
check("the last step assembles U and V", steps.some((status) => / assembling U and V$/.test(status)));
check("demix is enabled", await page.isEnabled("#demix"));

// the demixing
first = (await getLog()).length;
await page.click("#demix");
await waitForStatus(page, "^demixed|stopped|no signals|error", DEMIXING_TIMEOUT);
const demixed = await getStatus(page);
check("the pass ends", /^demixed, \d+ signals$/.test(demixed), demixed);
const log = (await getLog()).slice(first);
const bars = log.map(({ bar }) => bar);
check("the progress bar moves without a value during the initialization", bars.includes("moving"));
const counts = bars.filter((bar) => /^\d+\/\d+$/.test(bar)).map((bar) => bar.split("/").map(Number));
const last = counts.at(-1) ?? [0, 0];
check("the progress bar counts the iterations to the end", counts.length > 0 && last[0] === last[1], last.join("/"));
check("the progress bar disappears at the end", bars.at(-1) === "hidden");
check("the status shows the iterations", log.some(({ status }) => /^iteration \d+, \d+ signals/.test(status)));

// the colorbars, right of the images of the row: image i spans imageWidth CSS pixels left of colorbar i
const { canvas, colorbars } = await page.evaluate(() => {
    const getRect = (element) => {
        const { left, top, width, height } = element.getBoundingClientRect();
        return { left, top, width, height };
    };
    return {
        canvas: getRect(document.getElementById("canvas")),
        colorbars: [...document.querySelectorAll(".colorbar")].map(getRect).sort((a, b) => a.left - b.left),
    };
});
// the images of the row (IMAGE_NAMES or RAW_IMAGE_NAMES of main.js) and the place of the AC image
const [nImages, acIndex] = raw ? [6, 4] : [5, 3];
check(`the ${nImages} images have a colorbar each`, colorbars.length === nImages, `${colorbars.length} colorbars`);
const imageWidth = colorbars[0].left - canvas.left;
const getImageRect = (i) => ({
    x: colorbars[i].left - imageWidth,
    y: canvas.top,
    width: imageWidth,
    height: canvas.height,
});
// the handles of a colorbar at the ends of the range, before any change
const barHeight = Math.max(50, canvas.height - 2 * PADDING - 2 * LINE_HEIGHT);
const getHandleX = (i) => colorbars[i].left + colorbars[i].width - PADDING - HANDLE_OVERHANG - BAR_WIDTH / 2;
const vmaxY = canvas.top + PADDING + LINE_HEIGHT + barHeight / 12;
const vminY = canvas.top + PADDING + LINE_HEIGHT + (11 / 12) * barHeight;

const movieImage = await page.screenshot({ clip: getImageRect(0) });
await page.mouse.move(getHandleX(0), vmaxY);
await page.mouse.down();
await page.mouse.move(getHandleX(0), vmaxY + barHeight / 3, { steps: 5 });
await page.mouse.up();
await page.waitForTimeout(300);
const brighterImage = await page.screenshot({ clip: getImageRect(0) });
check("a drag of the vmax handle changes the movie image", !movieImage.equals(brighterImage));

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

// the selection: the first point of a grid on the AC image where a double click shows a trace
const getTrace = () =>
    page.evaluate(() => {
        const trace = document.getElementById("trace");
        const data = trace.getContext("2d").getImageData(0, 0, trace.width, trace.height).data;
        let [red, signature] = [0, 0];
        for (let i = 0; i < data.length; i += 4) {
            red += data[i] > 200 && data[i + 1] < 100 && data[i + 2] < 100 ? 1 : 0;
            signature = (signature * 31 + data[i] + 7 * data[i + 1]) % 1000000007;
        }
        return { red, signature };
    });
const selectAt = async (x, y) => {
    await page.mouse.dblclick(x, y);
    await page.waitForTimeout(500);
    return getTrace();
};
const ac = getImageRect(acIndex);
let picked = null;
for (let row = 1; row < 8 && picked === null; row++) {
    for (let col = 1; col < 8 && picked === null; col++) {
        const [fx, fy] = [col / 8, row / 8];
        const trace = await selectAt(ac.x + fx * ac.width, ac.y + fy * ac.height);
        if (trace.red > 0) {
            picked = { fx, fy, x: ac.x + fx * ac.width, y: ac.y + fy * ac.height, trace };
        }
    }
}
check("a double click on a signal of the AC image shows its trace", picked !== null);

// pan and zoom keep the signal under the pointer, and a zoom out shows the whole field of view again
if (picked !== null) {
    const moviePoint = [getImageRect(0).x + imageWidth / 2, canvas.top + canvas.height / 2];
    const wholeView = await page.screenshot({ clip: getImageRect(0) });
    await page.mouse.move(picked.x, picked.y);
    await page.mouse.wheel(0, -600);
    await page.waitForTimeout(300);
    const zoomed = await selectAt(picked.x, picked.y);
    check("after a zoom of 4, a double click on the signal selects it", zoomed.signature === picked.trace.signature);
    // a drag towards the middle of the image, which keeps the view inside the field of view
    const [dx, dy] = [picked.fx < 0.5 ? 20 : -20, picked.fy < 0.5 ? 15 : -15];
    await page.mouse.move(picked.x, picked.y);
    await page.mouse.down();
    await page.mouse.move(picked.x + dx, picked.y + dy, { steps: 5 });
    await page.mouse.up();
    await page.waitForTimeout(300);
    const panned = await selectAt(picked.x + dx, picked.y + dy);
    check("after a pan, a double click where the signal moved selects it", panned.signature === picked.trace.signature);
    await page.mouse.move(...moviePoint);
    await page.mouse.wheel(0, 6000);
    await page.waitForTimeout(300);
    const zoomedOut = await page.screenshot({ clip: getImageRect(0) });
    check("a zoom out shows the whole field of view again", zoomedOut.equals(wholeView));
}

// a drop of a movie clears the movie before: the same movie again
const reopened = await openMovie();
const cleared = await page.evaluate(() => ({
    colorbars: document.querySelectorAll(".colorbar").length,
    demix: document.getElementById("demix").disabled,
    times: document.getElementById("times").textContent,
}));
check(
    "a new drop clears the movie and opens the new one",
    / frames of \d+ x \d+ pixels$/.test(reopened) && cleared.colorbars === 1 && cleared.demix && cleared.times === "",
    `${reopened}, ${cleared.colorbars} colorbar, times "${cleared.times}"`
);
if (raw) {
    const clearedShifts = await getShifts();
    check("the shifts of the movie before are gone", clearedShifts.orange + clearedShifts.blue === 0);
}

// the page in a new Firefox, with the stored kernel configs of the page before, so that it does not tune again. Firefox
// frees the GPU memory of a page only when it collects the objects of the page, some time after a reload: fast reloads
// lost the device on an RTX 3080, whose MAP_WRITE heap holds about 96 MiB. A closed Firefox frees all its GPU memory.
const openNewFirefox = async () => {
    const configs = await page.evaluate(() =>
        Object.entries(localStorage).filter(([key]) => key.startsWith("kernel-config "))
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
    await page.goto(PAGE_URL ?? `${server.url}browser/`);
    await page.waitForSelector("#tuning:not([disabled])", { timeout: TUNING_TIMEOUT });
    return (Date.now() - start) / 1000;
};

// a raw movie in a new Firefox: the drop of the HDF5 file gives the shifts of "motion correct"; in another new
// Firefox, "compress" without "motion correct" estimates them in the compression
if (raw) {
    const loadSeconds = await openNewFirefox();
    check("a new Firefox with the stored configs does not tune", loadSeconds < 5, `${loadSeconds.toFixed(1)} s`);
    await openMovie();
    await dropFile(page, savedPath);
    await waitForStatus(page, "motion correction of|error", OPEN_TIMEOUT);
    const loaded = await getStatus(page);
    check("a drop of the HDF5 file loads the motion correction", / correction of \d+ frames$/.test(loaded), loaded);
    const loadedShifts = await getShifts();
    check("the loaded shifts are those of motion correct", loadedShifts.signature === correctedShifts.signature);

    await openNewFirefox();
    await openMovie();
    await page.selectOption("#motion-correction", MOTION_CORRECTION);
    await page.click("#compress");
    await waitForStatus(page, "^compressed|error", COMPRESSION_TIMEOUT);
    const estimated = await getStatus(page);
    check("compress without motion correct ends", /^compressed, rank \d+$/.test(estimated), estimated);
    const nShown = await page.evaluate(() => document.querySelectorAll(".colorbar").length);
    check("the motion corrected image shows after the compression", nShown === 5, `${nShown} colorbars`);
    const estimatedShifts = await getShifts();
    const sameShifts = estimatedShifts.signature === correctedShifts.signature;
    check("the compression estimates the shifts of motion correct", sameShifts);
}
rmSync(downloads, { recursive: true });

check("no errors in the page", errors.length === 0, errors.slice(0, 3).join(" | "));
await browser.close();
if (server !== null) {
    server.close();
}
report();
