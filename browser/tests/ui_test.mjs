// The UI of the browser version on a movie, in a headed Firefox with WebGPU: the tuning of the kernels at the first
// visit, the drop of the movie, the compression and its steps, the demixing and its progress bar, the colorbars, the
// selection of a signal, and pan and zoom. Usage, from the root of the repository:
//
//     MOVIE=movie.tif [FRAME_RATE=20] [POWER=low-power] [BINDING_GIB=1] [WORKGROUP_KIB=32] [URL=url] \
//         node browser/tests/ui_test.mjs
//
// MOVIE is a TIFF movie as ../CLAUDE.md describes it. FRAME_RATE is needed if the file gives no frame rate. POWER
// chooses the entry of the device menu by its value, "high-performance" or "low-power", the first entry by default.
// With one adapter, the menu has only the entry "high-performance". BINDING_GIB limits the storage bindings, 1 by
// default, and WORKGROUP_KIB the workgroup memory, not by default, see helpers.mjs. The storage buffers of a kernel are
// always limited to 16, as Chrome gives them. Without URL, the test serves the
// repository with Python's http.server. With URL, it opens the page there, for example on a site of build_site.py. On
// Linux without a display, run it with xvfb-run.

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

const { MOVIE, FRAME_RATE, POWER, BINDING_GIB = "1", WORKGROUP_KIB = "0", URL: PAGE_URL } = process.env;
if (MOVIE === undefined) {
    console.error("set MOVIE to the path of a TIFF movie");
    process.exit(2);
}
// the longest times of the steps, in ms
const TUNING_TIMEOUT = 5 * 60 * 1000;
const OPEN_TIMEOUT = 10 * 60 * 1000;
const COMPRESSION_TIMEOUT = 60 * 60 * 1000;
const DEMIXING_TIMEOUT = 60 * 60 * 1000;
// the layout of colorbar.js in CSS pixels: padding, line height, handle overhang, bar width
const [PADDING, LINE_HEIGHT, HANDLE_OVERHANG, BAR_WIDTH] = [8, 17, 3, 16];

const { check, report } = createChecks();
const server = PAGE_URL === undefined ? await serve(REPOSITORY) : null;
const browser = await launchFirefox();
const errors = [];
const page = await newPage(browser, {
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

// the movie
if (POWER !== undefined) {
    await page.selectOption("#power", POWER);
}
await dropFile(page, MOVIE);
await waitForStatus(page, "frames of|error", OPEN_TIMEOUT);
const opened = await getStatus(page);
check("the movie opens", / frames of \d+ x \d+ pixels$/.test(opened), opened);
check("tune again is disabled after the first drop", await page.isDisabled("#tune-again"));
if (FRAME_RATE !== undefined) {
    await page.fill("#frame-rate", FRAME_RATE);
    await page.dispatchEvent("#frame-rate", "input");
}
check("compress is enabled", await page.isEnabled("#compress"));

// the compression
let first = (await getLog()).length;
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
check("the five images have a colorbar each", colorbars.length === 5, `${colorbars.length} colorbars`);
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
await page.mouse.dblclick(getHandleX(3) - BAR_WIDTH / 2 - HANDLE_OVERHANG - 3 - 8, vminY + 6);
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
const ac = getImageRect(3);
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

check("no errors in the page", errors.length === 0, errors.slice(0, 3).join(" | "));
await browser.close();
if (server !== null) {
    server.close();
}
report();
