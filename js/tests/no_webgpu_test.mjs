// The notices of index.html at the load of the page, modal dialogs. The WebGPU notice: open with its four guides and
// the settings of Firefox on Linux in a Firefox with WebGPU off, where a drop after its close gives an error; open in a
// Firefox whose WebGPU gives no adapter; closed in a Firefox with WebGPU on. The Safari notice: open in Firefox on a
// Mac, also without WebGPU or without an adapter, where the WebGPU notice stays closed; the first-visit dialog after
// its close, without the recommendation of Firefox; closed in Safari on a Mac. A page gives the user agent and the
// vendor of a browser on a Mac with an init script. Usage, from the root of the repository:
//
//     node js/tests/no_webgpu_test.mjs
//
// On Linux without a display, run it with xvfb-run.

import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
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

const GUIDES = ["firefox", "chrome", "safari", "edge"].map((name) => `https://enablegpu.com/guides/${name}/`);
const LINUX_SETTINGS = ["about:config", "dom.webgpu.enabled", "gfx.webgpu.ignore-blocklist"];
// the user agent and the vendor of Firefox and of Safari on a Mac
const MAC_FIREFOX = {
    userAgent: "Mozilla/5.0 (Macintosh; Intel Mac OS X 10.15; rv:150.0) Gecko/20100101 Firefox/150.0",
    vendor: "",
};
const MAC_SAFARI = {
    userAgent:
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/26.0 " +
        "Safari/605.1.15",
    vendor: "Apple Computer, Inc.",
};

const { check, report } = createChecks();
const server = await serve(REPOSITORY);
const url = `${server.url}js/`;

/**
 * a page of browser at the page of the web app, whose navigator gives the user agent and the vendor of mac (MAC_FIREFOX
 * or MAC_SAFARI) if it is not null, and no WebGPU adapter if noAdapter
 */
async function openPage(browser, { mac = null, noAdapter = false } = {}) {
    const page = await newPage(browser);
    await page.addInitScript(
        ([mac, noAdapter]) => {
            if (mac !== null) {
                Object.defineProperty(navigator, "userAgent", { get: () => mac.userAgent });
                Object.defineProperty(navigator, "vendor", { get: () => mac.vendor });
            }
            if (noAdapter) {
                navigator.gpu.requestAdapter = async () => null;
            }
        },
        [mac, noAdapter]
    );
    await page.goto(url);
    return page;
}

/** whether the dialog of that id is open as a modal dialog */
function isModal(page, id) {
    return page.evaluate((id) => document.getElementById(id).matches(":modal"), id);
}

/** waits until the device menu lists the adapters */
function waitForAdapters(page) {
    return page.waitForFunction(() => document.getElementById("power").options.length > 0, null, { timeout: 10000 });
}

let browser = await launchFirefox({ webgpu: false });
let page = await openPage(browser);
const notice = await page.evaluate(() => {
    const dialog = document.getElementById("no-webgpu");
    return { links: [...dialog.querySelectorAll("a")].map((link) => link.href), text: dialog.textContent };
});
check("without WebGPU, the WebGPU notice opens as a modal dialog", await isModal(page, "no-webgpu"));
check(
    "the WebGPU notice links to the guides for Firefox, Chrome, Safari and Edge",
    JSON.stringify(notice.links) === JSON.stringify(GUIDES),
    notice.links.join(", ")
);
check(
    "the WebGPU notice gives the settings of Firefox on Linux",
    LINUX_SETTINGS.every((setting) => notice.text.includes(setting))
);
await waitForStatus(page, "no WebGPU", 10000).catch(() => null);
const noWebgpuStatus = await getStatus(page);
check("the status says that the browser has no WebGPU", /no WebGPU/.test(noWebgpuStatus), noWebgpuStatus);
await page.click("#no-webgpu button");
check("Close closes the WebGPU notice", !(await isModal(page, "no-webgpu")));
// a file of 8 bytes: the page needs a device before it reads the file
const folder = mkdtempSync(join(tmpdir(), "no-webgpu-"));
writeFileSync(join(folder, "movie.tif"), new Uint8Array(8));
await dropFile(page, join(folder, "movie.tif"));
await waitForStatus(page, "^error", 10000);
const dropStatus = await getStatus(page);
check("a drop shows that the browser has no WebGPU", /no WebGPU/.test(dropStatus), dropStatus);
rmSync(folder, { recursive: true });
await page.close();
page = await openPage(browser, { mac: MAC_FIREFOX });
check(
    "in Firefox on a Mac without WebGPU, only the Safari notice opens",
    (await isModal(page, "use-safari")) && !(await isModal(page, "no-webgpu"))
);
await browser.close();

browser = await launchFirefox();
// no adapter, as in a browser that blocks the GPU
page = await openPage(browser, { noAdapter: true });
await waitForStatus(page, "no WebGPU adapter", 10000).catch(() => null);
const noAdapterStatus = await getStatus(page);
check("without an adapter, the WebGPU notice opens as a modal dialog", await isModal(page, "no-webgpu"));
check("the status says that the browser gives no adapter", /no WebGPU adapter/.test(noAdapterStatus), noAdapterStatus);
await page.close();
page = await openPage(browser, { mac: MAC_FIREFOX, noAdapter: true });
await waitForStatus(page, "no WebGPU adapter", 10000).catch(() => null);
check(
    "in Firefox on a Mac without an adapter, only the Safari notice opens",
    (await isModal(page, "use-safari")) && !(await isModal(page, "no-webgpu"))
);
await page.close();
page = await openPage(browser);
await waitForAdapters(page);
check(
    "with WebGPU, the WebGPU notice and the Safari notice stay closed",
    !(await isModal(page, "no-webgpu")) && !(await isModal(page, "use-safari"))
);
await page.close();
page = await openPage(browser, { mac: MAC_FIREFOX });
check("in Firefox on a Mac, the Safari notice opens", await isModal(page, "use-safari"));
await waitForAdapters(page);
// the first-visit dialog would open in this time without the wait for the Safari notice
await page.waitForTimeout(2000);
check("the first-visit dialog waits for the close of the Safari notice", !(await isModal(page, "first-visit")));
await page.click("#use-safari button");
await page.waitForSelector("#first-visit[open]", { timeout: 10000 }).catch(() => null);
check("Close of the Safari notice opens the first-visit dialog", await isModal(page, "first-visit"));
const firstVisitText = await page.textContent("#first-visit");
check("on a Mac, the first-visit dialog does not recommend Firefox", !firstVisitText.includes("We recommend Firefox"));
await page.close();
page = await openPage(browser, { mac: MAC_SAFARI });
await waitForAdapters(page);
check(
    "in Safari on a Mac, the Safari notice and the WebGPU notice stay closed",
    !(await isModal(page, "use-safari")) && !(await isModal(page, "no-webgpu"))
);
await browser.close();
server.close();
report();
