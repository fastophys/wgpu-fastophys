// The WebGPU notice of index.html: shown with its four guides in a Firefox with WebGPU off, where a drop gives an
// error, and hidden in a Firefox with WebGPU on. Usage, from the root of the repository:
//
//     node browser/tests/no_webgpu_test.mjs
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

const { check, report } = createChecks();
const server = await serve(REPOSITORY);
const url = `${server.url}browser/`;

let browser = await launchFirefox({ webgpu: false });
let page = await newPage(browser);
await page.goto(url);
const notice = await page.evaluate(() => {
    const element = document.getElementById("no-webgpu");
    return { shown: !element.hidden, links: [...element.querySelectorAll("a")].map((link) => link.href) };
});
check("without WebGPU, the notice is shown", notice.shown);
check(
    "the notice links to the guides for Firefox, Chrome, Safari and Edge",
    JSON.stringify(notice.links) === JSON.stringify(GUIDES),
    notice.links.join(", ")
);
// a file of 8 bytes: the page needs a device before it reads the file
const folder = mkdtempSync(join(tmpdir(), "no-webgpu-"));
writeFileSync(join(folder, "movie.tif"), new Uint8Array(8));
await dropFile(page, join(folder, "movie.tif"));
await waitForStatus(page, "^error", 10000);
const status = await getStatus(page);
check("a drop shows that the browser has no WebGPU", /no WebGPU/.test(status), status);
await browser.close();
rmSync(folder, { recursive: true });

browser = await launchFirefox();
page = await newPage(browser);
await page.goto(url);
check("with WebGPU, the notice is hidden", await page.evaluate(() => document.getElementById("no-webgpu").hidden));
await browser.close();
server.close();
report();
