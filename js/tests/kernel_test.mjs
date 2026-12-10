// The kernel test in the browser: the dispatch of each kernel file of a folder (python/tests/kernels/store.py,
// make_kernel_files.py and kernel_capture.mjs) runs alone in a headed Firefox with WebGPU, with the ComputeShader of
// gpu.js (kernels/replay.js), on the inputs of the file, and must give the expected outputs of the file within float
// error, as test_kernels.py: integers equal, floats within the tolerance of the kernel (1e-4 of the largest magnitude
// of the expected values, or that of its reference), except at most 1e-3 of the values (compareValues of
// kernels/captures.js). One line per dispatch. A kernel of subgroups is skipped on a device without them, as Firefox
// gives its devices. Usage, from the root of the repository:
//
//     KERNELS=data/kernel_tests/kernels/ci/2p [POWER=low-power] node js/tests/kernel_test.mjs
//
// KERNELS is the folder of the kernel files of a movie in a set. POWER chooses the adapter, "high-performance" (the
// default) or "low-power". The device has all the limits of the adapter. On Linux without a display, run it with
// xvfb-run.

import { readdirSync } from "node:fs";
import { join, resolve } from "node:path";
import { createChecks, launchFirefox, newPage, REPOSITORY, serve } from "./helpers.mjs";

const folder = resolve(process.env.KERNELS);
const files = readdirSync(folder)
    .filter((name) => name.endsWith(".h5"))
    .sort()
    .map((name) => join(folder, name));
const power = process.env.POWER ?? "high-performance";
const { check, report } = createChecks();
const server = await serve(REPOSITORY);
const browser = await launchFirefox();
const errors = [];
const page = await newPage(browser, { bindingGib: 0, storageBuffers: 0, errors });

/** the text of the comparison of an output that differs from its expected values (compareValues of captures.js) */
function describe({ name, relative, differing, at, value, expected, scale }) {
    const difference = relative === null ? "Infinity" : relative.toExponential(2);
    const largest = `the largest at ${at} (${value} for ${expected})`;
    return `${name}: ${differing} values differ, ${largest}, ${difference} of ${scale}`;
}

page.on("console", (message) => {
    const text = message.text();
    if (text.startsWith("adapter ")) {
        console.log(text);
    }
    if (!text.startsWith("kernel-result ")) {
        return;
    }
    const { kernel, dispatch, bindings, error, skipped } = JSON.parse(text.slice("kernel-result ".length));
    const name = `${kernel} ${dispatch}`;
    if (skipped !== undefined) {
        console.log(`skip ${name}: ${skipped}`);
        return;
    }
    if (error !== undefined) {
        check(name, false, error);
        return;
    }
    const outside = bindings.filter(({ within }) => !within);
    check(name, outside.length === 0, outside.length === 0 ? "within float error" : outside.map(describe).join("; "));
});

console.log(`${files.length} kernel files in ${folder}`);
await page.goto(`${server.url}js/tests/kernels/replay.html?power=${power}`);
await page.waitForFunction(() => window.replayReady === true);
await page.setInputFiles("#kernel-files", files);
await page.waitForFunction(() => window.replayDone === true, null, { timeout: 0, polling: 1000 });
check("no errors of the page", errors.length === 0, errors.join("; "));
await browser.close();
server.close();
report();
