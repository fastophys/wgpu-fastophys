// Helpers of the tests of the browser version: a static web server, a headed Firefox with WebGPU, the drop of a file
// or a folder onto the page, and the count of the checks. Playwright runs the tests, see ../CLAUDE.md.

import { spawn } from "node:child_process";
import { statSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { firefox } from "playwright";

/** the root of the repository */
export const REPOSITORY = fileURLToPath(new URL("../..", import.meta.url));

/**
 * directory served by Python's http.server on a free port of 127.0.0.1, which browsers treat as a secure context like
 * localhost. Returns { url, close }, url ending with "/"
 */
export function serve(directory) {
    const server = spawn("python3", ["-u", "-m", "http.server", "0", "--bind", "127.0.0.1", "--directory", directory], {
        stdio: ["ignore", "pipe", "ignore"],
    });
    return new Promise((resolve, reject) => {
        server.on("error", reject);
        server.stdout.on("data", (data) => {
            const port = /port (\d+)/.exec(String(data));
            if (port !== null) {
                resolve({ url: `http://127.0.0.1:${port[1]}/`, close: () => server.kill() });
            }
        });
    });
}

/**
 * a headed Firefox with WebGPU on, or off with webgpu false: a headless Firefox reports WebGPU as blocked. On Linux
 * without a display, run the test with xvfb-run
 */
export function launchFirefox({ webgpu = true } = {}) {
    return firefox.launch({
        headless: false,
        firefoxUserPrefs: { "dom.webgpu.enabled": webgpu, "gfx.webgpu.ignore-blocklist": true },
    });
}

/**
 * a page of browser that records the errors of the page and of its console in errors. Its storage bindings and buffers
 * are limited to bindingGib GiB, as Firefox gave them on the development machine, its workgroup memory to
 * workgroupKib KiB, as many GPUs have 32 KiB, and the storage buffers of a kernel to storageBuffers, as Chrome gives
 * 16; 0 for the limits of the adapter
 */
export async function newPage(browser, { bindingGib = 1, workgroupKib = 0, storageBuffers = 16, errors = [] } = {}) {
    const page = await browser.newPage({ viewport: { width: 1800, height: 1000 } });
    page.on("console", (message) => {
        if (message.type() === "error") {
            errors.push(message.text());
        }
    });
    page.on("pageerror", (error) => errors.push(error.message));
    if (bindingGib > 0 || workgroupKib > 0 || storageBuffers > 0) {
        await page.addInitScript(
            ([bindingBytes, workgroupBytes, maxStorageBuffers]) => {
                if (typeof GPUAdapter === "undefined") {
                    return;
                }
                // the storage buffers of the vertex and fragment stages too: with more of them, Firefox gives that
                // number to every stage
                const caps = {
                    maxStorageBufferBindingSize: bindingBytes,
                    maxBufferSize: bindingBytes,
                    maxComputeWorkgroupStorageSize: workgroupBytes,
                    maxStorageBuffersPerShaderStage: maxStorageBuffers,
                    maxStorageBuffersInVertexStage: maxStorageBuffers,
                    maxStorageBuffersInFragmentStage: maxStorageBuffers,
                };
                const requestDevice = GPUAdapter.prototype.requestDevice;
                GPUAdapter.prototype.requestDevice = function (descriptor = {}) {
                    const requiredLimits = { ...descriptor.requiredLimits };
                    for (const [name, cap] of Object.entries(caps)) {
                        if (cap > 0 && name in requiredLimits) {
                            requiredLimits[name] = Math.min(requiredLimits[name], cap);
                        }
                    }
                    return requestDevice.call(this, { ...descriptor, requiredLimits });
                };
            },
            [bindingGib * 2 ** 30, workgroupKib * 2 ** 10, storageBuffers]
        );
    }
    return page;
}

/**
 * drops the file or folder at path onto the page, as a user drops it onto the window: the Files of a folder with their
 * webkitRelativePath, as an input of a folder gives them, since a test cannot give the entry of a folder
 */
export async function dropFile(page, path) {
    const folder = statSync(path).isDirectory();
    await page.evaluate((folder) => {
        const input = document.createElement("input");
        input.type = "file";
        input.id = "test-file";
        input.hidden = true;
        input.webkitdirectory = folder;
        document.body.append(input);
    }, folder);
    await page.setInputFiles("#test-file", path);
    await page.evaluate(() => {
        const dataTransfer = new DataTransfer();
        for (const file of document.getElementById("test-file").files) {
            dataTransfer.items.add(file);
        }
        document.getElementById("test-file").remove();
        document.dispatchEvent(new DragEvent("drop", { dataTransfer, bubbles: true, cancelable: true }));
    });
}

/** the text of the status of the page */
export function getStatus(page) {
    return page.evaluate(() => document.getElementById("status").textContent);
}

/** waits until the status matches pattern, the source of a RegExp */
export function waitForStatus(page, pattern, timeout) {
    return page.waitForFunction(
        (source) => new RegExp(source).test(document.getElementById("status").textContent),
        pattern,
        { timeout }
    );
}

/**
 * the checks of a test: check(name, passed, detail) prints one line per check, report() prints the result and sets
 * the exit code of the process
 */
export function createChecks() {
    let failed = 0;
    return {
        check(name, passed, detail = "") {
            console.log(`${passed ? "ok  " : "FAIL"} ${name}${detail === "" ? "" : `: ${detail}`}`);
            failed += passed ? 0 : 1;
        },
        report() {
            console.log(failed === 0 ? "all checks passed" : `${failed} checks failed`);
            process.exitCode = failed === 0 ? 0 : 1;
        },
    };
}
