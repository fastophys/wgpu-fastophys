// The page of the kernel test in the browser (../kernel_test.mjs): the dispatch of each kernel file of the file input
// runs alone on the device of the adapter of the URL parameter power (replayDispatch of captures.js), and its outputs
// are compared with the expected outputs of the file, within the attribute "tolerance" of the kernel (write_views.py)
// or RELATIVE_TOLERANCE. A line "kernel-result <JSON>" on the console per dispatch: { kernel, dispatch, bindings } with
// the comparison of each output (compareValues), { kernel, dispatch, error }, or { kernel, dispatch, skipped } for a
// kernel of subgroups on a device without them. Sets window.replayReady when the device is ready, and
// window.replayDone after the last dispatch.

import {
    composeWgsl,
    compareValues,
    createDevice,
    KernelFile,
    needsSubgroups,
    RELATIVE_TOLERANCE,
    replayDispatch,
} from "./captures.js";

const power = new URLSearchParams(location.search).get("power") ?? "high-performance";
const { adapter, device } = await createDevice(power);
console.log(`adapter ${JSON.stringify({ vendor: adapter.info.vendor, architecture: adapter.info.architecture })}`);

/** the result of a run of a dispatch of kernel, the item of kernels of KernelFile.open */
async function replay(file, kernel, dispatchName) {
    const result = { kernel: kernel.name, dispatch: dispatchName };
    if (!device.features.has("subgroups") && needsSubgroups(await composeWgsl(kernel.attrs))) {
        return { ...result, skipped: "the kernel needs subgroups, which the device does not have" };
    }
    try {
        const dispatch = await file.readDispatch(kernel.name, dispatchName);
        const outputs = await replayDispatch(kernel.attrs, dispatch);
        const tolerance = kernel.attrs.tolerance ?? RELATIVE_TOLERANCE;
        result.bindings = dispatch.bindings
            .filter(({ index, after }) => outputs.has(index) && after !== null)
            .map(({ index, attrs, after }) => ({
                name: attrs.name,
                ...compareValues(outputs.get(index), after, tolerance),
            }));
    } catch (error) {
        result.error = error.message;
    }
    return result;
}

document.getElementById("kernel-files").addEventListener("change", async ({ target }) => {
    for (const source of target.files) {
        const file = new KernelFile(source);
        for (const kernel of await file.open()) {
            for (const dispatchName of kernel.dispatches) {
                console.log(`kernel-result ${JSON.stringify(await replay(file, kernel, dispatchName))}`);
            }
        }
        file.close();
    }
    window.replayDone = true;
});
window.replayReady = true;
