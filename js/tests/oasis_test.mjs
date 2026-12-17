// The test of the AR(2) deconvolution of the browser version: the WASM module vendor/oasis.wasm (build_oasis.mjs) runs
// in Node on the traces of each file of a folder of python/tests/kernels/make_oasis_files.py, in each of its cases,
// with the deviates of oasis's draws, and must give the outputs of oasis's deconvolve within float error: an error for
// the same traces; c and s within TOLERANCE of the largest magnitude of each trace (the module gives them as float32),
// and b, g, sn and lam within TOLERANCE of their magnitude. One line per case. Usage, from the root of the repository:
//
//     OASIS=data/kernel_tests/oasis/ci node js/tests/oasis_test.mjs

import { readdirSync, readFileSync } from "node:fs";
import { join, resolve } from "node:path";
import h5wasm from "h5wasm/node";
import { createChecks, REPOSITORY } from "./helpers.mjs";

const TOLERANCE = 1e-6;

const folder = resolve(process.env.OASIS);
const { check, report } = createChecks();
const wasmBytes = readFileSync(join(REPOSITORY, "js", "vendor", "oasis.wasm"));
const wasm = (await WebAssembly.instantiate(wasmBytes, {})).instance.exports;
await h5wasm.ready;

/** the largest relative difference of values from expected, each by the largest magnitude of its group of size */
function getDifference(values, expected, size) {
    let largest = 0;
    for (let start = 0; start < expected.length; start += size) {
        let scale = 0;
        for (let i = start; i < start + size; i++) {
            scale = Math.max(scale, Math.abs(expected[i]));
        }
        for (let i = start; i < start + size; i++) {
            largest = Math.max(largest, Math.abs(values[i] - expected[i]) / Math.max(scale, Number.MIN_VALUE));
        }
    }
    return largest;
}

for (const name of readdirSync(folder).filter((file) => file.endsWith(".h5")).sort()) {
    const file = new h5wasm.File(join(folder, name), "r");
    const traces = file.get("traces");
    const [nSignals, nFrames] = traces.shape;
    const values = traces.value;
    for (const caseName of ["estimated", "given"]) {
        const group = file.get(caseName);
        const [tauD, tauR, frameRate] = ["tau_d", "tau_r", "frame_rate"].map((key) => Number(group.attrs[key].value));
        const deviates = group.get("deviates").value;
        const failed = group.get("failed").value;
        const outputs = { c: new Float32Array(nSignals * nFrames), s: new Float32Array(nSignals * nFrames) };
        const parameters = { b: [], g: [], sn: [], lam: [] };
        let failures = 0;
        for (let i = 0; i < nSignals; i++) {
            const pointer = wasm.trace_buffer(nFrames);
            new Float32Array(wasm.memory.buffer, pointer, nFrames).set(values.subarray(i * nFrames, (i + 1) * nFrames));
            const code = wasm.deconvolve_ar2(tauD, tauR, frameRate, deviates[2 * i], deviates[2 * i + 1]);
            failures += (code !== 0) !== (failed[i] === 1) ? 1 : 0;
            if (code === 0) {
                outputs.c.set(new Float32Array(wasm.memory.buffer, wasm.calcium(), nFrames), i * nFrames);
                outputs.s.set(new Float32Array(wasm.memory.buffer, wasm.spikes(), nFrames), i * nFrames);
                const [b, g0, g1, sn, lam] = new Float64Array(wasm.memory.buffer, wasm.parameters(), 5);
                parameters.b.push(b);
                parameters.g.push(g0, g1);
                parameters.sn.push(sn);
                parameters.lam.push(lam);
            } else {
                parameters.b.push(0);
                parameters.g.push(0, 0);
                parameters.sn.push(0);
                parameters.lam.push(0);
            }
        }
        const differences = {
            c: getDifference(outputs.c, group.get("c").value, nFrames),
            s: getDifference(outputs.s, group.get("s").value, nFrames),
            b: getDifference(parameters.b, group.get("b").value, 1),
            g: getDifference(parameters.g, group.get("g").value, 1),
            sn: getDifference(parameters.sn, group.get("sn").value, 1),
            lam: getDifference(parameters.lam, group.get("lam").value, 1),
        };
        const within = Object.values(differences).every((difference) => difference <= TOLERANCE);
        const text = Object.entries(differences).map(([key, difference]) => `${key} ${difference.toExponential(1)}`);
        check(
            `${name} ${caseName}: oasis's AR(2) of ${nSignals} traces, ${failed.filter((v) => v).length} errors`,
            failures === 0 && within,
            `${failures} traces with another error; ${text.join(", ")}`
        );
    }
    file.close();
}
report();
