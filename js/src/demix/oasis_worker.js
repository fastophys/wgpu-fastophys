// SPDX-License-Identifier: GPL-3.0-only
// Part of the deconvolution, a port of oasis 0.3.2 by Johannes Friedrich, under the GPL-3.0: see NOTICE.
//
// oasis's deconvolve with an AR(2) process for the Deconvolver of deconvolution.js, in a Web Worker, by the WASM module
// of the Rust crate js/oasis (vendor/oasis.wasm), which repeats oasis's Python code in float64. The main thread sends
// the compiled module once, { module }, then batches of traces, { traces, nFrames, nFramesPadded, tauD, tauR,
// frameRate, deviates }: traces [n, n_frames], 2 deviates per trace. The reply holds calcium and spikes [n,
// n_frames_padded], 0 at the padded frames, and b, g0, g1, sn and lam of each trace, or the error of the first trace
// that oasis cannot deconvolve.

// the errors of deconvolve_ar2 by their codes (ar2::Error of js/oasis/src/ar2.rs), the ValueError, IndexError or
// ZeroDivisionError of oasis's Python code
const ERRORS = {
    1: "math domain error: the roots of the AR(2) coefficients are not real and positive",
    2: "oasis cannot deconvolve a trace of 51 to 99 frames with AR(2)",
    3: "oasis cannot deconvolve a trace of fewer than 5 frames with AR(2)",
    4: "division by zero: a root of the AR(2) coefficients is 1",
};

// the instance of the module, a promise, since a batch can come before its instantiation ends
let instance = null;

self.onmessage = async ({ data }) => {
    if (data.module !== undefined) {
        instance = WebAssembly.instantiate(data.module, {});
        return;
    }
    // an exception of an async handler would not reach the main thread: it gets the error as the reply
    try {
        const wasm = (await instance).exports;
        const { traces, nFrames, nFramesPadded, tauD, tauR, frameRate, deviates } = data;
        const n = traces.length / nFrames;
        const calcium = new Float32Array(n * nFramesPadded);
        const spikes = new Float32Array(n * nFramesPadded);
        const parameters = new Float64Array(5 * n);
        for (let i = 0; i < n; i++) {
            // views made again after each call: the memory of the module can grow, which detaches its buffer
            const pointer = wasm.trace_buffer(nFrames);
            new Float32Array(wasm.memory.buffer, pointer, nFrames).set(traces.subarray(i * nFrames, (i + 1) * nFrames));
            const code = wasm.deconvolve_ar2(tauD, tauR, frameRate, deviates[2 * i], deviates[2 * i + 1]);
            if (code !== 0) {
                self.postMessage({ error: ERRORS[code], trace: i });
                return;
            }
            calcium.set(new Float32Array(wasm.memory.buffer, wasm.calcium(), nFrames), i * nFramesPadded);
            spikes.set(new Float32Array(wasm.memory.buffer, wasm.spikes(), nFrames), i * nFramesPadded);
            parameters.set(new Float64Array(wasm.memory.buffer, wasm.parameters(), 5), 5 * i);
        }
        self.postMessage({ calcium, spikes, parameters }, [calcium.buffer, spikes.buffer, parameters.buffer]);
    } catch (error) {
        self.postMessage({ error: String(error?.message ?? error), trace: 0 });
    }
};
