// The tuning panel: for each adapter of the device menu, its stored config (kernel_config.js) with the hardware values
// that the tuner (tuning.js) measured, the values of the parameters of the kernels and the times of their candidates.

import { loadKernelConfig } from "../core/kernel_config.js";

/** a table with a header row and rows, each cell a string or a node */
function createTable(header, rows) {
    const table = document.createElement("table");
    for (const [cells, tag] of [[header, "th"], ...rows.map((row) => [row, "td"])]) {
        const row = table.insertRow();
        for (const cell of cells) {
            const element = document.createElement(tag);
            element.append(cell);
            row.append(element);
        }
    }
    return table;
}

/**
 * the candidates of a parameter, [name, ms, whether their bits differ from those of the default] each, on one line, the
 * chosen candidate in bold
 */
function formatCandidates(candidates, chosen) {
    const line = document.createElement("span");
    candidates.forEach(([name, ms, differs], i) => {
        const item = document.createElement(name === chosen ? "b" : "span");
        item.textContent = `${name}: ${ms.toFixed(2)} ms${differs ? " (other bits)" : ""}`;
        line.append(i > 0 ? ", " : "", item);
    });
    return line;
}

// the descriptions of the parameters of the motion correction kernels, by parameter of MOTION_CORRECTION_DEFAULTS
const MOTION_CORRECTION_PARAMETERS = {
    realFftRowsWorkgroup: "invocations of a workgroup of real_fft_rows.wgsl",
    fftColumnsWorkgroup: "invocations of a workgroup of fft_columns and ifft_columns of fft_columns.wgsl",
    subpixelSumsWorkgroup: "invocations of a workgroup of subpixel_sums of subpixel_shifts.wgsl",
    subpixelChunk: "chunk of subpixel_shifts.wgsl",
    shiftRowsWorkgroup: "invocations of a workgroup along the rows of apply_rigid_shifts.wgsl",
    patchPeaksWorkgroup: "invocations of a workgroup of patch_peaks of patch_shifts.wgsl",
};

/** bytes in KiB or MiB */
function formatBytes(bytes) {
    return bytes < 2 ** 20 ? `${bytes / 2 ** 10} KiB` : `${bytes / 2 ** 20} MiB`;
}

/** the rows of the hardware values of config: the value, what the tuner measured */
function getHardwareRows({ hardware }) {
    const bandwidths = Object.entries(hardware.readBandwidthGbPerS).map(([kib, gbPerS]) => `${kib} KiB: ${gbPerS}`);
    return [
        ["L2 cache, the size read before the largest drop of the read bandwidth", formatBytes(hardware.l2Bytes)],
        ["read bandwidth by size read, GB/s", bandwidths.join(", ")],
        ["read bandwidth from memory", `${hardware.memoryBandwidthGbPerS} GB/s`],
        [
            "workgroups at the same time with the largest workgroup memory",
            String(hardware.concurrentWorkgroupsLargestMemory),
        ],
        ["workgroup memory", formatBytes(hardware.maxWorkgroupMemory)],
        ["invocations per workgroup", String(hardware.maxInvocationsPerWorkgroup)],
        ["timestamp queries", hardware.timestamps ? "yes" : "no, the times are those of the queue"],
        [
            "memory of the buffers that the compression uploads through, measured up to 2 GiB",
            hardware.uploadBytes === undefined ? "not measured" : formatBytes(hardware.uploadBytes),
        ],
    ];
}

/** the rows of the parameters of config: the parameter, its value, the times of its candidates */
function getParameterRows(config) {
    const { maximin, detrender, gram, blockSketch, blockProjection, cellSpmmT, traceStatistics } = config.measurements;
    const rows = maximin.map(({ tiled, window, nFrames, times, differ }) => {
        const { segmentFrames } = config.maximinSegments.find(
            (segment) => segment.tiled === tiled && segment.window === window && segment.nFrames === nFrames
        );
        const candidates = Object.entries(times).map(([length, ms]) => [length, ms, differ.includes(Number(length))]);
        return [
            `segment length of maximin.wgsl, traces in ${tiled ? "tiles" : "rows"}, window of ${window} frames, ` +
                `${nFrames} frames`,
            String(segmentFrames),
            formatCandidates(candidates, String(segmentFrames)),
        ];
    });

    const { times, differ } = detrender;
    const tracesPerInvocation = String(config.subtractTrendTracesPerInvocation);
    rows.push([
        "traces per invocation of the subtraction of the trends of traces in rows",
        tracesPerInvocation,
        formatCandidates(
            [
                ["1", times.default.subtract, false],
                ["4", times["4 traces per invocation"].subtract, differ.includes("4 traces per invocation")],
            ],
            tracesPerInvocation
        ),
    ]);

    // gram.wgsl, its variant and the GEMM for each number of rows that gram.wgsl takes on the device: the kernel is the
    // first one whose bits equal those of the GEMM for all of them, see tuneGram
    for (const [nRows, rowTimes] of Object.entries(gram.times)) {
        const faster = gram.kernel !== null && rowTimes[gram.kernel] < rowTimes.gemm ? gram.kernel : "GEMM";
        const kernels = Object.entries(gram.differ).map(([kernel, differRows]) => [
            kernel,
            rowTimes[kernel],
            differRows.includes(Number(nRows)),
        ]);
        const candidates = [...kernels, ["GEMM", rowTimes.gemm, false]];
        rows.push([`Gram matrix of ${nRows} rows`, faster, formatCandidates(candidates, faster)]);
    }
    const gramKernel = config.shaders["gram.wgsl"] ?? "gram.wgsl";
    rows.push([
        `invocations of a workgroup of ${gramKernel} at most`,
        config.gramMaxInvocations === 0 ? "0, the GEMM only" : String(config.gramMaxInvocations),
        "",
    ]);

    // the loads of the next words during the products of block_products.wgsl
    for (const [description, { times, differ }, value] of [
        [
            "block_sketch loads the words of the next step of frames during the products of a step",
            blockSketch,
            config.blockSketchPrefetch,
        ],
        [
            "block_projection loads the words of the next row of a block during the products of a row",
            blockProjection,
            config.blockProjectionPrefetch,
        ],
    ]) {
        const prefetch = value ? "yes" : "no";
        const candidates = [
            ["yes", times.default, false],
            ["no", times["no prefetch"], differ.includes("no prefetch")],
        ];
        rows.push([description, prefetch, formatCandidates(candidates, prefetch)]);
    }

    // the tile of the ring kernel of the background, columns x rows, see tuneRing
    const ringTile = `${config.ringTile[0]}x${config.ringTile[1]}`;
    const ring = config.measurements.ring;
    const ringCandidates =
        ring === undefined
            ? ""
            : formatCandidates(
                  Object.entries(ring.times).map(([name, ms]) => [name, ms, ring.differ.includes(name)]),
                  ringTile
              );
    rows.push(["tile of the ring kernel of the background, columns x rows", ringTile, ringCandidates]);

    for (const [original, measurement] of [
        ["cell_spmm_t.wgsl", cellSpmmT],
        ["trace_statistics_workgroup.wgsl", traceStatistics],
    ]) {
        const chosen = config.shaders[original] ?? original;
        const candidates = Object.entries(measurement.times).map(([name, ms]) => [
            name,
            ms,
            measurement.differ.includes(name),
        ]);
        rows.push([`kernel file of ${original}`, chosen, formatCandidates(candidates, chosen)]);
    }

    for (const { length, parameter, times, differ } of config.measurements.motionCorrection) {
        const chosen = String(config.motionCorrection[parameter].find(([tunedLength]) => tunedLength === length)[1]);
        const candidates = Object.entries(times).map(([value, ms]) => [value, ms, differ.includes(Number(value))]);
        rows.push([
            `${MOTION_CORRECTION_PARAMETERS[parameter]}, FFT length ${length}`,
            chosen,
            formatCandidates(candidates, chosen),
        ]);
    }
    return rows;
}

/**
 * fills panel, a dialog, with the stored config of each adapter of adapters, the entries of the device menu (see
 * listAdapters in main.js), and shows it
 */
export function showTuning(panel, adapters) {
    const sections = adapters.map(({ label, configKey }) => {
        const section = document.createElement("section");
        const title = document.createElement("h3");
        title.textContent = label;
        section.append(title);
        const config = loadKernelConfig(configKey);
        if (config === null) {
            section.append("no stored tuning: the kernels use their values before the tuning");
            return section;
        }
        const { total, ...parts } = config.measurements.seconds;
        const summary = document.createElement("p");
        const partSeconds = Object.entries(parts).map(([name, seconds]) => `${name} ${seconds} s`);
        summary.textContent = `tuned in ${total} s: ${partSeconds.join(", ")}`;
        section.append(
            summary,
            createTable(["hardware value", "measured"], getHardwareRows(config)),
            createTable(["parameter", "value", "times of the candidates"], getParameterRows(config))
        );
        return section;
    });
    panel.querySelector(".tuning-content").replaceChildren(...sections);
    panel.showModal();
}
