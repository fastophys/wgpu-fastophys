// The parameters of the steps of the pipelines, as the forms of their cards show them (form.js, steps.js): the type of
// each value, its default, its limits, its help text with masknmf's name, and whether it is in the advanced section;
// the steps of each pipeline and the defaults of its values (PIPELINES); the checks of each step across its fields
// and against the movie (checkStep); and the smallest movie of a pipeline (getMovieLimits), which the start dialog
// checks. The defaults of STEP_FIELDS are those of the two-photon pipeline, the values of
// run_pipeline_2p.py: masknmf's TwoPhotonCalciumPipeline with blocks of 32 x 32 pixels and one demixing pass with a
// mad correlation threshold of 0.6. The one-photon pipeline has the values of masknmf's OnePhotonCalciumPipeline, as
// the Python OnePhotonPipeline.
//
// A field has these members:
// - key: the name of the value in the config of the step
// - label: the text in the form, masknmf's name with spaces
// - type: "integer", "number", "fraction" (a number from 0 to 1), "pair" (two numbers: rows and columns, or a first and
//   a last value), "toggle" (true or false) or "choice" (one of choices)
// - element: the type of the two numbers of a pair, "integer" or "fraction"; pairLabels: the names of the two numbers
// - defaultValue: the value of a reset, null for a value that the user must give
// - min, max: the limits of each number; minExclusive: the number must be above min; even: an even whole number
// - increment: the change of the minus and the plus button of a number; a whole number has them with 1
// - optional: the label of the switch of a value that can be off, which is then null
// - unit: the text after the control
// - advanced: whether the field is in the advanced section of its card
// - when(values): whether the field shows for the values of its step
// - pipeline: the only pipeline whose card has the field, for a field of one pipeline
// - id: the id of its input, for the tests
// - help: the text of its tooltip

import { MAX_COMPONENTS, QR_MAX_ROWS } from "../compress/compressor.js";

// masknmf's num_iterations of compute_template by the kind of the motion correction, the default of the template passes
export const TEMPLATE_PASSES = { rigid: 3, "piecewise rigid": 1 };
// the most patches in a frame of the piecewise rigid motion correction, maxComputeWorkgroupsPerDimension
const MAX_PATCHES = 65535;
// the widest block of the compression in pixels, see block_products.wgsl
const MAX_BLOCK_WIDTH = 64;
// the fewest frames of a movie for every pipeline: on a crop of the two-photon test movie, the compression found no
// components in 5 frames and the detrender stopped with 3, the demixing found no signals in 6 and 9 frames, and 10
// frames ran in the Python and the browser versions
const MIN_FRAMES = 10;
// the largest side and number of frames that getMovieLimits tries
const MAX_LIMIT = 4096;

const isPiecewise = (values) => values.kind === "piecewise rigid";
const hasFinalPass = (values) => values.finalMadCorrelationThreshold !== null;

/**
 * the switch of the out-of-core version of a step, the first row of its card: off, the step runs out of core when it
 * does not fit in the GPU memory; on, always (isOutOfCore in main.js)
 */
const outOfCoreField = (id, help) => ({
    key: "outOfCore",
    label: "out-of-core",
    type: "toggle",
    defaultValue: false,
    id,
    help,
});
// the help text of the switch of the steps that read V of the compression in chunks of frames from a file
const READS_V_HELP =
    "Reads V in chunks of frames from a file. Runs this way automatically when the demixing doesn't fit in GPU " +
    "memory; turn it on to always use it.";

// the fields of masknmf's NMFConfig, of the cards of the demixing passes
const NMF_FIELDS = [
    {
        key: "maxiter",
        label: "iterations",
        type: "integer",
        defaultValue: 40,
        min: 1,
        max: 1000,
        help: "masknmf maxiter: the iterations of each pass",
    },
    {
        key: "supportThreshold",
        label: "support threshold",
        type: "pair",
        element: "fraction",
        pairLabels: ["first", "last"],
        defaultValue: [0.95, 0.4],
        help: "masknmf support_threshold: the correlation threshold of the support updates, at the first and at the " +
            "last update of a pass. In the one-photon demixing, of its first pass",
    },
    {
        key: "ringModelStartPt",
        label: "ring model start",
        type: "integer",
        defaultValue: 0,
        min: 0,
        optional: "ring model",
        help: "masknmf ring_model_start_pt: the iteration at which the ring model of the background starts. Off: " +
            "no ring model",
    },
    {
        key: "deletionThreshold",
        label: "deletion threshold",
        type: "fraction",
        defaultValue: 0.2,
        advanced: true,
        help: "masknmf deletion_threshold",
    },
    {
        key: "minBrightness",
        label: "min brightness",
        type: "number",
        defaultValue: 1,
        min: 0,
        advanced: true,
        help: "masknmf min_brightness: signals that are less bright are deleted",
    },
    {
        key: "ringRadius",
        label: "ring radius",
        type: "integer",
        defaultValue: 10,
        min: 1,
        unit: "px",
        advanced: true,
        help: "masknmf ring_radius: the radius of the ring model of the background",
    },
    {
        key: "backgroundDownsamplingFactor",
        label: "background downsampling factor",
        type: "integer",
        defaultValue: 30,
        min: 1,
        advanced: true,
        help: "masknmf background_downsampling_factor",
    },
    {
        key: "mergeThreshold",
        label: "merge threshold",
        type: "fraction",
        defaultValue: 0.6,
        advanced: true,
        help: "masknmf merge_threshold: the correlation of the traces above which two signals merge",
    },
    {
        key: "mergeOverlapThreshold",
        label: "merge overlap threshold",
        type: "fraction",
        defaultValue: 0.6,
        advanced: true,
        help: "masknmf merge_overlap_threshold",
    },
    {
        key: "updateFrequency",
        label: "update frequency",
        type: "integer",
        defaultValue: 4,
        min: 1,
        advanced: true,
        help: "masknmf update_frequency: the iterations between two support updates",
    },
    {
        key: "cNonneg",
        label: "c nonneg",
        type: "toggle",
        defaultValue: true,
        advanced: true,
        help: "masknmf c_nonneg: nonnegative traces",
    },
    {
        key: "reassignBackground",
        label: "reassign background",
        type: "toggle",
        defaultValue: true,
        advanced: true,
        help: "masknmf reassign_background",
    },
    {
        key: "maxSpeckleSize",
        label: "max speckle size",
        type: "integer",
        defaultValue: 3,
        min: 1,
        unit: "px",
        optional: "despeckle",
        advanced: true,
        help: "masknmf max_speckle_size: after the last iteration, detached islands of at most this many pixels " +
            "are removed. Off: no despeckle",
    },
    {
        key: "speckleConnectivity",
        label: "speckle connectivity",
        type: "choice",
        choices: [4, 8],
        defaultValue: 8,
        advanced: true,
        help: "masknmf speckle_connectivity: 4 or 8 neighbors make an island",
    },
    {
        key: "speckleRelThreshold",
        label: "speckle rel threshold",
        type: "fraction",
        defaultValue: 0.1,
        advanced: true,
        help: "masknmf speckle_rel_threshold",
    },
];

export const STEP_FIELDS = {
    motionCorrection: [
        {
            key: "kind",
            label: "kind",
            type: "choice",
            choices: ["rigid", "piecewise rigid"],
            defaultValue: "rigid",
            id: "motion-correction",
            help: "rigid: one shift for each frame. Piecewise rigid: one shift for each patch of each frame",
        },
        {
            key: "maxShifts",
            label: "max shifts",
            type: "pair",
            element: "integer",
            defaultValue: [15, 15],
            min: 0,
            unit: "px",
            when: (values) => !isPiecewise(values),
            help: "masknmf max_shifts: the largest shift in rows and in columns, in pixels",
        },
        {
            key: "templatePasses",
            label: "template passes",
            type: "integer",
            defaultValue: TEMPLATE_PASSES.rigid,
            min: 1,
            max: 20,
            id: "template-passes",
            help: "masknmf num_iterations of compute_template: 3 for rigid and 1 for piecewise rigid by default",
        },
        {
            key: "referenceHighpassSigma",
            label: "reference highpass sigma",
            type: "number",
            defaultValue: 5,
            min: 0,
            minExclusive: true,
            increment: 1,
            unit: "px",
            optional: "highpass",
            id: "reference-highpass-sigma",
            help: "masknmf reference_highpass_sigma of SpatialHighpassMotionCorrectionConfig: the template and the " +
                "shifts come from the frames filtered with a highpass of this sigma, and the shifts apply to the raw " +
                "frames. Off: from the raw frames",
        },
        {
            key: "minimumPatchSizes",
            label: "minimum patch sizes",
            type: "pair",
            element: "integer",
            defaultValue: [50, 50],
            min: 1,
            unit: "px",
            when: isPiecewise,
            help: "masknmf minimum_patch_sizes: the smallest rows and columns of a patch",
        },
        {
            key: "overlaps",
            label: "overlaps",
            type: "pair",
            element: "integer",
            defaultValue: [5, 5],
            min: 0,
            unit: "px",
            when: isPiecewise,
            help: "masknmf overlaps: the rows and columns that two adjacent patches share",
        },
        {
            key: "maxRigidShifts",
            label: "max rigid shifts",
            type: "pair",
            element: "integer",
            defaultValue: [15, 15],
            min: 0,
            unit: "px",
            when: isPiecewise,
            help: "masknmf max_rigid_shifts: the largest rigid shift in rows and in columns, in pixels",
        },
        {
            key: "maxDeviationRigid",
            label: "max deviation rigid",
            type: "pair",
            element: "integer",
            defaultValue: [2, 2],
            min: 0,
            unit: "px",
            advanced: true,
            when: isPiecewise,
            help: "masknmf max_deviation_rigid: the largest difference of the shift of a patch from the rigid shift",
        },
        {
            key: "metrics",
            label: "metrics",
            type: "toggle",
            defaultValue: false,
            id: "motion-correction-metrics",
            help:
                "Computes the crispness and residual optical flow metric scores described in the original NoRMCorre " +
                "paper",
        },
    ],
    compression: [
        outOfCoreField(
            "out-of-core",
            "Compresses the movie in chunks of frames and saves V to a file. Movies too large for the GPU memory use " +
                "it automatically; turn it on to always use it."
        ),
        {
            key: "frameRate",
            label: "frame rate",
            type: "number",
            defaultValue: null,
            min: 0,
            minExclusive: true,
            unit: "Hz",
            id: "frame-rate",
            help: "the frames per second, for the detrenders of the compression and of the demixing",
        },
        {
            key: "blockSizes",
            label: "block sizes",
            type: "pair",
            element: "integer",
            defaultValue: [32, 32],
            min: 4,
            even: true,
            unit: "px",
            help:
                `masknmf block_sizes: the rows and columns of a block, even, at most ${MAX_BLOCK_WIDTH} columns and ` +
                `${QR_MAX_ROWS} pixels`,
        },
        {
            key: "maxComponents",
            label: "max components",
            type: "integer",
            defaultValue: 20,
            min: 1,
            max: MAX_COMPONENTS,
            help: "masknmf max_components: the most components of a block",
        },
        {
            key: "simConf",
            label: "sim conf",
            type: "integer",
            defaultValue: 5,
            min: 0,
            max: 100,
            advanced: true,
            help: "masknmf sim_conf: the percentile of the statistics of the simulated noise blocks, the thresholds",
        },
        {
            key: "maxConsecutiveFailures",
            label: "max consecutive failures",
            type: "integer",
            defaultValue: 1,
            min: 1,
            advanced: true,
            help: "masknmf max_consecutive_failures: the rejected components in a row that end a block",
        },
        {
            key: "computeNormalizer",
            label: "compute normalizer",
            type: "toggle",
            defaultValue: true,
            advanced: true,
            help: "masknmf compute_normalizer: divide each pixel by its noise standard deviation",
        },
        {
            key: "streamingChunkFrames",
            label: "streaming chunk frames",
            type: "integer",
            defaultValue: 1000,
            min: 16,
            optional: "streaming chunk frames",
            advanced: true,
            when: (values) => values.outOfCore === true,
            id: "streaming-chunk-frames",
            help:
                "the frames of the movie and of V that the GPU holds at once in the out-of-core compression. Off: as " +
                "many as fit in the free GPU memory",
        },
    ],
    filters: [
        outOfCoreField(
            "filters-out-of-core",
            "Filters V in chunks of frames from a file. Runs this way automatically when the filters don't fit in " +
                "GPU memory; turn it on to always use it."
        ),
        {
            key: "rank",
            label: "global signal rank",
            type: "integer",
            defaultValue: 20,
            min: 1,
            max: 100,
            id: "global-signal-rank",
            help: "masknmf rank of GlobalSignalFilterConfig: the components of a randomized SVD of the compressed " +
                "movie that the global signal filter removes",
        },
        {
            key: "numOversamples",
            label: "num oversamples",
            type: "integer",
            defaultValue: 5,
            min: 0,
            max: 100,
            advanced: true,
            help: "masknmf num_oversamples of GlobalSignalFilterConfig: the random columns of the randomized SVD " +
                "beyond the rank",
        },
        {
            key: "filterSigma",
            label: "filter sigma",
            type: "number",
            defaultValue: 5,
            min: 0,
            minExclusive: true,
            increment: 1,
            unit: "px",
            id: "filter-sigma",
            help: "masknmf filter_sigma of SpatialHighpassConfig: the width of the Gaussian of the spatial highpass, " +
                "which subtracts the frame blurred by the Gaussian from the frame",
        },
    ],
    initialization: [
        outOfCoreField(
            "initialization-out-of-core",
            `${READS_V_HELP} The demixing step after it uses the same demixer, so it also runs out of core.`
        ),
        {
            key: "madCorrelationThreshold",
            label: "mad correlation threshold",
            type: "fraction",
            defaultValue: 0.6,
            help: "masknmf mad_correlation_threshold: the correlation that the pixels of a superpixel must exceed",
        },
        {
            key: "sign",
            label: "sign",
            type: "choice",
            choices: ["positive", "negative", "unconstrained"],
            defaultValue: "positive",
            help: "masknmf sign of the initialization and of the demixing: the polarity of the indicator",
        },
        {
            key: "madThreshold",
            label: "mad threshold",
            type: "number",
            defaultValue: 1,
            min: 0,
            advanced: true,
            help: "masknmf mad_threshold: the deviations above it, in median absolute deviations, count",
        },
        {
            key: "minPeakDistance",
            label: "min peak distance",
            type: "integer",
            defaultValue: 3,
            min: 1,
            unit: "px",
            advanced: true,
            help: "masknmf min_peak_distance: the smallest distance between two peaks of the local correlation image",
        },
        {
            key: "residualThreshold",
            label: "residual threshold",
            type: "fraction",
            defaultValue: 0.3,
            advanced: true,
            help: "masknmf residual_threshold: the selection of the pure superpixels",
        },
        {
            key: "patchSize",
            label: "patch size",
            type: "pair",
            element: "integer",
            defaultValue: [40, 40],
            min: 1,
            unit: "px",
            advanced: true,
            help: "masknmf patch_size: the rows and columns of the patches of the selection of pure superpixels",
        },
        {
            key: "windowFrames",
            label: "correlation window frames",
            type: "integer",
            defaultValue: 10000,
            min: 100,
            optional: "correlation window frames",
            advanced: true,
            id: "correlation-window-frames",
            help:
                "the frames of each window of the local correlation image, which overlap by half. Off: windows of " +
                "10,000 frames for a movie of more than 20,000 frames, else all frames",
        },
    ],
    filteredDemixing: [
        outOfCoreField("filtered-demixing-out-of-core", READS_V_HELP),
        {
            key: "passes",
            label: "passes",
            type: "integer",
            defaultValue: 2,
            min: 1,
            max: 20,
            id: "filtered-passes",
            help: "the passes of masknmf's filtered_demixing_config: each pass after the first starts from a new " +
                "initialization on the residual of the pass before it, with the values of the initialization step",
        },
        ...NMF_FIELDS,
    ],
    demixing: [
        outOfCoreField("demixing-out-of-core", READS_V_HELP),
        ...NMF_FIELDS,
        {
            key: "finalMadCorrelationThreshold",
            label: "final mad correlation threshold",
            type: "fraction",
            defaultValue: 0.5,
            optional: "final pass",
            pipeline: "onePhoton",
            id: "final-mad-correlation-threshold",
            help: "masknmf mad_correlation_threshold of the initialization of the final pass of " +
                "unfiltered_demixing_config, on the residual of the first pass, with the other values of the " +
                "initialization step. Off: no final pass",
        },
        {
            key: "finalSupportThreshold",
            label: "final support threshold",
            type: "pair",
            element: "fraction",
            pairLabels: ["first", "last"],
            defaultValue: [0.95, 0.6],
            pipeline: "onePhoton",
            when: hasFinalPass,
            help: "masknmf support_threshold of the final pass, at the first and at the last support update",
        },
        {
            key: "finalPatchSize",
            label: "final patch size",
            type: "pair",
            element: "integer",
            defaultValue: [40, 40],
            min: 1,
            unit: "px",
            advanced: true,
            pipeline: "onePhoton",
            when: hasFinalPass,
            help: "masknmf patch_size of the initialization of the final pass",
        },
        {
            key: "carryBackground",
            label: "carry background",
            type: "toggle",
            defaultValue: true,
            advanced: true,
            pipeline: "onePhoton",
            when: hasFinalPass,
            help: "masknmf carry_background of the initialization of the final pass: its local correlation image is " +
                "that of the residual of the first pass with its ring term",
        },
    ],
    deconvolution: [
        {
            key: "model",
            label: "model",
            type: "choice",
            choices: ["AR(1)", "AR(2)"],
            defaultValue: "AR(1)",
            id: "deconvolution-model",
            help: "the autoregressive process of the calcium in oasis's deconvolve: AR(1), an instant rise and a " +
                "decay, or AR(2), a rise time and a decay",
        },
        {
            key: "decayTime",
            label: "decay time",
            type: "number",
            defaultValue: 0.4,
            min: 0,
            minExclusive: true,
            increment: 0.1,
            unit: "s",
            optional: "given decay time",
            id: "decay-time",
            help: "oasis tau_d of deconvolve: the decay time of the calcium indicator, for the coefficients of " +
                "every trace at the frame rate, with the rise time for AR(2). Off: the coefficients estimated from " +
                "the autocovariance of each trace, as oasis does by default, for AR(2) with the rise time",
        },
        {
            key: "riseTime",
            label: "rise time",
            type: "number",
            defaultValue: 0.05,
            min: 0,
            minExclusive: true,
            increment: 0.01,
            unit: "s",
            when: (values) => values.model === "AR(2)" && values.decayTime !== null,
            id: "rise-time",
            help: "oasis tau_r of deconvolve: the rise time of the calcium indicator, for the AR(2) coefficients of " +
                "every trace with the decay time",
        },
    ],
};

// the pipelines by key: the title, the steps in their order, and the defaults of the values of the steps that differ
// from those of STEP_FIELDS, from masknmf's default_configs of the pipeline
export const PIPELINES = {
    twoPhoton: {
        title: "two-photon",
        steps: ["motionCorrection", "compression", "initialization", "demixing", "deconvolution"],
        defaults: {
            motionCorrection: { referenceHighpassSigma: null },
            compression: { streamingChunkFrames: null },
            initialization: { windowFrames: null },
            deconvolution: { decayTime: null },
        },
    },
    onePhoton: {
        title: "one-photon",
        steps: [
            "motionCorrection",
            "compression",
            "filters",
            "initialization",
            "filteredDemixing",
            "demixing",
            "deconvolution",
        ],
        defaults: {
            motionCorrection: {
                kind: "piecewise rigid",
                templatePasses: TEMPLATE_PASSES["piecewise rigid"],
                minimumPatchSizes: [100, 100],
                overlaps: [30, 30],
                maxRigidShifts: [30, 30],
                maxDeviationRigid: [3, 3],
            },
            compression: { streamingChunkFrames: null },
            initialization: {
                madCorrelationThreshold: 0.8,
                minPeakDistance: 10,
                patchSize: [50, 50],
                windowFrames: null,
            },
            filteredDemixing: { supportThreshold: [0.95, 0.7], ringModelStartPt: null },
            demixing: { supportThreshold: [0.95, 0.7], ringRadius: 50, backgroundDownsamplingFactor: 50 },
            deconvolution: { decayTime: null },
        },
    },
};

/** the fields of the card of step in pipeline: the fields of all pipelines and those of pipeline */
export function getFields(step, pipeline) {
    return STEP_FIELDS[step].filter((field) => field.pipeline === undefined || field.pipeline === pipeline);
}

/** the default values of the card of step in pipeline, by key */
export function getDefaults(step, pipeline) {
    const defaults = Object.fromEntries(getFields(step, pipeline).map(({ key, defaultValue }) => [key, defaultValue]));
    return structuredClone({ ...defaults, ...PIPELINES[pipeline].defaults[step] });
}

/**
 * the errors of the values of a step across its fields and against the movie, { key: message }: values whose fields
 * have errors of their own (null) are not checked here. movie: { height, width, nFrames }, or null before a movie
 */
export function checkStep(step, values, movie) {
    const errors = {};
    const sides = movie === null ? null : [movie.height, movie.width];
    const given = (...keys) => keys.every((key) => values[key] !== null && values[key] !== undefined);
    // the error of a radius of a filter kernel that is not less than the sides of the frames
    const checkRadius = (key, radius) => {
        if (sides !== null && radius >= Math.min(...sides)) {
            errors[key] = `a kernel of radius ${radius} px, less than the frame: ${sides[0]} x ${sides[1]} px`;
        }
    };
    if (step === "motionCorrection" && sides !== null) {
        const halfSides = sides.map((side) => Math.floor(side / 2));
        const shiftsKey = isPiecewise(values) ? "maxRigidShifts" : "maxShifts";
        if (given(shiftsKey) && values[shiftsKey].some((shift, axis) => shift >= halfSides[axis])) {
            errors[shiftsKey] = `less than half the frame: ${halfSides[0]} x ${halfSides[1]} px`;
        }
        if (isPiecewise(values) && given("minimumPatchSizes", "overlaps")) {
            const { minimumPatchSizes, overlaps } = values;
            if (overlaps.some((overlap, axis) => overlap >= sides[axis])) {
                errors.overlaps = `less than the frame: ${sides[0]} x ${sides[1]} px`;
            } else if (minimumPatchSizes.some((size, axis) => size >= sides[axis])) {
                errors.minimumPatchSizes = `less than the frame: ${sides[0]} x ${sides[1]} px`;
            } else if (minimumPatchSizes.some((size, axis) => size <= 2 * overlaps[axis])) {
                errors.minimumPatchSizes = "more than twice the overlaps";
            } else {
                // the patches of each axis, as getPatchStarts of motion_correction.js counts them
                const counts = sides.map((side, axis) =>
                    Math.floor((side - overlaps[axis]) / (minimumPatchSizes[axis] - overlaps[axis]))
                );
                if (counts[0] * counts[1] > MAX_PATCHES) {
                    errors.minimumPatchSizes = `${counts[0] * counts[1]} patches, more than ${MAX_PATCHES}`;
                }
            }
        }
        const deviations = values.maxDeviationRigid;
        if (isPiecewise(values) && given("maxDeviationRigid") && deviations.some((d, axis) => d >= halfSides[axis])) {
            errors.maxDeviationRigid = `less than half the frame: ${halfSides[0]} x ${halfSides[1]} px`;
        }
        // the half side of masknmf's highpass kernel, see getHighpassTaps of motion_correction.js
        if (given("referenceHighpassSigma")) {
            checkRadius("referenceHighpassSigma", Math.floor((3 * values.referenceHighpassSigma) / 2));
        }
    }
    if (step === "compression" && sides !== null && given("blockSizes")) {
        const [rows, columns] = values.blockSizes;
        if (rows > sides[0] || columns > sides[1]) {
            errors.blockSizes = `at most the frame: ${sides[0]} x ${sides[1]} px`;
        } else if (columns > MAX_BLOCK_WIDTH) {
            errors.blockSizes = `at most ${MAX_BLOCK_WIDTH} columns`;
        } else if (rows * columns > QR_MAX_ROWS) {
            errors.blockSizes = `at most ${QR_MAX_ROWS} pixels, for example 32 x 32`;
        } else if (values.outOfCore && columns % 4 !== 0) {
            // block_gram.wgsl of the out-of-core compression reads 4 pixels of a row at once
            errors.blockSizes = "a multiple of 4 columns out of core";
        }
    }
    // the out-of-core compression always divides each pixel by its noise std
    if (step === "compression" && values.outOfCore && values.computeNormalizer === false) {
        errors.outOfCore = "needs compute normalizer";
    }
    if (step === "filters") {
        // the radius of the Gaussian, see filterSpatialHighpass of filters.js
        if (given("filterSigma")) {
            checkRadius("filterSigma", Math.trunc(3 * values.filterSigma));
        }
        const columns = movie === null ? Infinity : Math.min(movie.nFrames, movie.height * movie.width);
        if (given("rank", "numOversamples") && values.rank + values.numOversamples > columns) {
            errors.rank = `with the oversamples at most the frames and the pixels: ${columns}`;
        }
    }
    const checkPatchSize = (key) => {
        if (sides !== null && given(key) && values[key].some((size, axis) => size > sides[axis])) {
            errors[key] = `at most the frame: ${sides[0]} x ${sides[1]} px`;
        }
    };
    if (step === "initialization") {
        checkPatchSize("patchSize");
    }
    if (step === "demixing" || step === "filteredDemixing") {
        for (const key of ["supportThreshold", "finalSupportThreshold"]) {
            if (given(key) && values[key][1] > values[key][0]) {
                errors[key] = "the last value at most the first one";
            }
        }
        if (given("maxiter", "ringModelStartPt") && values.ringModelStartPt >= values.maxiter) {
            errors.ringModelStartPt = `less than the iterations, ${values.maxiter}`;
        }
        checkPatchSize("finalPatchSize");
    }
    return errors;
}

/**
 * the smallest movie for the steps of pipeline from start on ("motionCorrection" or "compression") with values, the
 * values of their cards by step: { height, width, nFrames }, the smallest of each for which checkStep finds no errors,
 * and at least MIN_FRAMES frames. null if the values have errors on every movie
 */
export function getMovieLimits(pipeline, start, values) {
    // a start with the compression skips the card of the motion correction
    const steps = PIPELINES[pipeline].steps.filter((step) => step !== "motionCorrection" || start === step);
    const fits = (movie) => steps.every((step) => Object.keys(checkStep(step, values[step], movie)).length === 0);
    // the smallest value up to MAX_LIMIT for which fitsValue is true, null without one
    const getSmallest = (fitsValue) => {
        for (let value = 1; value <= MAX_LIMIT; value++) {
            if (fitsValue(value)) {
                return value;
            }
        }
        return null;
    };
    const side = getSmallest((value) => fits({ height: value, width: value, nFrames: MAX_LIMIT }));
    if (side === null) {
        return null;
    }
    return {
        height: getSmallest((value) => fits({ height: value, width: side, nFrames: MAX_LIMIT })),
        width: getSmallest((value) => fits({ height: side, width: value, nFrames: MAX_LIMIT })),
        nFrames: Math.max(MIN_FRAMES, getSmallest((value) => fits({ height: side, width: side, nFrames: value }))),
    };
}
