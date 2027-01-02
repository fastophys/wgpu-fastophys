// The browser version of run_pipeline_2p.py and of the Python OnePhotonPipeline: a motion corrected movie or a raw
// movie dropped onto the window, its frames read lazily from the file and shown with three.js on the WebGPU device of
// the computations. After a drop, the start dialog (start_dialog.js) asks for the frame rate, the pipeline and the
// first step. The panel at the left has a card for each step of the pipeline (steps.js), with the values of its
// parameters (parameters.js): masknmf's rigid or piecewise rigid motion correction of a raw movie, of 8-bit or 16-bit
// integers, the compression, the superpixel initialization and masknmf's demixing passes, viewed while they run. The
// two-photon pipeline runs the first of the passes of masknmf's TwoPhotonCalciumPipeline. The one-photon pipeline runs
// those of its OnePhotonCalciumPipeline: the filters of the compression (its global signal filter, then its spatial
// highpass), the initialization and the filtered demixing on the highpassed compression, then the demixing of the
// compression from the signals of the filtered demixing. The compression of a raw movie without a run of the motion
// correction estimates the shifts in its read of the movie. A new run of a step frees all GPU memory and shows the
// steps before it again; a step clears the results of the steps after it. A drop of masknmf's HDF5 file of its motion
// correction loads that.
//
// At the right, a tab for each step shows its images, each with a colorbar of its contrast limits on its right: drag a
// handle to move it, between the handles to move both, and double click a value to type it in. The motion correction
// shows the raw movie, after its run also the motion corrected frames and, with its switch, the template; the
// compression the movie that it reads and the compressed frames; the filters the compressed frames, those without the
// global signal and the highpassed ones; the initialization the local correlation image with its superpixels (red) and
// pure superpixels (green); the demixing the compressed frames and the frames of masknmf's AC and residual arrays, all
// three with the contours of the signals, and the filtered demixing the same frames of the highpassed compression. The
// compressed, AC and residual frames are without rescaling.
// The wheel zooms the images around the pixel under the pointer and a drag pans them, all images together. The slider
// sets the frame, and so do the plots below the images (line_plots.js). Below the motion correction, the shift plots
// show the mean shifts as masknmf's MotionCorrectionVis shows them. With piecewise rigid shifts, white vectors over the
// movie show the shift of each patch minus the mean of its frame; a click on a patch shows its shifts in a subplot,
// Shift+Click in one more, and the pointer over a patch or its subplot highlights both. The switch "show patches" of
// the card of the motion correction shows the patches of its values. In the compression tab, a click on a pixel sets
// the region, Shift+Click adds a pixel, and with the lasso switch a drag draws a polygon around the pixels of the
// region: the plot below shows the mean of the region in each frame before and after the compression
// (region_traces.js). In the tab of the demixing of the signals shown, the filtered demixing of the one-photon pipeline
// until its demixing runs, a double click on a signal of the PMD, AC or residual image chooses it, Shift+double click
// one more, and the plots below show the traces of the chosen signals, one subplot each, or one for all with the
// overlay switch. A chosen signal has a color of glasbey for its contour and its trace, and the pointer over it or over
// its subplot highlights both.
//
// At the first visit, a dialog (first_visit_dialog.js) asks the user to close the other programs that use the GPU,
// recommends Firefox in other browsers, and asks for the default GPU, which the device menu shows at each visit. Then
// the tuner (tuning.js) measures the parameters of the kernels for each adapter of the device menu and stores them in
// the browser, with an overlay that shows its progress. "tuning" shows the stored parameters.

import * as THREE from "three/webgpu";
import { clamp, float, ivec2, min, texture, textureLoad, uniform, uv, vec2 } from "three/tsl";

import {
    createBuffer,
    createEmptyBuffer,
    createTexture,
    destroyComputations,
    hashShaders,
    preloadShaders,
    readBuffers,
    roundUp,
    setDevice,
    setMemoryLimit,
    writeBuffer,
} from "./core/gpu.js";
import {
    KernelConfig,
    getAdapterKey,
    loadKernelConfig,
    removeKernelConfig,
    saveKernelConfig,
    setKernelConfig,
    setKernelHash,
} from "./core/kernel_config.js";
import { TUNING_SHADERS, measureUploadBytes, tuneKernelConfig } from "./tuning.js";
import { trackMovieNotOpened, trackMovieOpened, trackRun, trackRunEnd, trackStart } from "./analytics.js";
import { showTuning } from "./ui/tuning_panel.js";
import { TiffMovie } from "./io/tiff.js";
import { ScanImageTiff, isScanImageTiff } from "./io/scanimage_tiff.js";
import { AviMovie, Hdf5Movie, ZarrMovie } from "./io/array_movie.js";
import { MovieView } from "./io/movie_view.js";
import {
    MotionCorrectionProjections,
    PiecewiseRigidMotionCorrector,
    RigidMotionCorrector,
    constructMocoTemplate,
    exportMotionCorrection,
    getPatchStarts,
    loadMotionCorrection,
} from "./motion_correct/motion_correction.js";
import {
    HighpassedFrames,
    MOTION_CORRECTED_FRAMES_SHADERS,
    MotionCorrectedFrames,
    RollingFrames,
} from "./motion_correct/frames.js";
import { DETRENDER_SHADERS, SplineDetrender, getGeometricKnotPositions } from "./core/detrender.js";
import { COMPRESSOR_SHADERS, Compressor } from "./compress/compressor.js";
import { CompressionBuffers, createTemporalBuffer } from "./compress/compression.js";
import { CompressionFilters, FILTERS_SHADERS } from "./compress/filters.js";
import { REGION_TRACES_SHADERS, RegionTraces } from "./compress/region_traces.js";
import { DEMIXING_FRAMES_SHADERS, DemixingFrames } from "./demix/frames.js";
import { OUT_OF_CORE_SHADERS, OutOfCoreCompression, OutOfCoreCompressor } from "./out_of_core/compressor.js";
import { OUT_OF_CORE_DEMIXER_SHADERS, OutOfCoreDemixer } from "./out_of_core/demixer.js";
import { OutOfCoreSplineDetrender } from "./out_of_core/detrender.js";
import { OUT_OF_CORE_FILTERS_SHADERS, OutOfCoreFilters } from "./out_of_core/filters.js";
import { OutOfCoreFrames, OutOfCoreSignalBuffers } from "./out_of_core/frames.js";
import { OutOfCoreDetrender } from "./out_of_core/trend.js";
import { checkVFolder, removeStaleFolders, removeVFiles, requestPersistentStorage } from "./out_of_core/v_file.js";
import { DEMIXER_SHADERS, Demixer, NoSignalsDetectedError } from "./demix/demixer.js";
import { getWindowFrames } from "./demix/windows.js";
import { DECONVOLUTION_SHADERS, Deconvolver } from "./demix/deconvolution.js";
import { SignalBuffers } from "./demix/hals.js";
import { pairwiseSum, quantile } from "./core/arrays.js";
import { writeDemixingResults } from "./demix/results.js";
import { createDownloadWriter } from "./io/download.js";
import { componentAtPixel } from "./ui/rois.js";
import { Colorbar } from "./ui/colorbar.js";
import { LinePlots, SUBPLOT_HEIGHT } from "./ui/line_plots.js";
import { COLORMAPS, GLASBEY_LIGHT } from "./ui/colormaps.js";
import { ColormapMenu } from "./ui/colormap_menu.js";
import { CropSelector } from "./ui/crop_selector.js";
import { SubsetSelector } from "./ui/subset_selector.js";
import { PIPELINES, TEMPLATE_PASSES, getDefaults, getMovieLimits } from "./ui/parameters.js";
import { StepCard } from "./ui/steps.js";
import { StartDialog } from "./ui/start_dialog.js";
import { FirstVisitDialog } from "./ui/first_visit_dialog.js";
import { AbortDialog } from "./ui/abort_dialog.js";
import { ErrorDialog } from "./ui/error_dialog.js";
import { Tutorial } from "./ui/tutorial.js";

const power = document.getElementById("power");
const memoryLimitInput = document.getElementById("memory-limit");
const tuningButton = document.getElementById("tuning");
const tuningOverlay = document.getElementById("tuning-overlay");
const tuningStep = document.getElementById("tuning-step");
const tuningProgress = document.getElementById("tuning-progress");
const tuningPanel = document.getElementById("tuning-panel");
const tuneAgainButton = document.getElementById("tune-again");
const movieInfo = document.getElementById("movie-info");
const statusText = document.getElementById("status");
// the panel of the cards of the steps, and the main area with the drop zone or the viewer of the movie
const stepsPanel = document.getElementById("steps");
// the About and Tutorial buttons above the cards, the About dialog of index.html and the tutorial (tutorial.js)
const aboutButton = document.getElementById("about-button");
const aboutDialog = document.getElementById("about");
const tutorialButton = document.getElementById("tutorial-button");
const tutorial = new Tutorial();
const mainArea = document.getElementById("main");
const drop = document.getElementById("drop");
const viewer = document.getElementById("viewer");
// the bar at the top of the viewer with a tab for each step, and the row below it with the options of the view of each
// tab: the template switch and the window of the rolling mean of the motion correction, the lasso switch of the
// compression, the radius and the alpha of the squares of the superpixels, the movie options and the contour, overlay
// and compressed switches of the demixing, and the crosshair switch of all tabs
const viewerBar = viewer.querySelector(".viewer-bar");
const tabButtons = [...document.querySelectorAll("#tabs button")];
const viewOptions = viewer.querySelector(".view-options");
const tabOptions = [...viewOptions.querySelectorAll(".tab-options")];
const templateSwitch = document.getElementById("show-template");
const highpassSwitch = document.getElementById("show-highpass");
const rollingWindow = document.getElementById("rolling-window");
const lassoSwitch = document.getElementById("lasso");
const superpixelRadius = document.getElementById("superpixel-radius");
const superpixelRadiusValue = document.getElementById("superpixel-radius-value");
const superpixelAlpha = document.getElementById("superpixel-alpha");
const superpixelAlphaValue = document.getElementById("superpixel-alpha-value");
const contourSwitch = document.getElementById("show-contours");
const overlaySwitch = document.getElementById("overlay-signals");
const compressedSwitch = document.getElementById("show-compressed");
// the button of the movie options of the demixing tabs, their menu, and its switches of the PMD, AC, residual and
// fluctuating background frames, in the order of DEMIXING_IMAGES; the crosshair switch of all tabs
const movieOptionsButton = document.getElementById("movie-options-button");
const movieOptions = document.getElementById("movie-options");
const movieSwitches = [...movieOptions.querySelectorAll("input")];
const crosshairSwitch = document.getElementById("crosshair");
// the titles of the images, and the frame index above the slider
const titlesBox = document.getElementById("image-titles");
const frameControls = viewer.querySelector(".frame-controls");
const canvas = document.getElementById("canvas");
// the canvas of the images, the canvases of their colorbars, the polygon of the lasso over it, and the label of the
// row and the column of the pixel of the crosshair
const imagesBox = document.getElementById("images");
const lassoPath = document.getElementById("lasso-path");
const crosshairLabel = document.getElementById("crosshair-pixel");
// the canvas of the selector of the spatial crop over the images, and the bar of the selector of the temporal subset
// below the slider
const cropCanvas = document.getElementById("crop-canvas");
const subsetBar = document.getElementById("subset-bar");
// the boxes of the plots: the shifts of the motion correction (shiftPlots), the traces of the region (regionPlots)
// and the traces of the chosen signals (signalPlots)
const shiftPlotsBox = document.getElementById("shift-plots");
const regionPlotsBox = document.getElementById("region-plots");
// the progress bar of the reads of the traces of a region, above their plot
const regionProgress = document.getElementById("region-progress");
const signalPlotsBox = document.getElementById("signal-plots");
const slider = document.getElementById("slider");
const frameText = document.getElementById("frame");
// the playback above the slider: a frame back, play or pause, a frame forward, and the frame rate with its stepper
const stepBackButton = document.getElementById("step-back");
const playButton = document.getElementById("play");
const stepForwardButton = document.getElementById("step-forward");
const fpsBox = document.getElementById("fps");
const playbackControls = [stepBackButton, playButton, stepForwardButton, fpsBox, ...fpsBox.parentElement.children];
const errorDialog = new ErrorDialog(document.getElementById("error-dialog"));
// a movie too small for a pipeline shows its message in the error dialog, without an error text
const startDialog = new StartDialog(document.getElementById("start-dialog"), {
    getStepValues,
    showError: (title, message) => errorDialog.show(title, "", message),
});
const firstVisitDialog = new FirstVisitDialog(document.getElementById("first-visit"));
const abortDialog = new AbortDialog(document.getElementById("abort-dialog"));
// the dialog of index.html for a browser without a WebGPU adapter, which listAdapters opens, and the dialog that asks
// for Safari on a Mac, which an inline script of index.html opens at the load of the page
const noWebgpuDialog = document.getElementById("no-webgpu");
const useSafariDialog = document.getElementById("use-safari");

// the exceptions that no code of the page catches, also those of promises, in the error dialog; the console shows them
// too. An error of the dialog itself goes to the console only
window.addEventListener("error", (event) => showUncaughtError(event.error ?? event.message));
window.addEventListener("unhandledrejection", (event) => showUncaughtError(event.reason));
// Firefox 153 on Linux crashed at a reload when its parent process dropped the queue of the device before the textures
// that the WebGPU canvases of the page share with the compositor ("Queue[Id(2,1)] does not exist" in
// wgpu_vksemaphore_destroy). When the page goes away, the canvases give their textures back first; a page that Firefox
// keeps for the back button keeps them. A canvas with a 2D context has no WebGPU context.
window.addEventListener("pagehide", (event) => {
    if (!event.persisted) {
        document.querySelectorAll("canvas").forEach((element) => element.getContext("webgpu")?.unconfigure());
    }
});

/** an exception that no code of the page catches, in the error dialog */
function showUncaughtError(error) {
    try {
        errorDialog.show("Unexpected error", error);
    } catch (dialogError) {
        console.error(dialogError);
    }
}

/** the error that stops a run after the user confirmed its abort, see showStepProgress */
class AbortedRunError extends Error {
    constructor() {
        super("aborted");
        this.name = "AbortedRunError";
    }
}

// the images of the active tab in a row (getTabImages), each with its colorbar on its right, COLORBAR_WIDTH CSS pixels
// wide as in run_pipeline_2p.py
const COLORBAR_WIDTH = 80;
// the images of the tab of each demixing by its step, its PMD, AC, residual and fluctuating background frames, in the
// order of the switches of the movie options (movieSwitches): a double click on them chooses a signal of that demixing
const DEMIXING_IMAGES = {
    filteredDemixing: ["highpassed", "filteredAc", "filteredResidual", "filteredBackground"],
    demixing: ["compressed", "ac", "residual", "background"],
};
// the demixing tab of the signals of the initialization by the pipeline: the initialization reads the compression of
// that demixing, whose step is the pass after the initialization, with the same demixer
const INITIALIZED_TAB = { twoPhoton: "demixing", onePhoton: "filteredDemixing" };
// the steps after the compression with an out-of-core version and its switch, which read V of a compression in the GPU
// memory or from a file (isOutOfCore, moveCompressions)
const READS_V_STEPS = ["filters", "initialization", "filteredDemixing", "demixing"];
// the passes of the demixing, whose tabs show their frames while they run, without interactions (isBlankTab)
const DEMIXING_PASSES = ["filteredDemixing", "demixing"];
// the most subplots of the shift plots and of the signal plots in view, more in a scroll (.plots in theme.css), and
// the height of the plot of the region in CSS pixels
const MAX_SUBPLOTS = 3;
const REGION_PLOT_HEIGHT = 2 * SUBPLOT_HEIGHT;
// the alpha of the contours of the signals that are not chosen, white, and of the footprint of the chosen signal under
// the pointer, in its color (drawContours)
const CONTOUR_ALPHA = 26;
const FOOTPRINT_ALPHA = 90;
// the pixels of the region over the images of the compression (drawRegionOverlay): white, alpha 0.4
const REGION_FILL = [255, 255, 255, 102];
// the height of the main area beside the parts of the viewer in CSS pixels: its padding and the gaps between the parts
const VIEWER_SPACING = 90;
// the title above each image, by its name; the movie of a float32 movie is "Movie"
const IMAGE_TITLES = {
    movie: "Raw",
    highpassedMovie: "Highpassed",
    corrected: "Motion corrected",
    template: "Template",
    compressed: "Compressed",
    globalRemoved: "Global signal removed",
    highpassed: "Highpassed",
    initialized: "Initialization",
    ac: "Demixed reconstruction",
    residual: "Residual",
    background: "Fluctuating background",
    filteredAc: "Demixed reconstruction",
    filteredResidual: "Residual",
    filteredBackground: "Fluctuating background",
};
// the localStorage key of the colormap that the user chose for each image, which the next visit uses again
const COLORMAPS_KEY = "image-colormaps";
// the patches of the piecewise rigid motion correction over the movie images (drawPatchOverlay): the fill of each patch
// (white, alpha 0.1), the outline of a patch with a subplot, and of the patch whose subplot is highlighted
const PATCH_FILL = 26;
const PATCH_OUTLINE = [255, 255, 255, 255];
const PATCH_HIGHLIGHT = [106, 165, 255, 255];
// the background of a highlighted subplot, --hover of theme.css
const HIGHLIGHT = "#232833";
// the color of the fit of a deconvolved signal in the signal plots, over its trace
const FIT_COLOR = "#ffffff";
// the farthest that the pointer of a click on an image goes from its press, in CSS pixels; a longer move is a drag
const CLICK_DISTANCE = 4;
// the colors of the row and the column shifts, those of masknmf's MotionCorrectionVis, and of the traces of the region
// before and after the compression, the same two colors
const SHIFT_COLORS = ["rgb(255, 153, 51)", "rgb(102, 179, 255)"];
const REGION_COLORS = [SHIFT_COLORS[1], SHIFT_COLORS[0]];
// the length of the vector of a shift of one pixel in pixels of the movie, as masknmf's MotionCorrectionVis draws it
const VECTOR_SCALE = 5;
// the largest zoom of the images, from the whole field of view
const MAX_ZOOM = 64;
// the background of the images and of the plots, --background of theme.css
const BACKGROUND = "#0e1014";

// masknmf's frame_batch_size of its pipelines, for the motion correction and the demixing
const FRAME_BATCH_SIZE = 300;
// the largest window of the rolling mean of the tab of the motion correction, and the most bytes of the caches of its
// raw, motion corrected and highpassed frames, 12 bytes per pixel and frame (RollingFrames)
const MAX_ROLLING_WINDOW = 99;
const ROLLING_BYTES = 2 ** 28;
const ROLLING_PIXEL_BYTES = 12;
// the card of each step of the pipelines (PIPELINES of parameters.js) by its key in parameters.js: its title, the id
// of its run button, and for a step without a tab of its own the step whose tab shows its results
const STEP_CARDS = {
    motionCorrection: { title: "Motion correction", runId: "motion-correct" },
    compression: { title: "Compression", runId: "compress" },
    filters: { title: "Filters", runId: "filter" },
    initialization: { title: "Initialization", runId: "initialize" },
    filteredDemixing: { title: "Filtered demixing", runId: "demix-filtered" },
    demixing: { title: "Demixing", runId: "demix" },
    deconvolution: { title: "Deconvolution", runId: "deconvolve", tab: "demixing" },
};
// the localStorage keys of the values of the cards of each pipeline, which the next visit shows again, and of the
// pipeline of the last movie, the first choice of the start dialog
const VALUES_KEYS = { twoPhoton: "step-values", onePhoton: "one-photon-step-values" };
const PIPELINE_KEY = "pipeline";
// the spline detrenders of the runs of masknmf's pipelines, of the compression and of the demixing: the arguments of
// getSplineDetrender after the frames and the frame rate
const DETRENDERS = {
    twoPhoton: {
        compression: { windowSeconds: 40, knotSeconds: 25, sigmaSeconds: 0.3 },
        demixing: { windowSeconds: 20, knotSeconds: 20, sigmaSeconds: 0.3 },
    },
    onePhoton: {
        compression: { windowSeconds: 15, knotSeconds: 10, sigmaSeconds: 0.3, edgeMode: "line" },
        demixing: {
            windowSeconds: 15,
            knotSeconds: 10,
            sigmaSeconds: 0.3,
            geometricFirstSeconds: 0.5,
            edgeMode: "line",
        },
    },
};
// the localStorage key of the default adapter, the power preference of the entry of the device menu that each visit
// shows first: the choice of the first-visit dialog or the last change of the menu
const DEFAULT_ADAPTER_KEY = "default-adapter";
// the localStorage key of the GPU memory limits of the user, in GiB by the key of the config of each adapter
const MEMORY_LIMITS_KEY = "gpu-memory-limits";

let device = null;
let renderer = null;
let scene = null;
let camera = null;
// the colormap textures by name (getColormapTexture), the colormap that the user chose for each image by its name,
// which stays for the images of later movies, runs and visits (loadColormapChoices), and the colormap menu of the
// colorbars
const colormapTextures = {};
const colormapChoices = loadColormapChoices();
const colormapMenu = new ColormapMenu();
// the movie of the steps: sourceMovie, the movie of the file or folder, or a MovieView of its spatial crop
// { top, left, height, width } and its temporal subset [first, stop] of frames, each null for all of it
let movie = null;
let sourceMovie = null;
let spatialCrop = null;
let temporalSubset = null;
// the selectors of the buttons "Spatial crop" and "Temporal subset" of the card of the motion correction while they
// are on, else null: a CropSelector over the images, and a SubsetSelector below the slider with subsetMovie, the movie
// with the spatial crop and all frames of the file, whose frames the image of the movie shows then
let cropSelector = null;
let subsetSelector = null;
let subsetMovie = null;
let cropButton = null;
let clearCropButton = null;
let subsetButton = null;
// the name of the file or folder of the movie, with the path of its array in an HDF5 file or a folder
let movieName = null;
// whether the movie is a raw movie, of 8-bit or 16-bit integers
let raw = false;
// the step whose tab is active, and the names of the images of that tab in their row (getTabImages)
let activeTab = "compression";
let imageNames = [];
// the texture of the frame of the movie that is shown, and the range of the colorbar of its image
let movieTexture = null;
let movieRange = null;
// the images by name: { mesh, vmin, vmax, colormap, overlays, colorbar }
const images = {};
// the width of a colorbar in pixels of the movie, the unit of the scene: COLORBAR_WIDTH at the size of the images
let colorbarSpan = 0;
// the CSS height of the plots of the active tab at the last resize: a change lays the images out again
let plotsHeight = 0;
// the region of the field of view that all images show, as the images of run_pipeline_2p.py share one controller: its
// first column and row, its width and height in pixels
const view = uniform(new THREE.Vector4(0, 0, 1, 1));
// the pointer position and the view at the start of a drag that pans the images
let panStart = null;
// the cards of the steps by step (see createSteps), the button of the motion correction that exports it, and the
// button of the demixing that exports its results
const cards = {};
let exportButton = null;
let exportResultsButton = null;
// the pipeline of the cards (a key of PIPELINES), of the last movie or the stored choice, and its steps in their order
let pipeline = loadPipeline();
let stepOrder = PIPELINES[pipeline].steps;
// the first step of the pipeline for the movie, from the start dialog: "motionCorrection" or "compression"; null before
let firstStep = null;
// the step that runs, or null; whether the user confirmed the abort of its run (abortStep), and the step whose last run
// was aborted, whose card shows "aborted" until a step runs again, or null
let running = null;
let abortRequested = false;
let abortedStep = null;
// the last run of each step by step, { values, detail }: the values of its card at the run and the text after its
// status; null without a result
const runs = Object.fromEntries(Object.keys(STEP_CARDS).map((step) => [step, null]));
// the index in stepOrder of the last step that ran on the GPU since clearImages: before a new run of this step or of a
// step before it, prepareRun frees the GPU memory. stepOrder.length after an error, for a new run of any step
let gpuStep = -1;
// the motion correction of a raw movie, the result of motionCorrect, of compress or of loadMotionCorrection, on the CPU
// for a new run of a later step; its motion corrected frames, the row and the column shift of each frame (see
// getShiftTraces), and the vectors of its patches over the movie image (see createVectors)
let motionCorrection = null;
let corrected = null;
// the frames of the raw movie highpassed with the reference highpass sigma of the card of the motion correction, while
// the highpass switch shows them (HighpassedFrames), or null; and the promise of the calls of showHighpass, which run
// one after another
let highpassed = null;
let highpassing = null;
// the rolling mean of the raw, the motion corrected and the highpassed frames of the tab of the motion correction, with
// a window of more than one frame, or null
let rolling = null;
let shiftTraces = null;
let vectors = null;
// with the crosshair switch, the lines of the crosshair over the images of the active tab at the pixel under the pointer
// (drawCrosshair), created at the first use, and the client position [x, y] of the pointer over the canvas, or null
let crosshair = null;
let crosshairPointer = null;
// the plots of the mean shifts and of the shifts of the chosen patches (LinePlots), the chosen patches in the order of
// their subplots, and the chosen patch under the pointer, or null; a patch is its index in the patch grid
let shiftPlots = null;
let chosenPatches = [];
let hoveredPatch = null;
// the plots of the traces of the region and of the chosen signals (LinePlots)
let regionPlots = null;
let signalPlots = null;
// the overlay of the patches over the movie images (drawPatchOverlay), the switch of the card of the motion correction
// that fills them, and the texture of the template of the motion correction
let patchOverlay = null;
let patchOption = null;
let templateTexture = null;
// the compression that the page shows and the steps read, on the CPU for a new run of a later step: compressionInMemory
// or outOfCoreCompression, as the last step that read it runs (moveCompressions); its buffers on the GPU in the first
// case
let compression = null;
let compressionBuffers = null;
// the compression in the GPU memory, the result of compress or of toCompression, and in a file, the
// OutOfCoreCompression of compressOutOfCore or of writeCompressionFile, each once a step needed it, else null; the
// frames of the compressed image while the page shows the file (OutOfCoreFrames, those of the demixing tab), and the
// trace of the compressed movie over a region from its file then, { pixels, buffer, getValue }
let compressionInMemory = null;
let outOfCoreCompression = null;
let outOfCoreFrames = null;
let fileTrace = null;
// the region of the compression tab, the indices of its pixels in the field of view, sorted, or null: it stays for a
// new run of a later step. Its overlay over the images of the compression, the traces of the regions (RegionTraces),
// the last trace of the movie before the compression, { pixels, values } of a region, the region whose trace before the
// compression is asked for while another one is computed, and the promise of those computations (computeMovieTraces)
let region = null;
let regionOverlay = null;
let regionTraces = null;
let movieTrace = null;
let requestedTrace = null;
let tracing = null;
// a drag with the lasso: the index of its image in the row, its points in the field of view and on the page, or null
let lasso = null;
// the filtered compressions of the one-photon pipeline, the results of filterCompression on the CPU for a new run of a
// later step: { globalRemoved, highpassed }, results of CompressionFilters or OutOfCoreCompressions, as the last step
// that read them runs; and the frames of the first, DemixingFrames or OutOfCoreFrames. filteredCopies holds them in
// the GPU memory (memory) and in files (file), each once a step needed it, else null
let filtered = null;
let filteredCopies = { memory: null, file: null };
let globalFrames = null;
// the tab of each demixing by its step (DEMIXING_IMAGES), once its compression is on the GPU: { buffers, result,
// frames, traces, contours }, the CompressionBuffers and the result of the compression that it demixes, its PMD, AC and
// residual frames (DemixingFrames), its RegionTraces for the signal plots, and the overlay of the contours of its
// signals over its images; and the demixing of the signals shown, the demixing after the initialization until the
// one-photon demixing runs
const demixingTabs = { filteredDemixing: null, demixing: null };
let signalTab = "demixing";
// the demixer of the signals shown, from the first initialization on
let demixer = null;
// the local correlation image of the last initialization, the pixels of its superpixels and of its pure superpixels
// (Demixer.getSuperpixels) on the CPU, for a new run of a later step, or null
let superpixels = null;
// the signals of the filtered demixing on the CPU (copySignals), for the one-photon demixing and a new run of it
let filteredSignals = null;
// the projections of the movie images by the step whose run computed them, then by the name of the image: { mean, max }
// of the raw and the motion corrected movie (MotionCorrectionProjections), { max } of the frames of the other steps
// (DemixingFrames.computeMaxImages), Float32Arrays [height * width] on the CPU, for a new run of a later step
let projectionImages = {};
// the switches of the projections that are on, "kind name" each: kind "mean" or "max" and the name of the image
// (getProjections), at most one kind for each image; they stay on across the tabs and the runs of a movie
const projectionSwitches = new Set();
// the signals shown: of the superpixel initialization, then of the demixer during and after the passes
let signals = null;
// the deconvolution of the signals of the last demixing, { deconvolver, signals }: its Deconvolver, whose outputs stay
// on the GPU, and the signals that it deconvolved; or null
let deconvolution = null;
// the contours, the centers and the values of a of rois.signals, for the overlays and the picking: those of the signals
// shown once updateRois has computed them
let rois = null;
// computes masknmf's contours and centers while the demixing runs (see updateRois), and answers in the order of the
// requests, whose callbacks roisReplies holds
const roisWorker = new Worker(new URL("./ui/rois_worker.js", import.meta.url), { type: "module" });
const roisReplies = [];
roisWorker.addEventListener("message", ({ data }) => {
    const { resolve, reject } = roisReplies.shift();
    if (data.error === undefined) {
        resolve(data);
    } else {
        reject(new Error(data.error));
    }
});
// the calls of updateRois, so that the result of a call does not replace that of a later one
let roisRequests = 0;
// the chosen signals in the order of their choice, { signal, color } each, color the index of its color in
// GLASBEY_LIGHT, and the chosen signal under the pointer, or null
let chosenSignals = [];
let hoveredSignal = null;
// the buffer of the lines of the signal plots: rows of n_frames_padded values, the trace of each chosen signal in the
// units of the compressed movie, then with the compressed switch the mean of the compressed movie over the support of
// each, then after the deconvolution of the signals the fit b + c of each and its spikes s in the same units
// (updateSignalPlots); or null
let signalLines = null;
// the overlay of the superpixels, an RGBA texture over the image of the local correlation image of the initialization,
// and its texture
let superpixelOverlay = null;
let localCorrelationTexture = null;
// the frame shown, the frame asked for while another one was read, and the promise of the frames that showFrame reads
// until no other one is asked for
let t = 0;
let requestedFrame = null;
let showing = null;
// whether the playback plays the frames (setPlaying), and the number of its last loop (play)
let playing = false;
let playbackCount = 0;
// the number of calls of clearImages: an async step that started before a clear stops when it sees another number
let clearCount = 0;
// true while loadMovie opens a movie, and while downloadDemixingResults writes the HDF5 file of the results
let opening = false;
let exporting = false;

function showStatus(text) {
    statusText.textContent = text;
}

/**
 * The device menu: one entry for each adapter that a power preference gives, as WebGPU has no list of the adapters.
 * Two preferences give the same adapter if its information, limits and features are the same: Firefox gives no names
 * of adapters, but their limits differ. An entry shows the name that the browser gives, and the preference if there are
 * two entries. Its value is the preference. Returns the entries, { powerPreference, label, configKey } each, configKey
 * the key of the stored config of the adapter. Without an adapter, the status says so and the WebGPU notice opens
 */
async function listAdapters() {
    if (navigator.gpu === undefined) {
        // the inline script of index.html opened the WebGPU notice
        showStatus("this browser has no WebGPU");
        power.disabled = true;
        return [];
    }
    const adapters = [];
    for (const powerPreference of ["high-performance", "low-power"]) {
        const adapter = await navigator.gpu.requestAdapter({ powerPreference });
        if (adapter === null) {
            continue;
        }
        const { vendor, architecture, device, description } = adapter.info;
        const limits = [];
        for (const name in adapter.limits) {
            limits.push(adapter.limits[name]);
        }
        const key = JSON.stringify([vendor, architecture, device, description, limits, [...adapter.features].sort()]);
        if (!adapters.some((known) => known.key === key)) {
            const name = description || [vendor, architecture || device].filter((part) => part !== "").join(" ");
            adapters.push({ powerPreference, key, name, configKey: getAdapterKey(powerPreference, adapter) });
        }
    }
    for (const entry of adapters) {
        const preference = entry.powerPreference.replace("-", " ");
        const named = `${preference}${entry.name ? `: ${entry.name}` : ""}`;
        entry.label = adapters.length === 1 ? entry.name || "the only adapter" : named;
    }
    power.replaceChildren(...adapters.map(({ powerPreference, label }) => new Option(label, powerPreference)));
    power.disabled = adapters.length === 0;
    if (adapters.length === 0) {
        showStatus("this browser gives no WebGPU adapter");
        // on a Mac, the open Safari notice says what to do
        if (!useSafariDialog.open) {
            noWebgpuDialog.showModal();
        }
    }
    const defaultAdapter = loadDefaultAdapter();
    if (adapters.some(({ powerPreference }) => powerPreference === defaultAdapter)) {
        power.value = defaultAdapter;
    }
    return adapters;
}

/** the stored default adapter, a power preference, or null */
function loadDefaultAdapter() {
    try {
        return localStorage.getItem(DEFAULT_ADAPTER_KEY);
    } catch {
        // no localStorage: the first entry of the device menu
        return null;
    }
}

/** stores powerPreference as the default adapter for the next visits */
function storeDefaultAdapter(powerPreference) {
    try {
        localStorage.setItem(DEFAULT_ADAPTER_KEY, powerPreference);
    } catch {
        // no localStorage: the next visit shows the first entry of the device menu
    }
}

/** the stored GPU memory limits, in GiB by the key of the config of each adapter, from localStorage */
function loadMemoryLimits() {
    try {
        return JSON.parse(localStorage.getItem(MEMORY_LIMITS_KEY)) ?? {};
    } catch {
        // no localStorage, or no JSON in it
        return {};
    }
}

/** the key of the stored config of the adapter of the device menu, undefined without adapters */
async function getMenuAdapterKey() {
    return (await adaptersListed).find(({ powerPreference }) => powerPreference === power.value)?.configKey;
}

/** the GPU memory limit field shows the stored limit of the adapter of the device menu, empty without one */
async function showMemoryLimit() {
    memoryLimitInput.value = loadMemoryLimits()[await getMenuAdapterKey()] ?? "";
}

/** the GPU memory limit of the field in bytes, null if the field is empty or not above 0 */
function getFieldMemoryLimit() {
    const gib = memoryLimitInput.valueAsNumber;
    return gib > 0 ? gib * 2 ** 30 : null;
}

/**
 * stores the GPU memory limit of the field for the adapter of the device menu for the next visits, none for an empty
 * field or a value not above 0, and gives it to the computations of the device if it is open (setMemoryLimit)
 */
async function storeMemoryLimit() {
    const key = await getMenuAdapterKey();
    if (key === undefined) {
        return;
    }
    const limits = loadMemoryLimits();
    if (getFieldMemoryLimit() === null) {
        delete limits[key];
        memoryLimitInput.value = "";
    } else {
        limits[key] = memoryLimitInput.valueAsNumber;
    }
    try {
        localStorage.setItem(MEMORY_LIMITS_KEY, JSON.stringify(limits));
    } catch {
        // no localStorage: the limit holds until the page goes away
    }
    if (device !== null) {
        setMemoryLimit(getFieldMemoryLimit());
    }
}

/**
 * At a visit with adapters without a stored config: at the first visit, without a stored default adapter, the
 * first-visit dialog, whose choice becomes the default adapter and the entry of the device menu; then the tuning of
 * those adapters (tuneAdapters). A config of kernels that changed since its tuning is not stored (loadKernelConfig),
 * so a change of the kernels tunes again, with the default adapter of the visit before
 */
async function prepareTuning(adapters) {
    if (loadDefaultAdapter() === null && adapters.some(({ configKey }) => loadKernelConfig(configKey) === null)) {
        power.value = await firstVisitDialog.chooseDefault(adapters, power.value);
        storeDefaultAdapter(power.value);
        await showMemoryLimit();
    }
    await tuneAdapters(adapters);
}

/**
 * the adapter of the chosen power preference and a device with all of its limits and features: a device gets WebGPU's
 * defaults for the limits it does not request
 */
async function createDevice(powerPreference) {
    if (navigator.gpu === undefined) {
        throw new Error("this browser has no WebGPU");
    }
    if (powerPreference === "") {
        throw new Error("this browser gives no WebGPU adapter");
    }
    const adapter = await navigator.gpu.requestAdapter({ powerPreference });
    if (adapter === null) {
        throw new Error(`no WebGPU adapter for ${powerPreference}`);
    }
    const requiredLimits = {};
    for (const name in adapter.limits) {
        requiredLimits[name] = adapter.limits[name];
    }
    const device = await adapter.requestDevice({ requiredLimits, requiredFeatures: [...adapter.features] });
    device.addEventListener("uncapturederror", (event) => {
        console.error(event.error);
        showStatus(`WebGPU error: ${event.error.message}`);
        errorDialog.show("WebGPU error", event.error);
    });
    device.lost.then((info) => {
        if (info.reason !== "destroyed") {
            showStatus(`the WebGPU device was lost: ${info.message}`);
            errorDialog.show("The WebGPU device was lost", info.message);
        }
    });
    console.log("adapter", adapter.info, "limits", requiredLimits, "features", [...adapter.features]);
    return device;
}

/**
 * The tuning of the kernels (tuning.js) for each adapter of adapters, the entries of the device menu, that has no
 * stored config of the kernels of the page, at the first visit or after a change of the kernels of the tuner, on a
 * device of its own that it destroys after, with the overlay that shows its progress. A failed tuning stores no config:
 * the kernels of the adapter use the values before the tuning, and the next visit tunes it again.
 */
async function tuneAdapters(adapters) {
    // disabled until the end, also after a reload, at which Firefox gives the button its state on the page before
    tuningButton.disabled = true;
    const untuned = adapters.filter(({ configKey }) => loadKernelConfig(configKey) === null);
    for (const [index, { powerPreference, label, configKey }] of untuned.entries()) {
        tuningOverlay.hidden = false;
        tuningStep.textContent = label;
        let tuningDevice = null;
        try {
            tuningDevice = await createDevice(powerPreference);
            setDevice(tuningDevice);
            await preloadShaders(TUNING_SHADERS);
            tuningDevice.pushErrorScope("out-of-memory");
            tuningDevice.pushErrorScope("validation");
            const config = await tuneKernelConfig((part, nParts, description) => {
                tuningStep.textContent = `${label}: ${description}`;
                tuningProgress.value = (index * nParts + part) / (untuned.length * nParts);
            });
            const errors = [await tuningDevice.popErrorScope(), await tuningDevice.popErrorScope()];
            const error = errors.find((scopeError) => scopeError !== null);
            if (error !== undefined) {
                throw new Error(`the tuning of ${label} failed: ${error.message}`);
            }
            tuningDevice.destroy();
            config.hardware.uploadBytes = await measureUploadBytes(powerPreference);
            saveKernelConfig(configKey, config);
            console.log("kernel config", label, config);
        } catch (error) {
            console.error(error);
            showStatus(`error: ${error.message}, the kernels of ${label} use their values before the tuning`);
            const note = "The kernels of this GPU use their default parameters. The next visit tunes them again.";
            errorDialog.show(`Could not tune the kernels of ${label}`, error, note);
        } finally {
            tuningDevice?.destroy();
        }
    }
    tuningOverlay.hidden = true;
    tuningButton.disabled = adapters.length === 0;
}

/** the colormap that the user chose for each image by its name, from localStorage: names of colormaps.js only */
function loadColormapChoices() {
    try {
        const stored = JSON.parse(localStorage.getItem(COLORMAPS_KEY)) ?? {};
        return Object.fromEntries(Object.entries(stored).filter(([, colormap]) => COLORMAPS[colormap] !== undefined));
    } catch {
        // no localStorage, or no JSON in it
        return {};
    }
}

/** the texture [256] of the colormap of that name (colormaps.js), created at its first use */
function getColormapTexture(name) {
    if (colormapTextures[name] === undefined) {
        const colormap = new THREE.DataTexture(COLORMAPS[name], 256, 1, THREE.RGBAFormat);
        colormap.colorSpace = THREE.SRGBColorSpace;
        colormap.minFilter = THREE.LinearFilter;
        colormap.magFilter = THREE.LinearFilter;
        colormap.needsUpdate = true;
        colormapTextures[name] = colormap;
    }
    return colormapTextures[name];
}

/** the pixel (col, row) of the field of view [height, width] at the uv coordinates of an image, in view */
function viewPixel(height, width) {
    return ivec2(
        min(view.x.add(uv().x.mul(view.z)), width - 1),
        min(view.y.add(float(1).sub(uv().y).mul(view.w)), height - 1)
    );
}

/**
 * the material of the view of a r32float GPUTexture [height, width] with the colormap of that name from the uniform
 * vmin to the uniform vmax, row 0 at the top, one texel per pixel with textureLoad, so that the texture needs no
 * filtering: { material, colormapNode }, the texture node of the colormap, which takes another colormap (see
 * setImageColormap)
 */
function createImageMaterial(gpuTexture, height, width, colormap, vmin, vmax) {
    const frameTexture = new THREE.ExternalTexture(gpuTexture);
    frameTexture.type = THREE.FloatType;
    const value = textureLoad(frameTexture, viewPixel(height, width)).r;
    const material = new THREE.MeshBasicNodeMaterial();
    const colormapNode = texture(
        getColormapTexture(colormap),
        vec2(clamp(value.sub(vmin).div(vmax.sub(vmin)), 0, 1), 0.5)
    );
    material.colorNode = colormapNode;
    return { material, colormapNode };
}

/**
 * a plane that shows the view of a r32float GPUTexture [height, width] with the colormap of that name from vmin to
 * vmax (createImageMaterial), and the material of the texture (frameMaterial), which the plane shows in place of a
 * projection (showProjection)
 */
function createImage(gpuTexture, height, width, colormap) {
    const vmin = uniform(0);
    const vmax = uniform(1);
    const { material, colormapNode } = createImageMaterial(gpuTexture, height, width, colormap, vmin, vmax);
    const mesh = new THREE.Mesh(new THREE.PlaneGeometry(width, height), material);
    return { mesh, vmin, vmax, colormap, colormapNode, frameMaterial: material, projection: null, frameColorbar: null };
}

/**
 * the projections that the switches of the image name offer in the active tab, [kind, values] each: the mean and the
 * max in the tab of the motion correction, the max in the other tabs, values from projectionImages, once a run
 * computed them
 */
function getProjections(name) {
    const kinds = activeTab === "motionCorrection" ? ["mean", "max"] : ["max"];
    const projections = [];
    for (const kind of kinds) {
        for (const stepProjections of Object.values(projectionImages)) {
            const values = stepProjections[name]?.[kind];
            if (values !== undefined) {
                projections.push([kind, values]);
                break;
            }
        }
    }
    return projections;
}

/**
 * The image name with the projection of its switch that is on in the active tab, or with its frames: the material of
 * its plane, and the range and the contrast limits of its colorbar, the min and the max of the projection, or those
 * of the frames as they were before the first projection. The projection goes into a texture and a material of the
 * image (image.projection) when it is shown, in place of the one before.
 */
function showProjection(name) {
    const image = images[name];
    // a name of the row before the images of the tab are added again (clearImages)
    if (image === undefined) {
        return;
    }
    const shown = getProjections(name).find(([kind]) => projectionSwitches.has(`${kind} ${name}`))?.[1] ?? null;
    const { colorbar } = image;
    if (shown === null) {
        if (image.frameColorbar !== null) {
            image.mesh.material = image.frameMaterial;
            colorbar.setRange(image.frameColorbar.range, image.frameColorbar.limits);
            [image.vmin.value, image.vmax.value] = [colorbar.vmin, colorbar.vmax];
            image.frameColorbar = null;
        }
        return;
    }
    // a projection of a new run, or of another tab, replaces the one before
    let replaced = null;
    if (image.projection?.values !== shown) {
        replaced = image.projection;
        image.projection = createProjection(shown, image);
    }
    if (image.mesh.material !== image.projection.material) {
        image.frameColorbar ??= { range: colorbar.range, limits: [colorbar.vmin, colorbar.vmax] };
        image.mesh.material = image.projection.material;
        colorbar.setRange(image.projection.range);
        [image.vmin.value, image.vmax.value] = image.projection.range;
    }
    if (replaced !== null) {
        replaced.material.dispose();
        replaced.texture.destroy();
    }
}

/**
 * the projection values of image, a Float32Array [height * width], in an r32float texture with a material of the
 * image's uniforms and colormap: { values, texture, material, colormapNode, range }, range the min and the max of the
 * values
 */
function createProjection(values, image) {
    const [height, width] = [movie.height, movie.width];
    const gpuTexture = createTexture({
        size: [width, height],
        format: "r32float",
        usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    device.queue.writeTexture({ texture: gpuTexture }, values, { bytesPerRow: 4 * width }, [width, height]);
    const { material, colormapNode } = createImageMaterial(
        gpuTexture,
        height,
        width,
        image.colormap,
        image.vmin,
        image.vmax
    );
    let [min, max] = [Infinity, -Infinity];
    for (const value of values) {
        [min, max] = [Math.min(min, value), Math.max(max, value)];
    }
    return { values, texture: gpuTexture, material, colormapNode, range: [min, max] };
}

/** an RGBA overlay [height, width] over the images, its pixels in data, row 0 at the top */
function createOverlay(height, width) {
    const data = new Uint8Array(4 * height * width);
    const overlay = new THREE.DataTexture(data, width, height, THREE.RGBAFormat);
    overlay.needsUpdate = true;
    return { data, texture: overlay };
}

/** a plane that shows the view of overlay over the image with that name */
function addOverlayMesh(overlay, name) {
    const value = textureLoad(overlay.texture, viewPixel(movie.height, movie.width));
    const material = new THREE.MeshBasicNodeMaterial({ transparent: true, depthTest: false });
    material.colorNode = value.rgb;
    material.opacityNode = value.a;
    const mesh = new THREE.Mesh(new THREE.PlaneGeometry(movie.width, movie.height), material);
    // the overlay of the mesh, for the contour switch, see placeImages
    mesh.userData.overlay = overlay;
    mesh.renderOrder = 1;
    scene.add(mesh);
    images[name].overlays.push(mesh);
    placeImages();
}

/**
 * the image with that name in its place in the row, with its colorbar of the contrast limits over range [min, max],
 * the first vmin and vmax; with the colormap that the user chose for that name before, and a right click on the
 * colorbar opens the colormap menu
 */
function addImage(name, image, [min, max]) {
    image.vmin.value = min;
    image.vmax.value = max;
    const colorbarCanvas = document.createElement("canvas");
    colorbarCanvas.className = "colorbar";
    colorbarCanvas.style.width = `${COLORBAR_WIDTH}px`;
    imagesBox.append(colorbarCanvas);
    image.colorbar = new Colorbar(colorbarCanvas, COLORMAPS[image.colormap], [min, max], (vmin, vmax) => {
        image.vmin.value = vmin;
        image.vmax.value = vmax;
        render();
    });
    colorbarCanvas.addEventListener("contextmenu", (event) => {
        event.preventDefault();
        colormapMenu.open(event.clientX, event.clientY, image.colormap, (colormap) => setImageColormap(name, colormap));
    });
    image.overlays = [];
    scene.add(image.mesh);
    images[name] = image;
    if (colormapChoices[name] !== undefined) {
        setImageColormap(name, colormapChoices[name]);
    }
    placeImages();
}

/**
 * the colormap of that name for the image with that name and its colorbar, kept for later images of that name, also in
 * localStorage for the next visit
 */
function setImageColormap(name, colormap) {
    const image = images[name];
    image.colormap = colormap;
    image.colormapNode.value = getColormapTexture(colormap);
    if (image.projection !== null) {
        image.projection.colormapNode.value = image.colormapNode.value;
    }
    image.colorbar.setColormap(COLORMAPS[colormap]);
    colormapChoices[name] = colormap;
    try {
        localStorage.setItem(COLORMAPS_KEY, JSON.stringify(colormapChoices));
    } catch {
        // no localStorage: the next visit shows the default colormaps
    }
    render();
}

/**
 * the images of the active tab, their overlays, their colorbars and their titles in their places in the row: the
 * slots of the images and their colorbars side by side, centered at 0 in the scene; the other images hidden. Each
 * overlay shows in the tab of its step only: the patches in the tab of the motion correction, the region in the tab of
 * the compression, and the contours of a demixing in its tab, with the contour switch.
 */
function placeImages() {
    const n = imageNames.length;
    const slot = movie.width + colorbarSpan;
    for (const [name, image] of Object.entries(images)) {
        const i = imageNames.indexOf(name);
        image.mesh.visible = i >= 0;
        for (const mesh of image.overlays) {
            const { overlay } = mesh.userData;
            // the demixing tab of an overlay of contours, else undefined
            const contourTab = Object.keys(demixingTabs).find((step) => demixingTabs[step]?.contours === overlay);
            mesh.visible =
                i >= 0 &&
                (overlay !== patchOverlay || activeTab === "motionCorrection") &&
                (overlay !== regionOverlay || activeTab === "compression") &&
                (contourTab === undefined || (activeTab === contourTab && contourSwitch.checked));
        }
        for (const mesh of [image.mesh, ...image.overlays]) {
            mesh.position.x = (i - n / 2) * slot + movie.width / 2;
        }
        image.colorbar.canvas.hidden = i < 0;
        if (i >= 0) {
            image.colorbar.canvas.style.left = `${(100 * (i * slot + movie.width)) / (n * slot)}%`;
            image.colorbar.draw();
        }
    }
    const headings = imageNames.map((name, i) => {
        const heading = document.createElement("span");
        heading.className = "image-heading";
        heading.style.left = `${(100 * i * slot) / (n * slot)}%`;
        heading.style.width = `${(100 * movie.width) / (n * slot)}%`;
        const title = document.createElement("span");
        title.className = "image-title";
        title.textContent = name === "movie" && !raw ? "Movie" : IMAGE_TITLES[name];
        heading.append(title);
        // a switch for each projection of the image in this tab, once a run computed it. One switch of an image at a
        // time is on: a switch that goes on turns the others off, also those of the other tabs
        const inputs = getProjections(name).map(([kind]) => {
            const input = document.createElement("input");
            Object.assign(input, { type: "checkbox", className: "switch", id: `projection-${kind}-${name}` });
            input.checked = projectionSwitches.has(`${kind} ${name}`);
            const label = document.createElement("label");
            label.className = "projection-switch";
            label.append(kind, input);
            heading.append(label);
            return [kind, input];
        });
        for (const [kind, input] of inputs) {
            input.addEventListener("change", () => {
                for (const other of ["mean", "max"]) {
                    projectionSwitches.delete(`${other} ${name}`);
                }
                for (const [, otherInput] of inputs) {
                    otherInput.checked = otherInput === input && input.checked;
                }
                if (input.checked) {
                    projectionSwitches.add(`${kind} ${name}`);
                }
                showProjection(name);
                render();
            });
        }
        showProjection(name);
        return heading;
    });
    titlesBox.replaceChildren(...headings);
}

/**
 * With the crosshair switch, the crosshair over the images of the active tab at the pixel of the field of view under the
 * pointer (crosshairPointer): in each image a horizontal and a vertical line through the center of that pixel, across
 * the whole image, at the pixel of the view after a pan or a zoom, and the row and the column of that pixel in
 * crosshairLabel at the top right of the image under the pointer. Hidden without the pointer over an image. The pixel
 * "col,row" in the data-crosshair attribute of the image box, for the tests.
 */
function drawCrosshair() {
    const at =
        movie === null || crosshairPointer === null
            ? null
            : imageAt({ clientX: crosshairPointer[0], clientY: crosshairPointer[1] });
    if (!crosshairSwitch.checked || at === null || at.fy < 0 || at.fy >= 1) {
        if (crosshair !== null) {
            crosshair.visible = false;
        }
        crosshairLabel.hidden = true;
        delete imagesBox.dataset.crosshair;
        return;
    }
    const n = imageNames.length;
    if (crosshair === null || crosshair.geometry.attributes.position.count < 4 * n) {
        if (crosshair !== null) {
            scene.remove(crosshair);
            crosshair.geometry.dispose();
            crosshair.material.dispose();
        }
        const geometry = new THREE.BufferGeometry();
        geometry.setAttribute("position", new THREE.BufferAttribute(new Float32Array(4 * n * 3), 3));
        const material = new THREE.LineBasicNodeMaterial({ color: 0xffffff, depthTest: false });
        crosshair = new THREE.LineSegments(geometry, material);
        crosshair.renderOrder = 3;
        crosshair.frustumCulled = false;
        scene.add(crosshair);
    }
    const [col, row] = getViewPixel(at);
    imagesBox.dataset.crosshair = `${col},${row}`;
    const slot = movie.width + colorbarSpan;
    // the right side of the label 4 CSS pixels left of the right side of the image under the pointer
    crosshairLabel.textContent = `row ${row}, col ${col}`;
    crosshairLabel.style.right = `calc(${100 - (100 * (at.index * slot + movie.width)) / (n * slot)}% + 4px)`;
    crosshairLabel.hidden = false;
    // the center of the pixel in fractions of the width and the height of the images, in the view
    const { x, y, z, w } = view.value;
    const fx = Math.min(Math.max((col + 0.5 - x) / z, 0), 1);
    const fy = Math.min(Math.max((row + 0.5 - y) / w, 0), 1);
    const positions = crosshair.geometry.attributes.position;
    for (let i = 0; i < n; i++) {
        const left = (i - n / 2) * slot;
        const lineY = (0.5 - fy) * movie.height;
        const lineX = left + fx * movie.width;
        // the horizontal line, then the vertical one
        positions.setXYZ(4 * i, left, lineY, 0);
        positions.setXYZ(4 * i + 1, left + movie.width, lineY, 0);
        positions.setXYZ(4 * i + 2, lineX, -movie.height / 2, 0);
        positions.setXYZ(4 * i + 3, lineX, movie.height / 2, 0);
    }
    positions.needsUpdate = true;
    crosshair.geometry.setDrawRange(0, 4 * n);
    crosshair.visible = true;
}

function render() {
    // the renderer comes with the first movie, but a resize of the window calls this before it
    if (renderer === null) {
        return;
    }
    drawCrosshair();
    if (vectors !== null) {
        vectors.lines.visible = imageNames.includes("movie");
        updateVectors();
    }
    renderer.render(scene, camera);
}

/**
 * the images of the active tab and their colorbars as wide as the main area, or as its height allows beside the tab
 * bar, the row of the options, the titles, the frame controls and the plots of the tab as they show now; their titles
 * as wide; the plots as wide as the viewer. While the selector of the spatial crop is on, the box of the images has the
 * shape of the frames of the file, which its canvas shows
 */
function resize() {
    // no images yet: while loadMovie reads the frames of a new movie, a resize of the plots calls this
    if (movie === null || imageNames.length === 0) {
        return;
    }
    const n = imageNames.length;
    // the CSS width of an image, from the CSS width and height that the images can take, at least 40 pixels
    const availableWidth = viewer.clientWidth;
    plotsHeight = getPlotsHeight();
    const besides =
        viewerBar.offsetHeight +
        viewOptions.offsetHeight +
        titlesBox.offsetHeight +
        frameControls.offsetHeight +
        plotsHeight;
    const availableHeight = mainArea.clientHeight - VIEWER_SPACING - besides;
    // the full frames of the file in the canvas over the images while the selector of the spatial crop is on
    const [shownHeight, shownWidth] =
        cropSelector === null ? [movie.height, movie.width] : [sourceMovie.height, sourceMovie.width];
    const imageWidth = Math.max(
        40,
        Math.min(availableWidth / n - COLORBAR_WIDTH, (availableHeight * shownWidth) / shownHeight)
    );
    const width = n * (imageWidth + COLORBAR_WIDTH);
    const height = (imageWidth * shownHeight) / shownWidth;
    colorbarSpan = (COLORBAR_WIDTH * movie.width) / imageWidth;
    camera.right = (n * (movie.width + colorbarSpan)) / 2;
    camera.left = -camera.right;
    camera.updateProjectionMatrix();
    canvas.style.width = `${width}px`;
    canvas.style.height = `${height}px`;
    titlesBox.style.width = `${width}px`;
    renderer.setPixelRatio(window.devicePixelRatio);
    renderer.setSize(width, height, false);
    placeImages();
    // inside the gutter of the scrollbar of their boxes
    shiftPlots?.resize(shiftPlotsBox.clientWidth || availableWidth);
    regionPlots?.resize(regionPlotsBox.clientWidth || availableWidth);
    signalPlots?.resize(signalPlotsBox.clientWidth || availableWidth);
    cropSelector?.draw();
    render();
}

/**
 * the CSS height of the plots of the active tab as they show now: that of their subplots, at most MAX_SUBPLOTS
 * subplots as more scroll (.plots in theme.css), 0 without subplots, and of the progress bar of the traces of a
 * region. So the images take the height that the plots leave, and the plots stay in view
 */
function getPlotsHeight() {
    const boxes = [shiftPlotsBox, regionProgress, regionPlotsBox, signalPlotsBox];
    return boxes.reduce((total, box) => total + box.offsetHeight, 0);
}

/** the first tab of the movie: the motion correction of a raw movie that does not start with the compression */
function getFirstTab() {
    return raw && firstStep !== "compression" ? "motionCorrection" : "compression";
}

/**
 * the images of the tab of step in their row, of those that exist: the motion correction shows the movie, the
 * highpassed movie with its switch, after its run the motion corrected frames, and the template with its switch; the
 * compression the movie that it reads and the compressed frames; the filters the compressed frames, those without the
 * global signal and the highpassed ones; the initialization the local correlation image, or the frames that it reads
 * before it; a demixing the PMD, AC, residual and fluctuating background frames of its compression (DEMIXING_IMAGES)
 * whose switches of the movie options are on. The movie if none of them exists, and while a selector of the spatial
 * crop or the temporal subset is on. None while the step runs, except for a pass of the demixing (isBlankTab)
 */
function getTabImages(step) {
    if (isSelecting()) {
        return ["movie"];
    }
    if (isBlankTab(step)) {
        return [];
    }
    const input = images.corrected !== undefined ? "corrected" : "movie";
    const demixingImages = (names) => names.filter((_, i) => movieSwitches[i].checked);
    const names = {
        motionCorrection: ["movie", "highpassedMovie", "corrected", ...(templateSwitch.checked ? ["template"] : [])],
        compression: [input, "compressed"],
        filters: ["compressed", "globalRemoved", "highpassed"],
        initialization: [
            images.initialized !== undefined ? "initialized" : DEMIXING_IMAGES[INITIALIZED_TAB[pipeline]][0],
        ],
        filteredDemixing: demixingImages(DEMIXING_IMAGES.filteredDemixing),
        demixing: demixingImages(DEMIXING_IMAGES.demixing),
    }[step].filter((name) => images[name] !== undefined);
    return names.length > 0 ? names : ["movie"];
}

/**
 * whether the tab of step is blank: while step runs, until its end, except for a pass of the demixing, whose tab shows
 * its frames, without interactions (updateTabs)
 */
function isBlankTab(step) {
    return step === running && !DEMIXING_PASSES.includes(step);
}

/**
 * The tab bar: the tabs of the steps of the pipeline, the tab of the motion correction only when it is the first tab;
 * the first tab, the tabs of the steps with a result and the tab of the running step enabled, only the first tab while
 * a selector of the spatial crop or the temporal subset is on; the active tab selected,
 * the first tab if the active one is disabled; the options of the view of the active tab once it shows its result,
 * none on a blank tab (isBlankTab), the template switch enabled with a template, and the highpass switch with the
 * highpass of the card of the motion correction. While a pass of the demixing runs, no interaction with the view.
 */
function updateTabs() {
    const firstTab = getFirstTab();
    const isEnabled = (step) => step === firstTab || ((runs[step] !== null || running === step) && !isSelecting());
    if (!isEnabled(activeTab)) {
        activeTab = firstTab;
    }
    for (const button of tabButtons) {
        const step = button.dataset.tab;
        button.hidden =
            !stepOrder.includes(step) || (step === "motionCorrection" && firstTab !== "motionCorrection");
        button.disabled = !isEnabled(step);
        button.setAttribute("aria-selected", String(step === activeTab));
    }
    // the options of the view of the active tab, of a result that it shows
    // the rolling mean also for the raw movie alone; the template switch is disabled without a template
    const shown = {
        motionCorrection: true,
        compression: compression !== null,
        filters: false,
        initialization: images.initialized !== undefined,
        filteredDemixing: true,
        demixing: true,
    };
    for (const options of tabOptions) {
        options.hidden =
            !options.dataset.tab.split(" ").includes(activeTab) || !shown[activeTab] || isBlankTab(activeTab);
    }
    templateSwitch.disabled = motionCorrection === null || motionCorrection.template === null;
    highpassSwitch.disabled = !raw || cards.motionCorrection?.values.referenceHighpassSigma === null;
    // the frames of a pass of the demixing while it runs: no pointer on the images, their options, colorbars and plots
    // (theme.css), and no frame of the slider or the playback
    const locked = DEMIXING_PASSES.includes(running);
    viewer.classList.toggle("locked", locked);
    slider.disabled = movie === null || locked;
    setPlaybackEnabled(movie !== null && !locked);
}

/**
 * the tab of step active, see layoutTab; with a rolling mean, the frame again: only the tab of the motion correction
 * shows the rolling means
 */
function setActiveTab(step) {
    activeTab = step;
    layoutTab();
    if (movie !== null && raw && Number(rollingWindow.value) > 1) {
        showFrame(t);
    }
}

/**
 * the layout of the active tab: the tab bar, the images of the tab (getTabImages) and their frames (updateFrames), the
 * shift plots in the tab of a motion correction, the plot of the region in the tab of a compression, the signal plots
 * in the tab of the demixing of the signals shown, and their sizes (resize); the cursor of the lasso over the images of
 * the compression with the lasso switch. A blank tab (isBlankTab) shows no images and no plots
 */
function layoutTab() {
    updateTabs();
    imageNames = getTabImages(activeTab);
    // the frames of a file of V are read first
    updateFrames().then(render, (error) => console.error(error));
    // no plots of the frames of the steps while a selector shows other frames, and none on a blank tab
    const noPlots = isSelecting() || isBlankTab(activeTab);
    shiftPlotsBox.hidden = activeTab !== "motionCorrection" || motionCorrection === null || noPlots;
    regionPlotsBox.hidden = activeTab !== "compression" || compression === null || noPlots;
    // the progress of the traces of a region that are read, in the tab of the compression
    regionProgress.hidden = activeTab !== "compression" || tracing === null || noPlots;
    signalPlotsBox.hidden = activeTab !== signalTab || noPlots;
    imagesBox.classList.toggle("lasso", activeTab === "compression" && compression !== null && lassoSwitch.checked);
    resize();
    // a blank tab: no images, colorbars and titles (placeImages), as resize lays out nothing without images
    if (imageNames.length === 0 && movie !== null && camera !== null) {
        placeImages();
        render();
    }
    // the outlines of the patches for the new size of the images
    drawPatchOverlay();
}

/** the menu of the movie options of the demixing tabs open or closed */
function setMovieOptionsOpen(open) {
    movieOptions.hidden = !open;
    movieOptionsButton.setAttribute("aria-expanded", String(open));
}

/**
 * a change of a switch of the movie options: the images of the demixing tabs again (layoutTab); the last switch that is
 * on cannot be turned off
 */
function changeMovieOptions() {
    const on = movieSwitches.filter((movieSwitch) => movieSwitch.checked);
    for (const movieSwitch of movieSwitches) {
        movieSwitch.disabled = on.length === 1 && movieSwitch.checked;
    }
    layoutTab();
}

/**
 * shows frame value of the movie, of its motion correction and of the compression, the last frame asked for while one
 * is read; returns the promise of the frames read until no other one is asked for (showing)
 */
function showFrame(value) {
    requestedFrame = value;
    slider.value = value;
    showing ??= showRequestedFrames();
    return showing;
}

/**
 * frame t of the movie, of its motion correction and of its highpassed movie in their textures. In the tab of the
 * motion correction, with a window of more than one frame, the rolling means of the frames around t instead
 * (RollingFrames), whose caches go at a change of the tab, of the window, of the motion correction or of the
 * highpassed movie. With the selector of the spatial crop on, the full frame of the file in its canvas instead; with
 * the selector of the temporal subset on, frame t of the file with the spatial crop (subsetMovie) alone.
 */
async function showMovieFrames(t) {
    if (cropSelector !== null) {
        // the full frame of the file, with the colormap and the contrast limits of the image of the movie
        const { colormap, vmin, vmax } = images.movie;
        const frame = await sourceMovie.getFrame((temporalSubset?.[0] ?? 0) + t);
        cropSelector.show(frame, COLORMAPS[colormap], [vmin.value, vmax.value]);
        return;
    }
    const window = getRollingWindow();
    if (window > 1) {
        if (
            rolling === null ||
            rolling.window !== window ||
            rolling.motionCorrection !== motionCorrection ||
            rolling.highpassed !== highpassed
        ) {
            rolling?.destroy();
            rolling = new RollingFrames(movie, motionCorrection, highpassed, window);
        }
        await rolling.show(t, {
            raw: movieTexture,
            corrected: corrected?.frame ?? null,
            highpassed: highpassed?.frame ?? null,
        });
        return;
    }
    rolling?.destroy();
    rolling = null;
    // the frames of the file while the temporal subset is chosen, without the other images, whose frames differ
    const frames = subsetMovie === null ? [corrected?.computeFrame(t), highpassed?.computeFrame(t)] : [];
    const [frame] = await Promise.all([(subsetMovie ?? movie).getFrame(t), ...frames]);
    device.queue.writeTexture({ texture: movieTexture }, frame, { bytesPerRow: 4 * movie.width }, [
        movie.width,
        movie.height,
    ]);
}

/**
 * the window of the rolling mean: the value of its field in the tab of the motion correction, else 1, also while a
 * selector of the spatial crop or the temporal subset is on
 */
function getRollingWindow() {
    return activeTab === "motionCorrection" && raw && !isSelecting() ? Number(rollingWindow.value) : 1;
}

/**
 * a change of the field of the window of the rolling mean: an even number becomes the odd number after it, within 1
 * and the max of the field; then the frame with the new window
 */
function changeRollingWindow() {
    let window = Math.round(Number(rollingWindow.value));
    if (!Number.isFinite(window) || window < 1) {
        window = 1;
    }
    if (window % 2 === 0) {
        window += 1;
    }
    rollingWindow.value = String(Math.min(window, Number(rollingWindow.max)));
    if (movie !== null) {
        showFrame(t);
    }
}

/**
 * frame t into the textures of the DemixingFrames and OutOfCoreFrames whose images the active tab shows; the others
 * compute it when their tab shows them
 */
async function updateFrames() {
    const allFrames = [
        [globalFrames, ["globalRemoved"]],
        ...Object.entries(demixingTabs).map(([step, tab]) => [tab?.frames ?? null, DEMIXING_IMAGES[step]]),
    ];
    for (const [frames, names] of allFrames) {
        if (frames !== null && frames.t !== t && names.some((name) => imageNames.includes(name))) {
            await setFrame(frames, t);
        }
    }
}

/** frame index into the textures of frames, a DemixingFrames, or an OutOfCoreFrames, which reads its file */
async function setFrame(frames, index) {
    if (frames instanceof OutOfCoreFrames) {
        await frames.show(index);
    } else {
        frames.t = index;
    }
}

/** the frames that showFrame asks for, until no other one is asked for */
async function showRequestedFrames() {
    try {
        while (requestedFrame !== null) {
            t = requestedFrame;
            requestedFrame = null;
            await showMovieFrames(t);
            await updateFrames();
            frameText.textContent = `frame ${t}`;
            render();
            shiftPlots?.setFrame(t);
            regionPlots?.setFrame(t);
            signalPlots?.setFrame(t);
        }
    } finally {
        showing = null;
    }
}

/** the frame rate of the playback: the integer of its box, from 1 to 1000 */
function getPlaybackRate() {
    const rate = Math.round(Number(fpsBox.value));
    return Number.isFinite(rate) ? Math.min(Math.max(rate, 1), 1000) : 1;
}

/**
 * The playback plays the frames from the frame shown on, or pauses; the play button shows pause while it plays. It
 * shows each frame before the next one, at most at the frame rate of its box (less when the frames take longer to
 * show), and the first frame after the last one.
 */
function setPlaying(value) {
    if (value === playing) {
        return;
    }
    playing = value;
    playButton.textContent = playing ? "⏸︎" : "▶︎";
    playButton.title = playing ? "pause" : "play";
    if (playing) {
        play(++playbackCount);
    }
}

/** the loop of the playback number, see setPlaying: it ends at a pause or at a new playback */
async function play(number) {
    while (playing && number === playbackCount && movie !== null) {
        const start = performance.now();
        await showFrame((t + 1) % (subsetMovie ?? movie).nFrames);
        const wait = 1000 / getPlaybackRate() - (performance.now() - start);
        if (wait > 0) {
            await new Promise((resolve) => setTimeout(resolve, wait));
        }
    }
}

/** the frame delta frames after the one asked for last, within the movie; it pauses the playback */
function stepFrame(delta) {
    setPlaying(false);
    showFrame(Math.min(Math.max((requestedFrame ?? t) + delta, 0), (subsetMovie ?? movie).nFrames - 1));
}

/** the controls of the playback enabled, or disabled and paused without a movie */
function setPlaybackEnabled(enabled) {
    if (!enabled) {
        setPlaying(false);
    }
    for (const control of playbackControls) {
        control.disabled = !enabled;
    }
}

/**
 * the cards of the steps of the pipeline in the panel at the left, in place of those of another pipeline, with the
 * values of the last visit (getStepValues), the export buttons of the motion correction and of the demixing, and the
 * buttons "Spatial crop" and "Temporal subset" of the motion correction
 */
function createSteps() {
    const stepValues = getStepValues(pipeline);
    const runners = {
        motionCorrection: motionCorrect,
        compression: compress,
        filters: filterCompression,
        initialization: initialize,
        filteredDemixing: demixFiltered,
        demixing: pipeline === "onePhoton" ? demixUnfiltered : demix,
        deconvolution: deconvolve,
    };
    for (const step of Object.keys(cards)) {
        cards[step].remove();
        delete cards[step];
    }
    stepOrder.forEach((step, index) => {
        cards[step] = new StepCard(stepsPanel, {
            step,
            pipeline,
            number: index + 1,
            ...STEP_CARDS[step],
            values: stepValues[step],
            getMovie: () => movie,
            // the click and the outcome of its run for the usage counts (analytics.js), unlike the runs of runStep
            // that open a file of a motion correction
            onRun: async () => {
                // in the click, which the prompt of the browser needs: the space of the files of V of a step with its
                // out-of-core switch on, and of the highpass of the filters of a compression in its file
                const highpassFile = step === "filters" && compression instanceof OutOfCoreCompression;
                if (cards[step].values.outOfCore === true || highpassFile) {
                    requestPersistentStorage();
                }
                trackRun(STEP_CARDS[step].title, pipeline);
                trackRunEnd(STEP_CARDS[step].title, pipeline, await runStep(step, runners[step]));
            },
            onAbort: () => abortStep(step),
            onChange: (values, key) => changeValues(step, values, key),
        });
    });
    exportButton = cards.motionCorrection.addButton({
        id: "export-motion-correction",
        label: "Export",
        onClick: downloadMotionCorrection,
    });
    exportButton.title = "download masknmf's HDF5 file of the motion correction";
    cropButton = cards.motionCorrection.addButton({
        id: "spatial-crop",
        label: "Spatial crop",
        onClick: toggleSpatialCrop,
    });
    // with the selector of the spatial crop on only
    clearCropButton = cards.motionCorrection.addButton({
        id: "clear-spatial-crop",
        label: "Clear spatial crop",
        onClick: clearSpatialCrop,
    });
    clearCropButton.hidden = true;
    subsetButton = cards.motionCorrection.addButton({
        id: "temporal-subset",
        label: "Temporal subset",
        onClick: toggleTemporalSubset,
    });
    for (const button of [cropButton, subsetButton]) {
        button.setAttribute("aria-pressed", "false");
    }
    exportResultsButton = cards.demixing.addButton({
        id: "export-demixing",
        label: "Export",
        onClick: downloadDemixingResults,
    });
    exportResultsButton.title =
        "download masknmf's HDF5 file of the demixing results, with the deconvolution after its run";
    patchOption = cards.motionCorrection.addOption({
        id: "show-patches",
        label: "show patches",
        help: "the patches of these values over the raw and the motion corrected movie: overlaps show brighter",
        onChange: drawPatchOverlay,
    });
    updateSteps();
}

/** the values of the cards of a pipeline of the last visit by step, from localStorage */
function loadStoredValues(storedPipeline) {
    try {
        return JSON.parse(localStorage.getItem(VALUES_KEYS[storedPipeline])) ?? {};
    } catch {
        // no localStorage, or no JSON in it
        return {};
    }
}

/**
 * the values of the cards of the steps of a pipeline by step: the defaults with the values of the last visit, for the
 * cards (createSteps) and for the checks of the start dialog
 */
function getStepValues(stepsPipeline) {
    const stored = loadStoredValues(stepsPipeline);
    const steps = PIPELINES[stepsPipeline].steps;
    return Object.fromEntries(steps.map((step) => [step, { ...getDefaults(step, stepsPipeline), ...stored[step] }]));
}

/**
 * stores the values of the cards of the pipeline for the next visit as the user set them (userValues), without the
 * frame rate, which belongs to the movie
 */
function storeValues() {
    const values = Object.fromEntries(stepOrder.map((step) => [step, cards[step].userValues]));
    delete values.compression.frameRate;
    try {
        localStorage.setItem(VALUES_KEYS[pipeline], JSON.stringify(values));
    } catch {
        // no localStorage: the next visit shows the defaults
    }
}

/** the pipeline of the last movie from localStorage, two-photon without one */
function loadPipeline() {
    try {
        const stored = localStorage.getItem(PIPELINE_KEY);
        return PIPELINES[stored] === undefined ? "twoPhoton" : stored;
    } catch {
        // no localStorage
        return "twoPhoton";
    }
}

/**
 * the pipeline of the movie, a key of PIPELINES, stored for the start dialog of the next movie: for another pipeline,
 * the cards of its steps with its stored values, and the frame rate of the compression of the cards before
 */
function setPipeline(newPipeline) {
    try {
        localStorage.setItem(PIPELINE_KEY, newPipeline);
    } catch {
        // no localStorage: the next start dialog chooses the two-photon pipeline first
    }
    if (newPipeline === pipeline) {
        return;
    }
    const { frameRate } = cards.compression.values;
    pipeline = newPipeline;
    stepOrder = PIPELINES[pipeline].steps;
    createSteps();
    cards.compression.setValues({ frameRate });
}

/**
 * a change by the user of the values of the card of step; key is the changed value, null for a reset. A new kind of
 * motion correction gets masknmf's template passes of that kind; a change of the motion correction draws the patches
 * and the highpassed movie again
 */
function changeValues(step, values, key) {
    if (step === "motionCorrection" && key === "kind") {
        cards.motionCorrection.setValues({ templatePasses: TEMPLATE_PASSES[values.kind] });
    }
    storeValues();
    updateSteps();
    if (step === "motionCorrection") {
        drawPatchOverlay();
        showHighpass();
    }
}

/**
 * the status, the run button and the controls of each card, the export buttons, the buttons of the spatial crop and
 * the temporal subset, the patch switch of the motion correction, the tab bar, and the movie in the top bar, for the
 * state of the pipeline
 */
function updateSteps() {
    for (const step of stepOrder) {
        const card = cards[step];
        const run = runs[step];
        if (step === running) {
            card.setStatus("running");
        } else if (step === "motionCorrection" && firstStep === "compression") {
            card.setStatus("skipped");
        } else if (step === abortedStep) {
            card.setStatus("aborted");
        } else if (run !== null) {
            const current = JSON.stringify(card.values) === JSON.stringify(run.values);
            card.setStatus(current ? "done" : "out of date", run.detail);
        } else {
            card.setStatus("not run");
        }
        card.setRunnable(canRun(step));
        card.setDisabled(step === running || card.status === "skipped");
    }
    exportButton.disabled = running !== null || motionCorrection === null || motionCorrection.template === null;
    exportResultsButton.disabled = running !== null || exporting || runs.demixing === null;
    // one selector at a time, for a movie that starts with the motion correction, while no step runs
    const selectable = movie !== null && firstStep === "motionCorrection" && !isBusy();
    cropButton.disabled = !selectable || subsetSelector !== null;
    subsetButton.disabled = !selectable || cropSelector !== null;
    patchOption.row.hidden = cards.motionCorrection.values.kind !== "piecewise rigid";
    updateTabs();
    showMovieInfo();
}

/**
 * whether step can run: a movie with its first step, no running step, no selector of the spatial crop or the temporal
 * subset on, valid values of its card, and the result of the step before it. Without a run of the motion correction,
 * the compression of a raw movie estimates the shifts with the values of the card of the motion correction
 */
function canRun(step) {
    if (movie === null || firstStep === null || isBusy() || isSelecting() || !cards[step].valid) {
        return false;
    }
    if (step === "motionCorrection") {
        return firstStep === "motionCorrection";
    }
    if (step === "compression") {
        return firstStep === "compression" || runs.motionCorrection !== null || cards.motionCorrection.valid;
    }
    return runs[stepOrder[stepOrder.indexOf(step) - 1]] !== null;
}

/**
 * the movie in the top bar: its name, frames, frame size, values, the frame rate of the compression and the pipeline
 * once the start dialog has chosen it
 */
function showMovieInfo() {
    if (movie === null) {
        movieInfo.textContent = "";
        return;
    }
    const parts = [movieName, `${movie.nFrames} frames`, `${movie.height} x ${movie.width} px`, movie.dtype];
    const { frameRate } = cards.compression.values;
    if (frameRate !== null) {
        parts.push(`${frameRate} Hz`);
    }
    if (firstStep !== null) {
        parts.push(PIPELINES[pipeline].title);
    }
    movieInfo.textContent = parts.join(" · ");
}

/**
 * the progress of a running step: the text in its card and in the status bar, its bar at value of max, or moving. Each
 * step reports its progress through it, so after a confirmed abort (abortStep) it stops the run there: it throws an
 * AbortedRunError at the next report, after the current chunk, row group, batch or iteration of the run
 */
function showStepProgress(card, text, value = null, max = 1) {
    if (abortRequested) {
        throw new AbortedRunError();
    }
    card.setMessage(text);
    card.showProgress(value, max);
    showStatus(text);
}

/**
 * A run of step with run(values, card), the function of the step, with the values of its card: the tab of the step
 * active (STEP_CARDS), prepareRun first, then the status and the progress in its card, then the values of the run in
 * runs and the layout of the tab again: the values of the card after the run, as a loaded motion correction sets its
 * kind. run returns { status, detail, message }: the text of the status bar, the text after the status of the card,
 * and the message of the card. A confirmed abort stops the run (abortStep): the card then shows "aborted", without a
 * result. Returns the outcome of the run: "done", "error", "aborted" or "no signals".
 */
async function runStep(step, run) {
    const card = cards[step];
    let outcome = "done";
    running = step;
    abortedStep = null;
    // a run frees and makes again the textures of the frames: the playback pauses
    setPlaying(false);
    updateSteps();
    setActiveTab(STEP_CARDS[step].tab ?? step);
    card.setMessage();
    try {
        await prepareRun(step, card);
        const { status, detail, message } = await run(card.values, card);
        runs[step] = { values: card.values, detail };
        card.setMessage(message);
        showStatus(status);
    } catch (error) {
        if (error instanceof AbortedRunError) {
            outcome = "aborted";
            abortedStep = step;
            card.setMessage();
            showStatus(`${STEP_CARDS[step].title} aborted`);
        } else {
            // no signals is a result of the values of the step, not an error of the page
            const noSignals = error instanceof NoSignalsDetectedError;
            outcome = noSignals ? "no signals" : "error";
            if (noSignals) {
                console.warn(error);
            } else {
                console.error(error);
                errorDialog.show(`${STEP_CARDS[step].title} failed`, error);
            }
            card.setMessage(error.message, true);
            showStatus(`${noSignals ? "no signals" : "error"}: ${error.message}`);
        }
        // the failed or aborted step can leave a part of its results: the next run of any step frees the GPU memory
        // first
        gpuStep = stepOrder.length;
    } finally {
        abortRequested = false;
        abortDialog.close();
        card.hideProgress();
        running = null;
        updateSteps();
        layoutTab();
    }
    return outcome;
}

/**
 * The abort of the run of step, once the user confirms it (AbortDialog), if the step still runs: the next progress
 * report of the run stops it (showStepProgress). The GPU work that the run submitted cannot stop, so the button of its
 * card shows a spinner and "Aborting..." until then.
 */
async function abortStep(step) {
    if (running !== step || abortRequested) {
        return;
    }
    const confirmed = await abortDialog.confirm(STEP_CARDS[step].title.toLowerCase());
    if (confirmed && running === step && !abortRequested) {
        abortRequested = true;
        cards[step].setAborting();
        showStatus("Aborting...");
    }
}

/**
 * Before a run of step: drops the results of step and of the steps after it, and moves V of the compression that a
 * step after the compression reads where the step runs (moveCompressions). If one of them ran on the GPU, or V moved,
 * frees all GPU memory (clearImages) and shows the results of the steps before step again from their copies on the
 * CPU: the movie, the motion correction, the compression, the filtered compressions and the signals of the filtered
 * demixing; for the demixing after the initialization the initialization, which runs again with the values of its last
 * run, with its progress in card, out of core if V moved into its file, and for a later step its local correlation
 * image and its superpixels. An initialization before a pass only removes the last one (removeInitialization):
 * initializeSignals does not change the demixer. A deconvolution only removes the last one (removeDeconvolution): it
 * reads the signals of the demixing and does not change them.
 */
async function prepareRun(step, card) {
    const index = stepOrder.indexOf(step);
    const initialization = runs.initialization;
    for (const later of stepOrder.slice(index)) {
        runs[later] = null;
        delete projectionImages[later];
    }
    if (index === 0) {
        motionCorrection = null;
    }
    if (index <= 1) {
        // the region and its trace belong to the compression, and so do the files of V
        compression = compressionInMemory = region = movieTrace = outOfCoreCompression = null;
        await removeVFiles();
    }
    if (index <= stepOrder.indexOf("initialization")) {
        superpixels = null;
    }
    // the results of the steps of the one-photon pipeline, whose index is -1 in the other pipeline
    if (index <= stepOrder.indexOf("filters")) {
        filtered = null;
        filteredCopies = { memory: null, file: null };
    }
    if (index <= stepOrder.indexOf("filteredDemixing")) {
        filteredSignals = null;
    }
    // V of the compression that the step reads where it runs: in the GPU memory or in a file (isOutOfCore)
    let moved = false;
    if (READS_V_STEPS.includes(step)) {
        moved = await moveCompressions(step, await isOutOfCore(step), card);
    }
    if (step === "deconvolution") {
        removeDeconvolution();
    } else if (step === "initialization" && gpuStep === index && !moved && hasInitializationWindows()) {
        removeInitialization();
    } else if (gpuStep >= index || moved) {
        await clearImages();
        addMovieImage();
        await showHighpass();
        if (motionCorrection !== null) {
            await showMotionCorrection(motionCorrection);
        }
        if (compression !== null) {
            await showCompression(compression);
        }
        if (filtered !== null) {
            await showFilters(filtered);
        }
        if (filteredSignals !== null) {
            await showFilteredSignals(filteredSignals);
        }
        if (stepOrder[index - 1] === "initialization") {
            await computeInitialization(initialization.values, card);
        } else if (superpixels !== null) {
            showSuperpixels();
        }
        layoutTab();
        await showFrame(t);
    }
    gpuStep = index;
}

/**
 * whether the demixer has the windows of the local correlation images that the card of the initialization gives, or
 * there is no demixer: else a new initialization frees the GPU memory first, and makes a new demixer (createDemixer)
 */
function hasInitializationWindows() {
    const windowFrames = getWindowFrames(compression.shape[0], cards.initialization.values.windowFrames);
    return demixer === null || demixer.windowFrames === windowFrames;
}

/**
 * removes the last initialization: its signals from the frames, the contours and the signal plots, its local
 * correlation image and its superpixels, for a new initialization before a pass
 */
function removeInitialization() {
    // a reply of rois_worker.js for its signals is dropped
    roisRequests++;
    signals = rois = hoveredSignal = null;
    chosenSignals = [];
    updateSignalPlots();
    const { frames, contours } = demixingTabs[signalTab];
    frames.setSignals(null);
    contours.data.fill(0);
    contours.texture.needsUpdate = true;
    if (images.initialized !== undefined) {
        removeImage("initialized");
        superpixelOverlay.texture.dispose();
        localCorrelationTexture.destroy();
        superpixelOverlay = localCorrelationTexture = superpixels = null;
    }
}

/** removes the last deconvolution: its lines from the signal plots and its outputs on the GPU, for a new one */
function removeDeconvolution() {
    const old = deconvolution;
    deconvolution = null;
    updateSignalPlots();
    old?.deconvolver.destroy();
}

/**
 * the device on the first drop, then the movie of openMovie() of the file or folder name, its first frame and the vmin
 * and vmax of its image, then the start dialog (chooseStart)
 */
async function loadMovie(name, openMovie) {
    if (isBusy()) {
        showStatus("wait for the end of the running step, then drop the movie again");
        return;
    }
    startDialog.close();
    opening = true;
    updateSteps();
    let loaded = false;
    try {
        if (device === null) {
            const adapters = await adaptersListed;
            if (!tuningOverlay.hidden) {
                showStatus("waiting for the kernel parameters...");
            }
            await adaptersTuned;
            showStatus("requesting the WebGPU device...");
            device = await createDevice(power.value);
            power.disabled = true;
            tuneAgainButton.disabled = true;
            const entry = adapters.find(({ powerPreference }) => powerPreference === power.value);
            setKernelConfig(loadKernelConfig(entry.configKey) ?? new KernelConfig());
            setDevice(device);
            setMemoryLimit(getFieldMemoryLimit());
            await preloadShaders([
                ...new Set([
                    ...COMPRESSOR_SHADERS,
                    ...OUT_OF_CORE_SHADERS,
                    ...FILTERS_SHADERS,
                    ...OUT_OF_CORE_FILTERS_SHADERS,
                    ...DETRENDER_SHADERS,
                    ...DEMIXING_FRAMES_SHADERS,
                    ...MOTION_CORRECTED_FRAMES_SHADERS,
                    ...DEMIXER_SHADERS,
                    ...OUT_OF_CORE_DEMIXER_SHADERS,
                    ...REGION_TRACES_SHADERS,
                    ...DECONVOLUTION_SHADERS,
                ]),
            ]);
            renderer = new THREE.WebGPURenderer({ canvas, device, antialias: false });
            await renderer.init();
            const plotOptions = { background: BACKGROUND, highlight: HIGHLIGHT, onFrame: showFrame };
            // the subplot of a patch has its index as key, see updateShiftPlots
            shiftPlots = await LinePlots.create(shiftPlotsBox, device, {
                ...plotOptions,
                unit: " px",
                onHover: (key) => hoverPatch(/^\d+$/.test(key ?? "") ? Number(key) : null),
            });
            regionPlots = await LinePlots.create(regionPlotsBox, device, { ...plotOptions, onHover: () => {} });
            // the subplot and the series of a chosen signal have its index as key, see updateSignalPlots
            signalPlots = await LinePlots.create(signalPlotsBox, device, {
                ...plotOptions,
                onHover: (key) => hoverSignal(key === null || key === "overlay" ? null : Number(key)),
            });
        }
        if (movie !== null) {
            await clearMovie();
        }
        showStatus(`opening ${name}...`);
        const opened = await openMovie();
        raw = opened.dtype !== "float32";
        movie = sourceMovie = opened;
        // the name of the file or folder, and the path of the array in it of an HDF5 file or a folder
        movieName = movie.path === undefined ? name : `${name} ${movie.path}`;
        cards.compression.setValues({ frameRate: movie.frameRate });
        drop.hidden = true;
        viewer.hidden = false;
        await showMovie();
        showStatus(`${movieName}: ${movie.nFrames} ${movie.dtype} frames of ${movie.height} x ${movie.width} pixels`);
        loaded = true;
        trackMovieOpened(movie.height, movie.width, movie.nFrames, raw);
    } catch (error) {
        console.error(error);
        trackMovieNotOpened();
        showStatus(`error: ${error.message}`);
        errorDialog.show("Could not open the movie", error);
    } finally {
        opening = false;
        updateSteps();
    }
    if (loaded) {
        await chooseStart(name);
    }
}

/**
 * the movie from its first frame, as after its drop: the scene and the camera of its frames, the view of all of them,
 * the vmin and vmax of its image from 10 frames spread across it, as in run_pipeline_2p.py, the largest window of the
 * rolling mean, its image (addMovieImage), the checks of the cards against it, and the time slider over its frames
 */
async function showMovie() {
    scene = new THREE.Scene();
    scene.background = new THREE.Color(BACKGROUND);
    // its left and right in resize, from the width of the colorbars in the scene
    camera = new THREE.OrthographicCamera(-1, 1, movie.height / 2, -movie.height / 2, 0.1, 10);
    camera.position.z = 1;
    view.value.set(0, 0, movie.width, movie.height);
    let vmin = Infinity;
    let vmax = -Infinity;
    for (let i = 0; i < 10; i++) {
        for (const value of await movie.getFrame(Math.trunc(i * ((movie.nFrames - 1) / 9)))) {
            vmin = Math.min(vmin, value);
            vmax = Math.max(vmax, value);
        }
    }
    movieRange = [vmin, vmax];
    // the largest odd window of the rolling mean whose caches fit in ROLLING_BYTES; each movie starts with the window
    // 1, its frames as they are
    const frameBytes = ROLLING_PIXEL_BYTES * movie.height * movie.width;
    const fit = Math.min(MAX_ROLLING_WINDOW, Math.floor(ROLLING_BYTES / frameBytes));
    rollingWindow.max = String(Math.max(1, fit % 2 === 0 ? fit - 1 : fit));
    rollingWindow.value = "1";
    addMovieImage();
    Object.values(cards).forEach((card) => card.refreshChecks());
    slider.max = movie.nFrames - 1;
    slider.disabled = false;
    setPlaybackEnabled(true);
    setActiveTab(getFirstTab());
    await showFrame(0);
}

/**
 * the image of the movie: a texture of its frame, with the colormap over movieRange; for a raw movie with the overlay
 * of the patches of its motion correction (drawPatchOverlay)
 */
function addMovieImage() {
    // written from the CPU, or by RollingFrames
    movieTexture = createTexture({
        size: [movie.width, movie.height],
        format: "r32float",
        usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.STORAGE_BINDING,
    });
    addImage("movie", createImage(movieTexture, movie.height, movie.width, "plasma"), movieRange);
    if (raw) {
        patchOverlay = createOverlay(movie.height, movie.width);
        // the colors of PATCH_HIGHLIGHT as given, not as linear values
        patchOverlay.texture.colorSpace = THREE.SRGBColorSpace;
        addOverlayMesh(patchOverlay, "movie");
        drawPatchOverlay();
    }
}

/**
 * the start dialog of the movie of the file or folder name: the frame rate, in the card of the compression and as the
 * frame rate of the playback, the pipeline, whose cards the panel shows (setPipeline), and its first step
 */
async function chooseStart(name) {
    const { start, frameRate, pipeline: chosen } = await startDialog.chooseStart(name, movie, raw, pipeline);
    trackStart(chosen);
    setPipeline(chosen);
    firstStep = start;
    cards.compression.setValues({ frameRate });
    fpsBox.value = String(Math.min(Math.max(Math.round(frameRate), 1), 1000));
    setActiveTab(getFirstTab());
    showStatus(`set the values of the ${start === "motionCorrection" ? "motion correction" : "compression"}, then Run`);
    updateSteps();
}

/**
 * whether work runs that a new movie or a run must not interrupt: an opening, an export of the results, a run of a
 * step, or the trace of a region before the compression
 */
function isBusy() {
    return opening || exporting || running !== null || tracing !== null;
}

/**
 * Frees the GPU memory of the computations and the images of their results: waits for the frame that showFrame reads,
 * removes the images, their overlays and colorbars, the vectors of the patches, the chosen patches and signals and the
 * subplots of the plots, which read GPU buffers, and destroys the GPU buffers and textures of the computations
 * (destroyComputations). The movie, the region and the results on the CPU stay.
 */
async function clearImages() {
    requestedFrame = null;
    await showing?.catch(() => {});
    clearCount++;
    // a reply of rois_worker.js for the signals of the images is dropped
    roisRequests++;
    for (const name of Object.keys(images)) {
        removeImage(name);
    }
    const contourOverlays = Object.values(demixingTabs).map((tab) => tab?.contours);
    for (const overlay of [superpixelOverlay, patchOverlay, regionOverlay, ...contourOverlays]) {
        overlay?.texture.dispose();
    }
    if (vectors !== null) {
        scene.remove(vectors.lines);
        vectors.lines.geometry.dispose();
        vectors.lines.material.dispose();
    }
    for (const plots of [shiftPlots, regionPlots, signalPlots]) {
        plots.setHighlighted(null);
        plots.setSubplots([]);
    }
    destroyComputations();
    movieTexture = corrected = rolling = shiftTraces = vectors = compressionBuffers = globalFrames = demixer = null;
    highpassed = null;
    regionTraces = signals = rois = hoveredSignal = signalLines = deconvolution = null;
    outOfCoreFrames = fileTrace = null;
    demixingTabs.filteredDemixing = demixingTabs.demixing = null;
    superpixelOverlay = localCorrelationTexture = null;
    patchOverlay = regionOverlay = templateTexture = hoveredPatch = null;
    chosenPatches = [];
    chosenSignals = [];
    gpuStep = -1;
}

/** removes the image with that name: its mesh and overlays from the scene, and its colorbar */
function removeImage(name) {
    const image = images[name];
    // the material of the frames or of the projection that the plane does not show, and the texture of the projection
    for (const material of [image.frameMaterial, image.projection?.material]) {
        if (material !== undefined && material !== image.mesh.material) {
            material.dispose();
        }
    }
    image.projection?.texture.destroy();
    for (const mesh of [image.mesh, ...image.overlays]) {
        scene.remove(mesh);
        mesh.geometry.dispose();
        mesh.material.dispose();
    }
    image.colorbar.canvas.remove();
    delete images[name];
}

/**
 * Clears the results of all steps, for another movie, or another spatial crop or temporal subset of it: frees the GPU
 * memory (clearImages), removes the files of V, and resets the results, the runs, the messages of the cards, the
 * projections, the template and highpass switches and the frame
 */
async function clearResults() {
    await clearImages();
    await removeVFiles();
    motionCorrection = compression = region = movieTrace = null;
    filtered = filteredSignals = superpixels = outOfCoreCompression = compressionInMemory = null;
    filteredCopies = { memory: null, file: null };
    projectionImages = {};
    projectionSwitches.clear();
    for (const step of stepOrder) {
        runs[step] = null;
        cards[step].setMessage();
    }
    imageNames = [];
    t = 0;
    templateSwitch.checked = highpassSwitch.checked = false;
}

/**
 * Clears the movie and all that the page made of it, for another movie: turns the selectors of the spatial crop and
 * the temporal subset off, clears the results (clearResults), stops the reads of the movie, and resets the crop, the
 * subset, the viewer and the frame. The device, the renderer, the colormaps, the kernel configs and the values of the
 * cards stay, except the frame rate.
 */
async function clearMovie() {
    closeSelectors();
    await clearResults();
    sourceMovie.destroy?.();
    movie = sourceMovie = spatialCrop = temporalSubset = movieName = movieRange = firstStep = null;
    cards.compression.setValues({ frameRate: null });
    raw = false;
    viewer.hidden = true;
    drop.hidden = false;
    slider.value = 0;
    slider.disabled = true;
    setPlaybackEnabled(false);
    frameText.textContent = "frame 0";
    updateSteps();
}

/** whether a selector of the spatial crop or the temporal subset is on */
function isSelecting() {
    return cropSelector !== null || subsetSelector !== null;
}

/**
 * turns the selectors of the spatial crop and the temporal subset off, without their selections: their buttons as
 * before the selectors, and the button "Clear spatial crop" hidden
 */
function closeSelectors() {
    cropSelector?.destroy();
    subsetSelector?.destroy();
    cropSelector = subsetSelector = subsetMovie = null;
    for (const button of [cropButton, subsetButton]) {
        button.setAttribute("aria-pressed", "false");
    }
    cropButton.textContent = "Spatial crop";
    clearCropButton.hidden = true;
}

/**
 * the smallest movie of the pipeline, its first step and the values of the cards (getMovieLimits): { height, width,
 * nFrames }, all 1 if no movie fits
 */
function getSelectionLimits() {
    const values = Object.fromEntries(stepOrder.map((step) => [step, cards[step].values]));
    return getMovieLimits(pipeline, firstStep, values) ?? { height: 1, width: 1, nFrames: 1 };
}

/**
 * The button "Spatial crop" of the card of the motion correction. A first click: the tab of the motion correction
 * shows only the movie, and the canvas over it its full frames from the file at the frames of the movie
 * (CropSelector), with the rectangle of the crop, none without one, of at least the frames of getSelectionLimits; the
 * button then reads "Set spatial crop", beside the button "Clear spatial crop" (clearSpatialCrop). A click on "Set
 * spatial crop": the crop of the rectangle, none without a rectangle or for the whole frame, for all steps
 * (applySelection).
 */
async function toggleSpatialCrop() {
    if (cropSelector !== null) {
        const rectangle = cropSelector.rectangle;
        closeSelectors();
        const whole =
            rectangle === null || (rectangle.height === sourceMovie.height && rectangle.width === sourceMovie.width);
        await applySelection(whole ? null : rectangle, temporalSubset);
        return;
    }
    const limits = getSelectionLimits();
    const shape = [sourceMovie.height, sourceMovie.width];
    cropSelector = new CropSelector(cropCanvas, shape, spatialCrop, [limits.height, limits.width]);
    cropButton.setAttribute("aria-pressed", "true");
    cropButton.textContent = "Set spatial crop";
    clearCropButton.hidden = false;
    updateSteps();
    setActiveTab(getFirstTab());
    await showFrame(t);
}

/** The button "Clear spatial crop", beside "Set spatial crop": the selector off, and all steps without a crop */
async function clearSpatialCrop() {
    closeSelectors();
    await applySelection(null, temporalSubset);
}

/**
 * The button "Temporal subset" of the card of the motion correction. On: the bar below the slider (SubsetSelector)
 * with the frames of the subset, all frames without one, at least those of getSelectionLimits; the slider over all
 * frames of the file, and the tab of the motion correction shows only the movie at them, with the spatial crop
 * (subsetMovie). Off: the frames of the bar, none for all frames, for all steps (applySelection).
 */
async function toggleTemporalSubset() {
    if (subsetSelector !== null) {
        const [start, stop] = subsetSelector.subset;
        const frame = t;
        closeSelectors();
        const all = start === 0 && stop === sourceMovie.nFrames;
        await applySelection(spatialCrop, all ? null : [start, stop], frame);
        return;
    }
    const first = temporalSubset?.[0] ?? 0;
    const subset = temporalSubset ?? [0, sourceMovie.nFrames];
    subsetMovie = spatialCrop === null ? sourceMovie : new MovieView(sourceMovie, spatialCrop);
    subsetSelector = new SubsetSelector(subsetBar, sourceMovie.nFrames, subset, getSelectionLimits().nFrames);
    subsetButton.setAttribute("aria-pressed", "true");
    updateSteps();
    setActiveTab(getFirstTab());
    slider.max = sourceMovie.nFrames - 1;
    await showFrame(first + t);
}

/**
 * The movie of the steps with the spatial crop crop and the temporal subset subset of the file (MovieView), each null
 * for all of it. If one changed, clears the results of all steps (clearResults) and shows the movie from its first
 * frame (showMovie), as a new movie with the values of the cards, the pipeline and the frame rate. Else shows the movie
 * as before the selector, at frame, a frame of the file, if given, else at the frame shown.
 */
async function applySelection(crop, subset, frame = null) {
    const same = (x, y) => JSON.stringify(x) === JSON.stringify(y);
    if (same(crop, spatialCrop) && same(subset, temporalSubset)) {
        slider.max = movie.nFrames - 1;
        updateSteps();
        layoutTab();
        const shown = frame === null ? t : frame - (temporalSubset?.[0] ?? 0);
        await showFrame(Math.min(Math.max(shown, 0), movie.nFrames - 1));
        return;
    }
    await clearResults();
    spatialCrop = crop;
    temporalSubset = subset;
    const [first, stop] = subset ?? [0, sourceMovie.nFrames];
    movie =
        crop === null && subset === null ? sourceMovie : new MovieView(sourceMovie, { ...crop, first, stop });
    await showMovie();
    updateSteps();
    showStatus(`${movieName}: ${movie.nFrames} ${movie.dtype} frames of ${movie.height} x ${movie.width} pixels`);
}

/**
 * A drop, its entry (the entry of the first item, for a folder) and its Files: a folder with AVI files holds their
 * movie, with its subfolders, else it is a zarr folder; an HDF5 file holds a movie, or a motion correction of masknmf
 * for the open raw movie; other files are TIFF or ScanImage movies. The array of a folder or an HDF5 file opens as the
 * movie, or the start dialog chooses it if there are several: the AVI files of a folder are an array.
 */
async function openDrop(entry, files) {
    if (isBusy()) {
        showStatus("wait for the end of the running step, then drop the file again");
        return;
    }
    const folder = await getDroppedFolder(entry, files);
    if (folder !== null) {
        const FolderMovie = folder.files.some(([path]) => /\.avi$/i.test(path)) ? AviMovie : ZarrMovie;
        const { arrays } = await FolderMovie.list(folder.files);
        await chooseArray(folder.name, arrays, (path) => FolderMovie.open(folder.name, folder.files, path));
        return;
    }
    const [file] = files;
    if (file === undefined) {
        return;
    }
    if (/\.(h5|hdf5)$/i.test(file.name)) {
        const { arrays, motionCorrection: isMotionCorrection } = await Hdf5Movie.list(file);
        if (isMotionCorrection) {
            if (raw && firstStep === "motionCorrection") {
                await openMotionCorrection(file);
            } else {
                showStatus(`${file.name} holds a motion correction: start its raw movie with the motion correction`);
            }
            return;
        }
        await chooseArray(file.name, arrays, (path) => Hdf5Movie.open(file, path));
        return;
    }
    await loadMovie(file.name, async () =>
        (await isScanImageTiff(file)) ? ScanImageTiff.open(file) : TiffMovie.open(file)
    );
}

/**
 * the dropped folder, { name, files }, its Files by their paths in it ([path, File] each), or null: from the entry of
 * a folder that a drop from the desktop gives, or from Files with a webkitRelativePath, as an input of a folder gives
 * them
 */
async function getDroppedFolder(entry, files) {
    if (entry?.isDirectory) {
        const folderFiles = [];
        // the entries of a folder come in batches, until an empty one
        const readFolder = async (folderEntry, prefix) => {
            const reader = folderEntry.createReader();
            for (;;) {
                const entries = await new Promise((resolve, reject) => reader.readEntries(resolve, reject));
                if (entries.length === 0) {
                    return;
                }
                for (const child of entries) {
                    if (child.isDirectory) {
                        await readFolder(child, `${prefix}${child.name}/`);
                    } else {
                        const file = await new Promise((resolve, reject) => child.file(resolve, reject));
                        folderFiles.push([`${prefix}${child.name}`, file]);
                    }
                }
            }
        };
        await readFolder(entry, "");
        return { name: entry.name, files: folderFiles };
    }
    const inFolder = files.filter((file) => file.webkitRelativePath !== "");
    if (inFolder.length === 0) {
        return null;
    }
    return {
        name: inFolder[0].webkitRelativePath.split("/")[0],
        files: inFolder.map((file) => [file.webkitRelativePath.split("/").slice(1).join("/"), file]),
    };
}

/**
 * the movie of the array of the file or folder name, arrays as ZarrMovie.list and Hdf5Movie.list give them: the only
 * one, or the one that the start dialog chooses if there are several; open(path) gives the movie of the array at path
 */
async function chooseArray(name, arrays, open) {
    if (arrays.length === 0) {
        throw new Error(`${name} has no array of 3 dimensions of 8-bit or 16-bit integers or float32 values`);
    }
    let path = arrays[0].path;
    if (arrays.length > 1) {
        showStatus(`${name} holds ${arrays.length} arrays: choose the dataset`);
        path = await startDialog.chooseArray(name, arrays);
    }
    await loadMovie(name, () => open(path));
}

/**
 * a corrector of masknmf's RigidMotionCorrectionConfig or PiecewiseRigidMotionCorrectionConfig with values, the values
 * of the card of the motion correction, the reference highpass sigma of its SpatialHighpassMotionCorrectionConfig, and
 * the frame_batch_size of the pipelines
 */
function createMotionCorrector(values) {
    const { referenceHighpassSigma } = values;
    if (values.kind === "rigid") {
        return new RigidMotionCorrector({
            maxShifts: values.maxShifts,
            batchSize: FRAME_BATCH_SIZE,
            referenceHighpassSigma,
        });
    }
    const { minimumPatchSizes, overlaps, maxRigidShifts, maxDeviationRigid } = values;
    return new PiecewiseRigidMotionCorrector({
        minimumPatchSizes,
        overlaps,
        maxRigidShifts,
        maxDeviationRigid,
        batchSize: FRAME_BATCH_SIZE,
        referenceHighpassSigma,
    });
}

/**
 * the template of a corrector of the raw movie (its computeTemplate) with masknmf's num_iterations of template passes,
 * with its steps in card
 */
async function computeTemplate(corrector, numIterations, card) {
    showStepProgress(card, "motion correction: the template...");
    await corrector.computeTemplate(movie, {
        numIterations,
        onProgress: (step, nSteps) =>
            showStepProgress(card, `motion correction: the template, step ${step} of ${nSteps}`, step, nSteps),
    });
}

/**
 * masknmf's motion correction of the raw movie with values, the values of its card, rigid or piecewise rigid: the
 * template and the shifts of the frames, with the progress in card, then shown (showMotionCorrection). In the same read
 * of the movie, the mean and the max projections of the raw and the motion corrected movie into projectionImages
 * (MotionCorrectionProjections), if the raw frames of a batch fit one part of the corrector (getEstimationBytes). With
 * the metrics switch, also the metrics of the motion correction (MotionCorrectionMetrics), summed up in the message
 * of the card.
 */
async function motionCorrect(values, card) {
    const start = performance.now();
    const corrector = createMotionCorrector(values);
    const onProgress = (nDone, nFrames) => {
        const text = `motion correction: the shifts of ${nDone} of ${nFrames} frames`;
        showStepProgress(card, text, nDone, nFrames);
    };
    const { metrics } = values;
    let result;
    let projections = null;
    try {
        await computeTemplate(corrector, values.templatePasses, card);
        if (corrector.getEstimationBytes(movie) === null) {
            result = await corrector.motionCorrect(movie, { onProgress, metrics });
        } else {
            const correction = new MotionCorrectionProjections(movie, corrector);
            try {
                ({ result, projections } = await correction.motionCorrect({ onProgress, metrics }));
            } finally {
                correction.destroy();
            }
        }
    } finally {
        // its GPU buffers freed before those of the motion corrected frames
        corrector.destroy();
    }
    if (projections !== null) {
        projectionImages.motionCorrection = { movie: projections.raw, corrected: projections.corrected };
    }
    const seconds = (performance.now() - start) / 1000;
    await showMotionCorrection(result);
    const patches = result.patchGrid === undefined ? "" : `, ${result.patchGrid.join(" x ")} patches`;
    const summary = result.metrics === null ? "" : `. ${getMetricsSummary(result.metrics)}`;
    return {
        status: `motion corrected, ${values.kind}${patches}`,
        detail: `${seconds.toFixed(1)} s`,
        message: `${values.kind}${patches}${summary}`,
    };
}

/**
 * the metrics of a motion correction (MotionCorrectionMetrics.finish) in a sentence: the mean correlation of the frames
 * with the template, the crispness of the mean image and the mean norm of the residual optical flow, raw and motion
 * corrected
 */
function getMetricsSummary({ nFrames, nFlow, correlations, crispness, flowNorms }) {
    const means = (values, n) => [0, 1].map((version) => pairwiseSum(values, version * n, n) / n);
    const pair = ([raw, corrected], format) => `${format(raw)} → ${format(corrected)}`;
    const correlation = pair(means(correlations, nFrames), (value) => value.toFixed(3));
    const crisp = pair([crispness[0], crispness[2]], (value) =>
        value.toLocaleString("en-US", { maximumSignificantDigits: 4 })
    );
    const flow = pair(means(flowNorms, nFlow), (value) => value.toPrecision(3));
    return (
        `Raw → corrected: mean correlation with the template ${correlation}, crispness ${crisp}, ` +
        `mean flow norm ${flow} px`
    );
}

/**
 * a motion correction of the raw movie shown: its motion corrected frames right of the movie with the contrast limits
 * of 10 of them and the overlay of the patches, its mean shifts in the shift plots, with piecewise rigid shifts the
 * vectors of the patches over the movie, and its template right of them with the template switch
 */
async function showMotionCorrection(result) {
    const correctedFrames = new MotionCorrectedFrames(movie, result);
    const range = await correctedFrames.computeVminVmax();
    addImage("corrected", createImage(correctedFrames.frame, movie.height, movie.width, "plasma"), range);
    addOverlayMesh(patchOverlay, "corrected");
    motionCorrection = result;
    corrected = correctedFrames;
    shiftTraces = getShiftTraces(result);
    if (result.patchGrid !== undefined) {
        vectors = createVectors(result.patchGrid);
    }
    if (templateSwitch.checked && result.template !== null) {
        addTemplateImage();
    }
    updateShiftPlots();
    await showFrame(t);
}

/** the image of the template of the motion correction, with the colormap of the movie over the range of the template */
function addTemplateImage() {
    const { template } = motionCorrection;
    const [height, width] = [movie.height, movie.width];
    templateTexture = createTexture({
        size: [width, height],
        format: "r32float",
        usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    device.queue.writeTexture({ texture: templateTexture }, template, { bytesPerRow: 4 * width }, [width, height]);
    let [vmin, vmax] = [Infinity, -Infinity];
    for (const value of template) {
        [vmin, vmax] = [Math.min(vmin, value), Math.max(vmax, value)];
    }
    addImage("template", createImage(templateTexture, height, width, "plasma"), [vmin, vmax]);
}

/** the template switch: the template right of the motion corrected movie, created at the first time */
function showTemplate() {
    if (templateSwitch.checked && images.template === undefined && motionCorrection?.template) {
        addTemplateImage();
    }
    layoutTab();
}

/**
 * The highpass switch: right of the raw movie, the raw movie highpassed with the reference highpass sigma of the card
 * of the motion correction, as masknmf highpasses the frames of the template and of the shifts (HighpassedFrames),
 * with the colorbar of 10 highpassed frames and the overlay of the patches. A new sigma makes the image again; without
 * the switch or the highpass of the card the image goes. With the rolling mean, the image is the mean of the
 * highpassed frames of the window. The calls run one after another (highpassing), an error shows in the status.
 */
function showHighpass() {
    highpassing = (highpassing ?? Promise.resolve()).then(updateHighpass).catch((error) => {
        console.error(error);
        showStatus(`error: ${error.message}`);
        errorDialog.show("Could not show the highpassed movie", error);
    });
    return highpassing;
}

/** the image of the highpassed movie for the highpass switch and the sigma of the card, see showHighpass */
async function updateHighpass() {
    if (movie === null) {
        return;
    }
    const sigma = raw ? cards.motionCorrection.values.referenceHighpassSigma : null;
    const shown = highpassSwitch.checked && sigma !== null;
    const stale = highpassed !== null && (!shown || highpassed.sigma !== sigma);
    if (stale) {
        // the frame that showFrame reads can highpass with these frames
        await showing?.catch(() => {});
        removeImage("highpassedMovie");
        highpassed.destroy();
        highpassed = null;
    }
    if (shown && highpassed === null) {
        const clears = clearCount;
        const frames = new HighpassedFrames(movie, sigma);
        const range = await frames.computeVminVmax();
        // a clear frees the GPU memory of the frames
        if (clearCount !== clears) {
            return;
        }
        highpassed = frames;
        addImage("highpassedMovie", createImage(highpassed.frame, movie.height, movie.width, "plasma"), range);
        addOverlayMesh(patchOverlay, "highpassedMovie");
    } else if (!stale) {
        return;
    }
    layoutTab();
    await showFrame(t);
}

/**
 * the subplots of the shift plots: the shifts of the motion correction, the mean over the patches for piecewise rigid
 * shifts, then the shifts of each chosen patch, its index as the key of its subplot, then with metrics their subplots
 * (getMetricsSubplots)
 */
function updateShiftPlots() {
    if (motionCorrection === null) {
        shiftPlots.setSubplots([]);
        return;
    }
    const getSeries = ([rows, columns]) => [
        { name: "row shift", values: rows, color: SHIFT_COLORS[0] },
        { name: "column shift", values: columns, color: SHIFT_COLORS[1] },
    ];
    const piecewise = motionCorrection.patchGrid !== undefined;
    const nColumns = piecewise ? motionCorrection.patchGrid[1] : 1;
    const { metrics = null } = motionCorrection;
    shiftPlots.setSubplots([
        { key: "mean", title: piecewise ? "mean shifts of the patches" : "shifts", series: getSeries(shiftTraces) },
        ...chosenPatches.map((patch) => ({
            key: String(patch),
            title: `patch: row ${Math.floor(patch / nColumns) + 1}, column ${(patch % nColumns) + 1}`,
            series: getSeries(getPatchShifts(motionCorrection, patch)),
        })),
        ...(metrics === null ? [] : getMetricsSubplots(metrics)),
    ]);
    shiftPlots.setFrame(t);
}

/**
 * the subplots of the metrics of a motion correction (MotionCorrectionMetrics.finish), raw and motion corrected in the
 * colors of before and after: the correlation of each frame with the template, and the norm of the residual optical
 * flow of the averaged frame of each frame
 */
function getMetricsSubplots({ nFrames, nFlow, correlations, flowNorms }) {
    const getSeries = (valueAt) =>
        ["raw", "motion corrected"].map((name, version) => ({
            name,
            color: REGION_COLORS[version],
            values: Float32Array.from({ length: nFrames }, (_, frame) => valueAt(version, frame)),
        }));
    // averaged frame j has the frames from j nFrames / nFlow on
    const averagedFrame = (frame) => Math.min(nFlow - 1, Math.floor((frame * nFlow) / nFrames));
    return [
        {
            key: "correlation",
            title: "correlation with the template",
            unit: "",
            series: getSeries((version, frame) => correlations[version * nFrames + frame]),
        },
        {
            key: "flow",
            title: "residual optical flow, norm",
            series: getSeries((version, frame) => flowNorms[version * nFlow + averagedFrame(frame)]),
        },
    ];
}

/** the row and the column shift of each frame of patch, of piecewise rigid shifts: [rows, columns] */
function getPatchShifts({ shifts, patchGrid }, patch) {
    const nPatches = patchGrid[0] * patchGrid[1];
    const nFrames = shifts.length / (2 * nPatches);
    const traces = [new Float32Array(nFrames), new Float32Array(nFrames)];
    for (let frame = 0; frame < nFrames; frame++) {
        traces[0][frame] = shifts[2 * (frame * nPatches + patch)];
        traces[1][frame] = shifts[2 * (frame * nPatches + patch) + 1];
    }
    return traces;
}

/**
 * the row and the column shift of each frame of a motion correction, [rows, columns]: of piecewise rigid shifts the
 * mean over the patches, as masknmf's MotionCorrectionVis shows them
 */
function getShiftTraces({ shifts, patchGrid }) {
    const nPatches = patchGrid === undefined ? 1 : patchGrid[0] * patchGrid[1];
    const nFrames = shifts.length / (2 * nPatches);
    const traces = [new Float32Array(nFrames), new Float32Array(nFrames)];
    for (let frame = 0; frame < nFrames; frame++) {
        for (let axis = 0; axis < 2; axis++) {
            let sum = 0;
            for (let patch = 0; patch < nPatches; patch++) {
                sum += shifts[2 * (frame * nPatches + patch) + axis];
            }
            traces[axis][frame] = sum / nPatches;
        }
    }
    return traces;
}

/**
 * the centers of the patches of a patch grid, [row, column] each, the patches in row-major order: masknmf's
 * compute_pwrigid_patch_midpoints, torch.round of linspace(0, size, n + 2)[1:-1] for each axis, halves to even
 */
function getPatchCenters([nRows, nColumns]) {
    const getCenters = (n, size) =>
        Array.from({ length: n }, (_, i) => {
            const value = ((i + 1) * size) / (n + 1);
            const rounded = Math.round(value);
            return rounded - value === 0.5 && rounded % 2 === 1 ? rounded - 1 : rounded;
        });
    const columns = getCenters(nColumns, movie.width);
    return getCenters(nRows, movie.height).flatMap((row) => columns.map((column) => [row, column]));
}

/**
 * the vectors of the patches of a patch grid over the movie image, white lines, three per patch with the arrowhead,
 * set at each render by updateVectors: { lines, centers }
 */
function createVectors(patchGrid) {
    const centers = getPatchCenters(patchGrid);
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute("position", new THREE.BufferAttribute(new Float32Array(centers.length * 6 * 3), 3));
    const material = new THREE.LineBasicNodeMaterial({ color: 0xffffff, depthTest: false });
    const lines = new THREE.LineSegments(geometry, material);
    lines.renderOrder = 2;
    lines.frustumCulled = false;
    scene.add(lines);
    return { lines, centers };
}

/**
 * The vectors of the patches at frame t in the view of the movie image, as masknmf's MotionCorrectionVis draws them:
 * from the center of each patch, VECTOR_SCALE times its shift minus the mean shift of its frame, its column shift along
 * x and its row shift down the rows (masknmf's pwrigid_shifts_to_ndvector gives the centers as (x, y) but the shifts as
 * (row, column)). A vector that leaves the view is not drawn.
 */
function updateVectors() {
    const { lines, centers } = vectors;
    const positions = lines.geometry.attributes.position;
    const { x: viewX, y: viewY, z: viewWidth, w: viewHeight } = view.value;
    // the left edge of the movie image in the scene, the scene units per pixel of the view
    const left = (imageNames.indexOf("movie") - imageNames.length / 2) * (movie.width + colorbarSpan);
    const [scaleX, scaleY] = [movie.width / viewWidth, movie.height / viewHeight];
    // the arrowhead: the vector turned by 150 degrees each way, 0.3 times as long, from the tip
    const [cos, sin] = [0.3 * Math.cos((5 * Math.PI) / 6), 0.3 * Math.sin((5 * Math.PI) / 6)];
    const shifts = motionCorrection.shifts;
    let nVertices = 0;
    centers.forEach(([row, column], patch) => {
        const first = 2 * (t * centers.length + patch);
        const dx = VECTOR_SCALE * (shifts[first + 1] - shiftTraces[1][t]);
        const dy = VECTOR_SCALE * (shifts[first] - shiftTraces[0][t]);
        // the center of the pixel, in pixels of the movie from its top left corner
        const start = [column + 0.5, row + 0.5];
        const tip = [start[0] + dx, start[1] + dy];
        const points = [start, tip];
        for (const side of [1, -1]) {
            points.push(tip, [tip[0] + cos * dx - side * sin * dy, tip[1] + side * sin * dx + cos * dy]);
        }
        const inView = ([x, y]) => x >= viewX && x <= viewX + viewWidth && y >= viewY && y <= viewY + viewHeight;
        if (points.every(inView)) {
            for (const [x, y] of points) {
                positions.setXYZ(nVertices++, left + (x - viewX) * scaleX, movie.height / 2 - (y - viewY) * scaleY, 0);
            }
        }
    });
    lines.geometry.setDrawRange(0, nVertices);
    positions.needsUpdate = true;
    // the vectors that the image shows, for the tests
    canvas.dataset.vectors = String(lines.visible ? nVertices / 6 : 0);
}

/**
 * the patches of minimumPatchSizes and overlaps on the frames of the movie, as getPatchStarts gives them to the
 * piecewise rigid corrector: [row, column, height, width] each, in the order of the shifts of the patches (by rows),
 * or null for values that it refuses
 */
function getPatches(minimumPatchSizes, overlaps) {
    try {
        const [rowStarts, height] = getPatchStarts(movie.height, minimumPatchSizes[0], overlaps[0]);
        const [columnStarts, width] = getPatchStarts(movie.width, minimumPatchSizes[1], overlaps[1]);
        return rowStarts.flatMap((row) => columnStarts.map((column) => [row, column, height, width]));
    } catch {
        return null;
    }
}

/**
 * the patches of the piecewise rigid motion correction, see getPatches, or null: a loaded file without patch sizes
 * gives only the patch grid
 */
function getCorrectionPatches() {
    const { patchGrid, minimumPatchSizes, overlaps } = motionCorrection ?? {};
    if (patchGrid === undefined || !minimumPatchSizes || !overlaps) {
        return null;
    }
    const patches = getPatches(minimumPatchSizes, overlaps);
    return patches?.length === patchGrid[0] * patchGrid[1] ? patches : null;
}

/** the patch of the motion correction whose center (see getPatchCenters) is the nearest to the pixel (col, row) */
function getNearestPatch(col, row) {
    let [nearest, nearestDistance] = [0, Infinity];
    vectors.centers.forEach(([centerRow, centerColumn], patch) => {
        const distance = (centerRow - row) ** 2 + (centerColumn - col) ** 2;
        if (distance < nearestDistance) {
            [nearest, nearestDistance] = [patch, distance];
        }
    });
    return nearest;
}

/**
 * The overlay of the patches over the raw and the motion corrected movie. With the patch switch, each patch of the
 * values of the card of the motion correction is white with alpha 0.1, so that the overlaps add up and show brighter.
 * Each chosen patch of the motion correction has a white outline, the hovered one a blue one, or for a loaded file
 * without patch sizes a square of 5 x 5 pixels at its center.
 */
function drawPatchOverlay() {
    if (patchOverlay === null) {
        return;
    }
    const { data } = patchOverlay;
    const [height, width] = [movie.height, movie.width];
    data.fill(0);
    const values = cards.motionCorrection.values;
    const filled =
        patchOption.input.checked && values.kind === "piecewise rigid"
            ? getPatches(values.minimumPatchSizes, values.overlaps)
            : null;
    for (const [top, left, patchHeight, patchWidth] of filled ?? []) {
        for (let row = top; row < top + patchHeight; row++) {
            for (let i = 4 * (row * width + left); i < 4 * (row * width + left + patchWidth); i += 4) {
                data.fill(255, i, i + 3);
                data[i + 3] = Math.min(255, data[i + 3] + PATCH_FILL);
            }
        }
    }
    const patches = getCorrectionPatches();
    // the hovered patch last, over the others
    const ordered = chosenPatches.filter((patch) => patch !== hoveredPatch);
    if (hoveredPatch !== null) {
        ordered.push(hoveredPatch);
    }
    // the outlines at least one CSS pixel wide at the size of the images, see layoutTab
    const thickness = canvas.clientHeight > 0 ? Math.max(1, Math.ceil(height / canvas.clientHeight)) : 1;
    for (const patch of ordered) {
        const color = patch === hoveredPatch ? PATCH_HIGHLIGHT : PATCH_OUTLINE;
        const [top, left, patchHeight, patchWidth] =
            patches?.[patch] ?? [vectors.centers[patch][0] - 2, vectors.centers[patch][1] - 2, 5, 5];
        const [bottom, right] = [Math.min(top + patchHeight, height) - 1, Math.min(left + patchWidth, width) - 1];
        for (let row = Math.max(top, 0); row <= bottom; row++) {
            for (let column = Math.max(left, 0); column <= right; column++) {
                const edge =
                    row < top + thickness ||
                    row > bottom - thickness ||
                    column < left + thickness ||
                    column > right - thickness;
                if (edge || patches === null) {
                    data.set(color, 4 * (row * width + column));
                }
            }
        }
    }
    patchOverlay.texture.needsUpdate = true;
    render();
}

/**
 * a click on the raw or the motion corrected movie at the pixel (col, row): the nearest patch in a subplot below the
 * mean shifts, in place of the chosen patches; with add, for Shift+Click, in a new subplot below the others, or its
 * subplot removed if it has one
 */
function choosePatch(col, row, add) {
    const patch = getNearestPatch(col, row);
    if (!add) {
        chosenPatches = [patch];
    } else if (chosenPatches.includes(patch)) {
        chosenPatches = chosenPatches.filter((chosen) => chosen !== patch);
    } else {
        chosenPatches = [...chosenPatches, patch];
    }
    updateShiftPlots();
    hoveredPatch = null;
    shiftPlots.setHighlighted(null);
    hoverPatch(patch);
    drawPatchOverlay();
}

/**
 * the patch under the pointer, on the movie images or on a subplot, or null: a chosen patch has its outline and its
 * subplot highlighted
 */
function hoverPatch(patch) {
    const hovered = chosenPatches.includes(patch) ? patch : null;
    if (hovered !== hoveredPatch) {
        hoveredPatch = hovered;
        shiftPlots.setHighlighted(hovered === null ? null : String(hovered));
        drawPatchOverlay();
    }
}

/**
 * the pixel [col, row] of a pointer event on the raw or the motion corrected movie, in the tab of a piecewise rigid
 * motion correction, or null
 */
function getPatchPixel(event) {
    if (activeTab !== "motionCorrection" || vectors === null || movie === null) {
        return null;
    }
    const at = imageAt(event);
    return at !== null && ["movie", "highpassedMovie", "corrected"].includes(at.name) ? getViewPixel(at) : null;
}

/**
 * masknmf's HDF5 file of a motion correction of the raw movie (see loadMotionCorrection) shown, as a run of the motion
 * correction that sets the kind of its card
 */
function openMotionCorrection(file) {
    return runStep("motionCorrection", async (values, card) => {
        showStepProgress(card, `opening ${file.name}...`);
        const result = await loadMotionCorrection(new Uint8Array(await file.arrayBuffer()));
        if (result.template !== null && (result.height !== movie.height || result.width !== movie.width)) {
            throw new Error(
                `the template of ${file.name} has ${result.height} x ${result.width} pixels, not ` +
                    `${movie.height} x ${movie.width}`
            );
        }
        await showMotionCorrection(result);
        const kind = result.patchGrid === undefined ? "rigid" : "piecewise rigid";
        card.setValues({ kind, metrics: result.metrics !== null });
        const summary = result.metrics === null ? "" : `. ${getMetricsSummary(result.metrics)}`;
        return {
            status: `${file.name}: the ${kind} motion correction of ${movie.nFrames} frames`,
            detail: "loaded",
            message: `${kind}, from ${file.name}${summary}`,
        };
    });
}

/** downloads the bytes of an HDF5 file, named as the movie file without its extension, then suffix */
function downloadHdf5(bytes, suffix) {
    const link = document.createElement("a");
    link.href = URL.createObjectURL(new Blob([bytes], { type: "application/x-hdf5" }));
    link.download = `${movie.file.name.replace(/\.[^.]*$/, "")}${suffix}`;
    link.click();
    // after the download has the bytes
    setTimeout(() => URL.revokeObjectURL(link.href), 60000);
}

/** masknmf's HDF5 file of the motion correction (exportMotionCorrection), downloaded */
async function downloadMotionCorrection() {
    try {
        downloadHdf5(await exportMotionCorrection(motionCorrection), "_motion_correction.hdf5");
    } catch (error) {
        console.error(error);
        showStatus(`error: ${error.message}`);
        errorDialog.show("Could not export the motion correction", error);
    }
}

/**
 * masknmf's HDF5 file of the DemixingResults of the last pass (Demixer.getResults or OutOfCoreDemixer.getResults,
 * writeDemixingResults), after a deconvolution of its signals with the group of the deconvolution, streamed as a
 * download with the name of the export of the Python version (createDownloadWriter); no step runs until its end
 */
async function downloadDemixingResults() {
    const name = `${movie.file.name.replace(/\.[^.]*$/, "")}_${pipeline === "onePhoton" ? "1p" : "2p"}_results.hdf5`;
    const writer = createDownloadWriter(name);
    exporting = true;
    updateSteps();
    try {
        const deconvolved = deconvolution?.signals === signals ? await deconvolution.deconvolver.getResults() : null;
        let results;
        if (demixer instanceof OutOfCoreDemixer) {
            // the global residual correlation image of the pass, which the first export computes
            showStatus("exporting the results...");
            const detrender = getDemixingDetrender();
            try {
                results = await demixer.getResults(detrender);
            } finally {
                detrender.destroy();
            }
        } else {
            results = await demixer.getResults();
        }
        await writeDemixingResults(results, deconvolved, (bytes) => writer.write(bytes));
        await writer.close();
        showStatus(`exported ${name}`);
    } catch (error) {
        await writer.abort();
        console.error(error);
        showStatus(`error: ${error.message}`);
        errorDialog.show("Could not export the results", error);
    } finally {
        exporting = false;
        updateSteps();
    }
}

/** masknmf's spline_detrender of its pipelines, of the parameters of getSplineParameters */
function getSplineDetrender(nFrames, frameRate, settings) {
    return new SplineDetrender(nFrames, getSplineParameters(nFrames, frameRate, settings));
}

/**
 * The parameters of masknmf's spline_detrender of its pipelines after the frames, for SplineDetrender and
 * OutOfCoreDetrender, from the window, the knot spacing and the smoothing in seconds: knots every knotSeconds, or with
 * geometricFirstSeconds dense at the start (getGeometricKnotPositions), the first one geometricFirstSeconds in and each
 * gap geometricGrowth times the last, at most knotSeconds; edgeMode "mirror" or "line", see SplineDetrender. As
 * get_spline_parameters of the Python pipelines
 */
function getSplineParameters(
    nFrames,
    frameRate,
    {
        windowSeconds,
        knotSeconds,
        sigmaSeconds,
        geometricFirstSeconds = null,
        geometricGrowth = 1.5,
        edgeMode = "mirror",
    }
) {
    const window = Math.trunc(windowSeconds * frameRate);
    if (window < 3) {
        throw new Error(
            `at ${frameRate} fps the ${windowSeconds} s detrending window of this pipeline is under 3 frames; it ` +
                `needs at least ${3 / windowSeconds} fps`
        );
    }
    let knotPositions = null;
    let numKnots = Math.max(4, Math.trunc(nFrames / frameRate / knotSeconds));
    if (geometricFirstSeconds !== null) {
        const positions = getGeometricKnotPositions(
            nFrames,
            frameRate,
            geometricFirstSeconds,
            geometricGrowth,
            knotSeconds
        );
        // a recording too short for any knot keeps the uniform ones
        if (positions.length > 0) {
            [knotPositions, numKnots] = [positions, positions.length];
        }
    }
    return { numKnots, knotPositions, window, sigma: Math.max(2.0, sigmaSeconds * frameRate), edgeMode };
}

/**
 * the compression of masknmf's pipelines with values, the values of its card, and the compression detrender of the
 * pipeline (DETRENDERS), with the progress in card, then shown (showCompressionResult). A raw movie is compressed with
 * the shifts of its motion correction; without them, if the pipeline starts with the motion correction, with the
 * shifts that the compression estimates with the values of the card of the motion correction, a run of the motion
 * correction; else as it is. With shifts, the pixels are weighted with masknmf's shift mask of them, as masknmf's
 * pipelines do.
 * With the out-of-core switch of the card, or for a movie that the compression cannot hold in the GPU memory
 * (Compressor.fitsGpuMemory), compressOutOfCore.
 */
async function compress(values, card) {
    if (values.outOfCore) {
        return compressOutOfCore(values, card);
    }
    const start = performance.now();
    const detrender = getSplineDetrender(movie.nFrames, values.frameRate, DETRENDERS[pipeline].compression);
    const { blockSizes, maxComponents, simConf, maxConsecutiveFailures, computeNormalizer } = values;
    // the shift mask of the shifts of the motion correction; the compression makes it from the shifts it estimates
    const pixelWeighting =
        motionCorrection === null
            ? null
            : constructMocoTemplate({ shifts: motionCorrection.shifts, height: movie.height, width: movie.width });
    const compressor = new Compressor({
        blockSizes,
        maxComponents,
        simConf,
        maxConsecutiveFailures,
        computeNormalizer,
        pixelWeighting,
        detrender,
    });
    // a raw movie that starts with the motion correction, without its run: the compression estimates the shifts
    const estimatesShifts = motionCorrection === null && firstStep === "motionCorrection";
    const fits = await compressor.fitsGpuMemory(movie, {
        corrected: motionCorrection !== null || estimatesShifts,
        weighted: pixelWeighting !== null || estimatesShifts,
    });
    if (!fits) {
        detrender.destroy();
        // the checks of the card of the out-of-core compression (checkStep), which the switch turns on
        if (blockSizes[1] % 4 !== 0 || !computeNormalizer) {
            throw new Error(
                "This movie does not fit in GPU memory, so it needs out-of-core compression. Out-of-core " +
                    "compression needs a block width that is a multiple of 4 and compute normalizer turned on."
            );
        }
        console.log("the compression does not fit in the GPU memory: out-of-core compression");
        return compressOutOfCore(values, card, true);
    }
    const options = {};
    // the values of the card of the motion correction for the shifts that the compression estimates
    let correctionValues = null;
    if (motionCorrection !== null) {
        options.motionCorrection = motionCorrection;
    } else if (estimatesShifts) {
        correctionValues = cards.motionCorrection.values;
        options.motionCorrector = createMotionCorrector(correctionValues);
        await computeTemplate(options.motionCorrector, correctionValues.templatePasses, card);
    }
    let result;
    try {
        result = await compressor.compress(movie, 0, {
            onProgress: (step, nSteps, what) =>
                showStepProgress(card, `compressing, step ${step} of ${nSteps}: ${what}`, step, nSteps),
            ...options,
        });
    } finally {
        detrender.destroy();
    }
    const seconds = (performance.now() - start) / 1000;
    logChecksums(result, seconds, compressor.getTimings());
    console.log("layout", compressor.getLayout());
    if (correctionValues !== null) {
        await showMotionCorrection(result.motionCorrection);
        runs.motionCorrection = { values: correctionValues, detail: "in the compression" };
    }
    const projectionSeconds = await showCompressionResult(result, values, card);
    return {
        status: `compressed, rank ${result.rank}`,
        detail: `${(seconds + projectionSeconds).toFixed(1)} s`,
        message: `rank ${result.rank}`,
    };
}

/**
 * The out-of-core compression of the card's values, as compress with OutOfCoreCompressor and OutOfCoreDetrender: the
 * movie read twice in chunks of frames, V written to the file v.bin of the folder of the page in the browser storage
 * (VFile), in place of the files of V before. Then shown (showCompressionResult). automatic: compress chose it for a
 * movie that the GPU memory does not hold, without the switch, whose click asks for persistent storage.
 */
async function compressOutOfCore(values, card, automatic = false) {
    if (automatic) {
        requestPersistentStorage();
    }
    const start = performance.now();
    const detrender = new OutOfCoreDetrender(
        movie.nFrames,
        getSplineParameters(movie.nFrames, values.frameRate, DETRENDERS[pipeline].compression)
    );
    const { blockSizes, maxComponents, simConf, maxConsecutiveFailures, streamingChunkFrames } = values;
    // the shift mask of the shifts of the motion correction; the compression makes it from the shifts it estimates
    const pixelWeighting =
        motionCorrection === null
            ? null
            : constructMocoTemplate({ shifts: motionCorrection.shifts, height: movie.height, width: movie.width });
    const compressor = new OutOfCoreCompressor({
        blockSizes,
        maxComponents,
        simConf,
        maxConsecutiveFailures,
        pixelWeighting,
        streamingChunkFrames,
    });
    const options = {};
    // the values of the card of the motion correction for the shifts that the compression estimates
    let correctionValues = null;
    let result;
    try {
        // the folder of the files of V before the template and the reads, so that a window without the browser storage
        // stops at once
        await removeVFiles();
        await checkVFolder();
        if (motionCorrection !== null) {
            options.motionCorrection = motionCorrection;
        } else if (firstStep === "motionCorrection") {
            correctionValues = cards.motionCorrection.values;
            options.motionCorrector = createMotionCorrector(correctionValues);
            await computeTemplate(options.motionCorrector, correctionValues.templatePasses, card);
        }
        result = await compressor.compress(movie, "v.bin", {
            seed: 0,
            detrender,
            onProgress: (step, nSteps, what) =>
                showStepProgress(card, `compressing out of core, ${what}`, step, nSteps),
            ...options,
        });
    } catch (error) {
        // the file of a failed or aborted compression, whose space the next one needs
        await removeVFiles().catch((removeError) => console.warn(removeError));
        throw error;
    }
    const seconds = (performance.now() - start) / 1000;
    console.log(
        `out-of-core compression: rank ${result.rank}, ${result.vFileColumns} columns of V, chunk ` +
            `${result.streamingChunkFrames}, ${seconds.toFixed(1)} s`
    );
    if (correctionValues !== null) {
        await showMotionCorrection(result.motionCorrection);
        runs.motionCorrection = { values: correctionValues, detail: "in the compression" };
    }
    const projectionSeconds = await showCompressionResult(result, values, card);
    return {
        status: `compressed out of core, rank ${result.rank}`,
        detail: `${(seconds + projectionSeconds).toFixed(1)} s`,
        message: `rank ${result.rank}`,
    };
}

/**
 * the compression result of compress or compressOutOfCore with values, the values of its card, shown where the step
 * after it reads V (isOutOfCore): in the GPU memory, V of an out-of-core compression read from its file first; or from
 * a file, V of a compression in the GPU memory written into it first, in chunks of the streaming chunk frames of the
 * card (moveCompressions). Then the max projection of the compressed movie, with the progress in card. Returns the
 * seconds of the projection.
 */
async function showCompressionResult(result, values, card) {
    if (result instanceof OutOfCoreCompression) {
        outOfCoreCompression = result;
    } else {
        compressionInMemory = result;
    }
    compression = result;
    const next = stepOrder[stepOrder.indexOf("compression") + 1];
    await moveCompressions(next, await isOutOfCore(next), card, values.streamingChunkFrames);
    await showCompression(compression);
    const [maxImages, seconds] = await computeMaxImages(demixingTabs.demixing.frames, card);
    projectionImages.compression = { compressed: { max: maxImages.pmd } };
    return seconds;
}

/**
 * whether step, one of READS_V_STEPS, runs out of core: with the switch of its card on, or when its estimate of the
 * GPU memory does not fit there (Demixer.fitsGpuMemory). The initialization and the pass after it (INITIALIZED_TAB)
 * share the demixer, as in masknmf: the initialization also runs out of core with the switch of the pass on, and the
 * pass as the initialization, with V in the file, or with its switch on, which then runs the initialization again out
 * of core (prepareRun). The estimates count the compressions of the page in the GPU memory: the filters during their
 * run (CompressionFilters.getMemoryBytes), the demixings beside the filtered compressions, and the demixing of the
 * one-photon pipeline with the demixer of the filtered demixing if it is in the GPU memory.
 */
async function isOutOfCore(step) {
    const pass = INITIALIZED_TAB[pipeline];
    let outOfCore = cards[step].values.outOfCore || (step === "initialization" && cards[pass].values.outOfCore);
    if (step === pass) {
        outOfCore ||= getReadCompression(step) instanceof OutOfCoreCompression;
    } else if (!outOfCore) {
        const factor = cards[step === "demixing" ? "demixing" : pass].values.backgroundDownsamplingFactor;
        const windowFrames = getStepWindowFrames(step);
        const filters = CompressionFilters.getMemoryBytes(compression);
        let bytes = Demixer.getMemoryBytes(compression, factor, { windowFrames });
        if (step === "filters") {
            bytes = Demixer.getMemoryBytes(compression, factor, { windowFrames, nDemixings: 0 }) + filters.during;
        } else if (pipeline === "onePhoton") {
            const nDemixings = step === "demixing" && demixer instanceof Demixer ? 2 : 1;
            bytes = Demixer.getMemoryBytes(compression, factor, { windowFrames, nDemixings }) + filters.after;
        }
        outOfCore = !(await Demixer.fitsGpuMemory(compression, bytes, windowFrames));
    }
    console.log(`${step}: ${outOfCore ? "out of core" : "in the GPU memory"}`);
    return outOfCore;
}

/** whether step reads the filtered compressions: the initialization and the filtered demixing of the 1p pipeline */
function readsFiltered(step) {
    return pipeline === "onePhoton" && (step === "initialization" || step === "filteredDemixing");
}

/** the compression that step reads: the highpassed compression (readsFiltered), else the compression */
function getReadCompression(step) {
    return readsFiltered(step) ? filtered.highpassed : compression;
}

/**
 * puts V of the compression that step reads (getReadCompression) in a file if outOfCore, else in the GPU memory: into
 * compression from compressionInMemory or outOfCoreCompression, or for the filtered compressions, which move together,
 * into filtered from filteredCopies. A first move writes V into a file in chunks of chunkFrames frames, by default the
 * streaming chunk frames of the run of the compression (writeCompressionFile, writeFilteredFiles), or reads it from
 * its file (toCompression), with the progress in card. Returns whether V moved.
 */
async function moveCompressions(step, outOfCore, card, chunkFrames = runs.compression?.values.streamingChunkFrames) {
    if ((getReadCompression(step) instanceof OutOfCoreCompression) === outOfCore) {
        return false;
    }
    if (readsFiltered(step)) {
        const { memory, file } = filteredCopies;
        if (outOfCore) {
            filteredCopies.file = file ?? (await writeFilteredFiles(memory, chunkFrames, card));
        } else if (memory === null) {
            showStepProgress(card, "reading V of the filtered compressions from their files");
            filteredCopies.memory = {
                globalRemoved: await file.globalRemoved.toCompression(),
                highpassed: await file.highpassed.toCompression(),
            };
        }
        filtered = filteredCopies[outOfCore ? "file" : "memory"];
    } else if (outOfCore) {
        outOfCoreCompression ??= await writeCompressionFile(compressionInMemory, chunkFrames, card);
        compression = outOfCoreCompression;
    } else {
        if (compressionInMemory === null) {
            showStepProgress(card, "reading V from its file");
            compressionInMemory = await outOfCoreCompression.toCompression();
        }
        compression = compressionInMemory;
    }
    return true;
}

/**
 * the out-of-core compression of result, a compression in the GPU memory: its V written into the file v.bin of the
 * folder of the page (OutOfCoreCompression.fromCompression), in chunks of chunkFrames frames, if given, with the
 * progress in card
 */
async function writeCompressionFile(result, chunkFrames, card) {
    showStepProgress(card, "writing V into a file");
    requestPersistentStorage();
    return OutOfCoreCompression.fromCompression(result, "v.bin", chunkFrames);
}

/**
 * the filtered compressions in the GPU memory of filterCompression, { globalRemoved, highpassed }, as out-of-core
 * compressions: their V written into the files v_global.bin and v_highpassed.bin of the folder of the page, in chunks
 * of chunkFrames frames, if given, with the progress in card
 */
async function writeFilteredFiles({ globalRemoved, highpassed }, chunkFrames, card) {
    showStepProgress(card, "writing V of the filtered compressions into files");
    requestPersistentStorage();
    return {
        globalRemoved: await OutOfCoreCompression.fromCompression(globalRemoved, "v_global.bin", chunkFrames),
        highpassed: await OutOfCoreCompression.fromCompression(highpassed, "v_highpassed.bin", chunkFrames),
    };
}

/**
 * the max projections of frames, a DemixingFrames (computeMaxImages), with the progress in card after prefix:
 * [images, seconds], images as computeMaxImages gives them and the seconds that they took, which the console shows
 */
async function computeMaxImages(frames, card, prefix = "") {
    const start = performance.now();
    const images = await frames.computeMaxImages((done, nFrames) =>
        showStepProgress(card, `${prefix}max projections, ${done} of ${nFrames} frames`, done, nFrames)
    );
    const seconds = (performance.now() - start) / 1000;
    console.log(`${prefix}max projections: ${seconds.toFixed(2)} s`);
    return [images, seconds];
}

/**
 * the max projections of the AC, residual and fluctuating background frames of the demixing tab of step, after its
 * last pass, into projectionImages by the names of their images (DEMIXING_IMAGES), with the progress in card; returns
 * the seconds that they took
 */
async function computeDemixingMaxImages(step, card) {
    const [images, seconds] = await computeMaxImages(demixingTabs[step].frames, card);
    const [, ac, residual, background] = DEMIXING_IMAGES[step];
    projectionImages[step] = {
        [ac]: { max: images.ac },
        [residual]: { max: images.residual },
        [background]: { max: images.background },
    };
    return seconds;
}

/**
 * the compression result, the result of compress, on the GPU: the tab of its demixing (addDemixingTab), the overlay of
 * the region, and the region of a run before (showRegion)
 */
async function showCompression(result) {
    if (result instanceof OutOfCoreCompression) {
        await showFileCompression(result);
        return;
    }
    compressionBuffers = new CompressionBuffers(result);
    await addDemixingTab("demixing", compressionBuffers, result);
    regionOverlay = createOverlay(movie.height, movie.width);
    addOverlayMesh(regionOverlay, images.corrected !== undefined ? "corrected" : "movie");
    addOverlayMesh(regionOverlay, "compressed");
    regionTraces = demixingTabs.demixing.traces;
    compression = result;
    showRegion();
    render();
}

/**
 * an out-of-core compression whose V stays in its file, shown in the compression tab and in the tab of its demixing
 * (addDemixingTab): its frames from the rows of V of the file (OutOfCoreFrames), the overlay of the region, and the
 * region of a run before, whose trace after the compression comes from the file (computeMovieTraces)
 */
async function showFileCompression(result) {
    await addDemixingTab("demixing", null, result);
    outOfCoreFrames = demixingTabs.demixing.frames;
    regionOverlay = createOverlay(movie.height, movie.width);
    addOverlayMesh(regionOverlay, images.corrected !== undefined ? "corrected" : "movie");
    addOverlayMesh(regionOverlay, "compressed");
    regionTraces = demixingTabs.demixing.traces;
    fileTrace = null;
    compression = result;
    showRegion();
    if (region !== null) {
        requestedTrace = region;
        tracing ??= computeMovieTraces();
    }
    render();
}

/**
 * the tab of the demixing step of a compression on the GPU, its CompressionBuffers buffers and its result: its PMD, AC,
 * residual and fluctuating background frames as its images (DEMIXING_IMAGES), with the contrast limits of 10 PMD frames,
 * and the overlay of the contours of its signals over them, in demixingTabs. For an out-of-core compression whose
 * later steps run out of core, result, buffers is null: its frames from its file of V (OutOfCoreFrames), whose buffers
 * of one frame are those of the tab.
 */
async function addDemixingTab(step, buffers, result) {
    // the frames once they read the file, so that a failed read leaves no frames that read it at each frame
    const frames = result instanceof OutOfCoreCompression ? new OutOfCoreFrames(result) : new DemixingFrames(buffers);
    buffers ??= frames.buffers;
    const range = await frames.computeVminVmax();
    const textures = [frames.pmd, frames.ac, frames.residual, frames.background];
    DEMIXING_IMAGES[step].forEach((name, i) =>
        addImage(name, createImage(textures[i], movie.height, movie.width, "plasma"), range)
    );
    await setFrame(frames, t);
    const contours = createOverlay(movie.height, movie.width);
    // the colors of the chosen signals as given, not as linear values
    contours.texture.colorSpace = THREE.SRGBColorSpace;
    for (const name of DEMIXING_IMAGES[step]) {
        addOverlayMesh(contours, name);
    }
    demixingTabs[step] = { buffers, result, frames, traces: new RegionTraces(result, buffers), contours };
}

/**
 * The filters of the compression of the one-photon pipeline with values, the values of its card: masknmf's global
 * signal filter, then its spatial highpass of the result (CompressionFilters), with the progress in card, then shown
 * (showFilters). Out of core (OutOfCoreFilters) if the compression is in its file, where prepareRun put it
 * (isOutOfCore).
 */
async function filterCompression(values, card) {
    const start = performance.now();
    const outOfCore = compression instanceof OutOfCoreCompression;
    const filters = outOfCore ? new OutOfCoreFilters() : new CompressionFilters();
    const options = { rank: values.rank, numOversamples: values.numOversamples };
    showStepProgress(card, `filters: the global signal of rank ${values.rank}...`);
    if (outOfCore) {
        // V of the highpass into the file v_highpassed.bin, in place of the one of a run before
        const globalRemoved = await filters.filterGlobalSignal(compression, options);
        showStepProgress(card, `filters: the spatial highpass of sigma ${values.filterSigma} px...`);
        const highpassed = await filters.filterSpatialHighpass(globalRemoved, "v_highpassed.bin", values.filterSigma);
        filters.destroy();
        await showFilters({ globalRemoved, highpassed });
    } else {
        const [globalBuffers, globalRemoved] = await filters.filterGlobalSignal(
            compressionBuffers,
            compression,
            options
        );
        showStepProgress(card, `filters: the spatial highpass of sigma ${values.filterSigma} px...`);
        const [highpassBuffers, highpassed] = await filters.filterSpatialHighpass(
            globalBuffers,
            globalRemoved,
            values.filterSigma
        );
        filters.destroy();
        await showFilters({ globalRemoved, highpassed }, { globalRemoved: globalBuffers, highpassed: highpassBuffers });
    }
    filteredCopies = outOfCore ? { memory: null, file: filtered } : { memory: filtered, file: null };
    let seconds = (performance.now() - start) / 1000;
    const [globalImages, globalSeconds] = await computeMaxImages(globalFrames, card, "global signal removed: ");
    const [highpassedImages, highpassedSeconds] = await computeMaxImages(
        demixingTabs.filteredDemixing.frames,
        card,
        "highpassed: "
    );
    projectionImages.filters = { globalRemoved: { max: globalImages.pmd }, highpassed: { max: highpassedImages.pmd } };
    seconds += globalSeconds + highpassedSeconds;
    return {
        status: "filtered the compression",
        detail: `${seconds.toFixed(1)} s`,
        message: `global signal of rank ${values.rank} removed, highpass of sigma ${values.filterSigma} px`,
    };
}

/**
 * the filtered compressions of filterCompression shown, results { globalRemoved, highpassed } on the CPU, and their
 * CompressionBuffers in buffers, or new ones that share U with the compression on the GPU, in the GPU memory or of the
 * frames of its file: the frames without the global signal as an image, and the tab of the filtered demixing of the
 * highpassed compression (addDemixingTab). Both filtered compressions are in the GPU memory, or both in files.
 */
async function showFilters(results, buffers = null) {
    if (results.highpassed instanceof OutOfCoreCompression) {
        // the filtered compressions in their files of V, their frames from them
        globalFrames = new OutOfCoreFrames(results.globalRemoved);
        buffers = { highpassed: null };
    } else {
        // U of the compression on the GPU, whose buffers hold one frame of V while the page shows its file
        const spatial = demixingTabs.demixing.buffers;
        const getBuffers = ({ v, rank, shape, meanImage, noiseStdImage }) =>
            spatial.withTemporal(createTemporalBuffer(v, rank, shape[0]), meanImage, noiseStdImage, shape[0]);
        buffers ??= { globalRemoved: getBuffers(results.globalRemoved), highpassed: getBuffers(results.highpassed) };
        globalFrames = new DemixingFrames(buffers.globalRemoved);
    }
    const range = await globalFrames.computeVminVmax();
    addImage("globalRemoved", createImage(globalFrames.pmd, movie.height, movie.width, "plasma"), range);
    await setFrame(globalFrames, t);
    await addDemixingTab("filteredDemixing", buffers.highpassed, results.highpassed);
    filtered = results;
    render();
}

/**
 * signals (SignalBuffers) on the CPU, for a new run of a later step: { a, c, b, ringTerm, nSignals }, a as
 * SignalBuffers.getA gives it, c [n_frames, n_signals] (getC), b (getB), and the factorized ring term [q0, q1] of
 * SignalBuffers.setFactorizedRingTerm or null, of the compression of buffers. For the signals of the out-of-core
 * demixer: { outOfCore, nSignals }, outOfCore the signals of OutOfCoreDemixer.getSignals.
 */
async function copySignals(signals, buffers) {
    if (signals instanceof OutOfCoreSignalBuffers) {
        // the signals of the out-of-core demixer, which hold their traces in the memory of the page
        return { outOfCore: await demixer.getSignals(), nSignals: signals.nSignals };
    }
    const { rank, nFrames, nFramesPadded } = buffers;
    let ringTerm = null;
    if (signals.ringRank > 0) {
        const [ringRank, padded] = [signals.ringRank, signals.ringRankPadded];
        const { ringLeft, ringRight } = signals.buffers;
        const [left, right] = await readBuffers([
            [ringLeft, Float32Array, rank * padded],
            [ringRight, Float32Array, padded * nFramesPadded],
        ]);
        const q0 = new Float32Array(rank * ringRank);
        for (let k = 0; k < rank; k++) {
            q0.set(left.subarray(k * padded, k * padded + ringRank), k * ringRank);
        }
        const q1 = new Float32Array(ringRank * nFrames);
        for (let r = 0; r < ringRank; r++) {
            q1.set(right.subarray(r * nFramesPadded, r * nFramesPadded + nFrames), r * nFrames);
        }
        ringTerm = [q0, q1];
    }
    const [a, c, b] = await Promise.all([signals.getA(), signals.getC(), signals.getB()]);
    return { a, c, b, ringTerm, nSignals: signals.nSignals };
}

/**
 * the signals of a copy of copySignals on the GPU, of the compression of buffers, as SignalBuffers, or for those of the
 * out-of-core demixer as OutOfCoreSignalBuffers
 */
function createSignals(copy, buffers) {
    if (copy.outOfCore !== undefined) {
        return OutOfCoreSignalBuffers.fromSignals(buffers, copy.outOfCore, FRAME_BATCH_SIZE);
    }
    const { nFrames, nFramesPadded } = buffers;
    const n = copy.nSignals;
    const traces = new Float32Array(n * nFramesPadded);
    for (let t = 0; t < nFrames; t++) {
        for (let s = 0; s < n; s++) {
            traces[s * nFramesPadded + t] = copy.c[t * n + s];
        }
    }
    const { pixels, signals, values } = copy.a;
    const created = SignalBuffers.fromBuffers(
        buffers,
        pixels,
        signals,
        n,
        createBuffer(values),
        createBuffer(traces),
        createBuffer(copy.b),
        { frameBatchSize: FRAME_BATCH_SIZE }
    );
    if (copy.ringTerm !== null) {
        created.setFactorizedRingTerm(copy.ringTerm);
    }
    return created;
}

/**
 * the signals of the filtered demixing shown again in its tab from their copy on the CPU (copySignals), for a new run
 * of the demixing: its AC and residual frames and the contours of the signals
 */
async function showFilteredSignals(copy) {
    signalTab = "filteredDemixing";
    await showSignals(createSignals(copy, demixingTabs.filteredDemixing.buffers));
}

/**
 * the rank, times and sums to compare with the Python Compressor, U V[:, 0] does not depend on the signs of
 * components
 */
function logChecksums(compression, seconds, timings) {
    const [nFrames, height, width] = compression.shape;
    const uv0 = new Float64Array(height * width);
    const { rows, cols, values } = compression.u;
    for (let entry = 0; entry < rows.length; entry++) {
        uv0[rows[entry]] += values[entry] * compression.v[cols[entry] * nFrames];
    }
    const sum = (array) => array.reduce((total, value) => total + value, 0);
    console.log({
        seconds,
        ...timings,
        rank: compression.rank,
        meanImageSum: sum(compression.meanImage),
        noiseStdImageSum: sum(compression.noiseStdImage),
        uv0SquaredNorm: sum(uv0.map((value) => value * value)),
    });
}

/**
 * the pixel [col, row] of a pointer event on an image of the tab of the compression, the movie that it read or the
 * compressed frames, once the compression has a result, or null
 */
function getRegionPixel(event) {
    if (activeTab !== "compression" || compression === null || movie === null) {
        return null;
    }
    const at = imageAt(event);
    return at === null ? null : getViewPixel(at);
}

/**
 * the pixels of the field of view whose centers are inside polygon, [x, y] points in pixels, by the even-odd rule: in
 * each row, the pixels between pairs of crossings of the polygon with the line through the centers of the row
 */
function getPolygonPixels(polygon) {
    const ys = polygon.map(([, y]) => y);
    const pixels = [];
    const first = Math.max(0, Math.floor(Math.min(...ys)));
    const last = Math.min(movie.height - 1, Math.ceil(Math.max(...ys)));
    for (let row = first; row <= last; row++) {
        const y = row + 0.5;
        const crossings = [];
        polygon.forEach(([x0, y0], i) => {
            const [x1, y1] = polygon[(i + 1) % polygon.length];
            if (y0 <= y !== y1 <= y) {
                crossings.push(x0 + ((y - y0) / (y1 - y0)) * (x1 - x0));
            }
        });
        crossings.sort((a, b) => a - b);
        for (let k = 0; k + 1 < crossings.length; k += 2) {
            // the columns whose centers col + 0.5 are in [crossings[k], crossings[k + 1])
            const stop = Math.min(movie.width, Math.ceil(crossings[k + 1] - 0.5));
            for (let col = Math.max(0, Math.ceil(crossings[k] - 0.5)); col < stop; col++) {
                pixels.push(row * movie.width + col);
            }
        }
    }
    return pixels;
}

/** the polygon of the drag with the lasso over the images, at its points on the page */
function drawLasso() {
    const box = imagesBox.getBoundingClientRect();
    const points = lasso.pagePoints.map(([x, y]) => `${x - box.left},${y - box.top}`);
    lassoPath.firstElementChild.setAttribute("points", points.join(" "));
    lassoPath.toggleAttribute("hidden", false);
}

/** whether the regions a and b have the same pixels */
function isSamePixels(a, b) {
    return a.length === b.length && a.every((pixel, i) => pixel === b[i]);
}

/**
 * The region: the pixels (indices in the field of view) in place of the region, or with add added to it, then shown
 * (showRegion), and its trace before the compression asked for (computeMovieTraces) if that is not the last one. Not
 * while a step runs, whose GPU memory the trace before the compression would share.
 */
function setRegion(pixels, add) {
    if (opening || running !== null) {
        showStatus("wait for the end of the running step, then choose the region");
        return;
    }
    const pixelSet = new Set(add && region !== null ? [...region, ...pixels] : pixels);
    if (pixelSet.size === 0) {
        return;
    }
    region = Uint32Array.from(pixelSet).sort();
    showRegion();
    if (movieTrace === null || !isSamePixels(movieTrace.pixels, region)) {
        requestedTrace = region;
        tracing ??= computeMovieTraces();
        updateSteps();
    }
}

/**
 * the region in its overlay, REGION_FILL on its pixels, and its plot: the trace of the movie before the compression,
 * once computed, and the trace of the compressed movie, both in the units of the movie; none without a region
 */
function showRegion() {
    regionOverlay.data.fill(0);
    for (const pixel of region ?? []) {
        regionOverlay.data.set(REGION_FILL, 4 * pixel);
    }
    regionOverlay.texture.needsUpdate = true;
    updateRegionPlots();
    render();
}

/** the plot of the region, see showRegion */
function updateRegionPlots() {
    if (region === null) {
        regionPlots.setSubplots([]);
        return;
    }
    // with V in its file, the trace after the compression once computeMovieTraces read it
    if (outOfCoreFrames !== null && (fileTrace === null || !isSamePixels(fileTrace.pixels, region))) {
        regionPlots.setSubplots([]);
        return;
    }
    const { buffer, getValue } = outOfCoreFrames === null ? regionTraces.getCompressedTrace(region) : fileTrace;
    const before = movieTrace !== null && isSamePixels(movieTrace.pixels, region) ? movieTrace.values : null;
    const series = [
        ...(before === null ? [] : [{ name: "before compression", color: REGION_COLORS[0], values: before }]),
        { name: "after compression", color: REGION_COLORS[1], offset: 0, getValue },
    ];
    const title = `${region.length} ${region.length === 1 ? "pixel" : "pixels"}`;
    regionPlots.setSubplots([{ key: "region", title, series }], {
        buffer,
        nFrames: movie.nFrames,
        subplotHeight: REGION_PLOT_HEIGHT,
    });
    regionPlots.setFrame(t);
}

/**
 * the traces of the movie before the compression over the regions that setRegion asks for, until no other one is
 * asked for: each one the new movieTrace, in the plot if its region is still the region. The progress bar above the
 * plot shows the frames read, in the tab of the compression. The runs of the steps wait for the end (isBusy).
 */
async function computeMovieTraces() {
    // the frames read of the traces, in the progress bar above their plot, which moves without a value before them
    const showProgress = (nDone, nFrames) => {
        [regionProgress.max, regionProgress.value] = [nFrames, nDone];
    };
    regionProgress.removeAttribute("value");
    regionProgress.hidden = activeTab !== "compression";
    try {
        while (requestedTrace !== null) {
            const pixels = requestedTrace;
            requestedTrace = null;
            if (movieTrace === null || !isSamePixels(movieTrace.pixels, pixels)) {
                const values = await regionTraces.getMovieTrace(movie, motionCorrection, pixels, showProgress);
                movieTrace = { pixels, values };
            }
            // with V in the file of an out-of-core compression, the trace after the compression from the file too
            if (outOfCoreFrames !== null && (fileTrace === null || !isSamePixels(fileTrace.pixels, pixels))) {
                regionProgress.removeAttribute("value");
                const trace = await regionTraces.getFileCompressedTrace(pixels, showProgress);
                fileTrace = { pixels, ...trace };
            }
            if (region !== null && isSamePixels(region, pixels)) {
                updateRegionPlots();
                showStatus(`the traces of a region of ${pixels.length} pixels`);
            }
        }
    } catch (error) {
        console.error(error);
        showStatus(`error: ${error.message}`);
        errorDialog.show("Could not compute the traces of the region", error);
    } finally {
        tracing = null;
        regionProgress.hidden = true;
        updateSteps();
    }
}

/** the CSS color of a chosen signal, its color of GLASBEY_LIGHT */
function getSignalColor({ color }) {
    return GLASBEY_LIGHT[color % GLASBEY_LIGHT.length];
}

/**
 * the contours of the signals in the overlay of the images of their demixing tab, once they are computed: white with
 * alpha CONTOUR_ALPHA, those of the chosen signals in their colors, and the footprint of the chosen signal under the
 * pointer filled with its color
 */
function drawContours() {
    const overlay = demixingTabs[signalTab]?.contours ?? null;
    if (overlay === null || rois === null) {
        return;
    }
    const data = overlay.data;
    data.fill(0);
    for (const pixels of rois.contours) {
        for (const pixel of pixels) {
            data.set([255, 255, 255, CONTOUR_ALPHA], 4 * pixel);
        }
    }
    const { aPtr, aPixels } = rois.signals.structures;
    for (const chosen of chosenSignals) {
        const rgb = [1, 3, 5].map((i) => parseInt(getSignalColor(chosen).slice(i, i + 2), 16));
        if (chosen.signal === hoveredSignal) {
            for (let entry = aPtr[chosen.signal]; entry < aPtr[chosen.signal + 1]; entry++) {
                if (rois.values[entry] > 0) {
                    data.set([...rgb, FOOTPRINT_ALPHA], 4 * aPixels[entry]);
                }
            }
        }
        for (const pixel of rois.contours[chosen.signal]) {
            data.set([...rgb, 255], 4 * pixel);
        }
    }
    overlay.texture.needsUpdate = true;
}

/**
 * masknmf's contours and centers of the signals shown, computed by rois_worker.js while the demixing runs, then drawn.
 * The result of a call is dropped when updateRois was called again in the meantime.
 */
async function updateRois() {
    const request = ++roisRequests;
    const shown = signals;
    const a = await shown.getA();
    const { contours, centers } = await new Promise((resolve, reject) => {
        roisReplies.push({ resolve, reject });
        roisWorker.postMessage({ ...a, nSignals: shown.nSignals, fovShape: [movie.height, movie.width] });
    });
    if (request === roisRequests) {
        rois = { signals: shown, contours, centers, values: a.values };
        drawContours();
        render();
    }
}

/**
 * a double click on signal, or on no signal for null: the only chosen signal in place of the chosen ones, or none;
 * with add, for Shift, one more chosen signal, or one less if it is chosen. A new chosen signal takes the first color
 * of GLASBEY_LIGHT that no other chosen signal has.
 */
function chooseSignal(signal, add) {
    const isChosen = chosenSignals.some((chosen) => chosen.signal === signal);
    if (!add) {
        chosenSignals = [];
    } else if (isChosen) {
        chosenSignals = chosenSignals.filter((chosen) => chosen.signal !== signal);
    }
    if (signal !== null && !(add && isChosen)) {
        const colors = new Set(chosenSignals.map(({ color }) => color));
        let color = 0;
        while (colors.has(color)) {
            color++;
        }
        chosenSignals = [...chosenSignals, { signal, color }];
    }
    hoveredSignal = null;
    updateSignalPlots();
    drawContours();
    render();
    // the signal is under the pointer
    hoverSignal(signal);
}

/**
 * The subplots of the signal plots: one for each chosen signal, or with the overlay switch one for all, with the key
 * "overlay" and a legend of the signals. Their lines read signalLines on the GPU: the trace of each signal in the units
 * of the compressed movie of its demixing (writeSignalLines), and with the compressed switch under it the mean of that
 * compressed movie over the support of its footprint, masknmf's compression_array_roi_averages, in its color mixed
 * halfway to white. After the deconvolution of the signals, the fit b + c of each over its trace in FIT_COLOR, and its
 * spikes s in its color mixed halfway to white, in the same units.
 */
function updateSignalPlots() {
    const old = signalLines;
    signalLines = null;
    if (signals === null || chosenSignals.length === 0) {
        signalPlots.setSubplots([]);
        old?.destroy();
        return;
    }
    const n = chosenSignals.length;
    const nFramesPadded = roundUp(movie.nFrames, 4);
    const compressed = compressedSwitch.checked;
    const fitRow = getFitRow();
    const nRows = (compressed ? 2 : 1) * n + (fitRow === null ? 0 : 2 * n);
    signalLines = createEmptyBuffer(4 * nRows * nFramesPadded);
    writeSignalLines();
    if (compressed) {
        const supports = chosenSignals.map(({ signal }) => getSupport(signal));
        const { traces, result } = demixingTabs[signalTab];
        if (result instanceof OutOfCoreCompression) {
            // from the file of V, into these lines if they are still those of the plots
            const lines = signalLines;
            traces.getFileCompressedMeans(supports).then((means) => {
                if (lines === signalLines) {
                    writeBuffer(lines, means, 4 * n * nFramesPadded);
                    signalPlots.refresh();
                }
            }, showSignalsError);
        } else {
            traces.writeCompressedMeans(supports, signalLines, n);
        }
    }
    // the series of each chosen signal: its mean of the compressed movie under its trace, its fit and its spikes, all
    // with its key
    const signalSeries = chosenSignals.map((chosen, i) => {
        const [key, color] = [String(chosen.signal), getSignalColor(chosen)];
        const series = [{ key, name: `signal ${chosen.signal}`, color, offset: i * nFramesPadded }];
        if (compressed) {
            const offset = (n + i) * nFramesPadded;
            series.unshift({ key, name: "compressed", color: getLightColor(color), offset, underlay: true });
        }
        if (fitRow !== null) {
            series.push({ key, name: "fit", color: FIT_COLOR, offset: (fitRow + i) * nFramesPadded });
            const offset = (fitRow + n + i) * nFramesPadded;
            series.push({ key, name: "spikes", color: getLightColor(color), offset });
        }
        return series;
    });
    const overlay = overlaySwitch.checked;
    const subplots = overlay
        ? [{ key: "overlay", title: "", series: signalSeries.flat(), legend: true }]
        : signalSeries.map((series, i) => ({ key: String(chosenSignals[i].signal), title: "", series }));
    signalPlots.setSubplots(subplots, {
        buffer: signalLines,
        nFrames: movie.nFrames,
        subplotHeight: overlay ? MAX_SUBPLOTS * SUBPLOT_HEIGHT : SUBPLOT_HEIGHT,
    });
    old?.destroy();
    signalPlots.setHighlighted(hoveredSignal === null ? null : String(hoveredSignal));
    signalPlots.setFrame(t);
}

/**
 * the traces of the chosen signals into the first rows of signalLines, each times the mean of the values of its
 * footprint on its support, as masknmf's viewer scales them, so that they have the units of the compressed movie;
 * after the deconvolution of the signals, from getFitRow on their fits b + c, then their spikes s, with these scales
 */
function writeSignalLines() {
    if (signalLines === null) {
        return;
    }
    const indices = chosenSignals.map(({ signal }) => signal);
    const scales = indices.map(getFootprintMean);
    const { traces } = demixingTabs[signalTab];
    if (signals instanceof OutOfCoreSignalBuffers) {
        // the traces of the chosen signals of the out-of-core demixing, from the memory of the page
        const [buffer, rows] = signals.getTraceBuffer(indices);
        traces.writeScaledTraces(buffer, rows, scales, signalLines);
    } else {
        traces.writeScaledTraces(signals.buffers.temporalDemixed, indices, scales, signalLines);
    }
    const fitRow = getFitRow();
    if (fitRow !== null) {
        const { deconvolver } = deconvolution;
        const baselines = indices.map((signal, i) => scales[i] * deconvolver.parameters.b[signal]);
        traces.writeScaledTraces(deconvolver.calcium, indices, scales, signalLines, fitRow, baselines);
        traces.writeScaledTraces(deconvolver.spikes, indices, scales, signalLines, fitRow + indices.length);
    }
}

/**
 * the row of signalLines of the fit of the first chosen signal, after their traces and with the compressed switch
 * their means; null without a deconvolution of the signals shown
 */
function getFitRow() {
    if (deconvolution?.signals !== signals) {
        return null;
    }
    return (compressedSwitch.checked ? 2 : 1) * chosenSignals.length;
}

/** the entries of the footprint of signal with a value other than 0, its support, in the values of rois */
function getSupportEntries(signal) {
    const { aPtr } = rois.signals.structures;
    const entries = [];
    for (let entry = aPtr[signal]; entry < aPtr[signal + 1]; entry++) {
        if (rois.values[entry] !== 0) {
            entries.push(entry);
        }
    }
    return entries;
}

/** the pixels of the support of the footprint of signal, see getSupportEntries */
function getSupport(signal) {
    const { aPixels } = rois.signals.structures;
    return Uint32Array.from(getSupportEntries(signal), (entry) => aPixels[entry]);
}

/** the mean of the values of the footprint of signal on its support, see getSupportEntries */
function getFootprintMean(signal) {
    const entries = getSupportEntries(signal);
    return entries.length === 0 ? 0 : entries.reduce((sum, entry) => sum + rois.values[entry], 0) / entries.length;
}

/** the CSS color #rrggbb mixed halfway to white */
function getLightColor(color) {
    const channels = [1, 3, 5].map((i) => Math.round((parseInt(color.slice(i, i + 2), 16) + 255) / 2));
    return `#${channels.map((value) => value.toString(16).padStart(2, "0")).join("")}`;
}

/**
 * the signal under the pointer, on the images, or on its subplot or its name in the signal plots, or null: a chosen
 * signal has its footprint filled and its subplot highlighted, or with the overlay switch the other traces dimmed
 */
function hoverSignal(signal) {
    const hovered = chosenSignals.some((chosen) => chosen.signal === signal) ? signal : null;
    if (hovered !== hoveredSignal) {
        hoveredSignal = hovered;
        signalPlots.setHighlighted(hovered === null ? null : String(hovered));
        drawContours();
        render();
    }
}

/**
 * new signals in the frames of the tab of their demixing, and none chosen: the chosen signals were indices of the
 * signals before. Their contours stay until those of the new ones are computed: returns that update (updateRois)
 */
function showSignals(newSignals) {
    signals = newSignals;
    demixingTabs[signalTab].frames.setSignals(signals);
    chosenSignals = [];
    hoveredSignal = null;
    updateSignalPlots();
    drawContours();
    render();
    return updateRois();
}

/** an error of the contours of showSignals, which does not stop the step that called it, in the error dialog */
function showSignalsError(error) {
    console.error(error);
    errorDialog.show("Could not compute the contours of the signals", error);
}

/** the local correlation image of the superpixel initialization, its superpixels and pure superpixels */
function showSuperpixels() {
    const [image] = superpixels;
    const [height, width] = [movie.height, movie.width];
    localCorrelationTexture = createTexture({
        size: [width, height],
        format: "r32float",
        usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    const destination = { texture: localCorrelationTexture };
    device.queue.writeTexture(destination, image, { bytesPerRow: 4 * width }, [width, height]);
    let [vmin, vmax] = [Infinity, -Infinity];
    for (const value of image) {
        [vmin, vmax] = [Math.min(vmin, value), Math.max(vmax, value)];
    }
    addImage("initialized", createImage(localCorrelationTexture, height, width, "gray"), [vmin, vmax]);

    superpixelOverlay = createOverlay(height, width);
    addOverlayMesh(superpixelOverlay, "initialized");
    drawSuperpixels();
}

/**
 * the superpixels of the last initialization in their overlay: squares of 2 r + 1 pixels, r the value of the radius
 * slider, red, and the pure superpixels green over them, with the alpha of the alpha slider
 */
function drawSuperpixels() {
    const radius = Number(superpixelRadius.value);
    const alpha = Number(superpixelAlpha.value);
    superpixelRadiusValue.textContent = `${radius} px`;
    superpixelAlphaValue.textContent = alpha.toFixed(2);
    if (superpixelOverlay === null || superpixels === null) {
        return;
    }
    const [, peaks, purePeaks] = superpixels;
    const [height, width] = [movie.height, movie.width];
    const { data } = superpixelOverlay;
    data.fill(0);
    const byte = Math.round(255 * alpha);
    for (const [pixels, color] of [
        [peaks, [255, 0, 0, byte]],
        [purePeaks, [0, 255, 0, byte]],
    ]) {
        for (const pixel of pixels) {
            const [row, col] = [Math.floor(pixel / width), pixel % width];
            for (let y = Math.max(0, row - radius); y <= Math.min(height - 1, row + radius); y++) {
                for (let x = Math.max(0, col - radius); x <= Math.min(width - 1, col + radius); x++) {
                    data.set(color, 4 * (y * width + x));
                }
            }
        }
    }
    superpixelOverlay.texture.needsUpdate = true;
    render();
}

/**
 * the demixing detrender of the pipeline (DETRENDERS) at the frame rate of the compression, of the frames of the
 * windows of the local correlation images of the demixer
 */
function getDemixingDetrender() {
    const [frameRate, settings] = [runs.compression.values.frameRate, DETRENDERS[pipeline].demixing];
    const nFrames = demixer.windowFrames;
    if (demixer instanceof OutOfCoreDemixer) {
        // with the kernels of OutOfCoreSplineDetrender out of core
        return new OutOfCoreSplineDetrender(nFrames, getSplineParameters(nFrames, frameRate, settings));
    }
    return getSplineDetrender(nFrames, frameRate, settings);
}

/**
 * the superpixel initialization of the pipeline with values, the values of its card, with the progress in card, then
 * shown (computeInitialization)
 */
async function initialize(values, card) {
    const seconds = await computeInitialization(values, card);
    const [, peaks, purePeaks] = superpixels;
    return {
        status: `initialized, ${signals.nSignals} signals`,
        detail: `${seconds.toFixed(1)} s`,
        message: `${purePeaks.length} pure superpixels of ${peaks.length}`,
    };
}

/**
 * masknmf's superpixel initialization with values, the values of the card of the initialization, and the demixing
 * detrender, with its progress in card: the demixer of the compression of the demixing after it (INITIALIZED_TAB) at
 * the first one, then the signals, whose contours are computed after it, and the local correlation image with its
 * superpixels. Returns its seconds
 */
async function computeInitialization(values, card) {
    showStepProgress(card, "initializing...");
    const start = performance.now();
    signalTab = INITIALIZED_TAB[pipeline];
    demixer ??= await createDemixer(signalTab, values.windowFrames);
    const detrender = getDemixingDetrender();
    let initialSignals;
    try {
        initialSignals = await demixer.initializeSignals({
            ...values,
            detrender,
            onProgress: (what, done = null, total = 1) =>
                showStepProgress(card, `initializing: ${what}...`, done, total),
        });
    } finally {
        detrender.destroy();
    }
    superpixels = demixer.getSuperpixels();
    const seconds = (performance.now() - start) / 1000;
    // an error of the contours does not stop the step after them
    showSignals(getInitializedSignals(initialSignals)).catch(showSignalsError);
    showSuperpixels();
    render();
    return seconds;
}

/**
 * the demixer of the compression of the demixing tab step: a Demixer of the compression in the GPU memory, or an
 * OutOfCoreDemixer of an out-of-core compression whose V stays in its file, with windows of windowFrames frames for its
 * local correlation images, null for those of getWindowFrames
 */
async function createDemixer(step, windowFrames) {
    const { buffers, result } = demixingTabs[step];
    if (result instanceof OutOfCoreCompression) {
        return new OutOfCoreDemixer(result, { frameBatchSize: FRAME_BATCH_SIZE, windowFrames });
    }
    return Demixer.create(buffers, result, { frameBatchSize: FRAME_BATCH_SIZE, windowFrames });
}

/**
 * the frames of the windows of the local correlation images of the demixer of step, as the card of the initialization
 * gives them, null for those of getWindowFrames: the values of the last run of the initialization for a step after it,
 * which uses the demixer of that run or its windows
 */
function getStepWindowFrames(step) {
    const afterInitialization = stepOrder.indexOf(step) > stepOrder.indexOf("initialization");
    const values = afterInitialization && runs.initialization !== null ? runs.initialization.values : null;
    return (values ?? cards.initialization.values).windowFrames;
}

/**
 * the signals of an initialization of the demixer for the page: the SignalBuffers of a Demixer, or for the signals of
 * an OutOfCoreDemixer, which hold their traces in the memory of the page, their OutOfCoreSignalBuffers
 */
function getInitializedSignals(initialized) {
    if (initialized instanceof SignalBuffers) {
        return initialized;
    }
    return OutOfCoreSignalBuffers.fromSignals(demixingTabs[signalTab].buffers, initialized, FRAME_BATCH_SIZE);
}

/** the current signals of the demixer for the page, see getInitializedSignals */
function getDemixerSignals() {
    return demixer instanceof OutOfCoreDemixer ? demixer.getSignalBuffers() : demixer.signals;
}

/** whether the signals of the page x and y are the same signals, their traces maybe changed */
function isSameSignals(x, y) {
    return (x?.signalBuffers ?? x) === (y?.signalBuffers ?? y);
}

/**
 * a pass of the demixer from the signals shown, with values, the values of masknmf's NMFConfig and the sign, and the
 * demixing detrender, with the progress in card after prefix: new signals shown when they changed, after the last
 * iteration the despeckled signals or the contours again. Returns the seconds of the iterations and of the outputs
 */
async function runPass(values, card, prefix = "") {
    const detrender = getDemixingDetrender();
    const { frames } = demixingTabs[signalTab];
    let seconds = 0;
    // the iterations of the pass, closed if an abort or an error stops the loop
    let iterations = null;
    try {
        card.showProgress(0, values.maxiter);
        // the signals of an initialization of an OutOfCoreDemixer, which its demix starts from
        iterations = demixer.demix(signals.source ?? signals, { ...values, detrender });
        for (;;) {
            const start = performance.now();
            const { value: iteration, done } = await iterations.next();
            seconds += (performance.now() - start) / 1000;
            if (done) {
                break;
            }
            const current = getDemixerSignals();
            if (isSameSignals(current, signals)) {
                // the traces changed in their buffer, or out of core in the memory of the page
                signals = current;
                await frames.setSignals(signals);
                writeSignalLines();
                signalPlots.refresh();
            } else {
                showSignals(current).catch(showSignalsError);
            }
            render();
            const { nSignals } = signals;
            const text = `iteration ${iteration}, ${nSignals} signals, background rank ${demixer.backgroundRank}`;
            showStepProgress(card, `${prefix}${text}`, iteration + 1, values.maxiter);
            if (iteration + 1 === values.maxiter) {
                const end = values.maxSpeckleSize === null ? "the outputs" : "despeckle and the outputs";
                showStepProgress(card, `${prefix}${end} of the pass...`, iteration + 1, values.maxiter);
            }
        }
    } finally {
        await iterations?.return();
        detrender.destroy();
    }
    // the despeckled signals and the outputs of the pass, after its last iteration, with their contours
    const current = getDemixerSignals();
    if (isSameSignals(current, signals)) {
        signals = current;
        await frames.setSignals(signals);
        await updateRois();
        // the scales of the traces from the new values of the footprints
        writeSignalLines();
        signalPlots.refresh();
    } else {
        await showSignals(current);
    }
    render();
    return seconds;
}

/**
 * a new superpixel initialization of the demixer on the residual of the signals of its last pass, with values, the
 * values of masknmf's SuperpixelInitConfig, and the demixing detrender, with its progress in card after prefix: its
 * signals shown, or null without signals, as masknmf's run_multipass ends its passes then. Returns [signals, seconds]
 */
async function initializePass(values, card, prefix) {
    showStepProgress(card, `${prefix}initializing...`);
    const start = performance.now();
    const detrender = getDemixingDetrender();
    let initialized = null;
    try {
        initialized = await demixer.initializeSignals({
            ...values,
            detrender,
            onProgress: (what, done = null, total = 1) =>
                showStepProgress(card, `${prefix}initializing: ${what}...`, done, total),
        });
    } catch (error) {
        if (!(error instanceof NoSignalsDetectedError)) {
            throw error;
        }
        console.warn(error);
    } finally {
        detrender.destroy();
    }
    if (initialized !== null) {
        // an error of the contours does not stop the step after them
        showSignals(getInitializedSignals(initialized)).catch(showSignalsError);
    }
    return [initialized, (performance.now() - start) / 1000];
}

/**
 * the pass of run_pipeline_2p.py from the signals of the initialization, with values, the values of its card, and the
 * sign of the initialization, see runPass
 */
async function demix(values, card) {
    let seconds = await runPass({ ...values, sign: runs.initialization.values.sign }, card);
    seconds += await computeDemixingMaxImages("demixing", card);
    return {
        status: `demixed, ${signals.nSignals} signals`,
        detail: `${seconds.toFixed(1)} s`,
        message: `${signals.nSignals} signals`,
    };
}

/**
 * The passes of masknmf's filtered_demixing_config on the highpassed compression, with values, the values of its card,
 * and the sign of the initialization: the first from the signals of the initialization, each other one from a new
 * initialization on the residual of the pass before it with the values of the initialization, until one finds no
 * signals, with the progress in card. Then the signals on the CPU for the demixing (filteredSignals).
 */
async function demixFiltered(values, card) {
    const initialization = runs.initialization.values;
    const { passes, ...nmfValues } = values;
    let seconds = 0;
    let done = 0;
    for (; done < passes; done++) {
        const prefix = `pass ${done + 1} of ${passes}: `;
        if (done > 0) {
            const [initialized, initializationSeconds] = await initializePass(initialization, card, prefix);
            seconds += initializationSeconds;
            if (initialized === null) {
                break;
            }
        }
        seconds += await runPass({ ...nmfValues, sign: initialization.sign }, card, prefix);
    }
    seconds += await computeDemixingMaxImages("filteredDemixing", card);
    filteredSignals = await copySignals(signals, demixingTabs.filteredDemixing.buffers);
    return {
        status: `filtered demixing, ${signals.nSignals} signals`,
        detail: `${seconds.toFixed(1)} s`,
        message: `${signals.nSignals} signals after ${done} ${done === 1 ? "pass" : "passes"}`,
    };
}

/**
 * the arguments of initializeSignalsCustom of the demixer for the signals of the filtered demixing, from their copy on
 * the CPU of either demixer (copySignals) of nFrames frames: their footprints without the zeros that masknmf's export
 * drops, and their traces. For an OutOfCoreDemixer [signals] with the trace of each signal as a row, else [footprints,
 * traces [nFrames, n_signals]], the footprints sorted by (signal, pixel) as SignalBuffers.getA gives them.
 */
function getCustomSignals(copy, nFrames) {
    const source = copy.outOfCore;
    const n = copy.nSignals;
    const { pixels, signals: owners, values } =
        source === undefined ? copy.a : { pixels: source.aPixels, signals: source.aSignals, values: source.aValues };
    const kept = [];
    values.forEach((value, e) => {
        if (value !== 0) {
            kept.push(e);
        }
    });
    if (demixer instanceof OutOfCoreDemixer) {
        // the trace of each signal from the traces [nFrames, n] of a copy of SignalBuffers
        const getRow = (s) => Float32Array.from({ length: nFrames }, (_, t) => copy.c[t * n + s]);
        const rows = source?.c ?? Array.from({ length: n }, (_, s) => getRow(s));
        return [
            {
                aPixels: Uint32Array.from(kept, (e) => pixels[e]),
                aSignals: Uint32Array.from(kept, (e) => owners[e]),
                aValues: Float32Array.from(kept, (e) => values[e]),
                nSignals: n,
                c: rows,
            },
        ];
    }
    let c = copy.c;
    if (source !== undefined) {
        kept.sort((x, y) => owners[x] - owners[y] || pixels[x] - pixels[y]);
        c = new Float32Array(nFrames * n);
        source.c.forEach((row, s) => row.forEach((value, t) => (c[t * n + s] = value)));
    }
    const footprints = {
        pixels: Uint32Array.from(kept, (e) => pixels[e]),
        signals: Uint32Array.from(kept, (e) => owners[e]),
        values: Float32Array.from(kept, (e) => values[e]),
    };
    return [footprints, c];
}

/**
 * The passes of masknmf's unfiltered_demixing_config on the compression, with values, the values of its card, and the
 * sign of the initialization, with the progress in card: the first from the signals of the filtered demixing by
 * masknmf's custom initialization (getCustomSignals); with the final pass on, the final pass from a new initialization
 * on the residual of the first, with the values of the initialization and the final mad correlation threshold, patch
 * size and carry background, if it finds signals. The contours of the filtered demixing stay in its tab, without the
 * chosen signals.
 */
async function demixUnfiltered(values, card) {
    const initialization = runs.initialization.values;
    // the values of the final pass, and those of masknmf's NMFConfig
    const { finalMadCorrelationThreshold, finalSupportThreshold, finalPatchSize, carryBackground, ...nmfValues } =
        values;
    const nPasses = finalMadCorrelationThreshold === null ? 1 : 2;
    chosenSignals = [];
    hoveredSignal = null;
    updateSignalPlots();
    drawContours();
    // a reply of rois_worker.js for the signals of the filtered demixing is dropped
    roisRequests++;
    rois = null;
    signalTab = "demixing";

    const start = performance.now();
    showStepProgress(card, `pass 1 of ${nPasses}: the signals of the filtered demixing...`);
    // the out-of-core demixer of the filtered demixing frees its chunks of V on the GPU first
    if (demixer instanceof OutOfCoreDemixer) {
        demixer.destroy();
    }
    demixer = await createDemixer("demixing", getStepWindowFrames("demixing"));
    const customSignals = getCustomSignals(filteredSignals, compression.shape[0]);
    const initialized = await demixer.initializeSignalsCustom(...customSignals, { cNonneg: true });
    // an error of the contours does not stop the step after them
    showSignals(getInitializedSignals(initialized)).catch(showSignalsError);
    let seconds = (performance.now() - start) / 1000;
    const passValues = { ...nmfValues, sign: initialization.sign };
    seconds += await runPass(passValues, card, `pass 1 of ${nPasses}: `);
    let passes = 1;
    if (nPasses === 2) {
        const prefix = "pass 2 of 2: ";
        const finalInitialization = {
            ...initialization,
            madCorrelationThreshold: finalMadCorrelationThreshold,
            patchSize: finalPatchSize,
            carryBackground,
        };
        const [finalSignals, initializationSeconds] = await initializePass(finalInitialization, card, prefix);
        seconds += initializationSeconds;
        if (finalSignals !== null) {
            seconds += await runPass({ ...passValues, supportThreshold: finalSupportThreshold }, card, prefix);
            passes = 2;
        }
    }
    seconds += await computeDemixingMaxImages("demixing", card);
    return {
        status: `demixed, ${signals.nSignals} signals`,
        detail: `${seconds.toFixed(1)} s`,
        message: `${signals.nSignals} signals after ${passes} ${passes === 1 ? "pass" : "passes"}`,
    };
}

/**
 * oasis's deconvolve of the traces of the signals of the demixing (Deconvolver), with values, the values of its card:
 * the AR process of its model, with the decay time, and the rise time for AR(2), at the frame rate of the compression,
 * or with the coefficients of each trace estimated without the decay time, with the progress in card. Then the fit and
 * the spikes of the chosen signals in the signal plots, and for estimated coefficients the median of the decay times
 * of the traces in the card, and of their rise times for AR(2) (oasis's ar1_to_tau and ar2_to_tau).
 */
async function deconvolve(values, card) {
    const start = performance.now();
    const { frameRate } = runs.compression.values;
    const order = values.model === "AR(2)" ? 2 : 1;
    const deconvolver = new Deconvolver(signals.nSignals, movie.nFrames, roundUp(movie.nFrames, 4));
    // the traces of the out-of-core demixing go to the GPU from the memory of the page
    const traces =
        signals instanceof OutOfCoreSignalBuffers ? signals.getTracesBuffer() : signals.buffers.temporalDemixed;
    try {
        await deconvolver.deconvolve(traces, {
            order,
            decayTime: values.decayTime,
            riseTime: order === 2 && values.decayTime !== null ? values.riseTime : null,
            frameRate,
            onProgress: (done, total) => showStepProgress(card, `deconvolving ${total} signals`, done, total),
        });
    } catch (error) {
        deconvolver.destroy();
        throw error;
    }
    deconvolution = { deconvolver, signals };
    updateSignalPlots();
    const seconds = (performance.now() - start) / 1000;
    const result = {
        status: `deconvolved, ${signals.nSignals} signals`,
        detail: `${seconds.toFixed(1)} s`,
        message: `${signals.nSignals} signals`,
    };
    if (values.decayTime === null) {
        const { g } = deconvolver.parameters;
        const tau = (root) => -1 / (Math.log(root) * frameRate);
        if (order === 1) {
            const decayTimes = Float64Array.from(g, tau);
            result.message = `median decay time ${quantile(decayTimes, 0.5).toFixed(2)} s`;
        } else {
            // equal roots can give g0^2 + 4 g1 slightly below 0 in float32
            const roots = Array.from({ length: signals.nSignals }, (_, i) => {
                const half = Math.sqrt(Math.max(0, g[2 * i] ** 2 + 4 * g[2 * i + 1])) / 2;
                return [g[2 * i] / 2 + half, g[2 * i] / 2 - half];
            });
            const decay = quantile(Float64Array.from(roots, ([d]) => tau(d)), 0.5).toFixed(2);
            const rise = quantile(Float64Array.from(roots, ([, r]) => tau(r)), 0.5).toFixed(2);
            result.message = `median decay time ${decay} s, rise time ${rise} s`;
        }
    }
    return result;
}

/**
 * the position of a pointer event in image i of the row, { fx, fy }, in fractions of its width and height from its top
 * left corner, also outside the image
 */
function getImagePosition(event, i) {
    const box = canvas.getBoundingClientRect();
    const worldX = camera.left + ((event.clientX - box.left) / box.width) * (camera.right - camera.left);
    const worldY = camera.top - ((event.clientY - box.top) / box.height) * (camera.top - camera.bottom);
    return {
        fx: (worldX - (i - imageNames.length / 2) * (movie.width + colorbarSpan)) / movie.width,
        fy: 0.5 - worldY / movie.height,
    };
}

/**
 * the image under a pointer event: its name, its index in the row and the position of the pointer in it
 * (getImagePosition). Null between and beside the images
 */
function imageAt(event) {
    for (let i = 0; i < imageNames.length; i++) {
        const { fx, fy } = getImagePosition(event, i);
        if (fx >= 0 && fx < 1) {
            return { name: imageNames[i], index: i, fx, fy };
        }
    }
    return null;
}

/** the point [x, y] of the field of view in pixels at a position { fx, fy } in an image (getImagePosition) */
function getViewPoint({ fx, fy }) {
    const { x, y, z, w } = view.value;
    return [x + fx * z, y + fy * w];
}

/** the pixel [col, row] of the field of view at a position { fx, fy } in an image (getImagePosition) */
function getViewPixel(position) {
    return getViewPoint(position).map(Math.floor);
}

/**
 * the pixel [col, row] of a pointer event on the PMD, AC or residual image in the tab of the demixing of the signals
 * shown, once their contours are computed, or null
 */
function getSignalPixel(event) {
    if (activeTab !== signalTab || movie === null || rois === null || rois.signals !== signals) {
        return null;
    }
    const at = imageAt(event);
    return at !== null && DEMIXING_IMAGES[signalTab].includes(at.name) ? getViewPixel(at) : null;
}

/** masknmf's picking: the signal whose footprint holds the pixel [col, row], the nearest center of those, or null */
function getSignalAt(pixel) {
    return componentAtPixel(rois.signals.structures, rois.values, rois.centers, [movie.height, movie.width], pixel);
}

/** a double click on a signal chooses it (chooseSignal), with Shift one more; outside the signals none */
function pickSignal(event) {
    const pixel = getSignalPixel(event);
    if (pixel !== null) {
        chooseSignal(getSignalAt(pixel), event.shiftKey);
    }
}

/** zooms all images around the pixel under the pointer, from the whole field of view up to MAX_ZOOM */
function zoomImages(event) {
    const at = movie === null ? null : imageAt(event);
    if (at === null) {
        return;
    }
    event.preventDefault();
    const v = view.value;
    // the distance of the wheel in pixels, a zoom of 2 per 300 of them
    const distance = event.deltaY * [1, 16, 800][event.deltaMode];
    const width = Math.min(Math.max(v.z * 2 ** (distance / 300), movie.width / MAX_ZOOM), movie.width);
    const height = (width * movie.height) / movie.width;
    // the pixel under the pointer stays under it
    const [x, y] = [v.x + at.fx * (v.z - width), v.y + at.fy * (v.w - height)];
    v.set(
        Math.min(Math.max(x, 0), movie.width - width),
        Math.min(Math.max(y, 0), movie.height - height),
        width,
        height
    );
    render();
}

/**
 * starts a drag with the first button on an image: a drag that pans all images, or with the lasso switch on an image
 * of the compression a polygon around the pixels of a region (see endPress)
 */
function startPan(event) {
    const at = movie === null || event.button !== 0 ? null : imageAt(event);
    if (at === null) {
        return;
    }
    canvas.setPointerCapture(event.pointerId);
    panStart = { clientX: event.clientX, clientY: event.clientY, x: view.value.x, y: view.value.y, distance: 0 };
    if (lassoSwitch.checked && getRegionPixel(event) !== null) {
        lasso = { image: at.index, points: [getViewPoint(at)], pagePoints: [[event.clientX, event.clientY]] };
    }
}

/**
 * the drag: with the lasso one more point of its polygon, else all images panned with it, up to the edges of the
 * field of view
 */
function pan(event) {
    if (panStart === null || !canvas.hasPointerCapture(event.pointerId)) {
        return;
    }
    // the farthest point of the drag from the press, see endPress
    const distance = Math.hypot(event.clientX - panStart.clientX, event.clientY - panStart.clientY);
    panStart.distance = Math.max(panStart.distance, distance);
    if (lasso !== null) {
        lasso.points.push(getViewPoint(getImagePosition(event, lasso.image)));
        lasso.pagePoints.push([event.clientX, event.clientY]);
        drawLasso();
        return;
    }
    const v = view.value;
    // the pixels of the field of view per CSS pixel: the canvas is as high as an image
    const scale = v.w / canvas.getBoundingClientRect().height;
    const x = panStart.x - (event.clientX - panStart.clientX) * scale;
    const y = panStart.y - (event.clientY - panStart.clientY) * scale;
    v.x = Math.min(Math.max(x, 0), movie.width - v.z);
    v.y = Math.min(Math.max(y, 0), movie.height - v.w);
    render();
}

/**
 * The end of a press on the images. A click, whose pointer stays at most CLICK_DISTANCE CSS pixels from the press: on
 * the raw or the motion corrected movie of the motion correction it chooses a patch (choosePatch), with Shift for
 * another subplot; on an image of the compression it sets the region to its pixel, with Shift adds the pixel
 * (setRegion). The end of a drag with the lasso sets the region to the pixels inside its polygon, with Shift adds them.
 */
function endPress(event) {
    const [press, drawn] = [panStart, lasso];
    panStart = lasso = null;
    lassoPath.toggleAttribute("hidden", true);
    if (press === null) {
        return;
    }
    const distance = Math.hypot(event.clientX - press.clientX, event.clientY - press.clientY);
    if (Math.max(press.distance, distance) > CLICK_DISTANCE) {
        if (drawn !== null) {
            setRegion(getPolygonPixels(drawn.points), event.shiftKey);
        }
        return;
    }
    const patchPixel = getPatchPixel(event);
    if (patchPixel !== null) {
        choosePatch(...patchPixel, event.shiftKey);
    }
    const regionPixel = getRegionPixel(event);
    if (regionPixel !== null) {
        setRegion([regionPixel[1] * movie.width + regionPixel[0]], event.shiftKey);
    }
}

/** the pointer over the images without a drag: the chosen patch or signal under it highlighted */
function hoverImages(event) {
    if (!canvas.hasPointerCapture(event.pointerId)) {
        const patchPixel = getPatchPixel(event);
        hoverPatch(patchPixel === null ? null : getNearestPatch(...patchPixel));
        const signalPixel = getSignalPixel(event);
        hoverSignal(signalPixel === null ? null : getSignalAt(signalPixel));
    }
}

createSteps();
// the files of V of pages that are gone, after a reload, a close or a crash
removeStaleFolders().catch((error) => console.warn("files of V of pages that are gone:", error));
// the hash of the kernels of the tuner, which a stored config must have; the entries of the device menu and the tuning
// of their adapters, after the close of the Safari notice and after the first-visit dialog if one has no stored config,
// which the first drop waits for; a change of the menu sets the default adapter
const kernelsHashed = preloadShaders(TUNING_SHADERS).then(async () =>
    setKernelHash(await hashShaders(TUNING_SHADERS))
);
const adaptersListed = listAdapters();
const safariNoticeClosed = useSafariDialog.open
    ? new Promise((resolve) => useSafariDialog.addEventListener("close", resolve, { once: true }))
    : null;
const adaptersTuned = Promise.all([adaptersListed, kernelsHashed, safariNoticeClosed]).then(([adapters]) =>
    prepareTuning(adapters)
);
power.addEventListener("change", () => {
    storeDefaultAdapter(power.value);
    showMemoryLimit();
});
memoryLimitInput.closest("label").title =
    "The most GPU memory the app may use. Leave it empty to measure the free GPU memory instead. On a Mac, set a " +
    "limit: Safari reloads tabs that use too much memory.";
memoryLimitInput.addEventListener("change", storeMemoryLimit);
adaptersListed.then(showMemoryLimit);
tuningButton.addEventListener("click", async () => showTuning(tuningPanel, await adaptersListed));
// the stored configs removed, the reload tunes all adapters again
tuneAgainButton.addEventListener("click", async () => {
    for (const { configKey } of await adaptersListed) {
        removeKernelConfig(configKey);
    }
    location.reload();
});
// the drop zone is highlighted while a drag is over the page; a drag enters and leaves each element under it, and
// dragDepth counts the elements that it entered and did not leave
let dragDepth = 0;
document.addEventListener("dragenter", () => {
    dragDepth++;
    drop.classList.add("over");
});
document.addEventListener("dragleave", () => {
    dragDepth--;
    if (dragDepth === 0) {
        drop.classList.remove("over");
    }
});
document.addEventListener("dragover", (event) => event.preventDefault());
// a movie, or masknmf's HDF5 file of the motion correction of the raw movie; the entry and the Files of a drop are only
// there during its event
document.addEventListener("drop", (event) => {
    event.preventDefault();
    dragDepth = 0;
    drop.classList.remove("over");
    const entry = event.dataTransfer.items[0]?.webkitGetAsEntry() ?? null;
    // loadMovie counts the movies that open and those that do not; these errors come before it, as a folder or an HDF5
    // file without a movie
    openDrop(entry, [...event.dataTransfer.files]).catch((error) => {
        console.error(error);
        trackMovieNotOpened();
        showStatus(`error: ${error.message}`);
        errorDialog.show("Could not open the dropped file or folder", error);
    });
});
// at the load of the page, Firefox's session restore puts the values of the last session in the fields of the viewer
// and sends their input and change events: without a movie, these events stop at the viewer
for (const type of ["input", "change"]) {
    viewer.addEventListener(
        type,
        (event) => {
            if (movie === null) {
                event.stopPropagation();
            }
        },
        { capture: true }
    );
}
slider.addEventListener("input", () => showFrame(Number(slider.value)));
// the playback: play or pause, a frame back or forward, and the stepper of the frame rate
playButton.addEventListener("click", () => setPlaying(!playing));
stepBackButton.addEventListener("click", () => stepFrame(-1));
stepForwardButton.addEventListener("click", () => stepFrame(1));
for (const [id, delta] of [
    ["fps-minus", -1],
    ["fps-plus", 1],
]) {
    document.getElementById(id).addEventListener("click", () => {
        fpsBox.value = String(Math.min(Math.max(getPlaybackRate() + delta, 1), 1000));
    });
}
for (const button of tabButtons) {
    button.addEventListener("click", () => setActiveTab(button.dataset.tab));
}
templateSwitch.addEventListener("change", showTemplate);
highpassSwitch.addEventListener("change", showHighpass);
superpixelRadius.addEventListener("input", drawSuperpixels);
superpixelAlpha.addEventListener("input", drawSuperpixels);
contourSwitch.addEventListener("change", () => {
    placeImages();
    render();
});
overlaySwitch.addEventListener("change", updateSignalPlots);
compressedSwitch.addEventListener("change", updateSignalPlots);
rollingWindow.addEventListener("change", changeRollingWindow);
// the minus and the plus button of the window of the rolling mean: the odd window 2 frames shorter or longer
for (const [id, delta] of [
    ["rolling-window-minus", -2],
    ["rolling-window-plus", 2],
]) {
    document.getElementById(id).addEventListener("click", () => {
        rollingWindow.value = String(Number(rollingWindow.value) + delta);
        changeRollingWindow();
    });
}
lassoSwitch.addEventListener("change", layoutTab);
// the movie options: their button opens or closes their menu, Escape or a press outside the menu closes it
movieOptionsButton.addEventListener("click", () => setMovieOptionsOpen(movieOptions.hidden));
document.addEventListener("pointerdown", (event) => {
    if (!movieOptions.contains(event.target) && !movieOptionsButton.contains(event.target)) {
        setMovieOptionsOpen(false);
    }
});
document.addEventListener("keydown", (event) => {
    if (event.key === "Escape") {
        setMovieOptionsOpen(false);
    }
});
movieSwitches.forEach((movieSwitch) => movieSwitch.addEventListener("change", changeMovieOptions));
crosshairSwitch.addEventListener("change", render);
canvas.addEventListener("dblclick", pickSignal);
canvas.addEventListener("wheel", zoomImages, { passive: false });
canvas.addEventListener("pointerdown", startPan);
canvas.addEventListener("pointermove", pan);
canvas.addEventListener("pointermove", hoverImages);
// the crosshair follows the pointer over the images
canvas.addEventListener("pointermove", (event) => {
    crosshairPointer = [event.clientX, event.clientY];
    if (crosshairSwitch.checked) {
        render();
    }
});
canvas.addEventListener("pointerup", endPress);
canvas.addEventListener("pointerleave", () => {
    hoverPatch(null);
    hoverSignal(null);
    crosshairPointer = null;
    if (crosshairSwitch.checked) {
        render();
    }
});
aboutButton.addEventListener("click", () => aboutDialog.showModal());
tutorialButton.addEventListener("click", () => tutorial.start());
window.addEventListener("resize", layoutTab);
// the images take the height that the plots leave: a subplot that comes or goes, as a chosen signal, resizes them, with
// the outlines of the patches for their new size
const plotsObserver = new ResizeObserver(() => {
    if (getPlotsHeight() !== plotsHeight) {
        resize();
        drawPatchOverlay();
    }
});
[shiftPlotsBox, regionPlotsBox, signalPlotsBox].forEach((box) => plotsObserver.observe(box));
