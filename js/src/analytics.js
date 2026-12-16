// The usage counts of the published site, with Umami Cloud (umami.is). build_site.py adds the script of Umami to the
// index.html of the site when UMAMI_WEBSITE_ID is set, as the deploy of main does. Without the script, as in
// development, in the tests, in the previews of pull requests and behind ad blockers, the events go nowhere. The events
// hold no file names, no error messages and no values of the movie: each click on the run button of a step and the
// outcome of its run, each movie that opens with its kind and its rounded size, each drop that opens no movie, and the
// pipeline that the start dialog starts.

// the name of each pipeline in the events, by its key in PIPELINES (parameters.js)
const PIPELINE_NAMES = { twoPhoton: "2p", onePhoton: "1p" };

/**
 * sends the event name with its properties to Umami, if its script loaded. An error of the script, or of its request,
 * does not reach the page
 */
function sendEvent(name, properties) {
    try {
        Promise.resolve(globalThis.umami?.track(name, properties)).catch(() => {});
    } catch {
        // a count is not worth an error of the page
    }
}

/** the properties of a run of the step of the title stepTitle, "Motion correction" for example, in pipeline */
function getRunProperties(stepTitle, pipeline) {
    return { step: stepTitle.toLowerCase(), pipeline: PIPELINE_NAMES[pipeline] };
}

/** the event "run" of a click on the run button of the step of the title stepTitle, in pipeline */
export function trackRun(stepTitle, pipeline) {
    sendEvent("run", getRunProperties(stepTitle, pipeline));
}

/**
 * the end of a run that trackRun counted: the event "run done", "run error", "run aborted" or "run no signals" by
 * outcome, as runStep of main.js returns it
 */
export function trackRunEnd(stepTitle, pipeline, outcome) {
    sendEvent(`run ${outcome}`, getRunProperties(stepTitle, pipeline));
}

/**
 * the event "movie opened" of a movie of height x width pixels and nFrames frames: raw (8-bit or 16-bit integers) or
 * motion corrected, its sides rounded to 100 pixels and its frames rounded to 500
 */
export function trackMovieOpened(height, width, nFrames, raw) {
    const round = (n, step) => Math.round(n / step) * step;
    sendEvent("movie opened", {
        movie: raw ? "raw" : "motion corrected",
        fov: `${round(height, 100)} x ${round(width, 100)}`,
        frames: round(nFrames, 500),
    });
}

/** the event "movie not opened" of a drop of a file or folder that opens no movie */
export function trackMovieNotOpened() {
    sendEvent("movie not opened");
}

/** the event "start" of the pipeline that the start dialog starts */
export function trackStart(pipeline) {
    sendEvent("start", { pipeline: PIPELINE_NAMES[pipeline] });
}
