// masknmf's contours and centers of the signals of main.js (computeContours and computeCenters of rois.js) in a Web
// Worker, so that the demixing runs while they are computed. A message holds the footprints a as SignalBuffers.getA
// returns them, the number of signals and the shape of the field of view [height, width]. The reply holds their
// contours and centers, or the error. The worker answers the messages in order.

import { computeCenters, computeContours } from "./rois.js";

addEventListener("message", ({ data: { pixels, signals, values, nSignals, fovShape } }) => {
    try {
        postMessage({
            contours: computeContours(pixels, signals, values, nSignals, fovShape),
            centers: computeCenters(pixels, signals, values, nSignals, fovShape[1]),
        });
    } catch (error) {
        postMessage({ error: `${error.stack ?? error}` });
    }
});
