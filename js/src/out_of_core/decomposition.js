// The mean and the noise std of each pixel of the out-of-core compression from the sums of its first read, as
// get_mean_and_noise_std of python/w_fastophys/out_of_core/_decomposition.py.

/**
 * masknmf's mean and noise std of each pixel from the sums of FirstRead.readPixelSums [3, nPixels] of the values y less
 * the offset, of y^2 and of (y[t] - y[t - 1])^2: the mean less the offset, and the noise std of the centered values c,
 * the square root of sum c[t]^2 / nFrames - sum c[t] c[t - 1] / (nFrames - 1), 0 below 1e-8 and then 1 below 1e-8.
 * firstFrame and lastFrame are the first and the last frame less the offset. With the differences, sum c[t] c[t - 1] =
 * sum c[t]^2 - (sum (c[t] - c[t - 1])^2 + c[0]^2 + c[-1]^2) / 2. Returns [mean, noiseStd], float64.
 */
export function getMeanAndNoiseStd(pixelSums, firstFrame, lastFrame, nFrames) {
    const n = firstFrame.length;
    const mean = new Float64Array(n);
    const noiseStd = new Float64Array(n);
    for (let p = 0; p < n; p++) {
        mean[p] = pixelSums[p] / nFrames;
        const centeredSquares = pixelSums[n + p] - nFrames * (mean[p] * mean[p]);
        const first = firstFrame[p] - mean[p];
        const last = lastFrame[p] - mean[p];
        const ends = first * first + last * last;
        let variance =
            (pixelSums[2 * n + p] + ends) / (2 * (nFrames - 1)) - centeredSquares / (nFrames * (nFrames - 1));
        if (variance < 1e-8) {
            variance = 0.0;
        }
        const std = Math.sqrt(variance);
        noiseStd[p] = std < 1e-8 ? 1.0 : std;
    }
    return [mean, noiseStd];
}
