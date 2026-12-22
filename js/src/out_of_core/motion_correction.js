// masknmf's piecewise rigid motion correction of a raw movie with the shifts estimated in the first read of the
// out-of-core compression (docs/out_of_core/out_of_core_svd.pdf), see OutOfCoreMotionCorrection, as
// python/w_fastophys/out_of_core/_motion_correction.py.

import { getTiledWidth, pollUntil } from "../core/gpu.js";
import { MotionCorrection, PiecewiseRigidMotionCorrector } from "../motion_correct/motion_correction.js";

/** the bytes of nFrames float32 frames in tiles of a movie of shape, see MotionCorrection.correctFrames */
export function getTileBytes([, height, width], nFrames) {
    return 4 * nFrames * height * getTiledWidth(width);
}

/**
 * masknmf's piecewise rigid motion correction of a raw movie for the two reads of the out-of-core compression, the
 * frames corrected in float32 as masknmf corrects them. In the first read (estimate), motionCorrector, with its
 * template, estimates the shifts of each batch of frames (its motionCorrect), and the batch is corrected with them. In
 * the second read (correctFrames of MotionCorrection), the frames are corrected with the same shifts, which
 * motionCorrection, the result of motionCorrect, holds after the first read. The rigid correction is not done so:
 * masknmf's rigid window depends on the largest shift of all frames. As OutOfCoreMotionCorrection of the Python
 * version.
 */
export class OutOfCoreMotionCorrection extends MotionCorrection {
    constructor(movie, motionCorrector) {
        if (!(motionCorrector instanceof PiecewiseRigidMotionCorrector)) {
            throw new Error("the first read estimates piecewise rigid shifts only, see OutOfCoreMotionCorrection");
        }
        const patchGrid = motionCorrector.getPatchGrid(movie);
        // the shifts estimated so far, 0 for the other frames
        super(movie, { shifts: new Float32Array(movie.nFrames * 2 * patchGrid[0] * patchGrid[1]), patchGrid });
        this._motionCorrector = motionCorrector;
        // the result of motionCorrect, after the first read
        this.motionCorrection = null;
    }

    /**
     * The first read: the shifts of each batch of frames of motionCorrect, then the batch corrected with them into
     * float32 frames in tiles (see MotionCorrection.correctFrames), await onBatch(tiles, start, n) for its n frames
     * from frame start. The GPU buffers of the motion corrector are freed after the read.
     */
    async estimate(onBatch) {
        const height = this._shape[1];
        const correctBatch = async (raw, start, n, shifts) => {
            this._shifts.set(await pollUntil(shifts), start * this._shiftsPerFrame);
            const tiles = this._buffer("batch_tiles", getTileBytes(this._shape, n));
            const band = this._prepareBand(0, height, [start, start + n], tiles, null);
            if (band.rawRows[0] !== 0 || band.rawRows[1] !== height) {
                throw new Error("the first read corrects the frames from all rows of the raw frames");
            }
            await this._correctFrames(band, raw, start, start, start + n);
            await onBatch(tiles, start, n);
        };
        this.motionCorrection = await this._motionCorrector.motionCorrect(this._movie, { onBatch: correctBatch });
        this._motionCorrector.destroy();
    }
}
