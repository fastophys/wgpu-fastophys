# Apple GPU changes (Claude)

A log of the changes made to get correct demixing results on M-series Macs, with the reason for each and how it was
verified. All measurements are on an Apple M4 (10 GPU cores, 32 KiB workgroup memory, subgroups of 32), macOS 26.7 and
then 27.2, with the test movie `ek350_250610_00001.tif` (11,796 frames of 512 x 512 pixels) and its reference results
`ek350_250610_00001_2p_results.hdf5` from the browser version on an AMD/NVIDIA GPU (319 signals).

The changes are uncommitted, in a working tree on `f1ec607` ("1p progress") that also had uncommitted changes before
this work. "Merging" at the end lists which files hold both.

## Summary

| # | Problem on Apple GPUs | Effect | Change |
|---|---|---|---|
| 1 | A data race in `block_qr.wgsl`, `cell_gram.wgsl` and `cell_gram_bounds.wgsl`: invocations wrote different components of the same vec4 | Wrong compression QR, wrong normalizers of the correlation images, so a wrong deletion test and mask expansion: footprints not over the cells | Each vec4 written whole by one invocation, or scalars |
| 2 | `gram.wgsl` miscompiled by Apple's shader compiler (all of naga, Tint and WebKit's WGSL compiler) | Wrong Gram matrices of the ring model (NaN in Python) when the kernel config allows `gram.wgsl` | Untuned default: the GEMM only. New variant `gram_loop.wgsl` that the tuners choose where `gram.wgsl` gives other bits than the GEMM |
| 3 | wgpu-native's timestamps read 0 on the M4 | The Python tuner divided by zero, so Python on a Mac could not tune | `GPUTimer` falls back to wall-clock timing |
| 4 | Safari 27.2 loses the device when a submission waits about 3 s from its submit to its completion | `error: map async was not successful` in the compression and the initialization | Backpressure on the GPU queue (at most 2 submissions in flight) and submissions sized by the measured time from submit to completion |
| 5 | Chrome (10) and Firefox (9) give fewer than 16 storage buffers per shader stage on macOS | The demixing kernels are invalid there | Documented only: only Safari can run the demixing on a Mac |
| 6 | Safari 26.6 failed to create about 500 pipelines (override expressions, Metal library creation) | Nothing ran correctly in Safari 26 | None: Safari 27.2 creates all of them |
| 7 | The submission budget of row 4, 100 ms, was below the time of one block's decomposition on the M4 | The compression of the raw test movie took 84-86 s instead of 31 s: one block per decomposition submission, whose `block_sketch` ran in 2 workgroups on 10 GPU cores | `SUBMISSION_BUDGET_MS` = 1 s |
| 8 | WebKit 27.2 on the M4 sometimes reads a compute pass far shorter than it ran, and the tuner kept the least of 2 timings | Tunings chose slow segment lengths of `maximin.wgsl` at random: the demixing's `maximin` took 1.4, 6.5 or 10.5 s per step | The median of 3 timings, and timings far below the time from submit to readback timed again; the tuned lengths transfer again after section 9 |
| 9 | WebKit zeroes each workgroup variable of a workgroup with a loop over its bytes, whose time depends much on the byte size | `maximin.wgsl` took up to 7 times as long for some segment lengths (its arrays of `capacity` floats) | `capacity` rounded up to a multiple of 8 floats (32 bytes) |
| 11 | The ring kernel of the background took 4 times as long as needed on the M4: its time grew with the statements of its tile of 64 x 16 | A pass of the demixing took 20.7 s | The tile a tuned parameter (`ringTile`, `ring_tile`): 32 x 2 on the M4, and the pass took 17.8 s |
| 12 | `gemm_nt.wgsl` reaches about a fifth of the M4's float32 peak | The GEMMs took about 5.4 s of a pass | None: a variant without the register prefetch was 5-10% faster in WebKit with the same bits, not worth it, and was removed |

## 1. Vector component writes in workgroup memory (race)

**Cause.** WGSL 8.5.1.3: "A write access to a component of a vector may access all of the memory locations associated
with that vector." Apple GPUs do so for a write with a dynamic component index (`v[i] = x`), in workgroup and storage
memory: a read-modify-write of the whole vector. Invocations that wrote different components of the same vec4 at the
same time lost all but one of the writes. AMD and NVIDIA write the single component, so the race never showed there.
A minimal reproducer (`data/m4_debug/component_store.py`): 256 invocations writing one component each of 64 vec4s lost
192 of the 256 writes with a dynamic index; constant indices (`.x`) and an `array<f32>` lost none (but WGSL allows
those to race too).

**Kernels with the pattern** (found with `data/m4_debug/scan_component_stores.py` over all kernels):

- `kernels/cell_gram.wgsl` and `kernels/cell_gram_bounds.wgsl`, `store_slot`: `lds[base][row % 4u] = value.x`, 4
  invocations per vec4 (the 4 rows of a block). Only one row survived: the Gram matrices of the cells were wrong, so the
  normalizers of the residual and background correlation images, the deletion test and the mask expansion.
- `kernels/block_qr.wgsl`, `sum_products`: `sums[parity][lid / 4u][lid % 4u] = s`. The Q of the QR of the sketches
  and of the TSQR was wrong: not orthonormal, not spanning the sketch.

**Changes.**

- `cell_gram.wgsl`, `cell_gram_bounds.wgsl`: `Chunk` now holds 2 `Block`s (4 rows x 4 columns each) instead of 6 slots
  of one row; `load_block` loads the 4 rows of a block, `store_block` writes it transposed as 4 whole vec4s, one per
  column. `n_slots` became `n_chunk_blocks`. The FMA loop is unchanged. The host checks (Python: at most 192 columns per
  cell; JS: `kc * maxCellCols <= 6144`) give at most 2 x 256 blocks, so they did not change. Header comments explain
  the race.
- `block_qr.wgsl`: `sums` is `array<array<f32, max_columns>, 2>`; `load_sums4` builds the vec4s from 4 scalars.
- `js/src/demix/correlation.js`: a comment ("slots" -> "blocks of its Chunk").

**Verification** (`data/m4_debug/`):

- `cell_gram_test.py`, `block_qr_test.py` against numpy on the M4: `cell_gram` error 1.0 -> 1.5e-7, `block_qr` Q
  orthonormal to 4e-7 (before: 0.07-0.11, span error 1.0). `web/kernel_fix_check.html` in WebKit and Chrome: the same.
- `ab_bits.py`: the fixed kernels give the same bits as the originals with their racing stores serialized by barriers
  (cell sizes 3-128, partial chunks, accumulate and alpha, kc 32/16/8, weighted QR). So AMD/NVIDIA results do not
  change.
- Python sanity checks on the M4 that failed before and pass now: `residual` (normalizer error 0.83 -> 2.7e-7),
  `deletion`, `expansion`, `background_images`; and still pass: `background`, `reassign`, `set_signals`, `uv`,
  `superpixels`, `hals`, `local_correlation`.
- The Python pass on the M4 on the compression of the reference file: 319 signals, the same 62,968 footprint entries
  as the reference, footprints within 5e-5 and traces within 9e-4 of the reference (before the fix: 489 signals, 9% of
  the footprints matched).

## 2. `gram.wgsl` on Apple GPUs

**Cause.** On the M4, `gram.wgsl` gave wrong sums with naga (Python, Firefox), Tint (Chrome) and WebKit's compiler
alike, at every size (8 to 248 rows), while `gemm_nt.wgsl` was right. The workgroup memory it stages was verified
correct; the wrong values were single lanes of the accumulators (an entry (2,4) wrong while its mirror (4,2) was
right): a miscompilation of its 32 unrolled steps of `fma` in Apple's shader compiler. The same steps as a loop, or
written as `a * b + c`, were right. Other variants (1-D workgroup array, constants for the overrides, a uniform loop
for the tile index, 256 invocations) stayed wrong. One variant (no prefetch) hung the GPU.

The browser tuner's bit check against the GEMM already turned `gram.wgsl` off on the M4, but without a stored tuning
(a failed tuning, or Python, whose tuner crashed, see 3) the default config used it: the ring model's Gram matrices
were wrong (NaN in Python).

**Changes.**

- `js/src/core/kernel_config.js`, `python/w_uphoria/core/_kernel_config.py`: the default of `gramMaxInvocations` /
  `gram_max_invocations` is 0 (the GEMM only) instead of `null`/`None` (the device limit).
- New `kernels/gram_loop.wgsl`: `gram.wgsl` with `chunk_fma` as a loop over the 32 columns of a chunk, the same FMAs in
  the same order.
- Tuners (`js/src/tuning.js` `tuneGram`, `python/w_uphoria/tuning.py` `tune_gram`): they time `gram.wgsl`,
  `gram_loop.wgsl` (`GRAM_KERNELS`) and the GEMM for each number of rows, with the device limit
  (`gramMaxInvocations: null`). The kernel is the first of `GRAM_KERNELS` whose bits equal the GEMM's for all rows, so
  `gram.wgsl` stays wherever it is right (AMD, NVIDIA) and `gram_loop.wgsl` is used where it is not (Apple), as a
  `shaders` entry `{"gram.wgsl": "gram_loop.wgsl"}`. The measurements are `{ times: { rows: { kernel: ms, gemm: ms } },
  differ: { kernel: [rows] }, kernel }`.
- `js/src/ui/tuning_panel.js`: shows both kernels and the GEMM per number of rows, and the kernel in use.
- `js/src/demix/background.js` `BACKGROUND_SHADERS`, `js/src/tuning.js` `TUNING_SHADERS`: `gram_loop.wgsl`.
- `TUNING_VERSION` +1 in both versions (a new candidate).

**Verification.** On the M4, `gram_loop.wgsl` is right and bit-equal to the GEMM at 8-248 rows in Python (naga), Chrome
(Tint) and WebKit. The Chrome tuner chooses it (`gramMaxInvocations` 320): 0.36 ms for 128 rows and 0.69 ms for 192
rows, the GEMM 0.50 and 1.56 ms. The Python tuner chooses it too. The Python pass with `gram_loop.wgsl` for every Gram
matrix of the ring model gives the same bits as with the GEMM (footprints, traces, ring term).

## 3. Python tuner on Apple GPUs

**Cause.** wgpu-native on the M4 lists `timestamp-query`, but the timestamps of compute passes read 0, so
`measure_hardware` divided by zero.

**Change.** `python/w_uphoria/tuning.py` `GPUTimer.time`: when all the timestamps of a timing are 0, it switches to the
wall-clock timing that it uses without the feature, for the rest of the tuning; `measure_hardware` records the flag
after its first timings.

**Verification.** The Python tuner completes on the M4 and stores a config (gram: `gram_loop.wgsl`, 320 invocations;
`cell_spmm_t_unrolled.wgsl`). With it, the Python pass gives the reference's 319 signals and supports.

## 4. Safari 27.2: device lost when a submission waits about 3 s

**Cause.** Measured in Playwright's WebKit 27.2 (the engine of Safari 27.2) with a spin kernel
(`data/m4_debug/web/queue_timeout.html`):

| Test | Result |
|---|---|
| 8 submissions of 0.5 s queued at once (with or without completion callbacks) | device lost at 3.05 s, while the 7th ran; the first 6 had completed one by one |
| the same, each waited for before the next | fine |
| 12 submissions of 0.5 s, at most 2 in flight (the GPU never idle) | fine for 6 s |

So it is not the GPU time of a submission, nor continuous GPU work: a submission that waits about 3 s from its submit
to its completion loses the device. WebKit destroys the device when a Metal command buffer fails
(https://bugs.webkit.org/show_bug.cgi?id=279691); no documented limit was found. Chrome and wgpu-native on the same
Mac run the same queues without a loss.

The app submits whole loops at once without waiting: the 24 bands of the local correlation image (48 submissions at
993 ms, all killed at 4,040 ms), and the stages of the compression ("submitted without waiting for the stages
before"). Not causes: the empty submits of `pollUntil` (dropping them changed nothing), buffers destroyed while in use
(deferring every destroy changed nothing).

**Verification of the fix before the change**: a page-level shim (`data/m4_debug/web/queue_proxy.js`) that keeps at
most 2 submissions in flight made the full initialization and pass run in WebKit 27.2: 319 signals, the same supports
as the reference, footprints within 2.3e-5 and traces within 3.9e-4 of it.

**Design.** Depending on submissions finishing fast enough is unavoidable on desktop GPUs (Windows resets the GPU after
2 s of one submission, amdgpu after about 10 s); what was missing was backpressure: the loops queued all their work at
once, so the wait of the last submission grew with the size of the movie. The change is the standard bounded queue
("frames in flight") plus submissions sized by measured time, so neither the movie size nor the GPU speed matters:

1. One submission path with backpressure (`js/src/core/gpu.js`):
   - `submitCommands(commandBuffers, measure)` submits at once (the order of the queue stays that of the calls, awaited
     or not) and keeps the submission in flight until `onSubmittedWorkDone` resolves.
   - `waitForQueue({ poll })` waits until at most `MAX_SUBMISSIONS_IN_FLIGHT` = 2 are in flight: the GPU runs one while
     the next one waits, so it does not idle, and no submission waits behind more than one.
   - `GPUComputation._submit(encoder, measure)` uses `submitCommands`; `_submitAndWait(encoder, measure, { poll })`
     returns a promise to await while more than 2 are in flight, or null, so that a loop that need not wait does not
     yield (the tuner records `LocalCorrelationImage.compute` into one encoder).
   - `setDevice` clears the submissions in flight and the measurements.
2. Submissions sized by measured time (`getSubmissionUnits(kind, maxUnits, minUnits)`): the units (traces, blocks,
   frames) of `SUBMISSION_BUDGET_MS` (100 ms at first, now 1 s, see section 7) at the time per unit measured from the
   submit to the completion of the submissions of the same kind (a slower measurement counts at once, a faster one by
   half); an eighth of `maxUnits` before a measurement. The measure is the time from submit to completion, not from
   the completion before: WebKit resolved several completions at once, which read 0 and made the chunks grow back to
   their maximum. Only for work whose results do not depend on the split.

**Changes.**

- `js/src/core/gpu.js`: the functions above, `getQueueStats()` for tests.
- `js/src/core/detrender.js`: `nextSubmissionTraces()` (time-sized, at most `getSubmissionTraces()`, which stays the
  fixed maximum that the tuner sizes its tests with) and `getSubmissionMeasure(nTraces)` (work = traces x padded
  frames x rank).
- `js/src/demix/local_correlation.js`: `compute` is async; the detrender of each band in time-sized chunks; each chunk
  and band waits while 2 are in flight. `js/src/demix/demixer.js` awaits it (2 calls). `js/src/tuning.js`:
  `RecordingLocalCorrelationImage._submitAndWait` returns null.
- `js/src/compress/compressor.js`: the detrender chunks of a stage (a `for...of` instead of `forEach`) in rows of the
  measured time (`_nextDetrenderSubmissionRows`), each waiting (not polled: the movie is read meanwhile);
  `_submitBlockDecompositions` is async, with batches of at most `DECOMPOSITION_BLOCKS` of the measured time, each
  waiting, a `key` for its shaders and buffers (`"<key> temporal all"`, ...) and the `noise` flag of the data; the 250
  simulated blocks of the roughness thresholds go through it in batches too (one submission of 1.1 s on the M4 before).
- `js/src/motion_correct/motion_correction.js`: `correctChunk` (of `_prepareBand`) returns the wait of
  `_submitAndWait` and measures per frame (`kind` per band); `_correctFrames(band, raw, rawStart, start, stop)`
  corrects in time-sized submissions, used by `_correctBand` and by the estimation's `onBatch`; the loops of the
  template, the shift estimation, the chunk parts and the patch shifts wait after each submission.
- Not time-sized, only with backpressure: the parts of the shift estimation (`_spectrumFrames`, whose size decides
  whether the spectra stay on the GPU or the frames are read twice), the patch parts, the template medians, the
  uploads of the compression (bounded by its pool of `MAP_WRITE` buffers), and the single submissions elsewhere.
- Python: no change (wgpu-native has no such limit).
- Docs: `js/docs/computation.md` (the compression's stages, WebGPU constraints, GPU helpers), `js/CLAUDE.md` (a rule
  for loops that submit much work).

**Verification** (WebKit 27.2, `data/m4_debug/web/`):

- The UI compression of the raw movie (`ui_compress.mjs`): before, `error: map async was not successful` after 22 s;
  after, `compressed, rank 6373` in 93-107 s. The longest wait from submit to completion: 0.9 s (the next longest
  0.48 s), measured with `latency_tracer.js`. Measured sizes: detrender about 1,200 traces per submission, the
  correction about 100 frames, the simulated blocks 2, the movie blocks 1 (about 0.2 s each, the smallest unit). These
  were with the budget of 100 ms, whose one block per submission made the compression slow: see section 7.
- The demixing harness (`demix_harness.html`, the reference compression, the full initialization and pass): 319
  signals, the same supports as the reference; footprints, traces, ring term and normalizers bit-identical to the run
  with the shim, whose submissions were not time-sized: the split does not change the results.
- The tuner completes in Chrome and WebKit (both choose `gram_loop.wgsl`).
- Open: the WebKit compression of the raw movie gives rank 6373, the reference file 10,602. Not investigated: the
  reference may come from other inputs or settings, or from code without the working tree's uncommitted compressor
  changes. Worth a run of the same code on an AMD/NVIDIA GPU.

## 5. Storage buffers per shader stage on macOS (documentation only)

Chrome 158 gives 10 and Firefox 159 gives 9 storage buffers per shader stage on the M4; the app needs 16 (HALS,
residual and frame kernels bind 11-16). WebKit gives 44. So only Safari runs the demixing on a Mac. Documented in
`js/CLAUDE.md` (requirements table) and `js/docs/computation.md` (WebGPU constraints).

## 6. Safari 26.6 (no change)

Safari 26.6.2 failed to create about 500 of the tuner's pipelines: "Failed to evaluate override value/expression" in
kernels whose overrides are computed from other overrides or size workgroup arrays with expressions, and "Compute
library failed creation" for entry points next to override-sized workgroup arrays they do not use (`gemm_nt_reduce`,
so every split GEMM). Safari 27.2 (WebKit 27.2) creates all of them, so there is no change for it.

## 7. Slow compression on the M4: the submission budget

**Symptom.** In Safari 27.2 on the M4, the compression of the raw test movie took 108 s, on the Radeon 780M about 20 s.
The motion correction took about 20 s on both.

**Cause.** The submission sizing of section 4 with `SUBMISSION_BUDGET_MS` = 100 ms. On the M4, the decomposition of
one block took 0.14 to 0.22 s from submit to completion, more than the budget, so `getSubmissionUnits` gave the
decompositions of the compression one block per submission, its minimum. `block_sketch` dispatches 2 workgroups per
block (`nBlocks * ceil(n_pixels / 512)`), so with one block it ran on 2 of the 10 GPU cores. A submission too small to
fill the GPU takes more time per unit, so the sizing never grew again. Not the kernels of section 1: they take the
same time as the original ones. Not the reads of the movie: the layout had one motion correction read (8.3 GB
available), as on the 780M.

Measured in WebKit 27.2 with `ui_profile.mjs`: the UI flow, the motion correction then the compression, and the GPU
time of every compute pass from timestamp queries (`gpu_pass_timer.js`). The variants were served in place of the
repository's files through Playwright routes:

| Variant | Compression | GPU time | `block_sketch` | `block_qr` + `cell_gram` | Longest wait |
|---|---|---|---|---|---|
| Budget 100 ms | 83.6-86.0 s | 80.6 s | 54.1 s in 6,066 passes | 1.4 s | |
| No sizing, batches of 16 blocks | 30.4 s | 28.1 s | 9.4 s in 498 passes | 0.16 s | |
| Budget 1 s | 30.8 s | 27.1 s | 9.7 s in 588 passes | 0.17 s | 1.09 s |
| Budget 1 s, the original `block_qr`, `cell_gram` and `cell_gram_bounds` | 37.0 s | 28.3 s | 10.1 s in 654 passes | 0.19 s | |
| No sizing, batches of 32 blocks | 33.9 s | 29.6 s | 10.0 s in 270 passes | 0.20 s | 1.74 s |

All runs with the kernels of section 1 gave rank 6373 and the same checksums of the results; the original kernels gave
rank 5136 (the race). Per pass, `block_qr` took 0.24 ms with the original kernel and 0.26 ms with the fixed one,
`cell_gram` 0.49 ms and 0.47 ms. The wall time of the run with the original kernels was longer from its waits for the
reads of the movie, not from GPU time.

**Change.** `SUBMISSION_BUDGET_MS` = 1000 in `js/src/core/gpu.js`: far below the about 3 s of Safari and the 2 s of GPU
time of Windows, and above the time of the batches that fill the GPU (batches of 16 blocks took about 0.2 s of GPU time
on the M4). On faster GPUs the sizes are their maximums, as before section 4: 16 blocks, `getSubmissionTraces()`
traces, the frames of a chunk. The comments that called the measured time GPU time now say measured time (it runs from
submit to completion). Docs: `js/docs/computation.md` (stage 5 of the compression, the WebGPU constraints rows of the
driver and of Safari, a new row on submissions that do not fill the GPU, `getSubmissionUnits`, the times of the M4
under "Performance") and `js/CLAUDE.md` (the rule on loops that submit much work).

**Verification.** With the change in the repository, without routes (`logs/profile_fixed_repo.log`): the compression
took 30.4 s, with rank 6373 and the same checksums; over the motion correction, the compression, the initialization and
a pass, 5,053 submissions, the longest wait from submit to completion was 1.03 s (a submission of the detrender of the
compression). The initialization and the pass gave 338 and 296 signals, as in all runs. In this run they took
14.3 s and 29.7 s, against 5.1 s and 21-23 s in the run of the same code as a variant: `maximin` took 10.5 s in each
instead of 1.4 s, in the same 64 submissions, so not from the sizing. Each run tunes again in a fresh browser profile,
and three tunings in a row chose different segment lengths of `maximin.wgsl` for 7 of their 12 entries, e.g. 1,500 or
2,000 frames for windows of 401 frames in rows (`tune_repeat.mjs`).

**The slow demixing: the tuning of `maximin.wgsl`.** The demixing detrender of the test movie (a window of 393 frames,
11,796 frames, in rows) takes the tuned segment of rows, a window of 401 frames and 12,000 frames. Pinned in the app
(`variants/kernel_config_force_rows401.js` served by a route), with all else the same:

| Tuned segment | Segments of the demixing | `maximin` per step | Initialization | Pass |
|---|---|---|---|---|
| 2,000 | 1,966 frames | 1.44 s | 5.2 s | 21.0 s |
| 1,500 | 1,475 frames | 6.47 s | 10.2 s | 25.8 s |
| 3,000 | 2,949 frames | 10.45 s | 14.1 s | 30.1 s |

The run with 3,000 matches the slow run (14.3 s, 29.7 s, `maximin` 10.5 s), so its tuning chose 3,000. The time of
`maximin` does not fall with the segment length on the M4: for the 4,096 traces of a submission of the demixing
(`maximin_bench.html`, configurations interleaved), segments of 787 frames took 29 ms, 1,311 and 1,475 frames 102-107
ms, 1,686 and 1,966 frames 21-23 ms, 2,360 frames 28 ms. The tuner sees this when its timings are right: in two of three
tunings it timed 31.4 ms for 1,000, 53.6 ms for 1,500, 28.6 ms for 2,000 and 52.8 ms for 3,000, and chose 2,000. In the
third it read 1.99 ms for both 1,500 and 3,000, an impossible time for its 5,592 traces of 12,000 frames, and chose
1,500. WebKit on the M4 sometimes reads a compute pass far shorter than it runs (the benchmark also read 3-6 ms for
passes of 21-107 ms), and the tuner keeps the least of `N_ROUNDS` = 2 timings, so one such reading wins. Not changed
yet: the tuner would take the median of three or more timings (`tuneMaximin`, and `GPUTimer.timeRuns` for the other
tuned values), with `TUNING_VERSION` raised so that stored configs are tuned again.

**What remains.** With the GPU filled, the M4 takes about 30 s, the 780M about 20 s. Batches of 32 blocks are not
faster than 16, so the GPU is busy. `block_sketch` and `block_projection` reach about a tenth of the M4's float32 peak,
and 12% and 19% of its memory bandwidth, so they are bound by latency or occupancy, not by FLOPs; not investigated
further. The demixing is slower too (the initialization 5.1 s and a pass 21-23 s, against 15-16 s for both on the
780M), but not from the sizing: its time-sized part, `maximin` in the local correlation image, took 1.4 s per step
with either budget. Most of it is `ring` (4.1 s), the GEMMs `phi`, `left_gram` and `psi` (4.9 s) and
`trace_statistics_workgroup` (1.9 s).

## 8. The tuner's timings: wrong timestamps in WebKit

**Cause.** WebKit 27.2 on the M4 sometimes reads a compute pass far shorter than it ran. In `maximin_bench.html`, each
timing a submission of its own on an idle GPU, passes whose time from submit to completion was 23, 102 and 164 ms read
1.3 to 7.1 ms in about one timing of ten (and once 126 ms for 164 ms). The tuner kept the least of 2 timings
(`N_RUNS`, `N_ROUNDS`), so one such reading chose the candidate: 1,500 or 3,000 frames for the grid point of the
demixing in one tuning of three (section 7). The wrong readings also came in pairs: with a median of 3 and no other
check, a tuning read 4.06 ms for 2,000 frames, whose passes took 53 ms.

**Change.**

- `js/src/tuning.js`: `N_RUNS` and `N_ROUNDS` 3, and the median of the timings (`median`) instead of the least in
  `GPUTimer.timeRuns`, `tuneMaximin` and `tuneAtLength` (the motion correction). `GPUTimer.time` times again a timing
  whose passes take less than half of its time from submit to readback, less 1 ms, `MAX_TIMING_ATTEMPTS` = 4 times at
  most: the GPU runs nothing else during a timing, so that time bounds the passes from above.
- `python/w_uphoria/tuning.py`: the same medians (`statistics.median`) and rounds, so that the two tuners keep the same
  structure; no check against the wall clock (wgpu-native's timestamps read 0 on the M4, where the Python tuner times
  with the wall clock). `import math` was unused after this and is removed.
- `TUNING_VERSION`: 9 in `kernel_config.js` and 8 in `_kernel_config.py` (raised again after section 2), so that
  stored configs, which can hold a choice from a wrong reading, are tuned again.
- Docs: `js/docs/computation.md` (the tuner, the tuning of the motion correction, a row of the differences from the
  Python version, the M4 under "Performance") and `docs/pipeline.md` (the tuner).

**Verification.** Four tunings in a row in WebKit 27.2 (`tune_repeat.mjs`, `logs/tune_repeat_median_wall.log`) chose
the same length, 1,000 frames, for the grid point of rows, a window of 401 frames and 12,000 frames, with medians of
31.4-31.7 ms for 1,000 frames, 53.4-54.4 ms for 1,500, 46.5-53.2 ms for 2,000 and 52.8-53.5 ms for 3,000; the earlier
readings of 28.6 ms for 2,000 frames were wrong too (`maximin_bench.html` with the wall clock: 53 ms). The Python tuner
completes on the M4 (31 s, `logs/py_tune_median.log`); its wall-clock times of this grid point are 34.5-39.4 ms for all
four lengths, without the jumps of WebKit, and it chose 1,500 frames. The whole tuning in WebKit took 24.4 s instead of
about 13 s, and 15 s after section 9, whose slow candidates had made the timings of `maximin.wgsl` long.

**Open: the tuned length is slow for this movie.** On the M4 in WebKit, the time of `maximin.wgsl` changes up to 4
times between nearby segment lengths, and the pattern changes with the window and the frame count. On the 11,796-frame
traces of the demixing detrender of the test movie (a window of 393 frames, 4,096 traces), segments of 983 frames took
97 ms, 1,000 frames 23 ms, 1,475 frames 102 ms, 1,500 frames 50 ms, 1,966 frames 23 ms, 2,000 frames 61 ms (exact
lengths set in `maximin_bench.html`, `raw=1`); the grid and the workgroup memory hardly differ between 983 and 1,000
frames. The time does not depend on the number of traces (5,592 traces gave the same pattern, 1.37 times slower). At
the tuner's grid point, 1,000 frames took 29 ms and 2,000 frames 53 ms; `getSegmentFrames` gives this movie the equal
segments nearest to the tuned length, 983 frames for 1,000, which are slow here. So with the corrected tuner, the
demixing of the test movie takes about 97 ms per submission of `maximin` instead of 23 ms with 1,966 frames, 6.2 s
per step instead of 1.4 s, every time instead of at random. The cause of the jumps, and their fix: section 9.

## 9. The cause of the jumps of `maximin.wgsl`: WebKit's zeroing of workgroup memory

**Cause.** WGSL zero-initializes workgroup variables. WebKit 27.2 does it at the start of each workgroup with
`__wgslZeroWorkgroupVar`, whose Metal source is among the strings of `WebGPU.framework`:

```cpp
static void __wgslZeroWorkgroupVar(threadgroup T& v)
{
    threadgroup char* p = (threadgroup char*)(&v);
    for (uint i = 0u; i < sizeof(T); i++)
        p[i] = 0;
}
```

a loop over the bytes of the variable. The names next to it (`RewriteGlobalVariables::storeInitialValue`,
`__localInvocationIndex`, `workgroupBarrier`) suggest one invocation runs it while the others wait at a barrier; this is
inferred from the strings, not from WebKit's source. How long the loop takes depends on the byte size of the variable,
not smoothly. A kernel with only two override-sized arrays of n floats and 49,152 workgroups (`zero_init_bench.html`,
the grid of `maximin.wgsl` on the demixing detrender) took 88 ms for n = 1,801 and 11 ms for 1,832, 137 ms for 2,293 and
17 ms for 2,296, 449 ms for 3,767 and 37 ms for 3,768. Over all multiples of 4 floats from 1,024 to 4,096
(`logs/zero_init_sweep4.log`), those of 16 or 48 bytes mod 64 took about twice as long as their neighbors, multiples of
32 bytes. Sizes that are not multiples of 16 bytes took 4 to 12 times as long.

`maximin.wgsl` has two arrays of `capacity` floats, `capacity` = the segment length + 4 half windows + 2 Gaussian radii
(at least), so the slow segment lengths were those whose `capacity` was a bad size. Changing only `capacity`, segments
of 983 frames took 97 ms with 1,801 floats and 23 ms with 1,832 (`maximin_bench.html`, `segments=983:1832`). Through
wgpu-native, whose MSL comes from naga, the same pairs took 19-24 ms on the same M4 (`maximin_bench_py.py`), so it is
WebKit's generated code, not the GPU or Metal's compiler alone. The tuner's grid point and the demixing of the test
movie have other windows and Gaussians, so other lengths were slow for each: this is why a tuned length did not
transfer (section 8).

**Change.**

- `js/src/core/detrender.js`: `CAPACITY_MULTIPLE` = 8; `_getSegments` rounds `capacity` up to a multiple of it, at
  most the capacity that the workgroup memory holds (`_maxCapacity`, stored by the constructor), at least the extent
  that the segment needs. The arrays only get larger, so the values do not change.
- `python/w_uphoria/core/_detrend.py`: the same in `_get_segments`, so that both versions have the same arrays
  (naga's code was not slow).
- Docs: `js/docs/computation.md` (a WebGPU constraints row, the M4 under "Performance", the time of the tuning),
  `docs/pipeline.md` (the arrays of `maximin`), `js/CLAUDE.md` (a rule: byte sizes of workgroup variables in multiples
  of 32).
- `TUNING_VERSION` not raised again: it is 9 and 8 since section 8, uncommitted, and a stored length is no longer
  slow.

**Verification.**

- `maximin_bench.html` through the config (no capacity set by hand), the demixing detrender of the test movie, 4,096
  traces: the tuned lengths 800 to 3,000, segments of 787 to 2,949 frames, took 21-29 ms (before: 21-164 ms), and the
  envelope had the same bits for every length and capacity, the old capacities included (a hash of all its words).
- `maximin_bench_py.py`: Python's default capacity in rows is now 2,296 instead of 2,293; the envelopes of all
  lengths and of the old and new capacities have the same bits; the times did not change (19-25 ms).
- The app in WebKit (`ui_profile.mjs`, `logs/profile_capacity_fix*.log`): the compression took 28.4 s instead of
  30.4-30.8 s (its `maximin` 2.8 s instead of 4.7-6 s: the tiles of the compression detrender had a slow capacity
  too), the initialization 5.1 s and a pass 20.7 s (`maximin` 1.44 s in each), with rank 6373, the same checksums
  and 338 and 296 signals. With the length of the slow run pinned (3,000), the initialization took 5.5 s and a pass
  21.4 s (`maximin` 1.83 s) instead of 14.1 s and 30.1 s (10.45 s). The longest wait from submit to completion was
  0.91 s.
- The tuner in WebKit (`logs/tune_repeat_capacity_fix.log`): two tunings chose the same lengths for all six entries
  in rows; at the grid point of the demixing it timed 31.4-31.8 ms for 1,000 frames, 40.7-40.8 for 1,500, 30.3-30.9
  for 2,000 and 34.7-35.1 for 3,000, and chose 2,000. The tuning took 14.9-15.5 s.
- Seen on the way: the first timing after a change of configuration sometimes read 37-43 ms where its time from
  submit to completion was 23-25 ms, wrong timestamps the other way; the median of three discards one.

**Not checked.** 58 kernels have workgroup variables, and WebKit zeroes each of them per workgroup. Variables of bad
sizes, or large ones in kernels of many workgroups (the GEMM tiles, `ring`), may cost time in Safari too.

## 10. Findings without changes: the demixing on the M4, and Safari's memory limit

**The demixing.** On the M4 in WebKit, the initialization took 5.1 s and a pass 20.7 s
(`logs/profile_capacity_fix.log`), about 15.5 s for both on the Radeon 780M (`js/docs/computation.md`, "Performance").
The GPU time of the pass, 20.5 s:

- GEMMs (`gemm_nt`), 6.55 s, of it about 1.1 s counted twice: the GPU runs `psi` beside `phi`, which do not depend on
  each other, and the timestamps of `psi` span most of `phi` (alone `psi` took 3 ms, beside `phi` 45-51 ms, the
  submission 49-52 ms; `web/gemm_bench.html?pair=1`). Alone, `phi` (6,373 x 304 x 11,796) took 45 ms, 1 TFLOP/s,
  and `left_gram` (304 x 304 x 262,144) 62 ms, 0.8 TFLOP/s, about a fifth of the M4's float32 peak; through
  wgpu-native the same GEMMs took 52 and 67-69 ms (`gemm_bench_py.py`), so not WebKit's code but `gemm_nt.wgsl` on
  this GPU: tiles of 128 x 128, 8 x 8 per invocation, and its chunks of 32 along k need 33 KB of workgroup memory,
  more than the M4's 32 KB, so they are 16 there.
- The local correlation image, 4.9 s, and 5.0 s in the initialization (2.8 s on the 780M): `trace_statistics_workgroup`
  1.85 s, `maximin` 1.44 s, the coefficients of the detrender 0.87 s, the residual traces and the correlations.
- `ring`, 4.07 s, 41 calls of about 100 ms. Its WGSL is generated with a statement per row and tap of a tile of 64
  columns and 16 rows. On the M4 its time grows with the tile, not with the work (`web/ring_bench.html`, 224 images of
  512 x 512, radius 10): 64 x 16 took 103 ms, 64 x 8 52 ms, 64 x 2 29 ms, 32 x 2 26 ms, with the same bits of the
  output for every tile, since each pixel adds its taps in the same order. Through wgpu-native, 64 x 16 took 105 ms
  (`ring_bench_py.py`), so not WebKit's code. Tiles of 32 x 2 would save about 3 s per pass on the M4; the AMD GPU for
  which the tile was made may prefer it as it is, so it would be a tuned parameter: section 11.
- The rest, 3.5 s.

**Safari's memory limit** (WebKit's `Source/WTF/wtf/MemoryPressureHandler.cpp`, main branch, read by a helper, not
checked against Safari's own build): the web content process of a page in the foreground is killed when its memory
footprint reaches 15 GB + 1 GB per page in the process on a Mac with more than 16 GB of RAM (7 GB + 1 GB per page
otherwise), so 16 GB for one tab on any Mac Studio; in the background, the less of 3 GB + 1 GB per page and 90% of the
RAM. The free memory of the machine plays no part. The check runs every 30 s; over the limit, WebKit first releases what
it can and measures again, then kills the process, and Safari reloads the page. Measured in Playwright's WebKit 27.2
with footprint(1) (`web/memory_attribution.mjs`): 3 GiB of WebGPU buffers added 3 GB to the GPU process and nothing to
the web content process; 1 GiB of ArrayBuffers added 1 GB to the web content process; 1 GiB of mapped, written
`MAP_WRITE` buffers added 1 GB to both while mapped (the app's pool of them is at most 2 GiB, `MAX_UPLOAD_BYTES` of
`upload_bytes_worker.js`). So the limit applies to the memory of the page and its workers, not to its GPU buffers. The
reloads at about 37 GB on a Mac Studio are not explained here: the footprint can grow far past 16 GB in the 30 s between
two checks, or the 37 GB may include the GPU process; Console.app's message "Terminating WebProcess because it has
exceeded the active memory limit" at the time of a reload would confirm the cause.

## 11. The tile of the ring kernel: a tuned parameter

**Change.**

- `js/src/core/kernel_config.js`: `ringTile`, the [columns, rows] of a tile of the ring kernel, [64, 16] by default (the
  tile before), checked to be two positive integers; `TUNING_VERSION` 10.
- `js/src/demix/background.js`: `ringWgsl(radius, [tileWidth, tileHeight])`, its workgroup size and the dispatch from
  the tile (`FluctuatingBaseline._ringTile`, from the kernel config when the background is made); `RING_TILE_HEIGHT`
  removed. With [64, 16] the WGSL is the same as before, character for character.
- `js/src/tuning.js`: `tuneRing`, a part of the tuning ("ring", `N_PARTS` 7). It times `RING_TILES` (64 x 16, 64 x 8,
  64 x 4, 64 x 2, 32 x 8, 32 x 4, 32 x 2, 32 x 1, 128 x 2) on 32 images of 512 x 512 normal values with a ring of radius
  10, the default of the demixing, and chooses the fastest whose output has the bits of 64 x 16; the measurements go to
  `measurements.ring`.
- `js/src/ui/tuning_panel.js`: a row with the tile and the times of the candidates.
- Python, the same: `ring_tile` in `_kernel_config.py` (a list in the YAML, `TUNING_VERSION` 9),
  `ring_wgsl(radius, tile)` in `demix/_background.py` (the same WGSL as before for (64, 16) at radii 5, 10 and 15),
  `tune_ring` in `tuning.py`.
- Docs: `js/docs/computation.md` (the parameter, the part of the tuner, the M4 under "Performance"), `docs/pipeline.md`
  (the kernel `ring` in section 6.2, `ring_tile`, `tune_ring`).

**Verification.**

- The tuner in WebKit (`logs/tune_repeat_ring.log`): two tunings chose 32 x 2, 3.6 ms against 14.2-14.6 ms for 64 x 16
  at its size, every tile with the bits of 64 x 16. The part took 0.3-0.6 s, the whole tuning 15.6-15.7 s.
- The Python tuner on the M4: it chose 32 x 1, 5.18 ms (32 x 2 within 0.001 ms), against 16.6 ms for 64 x 16, every
  tile with the bits of 64 x 16.
- The app in WebKit (`logs/profile_ring_tile.log`): `ring` took 1.02 s in a pass instead of 4.07 s, and the pass 17.8 s
  instead of 20.7 s, with the same rank, checksums and signals (338 and 296) as before.
- The demixing harness on the reference compression with `ringTile` [64, 16] and [32, 2] (`?config=default&override=`):
  the exported results have the same bits in all 29 datasets (`bits_equal_h5.py`, `logs/bits_equal_ring.log`); the pass
  took 23.8 s and 21.3 s.

## 12. A GEMM variant for the M4 (a prototype, removed)

**Why.** `gemm_nt.wgsl` reaches about a fifth of the M4's float32 peak (section 10), the same through wgpu-native, so it
is the kernel on this GPU, not WebKit's code. On the M4, with 32 KiB of workgroup memory, its padded chunks of 32
(33 KiB) do not fit, so tile_k is 16, and each invocation holds in registers its 64 sums, the current chunk and the
prefetched next chunk.

**Tried**, with the splits and the grid of `GEMM`, the bits compared with those of `gemm_nt.wgsl` with tile_k 16
(`web/gemm_variant_bench.html` in WebKit, `gemm_variant_py.py` through wgpu-native; WebKit / wgpu-native):

| Kernel | `psi` 300 x 304 x 11,796 | `phi` 6,373 x 304 x 11,796 | `left_gram` 304 x 304 x 262,144 | 2,048 x 2,048 x 2,048 | Bits |
|---|---|---|---|---|---|
| `gemm_nt.wgsl`, tile_k 16 | 4 / 6.5 ms | 46 / 52 ms | 62.5 / 69 ms | 14.5 / 16.6 ms | the reference |
| `gemm_nt_noprefetch.wgsl`, tile_k 16 | 4 / 5.2 ms | 43.5 / 43.2 ms | 56.5 / 57 ms | 13.5 / 14.0 ms | the same |
| swizzled, tile_k 16 | 4.5 ms | 49 ms | 65 ms | 14.5 ms | the same |

- `gemm_nt_noprefetch.wgsl`: each chunk is loaded at the start of its iteration instead of during the products
  of the chunk before, so that an invocation holds one chunk of A and B in registers, not two. The same FMAs in the same
  order, so the same bits. 5-10% faster in WebKit, 15-20% through wgpu-native. `gemm_nt.wgsl` prefetches so that the
  loads of a chunk are in flight during the products (RADV), so this variant may be slower on AMD; not measured there.
- Swizzled (`data/m4_debug/variants/gemm_nt_swizzled.wgsl`, not in `kernels/`): chunks without the vec4 of padding,
  their columns permuted by `c ^ ((k / 4) % 8)` against bank conflicts, so that the chunks of tile_k 32 take exactly 32
  KiB. With tile_k 16 it gives the same bits and no gain. With tile_k 32 WebKit hung (no result within 2 minutes) and
  wgpu-native gave other values in every output, so this does not work on the M4; whether from the 32 KiB or from the
  32 written-out steps was not checked.

**State.** Removed at the user's decision: a gain of 5-10% in WebKit is not worth a variant of `gemm_nt.wgsl`. No kernel
file of this section remains in `kernels/`; the numbers above are the record.

## Other documentation changes

- `js/CLAUDE.md`: a rule against writing different components of the same vector from different invocations; the
  storage buffers of macOS browsers.
- `js/docs/computation.md`: WebGPU constraints rows (storage buffers on macOS, component writes, `gram.wgsl` on Apple);
  the defaults and candidates of `gramMaxInvocations` and `shaders`; the `gram` part of the tuner; `Gram`.
- `docs/pipeline.md`: `gram` and `gram_loop` (sections 1.5, 1.8, the tuner, the kernel table); the whole-vec4 staging of
  `cell_gram`.

## Debug tools (not in the repository)

`data/m4_debug/` (gitignored) holds the reproducers, tests and logs, with a `README.md`: the component-store
reproducers, `cell_gram_test.py`, `block_qr_test.py`, `ab_bits.py`, the `gram.wgsl` experiments, `py_demix.py`,
`compare.py`, `py_tune.py`, and the browser pages in `web/` (`demix_harness.html`, `kernel_fix_check.html`,
`gram_check.html`, `tuner_debug.html`, `queue_timeout.html`, `queue_proxy.js`, `ui_compress.mjs`, `run_page.mjs`).
For section 7: `web/ui_profile.mjs` (the UI flow with the app's timings, `--route` to serve a variant of a file,
`--demix` for the initialization and a pass), `web/gpu_pass_timer.js` (the GPU time of every compute pass by label),
`web/latency_tracer.js` (the longest waits from submit to completion), `web/tune_repeat.mjs` (the tuned segment
lengths of `maximin.wgsl` of repeated tunings, and the tuner's timings of them), `web/maximin_bench.html` (the time of
`maximin.wgsl` per tuned or, with `raw=1`, exact segment length, with the time from submit to completion; `window`,
`frames`, `sigma`, `knots`, `traces` for other detrenders; `length:capacity` sets the capacity too),
`web/zero_init_bench.html` (workgroup memory alone, per array size), `maximin_bench_py.py` (`maximin.wgsl` through
wgpu-native), `py_tune_maximin.py` (the Python tuner's segment lengths), the variants in `variants/` and the logs
`logs/profile_*.log`, `logs/tune_repeat_*.log`, `logs/zero_init_sweep4.log`. For section 10: `web/ring_bench.html`
(tiles of `ring`), `ring_bench_py.py`, `web/gemm_bench.html` (`pair=1` for GEMMs in one submission), `gemm_bench_py.py`,
`web/memory_attribution.mjs` with `web/gpu_alloc.html` (the footprints of the web content and GPU processes). For
sections 11 and 12: `bits_equal_h5.py` (two HDF5 files compared bit for bit), `logs/tune_repeat_ring.log`,
`web/gemm_variant_bench.html` (GEMM kernels compiled with an explicit tile_k, bits compared), `gemm_variant_py.py` (the
same through wgpu-native), `variants/gemm_nt_swizzled.wgsl`, `logs/gemm_variant_bench.log`, `logs/gemm_variant_py.log`.

## Merging

Sections 1 to 8 are in commit `18e4d62` and section 9 in `0d47b8a` of the branch `apple-fixes` (on `f1ec607`), committed
by the user; sections 10 to 12 are uncommitted at the time of writing (the files of section 11 and this file). The lists
below describe the working tree on `f1ec607` before those commits.

- Files changed only for this log: `kernels/block_qr.wgsl`, `kernels/cell_gram.wgsl`, `kernels/cell_gram_bounds.wgsl`,
  `js/src/demix/correlation.js`, `js/src/demix/background.js`, `js/src/demix/local_correlation.js`,
  `js/src/ui/tuning_panel.js`, and the new `kernels/gram_loop.wgsl` and this file.
- Files that also hold the earlier uncommitted changes: `js/src/core/gpu.js`, `js/src/core/detrender.js`,
  `js/src/compress/compressor.js`, `js/src/demix/demixer.js`, `js/src/motion_correct/motion_correction.js`,
  `js/src/core/kernel_config.js`, `js/src/tuning.js`, `python/w_uphoria/core/_kernel_config.py`,
  `python/w_uphoria/tuning.py`, `js/CLAUDE.md`, `js/docs/computation.md`, `docs/pipeline.md`.
  `data/m4_debug/snapshots/before_queue/` has the first five as they were before the changes of section 4, that is
  with only the earlier uncommitted changes.

Where a branch with other changes touches the same lines:

- `TUNING_VERSION`: raised by three here in `kernel_config.js` (7 to 10) and `_kernel_config.py` (6 to 9), sections
  2, 8 and 11; after the merge, use a value above those of both branches, so that all stored configs are tuned again.
- `ringWgsl` / `ring_wgsl` take the tile now (section 11), and the kernel config has `ringTile` / `ring_tile`.
- `tuning.js` / `tuning.py`: `tuneGram` / `tune_gram` return 3 values now (invocations, shaders, measurements); the
  callers merge the shaders into the config's `shaders`.
- `compressor.js`: section 4 builds on `_submitBlockDecompositions`, `DECOMPOSITION_BLOCKS` and the loop of the
  detrender chunks of a stage from the earlier uncommitted changes, which `f1ec607` does not have.
- `gpu.js`: `_submit` goes through `submitCommands`, so that every submission of a computation counts in the queue's
  backpressure. A new loop that submits much work should use `_submitAndWait` and, where the split does not change
  the results, `getSubmissionUnits` (rule in `js/CLAUDE.md`).
