# Kernel Tests

This document explains the tests of the WGSL kernels and of the pipeline, in `python/tests/kernels/` and `js/tests/`.
Each kernel has a file of test data: the inputs of one of its dispatches in a run of the pipeline on a crop of a real
movie, and the outputs of that dispatch, the expected outputs. The tests run each kernel alone on the inputs of its
file and compare its outputs with the expected outputs within floating-point error, on any GPU. An end-to-end test runs
the whole pipeline on the raw crop and compares its final output with the expected final output. Two viewers show the
inputs and the outputs of each kernel, one with fastplotlib and one in the browser.

The tests of the browser UI are also in `js/tests/`. `js/CLAUDE.md` describes them.

1. [Structure](#1-structure)
2. [Running the Tests](#2-running-the-tests)
3. [Viewing a Kernel](#3-viewing-a-kernel)
4. [Making the Test Data](#4-making-the-test-data)
5. [GitHub Actions](#5-github-actions)

## 1. Structure

### 1.1 The Test Data

The tests use crops of two raw movies in `data/`: a two-photon movie and a one-photon movie (Table 1). Each crop is in
two sets of frames. The set "ci" has the first 1,000 frames, for the tests on GitHub Actions. The set "full" has all
the frames, for the tests on a local GPU.

**Table 1** The crops of the test movies

| Movie | File | Rows | Columns | Frames of "full" | Values | Frame rate | Pipeline |
|---|---|---|---|---|---|---|---|
| 2p | `ek350_250610_00001.tif` | 0 to 300 | 100 to 500 | 11,796 | int16 | 19.6568 Hz | `TwoPhotonPipeline` |
| 1p | `concat_1p.tiff` | 200 to 552 | 150 to 550 | 23,711 | uint8 | 20 Hz | `OnePhotonPipeline` |

The 1p crop has 352 rows, not 350, so that the cells of $\mathbf{U}$ have 16 × 16 pixels, as in the browser version.

The test data is in `data/kernel_tests/`, which git ignores. For each set and movie, it has the raw crop, a file for
each kernel and the expected final output of the pipeline:

```
data/kernel_tests/
    crops/2p_ci.tif                                   the raw crop of the 2p movie in the set ci
    kernels/ci/2p/subtract_ring.subtract_ring.h5      the file of a kernel: <file stem>.<entry point>.h5
    pipeline/ci/2p.h5                                 the expected final output, masknmf's DemixingResults
```

Table 2 gives the files of each set and movie. In the set "ci", 18 of the kernel files are those of the kernels that
only the browser version runs. In the set "full" of the 2p crop, `tile_frames` has no file: the copies of its
dispatches didn't fit in the GPU memory beside the pipeline.

**Table 2** The test data

| Set | Movie | Raw crop | Kernel files | Size of the kernel files | Expected final output |
|---|---|---|---|---|---|
| ci | 2p | 240 MB | 131 | 5.7 GB | 141 MB |
| ci | 1p | 141 MB | 131 | 4.6 GB | 177 MB |
| full | 2p | 2.8 GB | 112 | 12.3 GB | 535 MB |
| full | 1p | 3.3 GB | 113 | 13.0 GB | 517 MB |

### 1.2 The Kernel Files

The file of a kernel holds one of its dispatches in a run of the pipeline on a crop: the values of its bindings just
before the dispatch, the inputs, and just after it, the expected outputs. So each kernel gets the data that it gets in
the pipeline. The demixing kernels, for example, get the compression of the crop. The file holds the middle one of the
dispatches of the kernel whose copies hold at most 1 GiB. The first dispatch of a kernel can be a special case: at the
first update of HALS, each signal has one pixel.

The kernel is a group `kernels/<file stem>.<entry point>` of the HDF5 file. Each array is stored once, in `blobs/`, and
the bindings link to it:

```
kernels/subtract_ring.subtract_ring/    file "subtract_ring.wgsl", composition ["subtract_ring.wgsl"], wgsl_sha256,
                                        gpu "amd_radeon_780m_radv_phoenix", tolerance 0.0001
    dispatch_2/                         index 2, n_dispatches 4, grid [1, 350, 1],
                                        constants {"rank": 2797, "n4": 250, "ring_rank_padded": 108}
        binding_0/                      name "v", kind "read-only storage", before: a link to /blobs/<f4_4f78...
        binding_3/                      name "out", kind "storage", before, after, view {"layout": "lines", ...}
blobs/<f4_6791...                       the expected values of out after the dispatch, float32
```

- `composition` lists the files of the WGSL module in order: `reductions.wgsl` or `random.wgsl` before the file of the
  kernel, `fft.wgsl` after it. The tests compose the module again from the current files of `kernels/`.
- `gpu` names the GPU that gave the expected outputs. The current files come from the Radeon 780M.
- `grid` gives the workgroups of the dispatch in x, y and z, and `constants` its override constants.
- `index` is the dispatch of the file among the `n_dispatches` dispatches of the kernel in the run.
- `before` and `after` are flat arrays of the scalar type of the binding, f32, u32 or i32, or of the 32-bit words of a
  struct of several types.
- `view` gives the shape and the layout of a binding for the viewers, and `tolerance` the tolerance of the kernel.

### 1.3 The Tests

Table 3 lists the tests. In `test_kernels.py` and `test_reference.py`, pytest makes a test for each kernel file of the
set, with an ID such as `test_kernel[2p-subtract_ring.subtract_ring]`.

**Table 3** The tests

| Test | What it checks |
|---|---|
| `python/tests/kernels/test_kernels.py` | Each kernel, run alone on the inputs of its file, gives the expected outputs within floating-point error. |
| `python/tests/kernels/test_reference.py` | The expected outputs equal the outputs of the reference of the kernel, which numpy, scipy or masknmf compute from the inputs of the file. It runs no kernel. |
| `python/tests/kernels/test_variants.py` | Each variant that the tuning can choose gives the expected outputs of the default kernel: `gram_loop.wgsl`, the unrolled kernels, `block_sketch` and `block_projection` without the loads of the next frames or rows, and `ring` with each tile of `RING_TILES`. |
| `python/tests/kernels/test_pipeline.py` | The end-to-end test: the pipeline on the raw crop gives the expected final output. |
| `js/tests/kernel_test.mjs` | Each kernel, run alone in Firefox with the `ComputeShader` of `gpu.js`, gives the expected outputs within floating-point error. |

`test_kernels.py` skips three cases on another GPU than that of the expected outputs: the subgroup size probe, whose
output is a property of the GPU, `gemm_nn` without subgroups of 64, and a kernel config that doesn't fit the limits of
the GPU. Firefox gives no subgroups, so `kernel_test.mjs` skips `gemm_nn`, `trace_statistics` and the subgroup size
probe.

### 1.4 Floating-Point Error

The outputs of a kernel must equal the expected outputs within floating-point error. Devices and compilers round
differently, so the tests never compare bits:

- Integers must be equal.
- A float may differ from its expected value by at most 1e-4 of the largest magnitude of the expected values of the
  binding, or by the tolerance of the reference of the kernel where it's larger. -0.0 equals 0.0.
- At most 0.1% of the values of a binding may differ by more. The rounding of a device can move a maximum to another
  value that is nearly equal, or round a value near a half integer the other way.
- 32-bit integers are also compared as float32, for the float32 values that kernels write into `array<u32>`.

`compare_outputs` of `replay.py` applies these rules. It gives None, or why the values differ:

```python
import numpy as np
from replay import compare_outputs

expected = np.array([1000.0, 2.0, -0.0], dtype=np.float32)
compare_outputs(np.array([1000.05, 2.0, 0.0], dtype=np.float32), expected, 1e-4)  # None: 0.05 is 5e-5 of 1000
compare_outputs(np.array([1000.2, 2.0, 0.0], dtype=np.float32), expected, 1e-4)
# '1 of 3 values differ, the most at 0: 1000.2 for 1000, by 2.000e-01, 2.00e-04 of the scale 1.000e+03'
compare_outputs(np.array([3, 5], dtype=np.uint32), np.array([3, 4], dtype=np.uint32), 1e-4)
# '1 of 2 values differ, at 1 5 for 4'

ones = np.ones(2000, dtype=np.float32)
changed = ones.copy()
changed[7] = 1.5
compare_outputs(changed, ones, 1e-4)  # None: 1 of 2,000 values differs, and 0.1% may
```

### 1.5 References

The reference of a kernel computes its outputs from the inputs of its file with numpy, scipy or masknmf, in float64,
from the definition of the operation, not by repeating the steps of the kernel. `references/` has a module for each
module of the package, and each module maps the kernels to their references:

```python
def get_subtract_ring(inputs: KernelInputs) -> dict[str, np.ndarray]:
    """out = V - q0 q1"""
    constants, before = inputs.constants, inputs.before
    rank, n4, ring_rank_padded = constants["rank"], constants["n4"], constants["ring_rank_padded"]
    v = before["v"][: rank * 4 * n4].reshape(rank, 4 * n4).astype(np.float64)
    q0 = before["q0"][: rank * ring_rank_padded].reshape(rank, ring_rank_padded).astype(np.float64)
    q1 = before["q1"][: ring_rank_padded * 4 * n4].reshape(ring_rank_padded, 4 * n4).astype(np.float64)
    out = before["out"].astype(np.float64)  # the values that the kernel doesn't write stay as they were
    out[: rank * 4 * n4] = (v - q0 @ q1).ravel()
    return {"out": out}


REFERENCES = {"subtract_ring.subtract_ring": Reference(get_subtract_ring, 1e-6)}
```

`KernelInputs` holds the values of the bindings before the dispatch, by name, the override constants with the defaults
of the code, and the grid. With a tolerance of 1e-6, each float may differ from the reference by at most 1e-6 of the
largest magnitude of the expected values of the binding. A binding whose values have different magnitudes, such as the
fields of a struct, can give a scale for each value. Where the kernel makes a free choice, the reference takes it from
the expected outputs: the sign of a column of a QR factorization at a zero pivot, the position of a maximum among values
within float32 rounding of it, and the int16 of a value within float32 rounding of a half integer.

### 1.6 The End-to-End Test

The pipeline makes free choices: the signs of the components of the compression and the order of the signals. Another
GPU rounds differently, and the iterations of the demixing make these differences larger. So `test_pipeline.py`
compares measures that don't depend on these choices:

- The relative Frobenius differences of $\mathbf{U}\mathbf{V}$, of the mean image and of the noise image must be at
  most 1e-3.
- The relative Frobenius difference of $\mathbf{A}\mathbf{C}^\top$ must be at most 5e-2.
- The number of signals must be equal.
- The signals are matched one to one by the cosine similarity of their footprints. Each pair of signals must have a
  footprint similarity of at least 0.9 and a trace correlation of at least 0.95.

The relative Frobenius difference of $\mathbf{U}\mathbf{V}$ from the expected $\mathbf{U}_e\mathbf{V}_e$ is

```math
\frac{\lVert \mathbf{U}\mathbf{V} - \mathbf{U}_e\mathbf{V}_e \rVert_F}{\lVert \mathbf{U}_e\mathbf{V}_e \rVert_F}
```

The test computes it from the products of the factors, $\mathbf{U}^\top\mathbf{U}_e$ and $\mathbf{V}\mathbf{V}_e^\top$,
without $\mathbf{U}\mathbf{V}$, which has $p \times T$ values.

The limits are the differences between two GPUs, with a margin. Table 4 gives the differences of the final output of the
RTX A1000 from the expected final output of the Radeon 780M, in the set "ci". There, 2 of the 2,797 components of the
compression of the 2p crop and 6 of the 3,632 components of the 1p crop have the other sign. The 1p crop gives the same
97 signals in the same order. The 2p crop gives the same 208 signals, but 123 of them have another index, and 2 of them
differ more than the others.

**Table 4** The differences of the final output of the RTX A1000 from that of the Radeon 780M, set "ci"

| Measure | 2p | 1p | Limit |
|---|---|---|---|
| Relative Frobenius difference of $\mathbf{U}\mathbf{V}$ | 1.0e-4 | 2.5e-4 | 1e-3 |
| Relative Frobenius difference of the mean image | 3.3e-6 | 4.6e-6 | 1e-3 |
| Relative Frobenius difference of the noise image | 3.2e-6 | 5.2e-5 | 1e-3 |
| Relative Frobenius difference of $\mathbf{A}\mathbf{C}^\top$ | 2.7e-2 | 9.4e-5 | 5e-2 |
| Lowest footprint similarity of the matched signals | 0.941 | 1.000 | 0.9 |
| Lowest trace correlation of the matched signals | 0.969 | 1.000 | 0.95 |

The test doesn't compare the other arrays of the `DemixingResults`. Some of them differ by more than floating-point
error even on the same GPU. In two runs on the full 1p crop on the Radeon 780M, the values of the mean of the standard
correlation image, near 1e-8, differed by up to 0.69 of the largest one: these values are sums that cancel.

### 1.7 The Files of the Tests

**Table 5** The files of the tests

| File | Role |
|---|---|
| `python/tests/kernels/conftest.py` | The option `--set`, the adapter of the tests, and a test for each kernel file. |
| `python/tests/kernels/kernel_data.py` | The test movies, their crops, the sets and the paths of the test data. |
| `python/tests/kernels/store.py` | Reads and writes the kernel files. |
| `python/tests/kernels/replay.py` | Runs the dispatch of a kernel file alone, and compares its outputs (`compare_outputs`). |
| `python/tests/kernels/pipeline_run.py` | Runs the pipeline of a movie on its raw frames, with 3 GiB of free GPU memory for the compressor. |
| `python/tests/kernels/references/` | The reference and the view of each kernel, in a module for each module of the package. |
| `python/tests/kernels/make_crops.py` | Cuts the crops from the movies of `data/`. |
| `python/tests/kernels/make_kernel_files.py` | Makes the kernel files and the expected final output of a set and a movie. |
| `python/tests/kernels/extra_steps.py` | Runs the kernels that the pipeline doesn't run, for `make_kernel_files.py`. |
| `python/tests/kernels/wgsl/` | Test kernels for the files that only other kernels include: `reductions.wgsl`, `random.wgsl` and `fft.wgsl`. |
| `python/tests/kernels/write_views.py` | Writes the views and the tolerances into the kernel files, for the browser. |
| `python/tests/kernels/view.py` | The viewer with fastplotlib. |
| `js/tests/kernel_test.mjs` | The test in the browser. |
| `js/tests/kernel_capture.mjs` | Makes the kernel files of the kernels that only the browser version runs. |
| `js/tests/kernels/` | The pages of the test and of the viewer in the browser, and the modules that they use. |

## 2. Running the Tests

Run all the commands from the root of the repository.

### 2.1 Requirements

- The test data in `data/kernel_tests/`. Section 4 tells how to make it.
- Python with the package and its dependencies, masknmf, fastplotlib, pytest, h5py, tifffile and scipy.
- For the test and the viewer in the browser: a Firefox with WebGPU. In `js/`, run `npm install`, then
  `npx playwright install firefox`.

### 2.2 Choosing the GPU

The tests run on one of the adapters of fastplotlib. This command lists them with their indices:

```
PYTHONPATH=python python -c "import fastplotlib as fpl; [print(i, a.summary) for i, a in enumerate(fpl.enumerate_adapters())]"
```

For example:

```
0 AMD Radeon 780M (RADV PHOENIX) (IntegratedGPU) via Vulkan
1 NVIDIA RTX A1000 6GB Laptop GPU (DiscreteGPU) via Vulkan
```

The variable `KERNEL_TESTS_ADAPTER` gives the index of the adapter of the tests, 0 by default.

### 2.3 The Python Tests

```
PYTHONPATH=python KERNEL_TESTS_ADAPTER=0 pytest python/tests/kernels                     # the set ci
PYTHONPATH=python KERNEL_TESTS_ADAPTER=0 pytest python/tests/kernels --set full          # the set full
PYTHONPATH=python pytest python/tests/kernels/test_kernels.py -k "2p and subtract_ring"  # one kernel
PYTHONPATH=python pytest python/tests/kernels/test_pipeline.py                           # the end-to-end test
```

A failure names the dispatch, the binding and the number of values that differ, with the largest difference of floats
or the first integer that differs. Table 6 gives the time of all the tests.

**Table 6** The time of the Python tests

| Set | Radeon 780M | RTX A1000 | RTX 3080 |
|---|---|---|---|
| ci | 200 s | 207 s | 393 s |
| full | 486 s | 492 s | |

The end-to-end test takes 32 s of the set "ci" on the Radeon 780M, and about 80 s for each movie of the set "full". The
set "full" runs the pipeline on all the frames of the crops. Run it on one GPU at a time, with no other GPU work: two of
these runs at once hung the development laptop.

### 2.4 The Test in the Browser

```
KERNELS=data/kernel_tests/kernels/ci/2p POWER=low-power node js/tests/kernel_test.mjs
```

- `KERNELS` is a folder of kernel files: `ci/2p`, `ci/1p`, `full/2p` or `full/1p` of `data/kernel_tests/kernels/`.
- `POWER` chooses the adapter of Firefox, `high-performance` (the default) or `low-power`. On a laptop with two GPUs,
  `low-power` usually gives the integrated GPU.
- The test opens a Firefox window. On Linux without a display, start it with `xvfb-run -a -s "-screen 0 1920x1080x24"`.

The test writes a line for each kernel file and exits with code 1 if a check fails:

```
ok   a_downsample.a_downsample dispatch_61: within float error
skip gemm_nn.gemm_nn dispatch_61: the kernel needs subgroups, which the device does not have
ok   no errors of the page
all checks passed
```

A folder of the set "ci" took about 110 s, on the Radeon 780M and on the RTX A1000.

## 3. Viewing a Kernel

### 3.1 With fastplotlib

```
PYTHONPATH=python python python/tests/kernels/view.py --movie 2p --kernel subtract_ring.subtract_ring --set ci --adapter 0
```

`--kernel` is the name of a kernel file without `.h5`, and `ls data/kernel_tests/kernels/ci/2p` lists them.
`--adapter` is the index of the adapter that runs the kernel. The viewer runs the kernel, prints the comparison of each
output with its expected values, and opens a window with a row of subplots for each binding. Table 7 lists the columns.

**Table 7** The columns of the viewer

| Column | Values of the binding |
|---|---|
| before | The values before the dispatch, the input. |
| expected | The expected output. |
| output | The output of the run on this GPU. |
| output - expected | The difference, in a colormap whose middle is 0. |
| reference | The output of the reference of the kernel, for a kernel with a reference. |

The views of `references/` give the layout of each binding: images with a slider, an image, lines, a line or values. A
binding without a view is a line of its values.

### 3.2 In the Browser

1. Serve the root of the repository: `python3 -m http.server 8888 --bind 127.0.0.1`.
2. Open `http://localhost:8888/js/tests/kernels/viewer.html?power=low-power` in Firefox. `power` chooses the adapter, as
   `POWER` of the test in the browser.
3. Click "Browse…" and select the files of a folder, for example all the files of `data/kernel_tests/kernels/ci/2p`.
4. Choose a kernel in the menu.

The page shows each binding before the dispatch and its expected values, with the colorbar and the line plots of the
browser version. Then it runs the kernel and adds the values after the run and their difference from the expected
values. It has no reference. An image with a side of more than 4,096 pixels shows only one row or column in n, and its
label gives n.

## 4. Making the Test Data

Make the test data again after a change that changes the results of a kernel or of the pipeline. The tests compare the
outputs with the files, so such a change makes them fail. If the code of a kernel differs from the code of its file,
`test_kernels.py` adds "the kernel changed since the expected outputs were made" to the failure.

1. Cut the crops from the movies of `data/`, once:

   ```
   PYTHONPATH=python python python/tests/kernels/make_crops.py [2p] [1p]
   ```

2. Make the kernel files and the expected final output of each set and movie, all on one GPU:

   ```
   PYTHONPATH=python python python/tests/kernels/make_kernel_files.py --set ci --movie 2p --adapter 0
   ```

   It deletes the kernel files of the set and the movie first, also those of the browser-only kernels.

3. Make the kernel files of the kernels that only the browser version runs, on the same GPU:

   ```
   MOVIE=2p GPU=amd_radeon_780m_radv_phoenix SET=ci POWER=low-power node js/tests/kernel_capture.mjs
   ```

   `GPU` gives the attribute `gpu` of the files, because Firefox doesn't give the name of the device. Give the name that
   `make_kernel_files.py` writes: the name of the device in lowercase, with `_` between the words.

4. Write the views and the tolerances into the files of the set:

   ```
   PYTHONPATH=python python python/tests/kernels/write_views.py --set ci
   ```

`make_kernel_files.py` runs the pipeline on the raw crop several times. The first run uses the kernel config of the
adapter and writes the final output. The next runs record the dispatches, with the original kernel files instead of the
variants of the tuning. A run counts the dispatches of each kernel and the bytes of their copies, and the next run
records the middle one of the dispatches of each kernel whose copies hold at most 1 GiB. A dispatch whose copies don't
fit in the GPU memory is recorded in a later run, in at most three runs. After the pipeline, `extra_steps.py` runs the
kernels that the pipeline doesn't run on the crops: `SpMVImage`, `qr` and `jacobi_eigh`, the local correlation image
without subgroups, the bit check and the hardware probes of the tuner, the kernels of the figures of `docs/pipeline.md`
with `matvec` and `signal_trace`, `temporal_hals_cumulator`, the test kernels of `wgsl/`, and a compression of the first
1,000 frames with a motion corrector.

The compressor lays out the movie in the free GPU memory, which differs from run to run. So `pipeline_run.py` gives it
3 GiB of free GPU memory, in every run and in the end-to-end test, and all the runs have the same dispatches.

`kernel_capture.mjs` runs the page `js/index.html` through its UI on the crop, from the motion correction to the
demixing, and records the dispatches as `make_kernel_files.py` does. Table 8 gives the times on the Radeon 780M.

**Table 8** The time of the test data on the Radeon 780M

| Set | Movie | `make_kernel_files.py` | `kernel_capture.mjs` |
|---|---|---|---|
| ci | 2p | 187 s | 67 s |
| ci | 1p | 150 s | 74 s |
| full | 2p | 570 s | |
| full | 1p | 553 s | |

## 5. GitHub Actions

The workflow `.github/workflows/kernel-tests.yml` runs the tests of the set "ci": `test_reference.py`, then
`test_kernels.py`, `test_variants.py` and `test_pipeline.py` with lavapipe, Mesa's Vulkan driver on the CPU. It
downloads the test data from the assets of the release `kernel-tests-ci` of the repository: a tar archive of the crops,
the kernel files and the final outputs of the set "ci". An asset holds at most 2 GiB, so the archive is in parts. These
commands make the release:

```
cd data/kernel_tests
tar -cf - crops/2p_ci.tif crops/1p_ci.tif kernels/ci pipeline/ci | split -b 1900M - kernel-tests-ci.tar.part
gh release create kernel-tests-ci kernel-tests-ci.tar.part* --title "Kernel test data" --notes "the set ci"
```

To replace the test data, delete the release with `gh release delete kernel-tests-ci --cleanup-tag --yes`, then make it
again.
