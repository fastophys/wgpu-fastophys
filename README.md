# wgpu-fastophys

Very fast optical physiology analysis using highly optimized GPU kernels written in WGSL so it runs on [wgpu](https://github.com/gfx-rs/wgpu). Run an entire calcium imaging motion correction & source extraction pipeline in seconds, even on an integrated GPU!

Static web app at: https://fast-ophys.org/

This is essentially a wgpu implementation of [fastophys](https://github.com/fastophys/fastophys) which is originally written using torch to target CUDA. We don't cover the full extent of features in [fastophys](https://github.com/fastophys/fastophys) yet, but that is the goal.

## Overview

This is a summary of the full pipeline:

<img width="1362" height="203" alt="image" src="https://github.com/user-attachments/assets/320b79da-41d2-4c79-8742-88bb5acef3bf" />

We basically created optimized fused kernels wherever we can, and by efficiently implementing sparse operations. For example, the first sketching step for compression:

<img width="895" height="500" alt="image" src="https://github.com/user-attachments/assets/d04cd8de-3a50-4721-ba29-dfe6de546893" />

## License

Free for noncommercial use, including academic research, under the [PolyForm Noncommercial License 1.0.0](LICENSE). The deconvolution, a port of [oasis](https://github.com/j-friedrich/OASIS), is under the GPL-3.0: [NOTICE](NOTICE) lists its files.
