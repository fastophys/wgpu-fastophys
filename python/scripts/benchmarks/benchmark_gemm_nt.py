"""
Benchmark of the examples of out = A B^T with A and B [n, n]: gemm_nt_naive.wgsl, every operand read from the storage
buffers, gemm_nt_workgroup.wgsl, tiles of A and B staged in workgroup memory, and gemm_nt_workgroup_register.wgsl, the
same with a 4 x 4 register tile per invocation. Each dispatch is submitted alone and timed on the GPU with timestamps at
the beginning and end of its compute pass, as many times as fit in about a second (3 at least, 100 at most). A kernel
is skipped at a size when its time extrapolated from the previous size is above max_dispatch_ms: on the GPU that
drives the display, a dispatch that long freezes it. The throughput counts 2 n^3 flops and is compared to the float32
throughput of independent FMA chains on the same device, the error is that of 64 rows of out against float64. The
results are appended to results/benchmark_gemm_nt.csv.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pygfx

import fastplotlib as fpl

from w_fastophys.core import select_adapter
from w_fastophys.core._gpu import (
    load_shader,
    create_buffer,
    create_empty_buffer,
    read_buffer,
    set_constants_and_resources,
)
from w_fastophys.core._roofline import measure_fma_throughput, time_compute_passes

adapter = fpl.enumerate_adapters()[0]
print(adapter.info.device)
select_adapter(adapter)
pygfx.renderers.wgpu.enable_wgpu_features("timestamp-query")
device = pygfx.renderers.wgpu.get_shared().device

sizes = [256, 512, 1024, 4096, 8196]
max_dispatch_ms = 1000.0
# the side of the tile of out of a workgroup
kernels = pd.DataFrame(
    [
        {"kernel": "gemm_nt_naive", "tile": 16},
        {"kernel": "gemm_nt_workgroup", "tile": 16},
        {"kernel": "gemm_nt_workgroup_register", "tile": 64},
    ]
)

fma_throughput = measure_fma_throughput()
print(f"FMA throughput: {fma_throughput:.2f} TFLOP/s")

rng = np.random.default_rng(0)
results = []
# the size and mean time of the last run of each kernel
last_run = {}
for n in sizes:
    A = rng.standard_normal((n, n), dtype=np.float32)
    B = rng.standard_normal((n, n), dtype=np.float32)
    rows = rng.choice(n, 64, replace=False)
    expected = A[rows].astype(np.float64) @ B.astype(np.float64).T

    buffers = {0: create_buffer(device, A), 1: create_buffer(device, B), 2: create_empty_buffer(device, 4 * n * n)}
    for case in kernels.itertuples():
        if case.kernel in last_run:
            last_n, last_ms = last_run[case.kernel]
            if last_ms * (n / last_n) ** 3 > max_dispatch_ms:
                print(f"skipped {case.kernel} at n = {n}: about {last_ms * (n / last_n) ** 3:.0f} ms per dispatch")
                continue

        shader = load_shader(f"{case.kernel}.wgsl")
        set_constants_and_resources(shader, {"M": n, "N": n, "K": n}, buffers)
        n_tiles = -(-n // case.tile)

        def record(encoder):
            shader.encode(encoder, n_tiles, n_tiles)

        # warm up, compiles the pipeline, its time sets the number of repeats
        first_ms = time_compute_passes(record)[1]
        n_repeats = int(np.clip(1000.0 / first_ms, 3, 100))
        times = np.array([time_compute_passes(record)[1] for _ in range(n_repeats)])
        last_run[case.kernel] = (n, times.mean())

        out = read_buffer(buffers[2], np.float32, (n, n))
        tflops = 2 * n**3 / (times.mean() / 1e3) / 1e12
        results.append(
            {
                "device": adapter.info.device,
                "kernel": case.kernel,
                "n": n,
                "repeats": n_repeats,
                "mean": times.mean(),
                "median": np.median(times),
                "std": times.std(),
                "min": times.min(),
                "max": times.max(),
                "tflops": tflops,
                "efficiency": tflops / fma_throughput,
                "max-error": np.abs(out[rows] - expected).max() / np.abs(expected).max(),
            }
        )

df = pd.DataFrame(results)
print(df.to_string(index=False))

path = Path(__file__).parent.joinpath("results", "benchmark_gemm_nt.csv")
df.to_csv(path, index=False, mode="a", header=not path.is_file())
