"""The adapter of the computations: its limits, its features and its kernel config"""

import atexit
import ctypes
import os

import wgpu
import pygfx
import fastplotlib as fpl

from ._kernel_config import load_kernel_config, save_kernel_config, set_kernel_config


def keep_driver_libraries():
    """
    Marks the NVIDIA driver libraries that the process mapped as never unloaded (RTLD_NODELETE). At the exit of the
    process, the exit handler of libEGL_nvidia unloads the libraries that it loaded, while a thread of the driver can
    still run their code: with driver 575 on the RTX A1000, about two exits in three crashed with a segmentation fault.
    Registered with atexit by select_adapter, so that it runs after the driver has loaded all its libraries and before
    the exit handlers of the C libraries.
    """
    if not os.path.exists("/proc/self/maps"):
        return
    with open("/proc/self/maps") as maps:
        paths = {line.split()[-1] for line in maps if "libnvidia-" in line or "libEGL_nvidia" in line}
    for path in paths:
        try:
            # RTLD_NOLOAD: only a library that is loaded
            ctypes.CDLL(path, mode=os.RTLD_NOW | os.RTLD_NOLOAD | os.RTLD_NODELETE)
        except OSError:
            pass


def select_adapter(adapter: wgpu.GPUAdapter, tune: bool = False):
    """
    Select the adapter used by fastplotlib, request the buffer size limits needed to store the
    compression results, the workgroup size limits of trace_statistics.wgsl (1024 invocations), the
    subgroups feature if the adapter has it (see ``get_subgroup_size``) and the timestamps of the
    tuner, and use the kernel config of the adapter (see _kernel_config.py): the stored one, or one
    that the tuner measures and stores if there is none or tune is true (see tuning.py), and keep
    the libraries of the driver loaded at the exit (see ``keep_driver_libraries``).
    Must be called before any fastplotlib Figure is created.
    """
    atexit.register(keep_driver_libraries)
    fpl.select_adapter(adapter)
    pygfx.renderers.wgpu.set_wgpu_limits(
        **{
            limit: adapter.limits[limit]
            for limit in (
                "max-storage-buffer-binding-size",
                "max-buffer-size",
                "max-storage-buffers-per-shader-stage",
                "max-compute-invocations-per-workgroup",
                "max-compute-workgroup-size-x",
            )
        }
    )
    # wgpu-native has subgroups as the native feature "subgroup", a preferred feature is enabled if the adapter has it
    wgpu.preconfigure_default_device("select_adapter", preferred_features={"subgroup", "timestamp-query"})
    config = None if tune else load_kernel_config(adapter)
    if config is None:
        # imported here, since the tuner imports the steps, which import core
        from ..tuning import tune_kernel_config

        config = tune_kernel_config()
        save_kernel_config(adapter, config)
    set_kernel_config(config)
