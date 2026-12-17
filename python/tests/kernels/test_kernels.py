"""
Each kernel, run alone on the inputs of its file (replay.py), gives the expected outputs of the file within float error
(compare_outputs): within RELATIVE_TOLERANCE, or the tolerance of the reference of the kernel if it is larger, for the
kernels whose float32 rounding grows, such as with near-equal eigenvalues. The expected outputs come from one GPU (the
attribute "gpu" of the kernel): another device may not have the properties, the subgroup size or the limits of the
kernel config of that GPU.
"""

import pytest
import wgpu

from w_fastophys.core._gpu import get_subgroup_size

from kernel_data import get_kernel_path
from references import REFERENCES
from replay import DEVICE_KERNELS, RELATIVE_TOLERANCE, SUBGROUP_SIZES, compare_outputs, is_changed, replay
from store import read_dispatches


def test_kernel(movie, kernel, kernel_tests):
    dispatches = read_dispatches(get_kernel_path(kernel_tests.set_name, movie, kernel), kernel)
    expected_gpu = dispatches[0].kernel["gpu"]
    same_gpu = expected_gpu == kernel_tests.gpu
    if not same_gpu and kernel in DEVICE_KERNELS:
        pytest.skip(f"{kernel} gives a property of {expected_gpu}")
    if SUBGROUP_SIZES.get(kernel, get_subgroup_size()) != get_subgroup_size():
        pytest.skip(f"{kernel} needs subgroups of {SUBGROUP_SIZES[kernel]}, which this device does not have")
    tolerance = max(RELATIVE_TOLERANCE, REFERENCES[kernel].tolerance if kernel in REFERENCES else 0.0)
    failures = []
    for dispatch in dispatches:
        try:
            outputs = replay(dispatch)
        except wgpu.GPUError as error:
            if same_gpu:
                raise
            pytest.skip(f"the kernel config of {expected_gpu} does not fit this device: {error}")
        for index, values in outputs.items():
            binding = dispatch.bindings[index]
            reason = compare_outputs(values, binding.after, tolerance)
            if reason is not None:
                failures.append(f"dispatch {dispatch.index}, binding {index} ({binding.name}): {reason}")
    if failures and is_changed(dispatches[0].kernel):
        failures.append("the kernel changed since the expected outputs were made")
    assert not failures, "\n".join(failures)
