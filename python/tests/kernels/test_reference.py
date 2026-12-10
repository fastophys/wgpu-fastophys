"""
The expected outputs in the file of each kernel are the values of its reference (references/) on the inputs of the
file, within the tolerance of the reference: a test on the CPU, without a GPU.
"""

import numpy as np
import pytest

from kernel_data import get_kernel_path
from references import REFERENCES
from references.common import KernelInputs
from replay import compare
from store import read_dispatches


def get_fields(
    values: np.ndarray, expected: np.ndarray, scales: np.ndarray | None
) -> list[tuple[str, np.ndarray, np.ndarray, np.ndarray | None]]:
    """
    the arrays to compare of a binding, with their label: each field of a structured expected in the words of values,
    else values, as float32 for a float expected and 32-bit integer values (an array<u32> that the kernel bitcasts)
    """
    if expected.dtype.names is not None:
        values = values.view(expected.dtype)
        return [
            (f", field {field}", values[field], expected[field], None if scales is None else scales[field])
            for field in expected.dtype.names
        ]
    if values.dtype.kind in "iu" and expected.dtype.kind == "f":
        values = values.view(np.float32)
    return [("", values, expected, scales)]


def test_reference(movie, kernel, kernel_tests):
    reference = REFERENCES.get(kernel)
    if reference is None:
        pytest.skip(f"{kernel} has no reference")
    failures = []
    for dispatch in read_dispatches(get_kernel_path(kernel_tests.set_name, movie, kernel), kernel):
        inputs = KernelInputs(dispatch)
        for name, expected in reference.compute(inputs).items():
            expected, scales = expected if isinstance(expected, tuple) else (expected, None)
            scales = None if scales is None else np.ravel(scales)
            fields = get_fields(inputs.after[name], np.ravel(expected), scales)
            for label, values, field_expected, field_scales in fields:
                reason = compare(values, field_expected, reference.tolerance, field_scales)
                if reason is not None:
                    failures.append(f"dispatch {dispatch.index}, binding {name}{label}: {reason}")
    assert not failures, "\n".join(failures)
