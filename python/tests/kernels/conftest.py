"""
The options of the kernel tests and the adapter that they run on.

    --set: the set of the test data, "ci" (by default) or "full", see kernel_data.py

The tests run on the KERNEL_TESTS_ADAPTER-th of fastplotlib's adapters (0 by default, in the order of
VK_ICD_FILENAMES). The outputs must equal the expected ones within float error (see test_kernels.py), on the GPU of the
expected outputs as on another device, as on GitHub Actions.

Usage, from the root of the repository: PYTHONPATH=python pytest python/tests/kernels [--set ci]
"""

import os
from dataclasses import dataclass

import pytest

import fastplotlib as fpl
from w_uphoria.core import select_adapter

from kernel_data import MOVIES, SETS, get_gpu_name, list_kernel_files


@dataclass(frozen=True)
class KernelTests:
    """the set of the test data and the GPU of the tests"""

    set_name: str
    gpu: str


def pytest_addoption(parser):
    parser.addoption("--set", choices=list(SETS), default="ci", help="the set of the test data")


def pytest_configure(config):
    adapter = fpl.enumerate_adapters()[int(os.environ.get("KERNEL_TESTS_ADAPTER", "0"))]
    select_adapter(adapter)
    config.kernel_tests = KernelTests(set_name=config.getoption("--set"), gpu=get_gpu_name(adapter))


@pytest.fixture(scope="session")
def kernel_tests(request) -> KernelTests:
    return request.config.kernel_tests


def pytest_generate_tests(metafunc):
    """a test per movie and kernel file of the set, for the tests with the arguments movie and kernel"""
    if not {"movie", "kernel"} <= set(metafunc.fixturenames):
        return
    set_name = metafunc.config.kernel_tests.set_name
    cases = [(movie, kernel) for movie in MOVIES for kernel in list_kernel_files(set_name, movie)]
    metafunc.parametrize(("movie", "kernel"), cases, ids=[f"{movie}-{kernel}" for movie, kernel in cases])
