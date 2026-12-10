"""
Writes the views and the tolerances of the references (references/) into the kernel files of a set (store.py), for the
viewers and the tests that do not run Python, such as those of the browser: the attribute "view" of each binding that
has a view, the JSON of its View, and the attribute "tolerance" of each kernel with a reference, the tolerance of
test_kernels.py.

Usage, from the root of the repository, with python/ on PYTHONPATH, after make_kernel_files.py and
js/tests/kernel_capture.mjs:
    python python/tests/kernels/write_views.py [--set ci]
"""

import argparse
import dataclasses
import json
from pathlib import Path

import h5py

from kernel_data import MOVIES, SETS, get_kernel_path, list_kernel_files
from references import REFERENCES, VIEWS
from references.common import KernelInputs
from replay import RELATIVE_TOLERANCE
from store import read_dispatches


def write_views(path: Path, kernel: str):
    """the attribute view of each binding with a view of the dispatches of the file path of kernel"""
    for dispatch in read_dispatches(path, kernel):
        views = VIEWS[kernel](KernelInputs(dispatch))
        with h5py.File(path, "r+") as file:
            group = file["kernels"][kernel][f"dispatch_{dispatch.index}"]
            for binding in dispatch.bindings.values():
                attrs = group[f"binding_{binding.index}"].attrs
                if binding.name in views:
                    attrs["view"] = json.dumps(dataclasses.asdict(views[binding.name]))
                elif "view" in attrs:
                    del attrs["view"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--set", choices=list(SETS), default="ci")
    set_name = parser.parse_args().set
    for movie in MOVIES:
        for kernel in list_kernel_files(set_name, movie):
            path = get_kernel_path(set_name, movie, kernel)
            if kernel in VIEWS:
                write_views(path, kernel)
            if kernel in REFERENCES:
                with h5py.File(path, "r+") as file:
                    file["kernels"][kernel].attrs["tolerance"] = max(RELATIVE_TOLERANCE, REFERENCES[kernel].tolerance)
