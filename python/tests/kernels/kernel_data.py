"""
The data of the kernel tests: a crop of each of the two test movies, in two sets of frames; the file of each kernel,
with the inputs and the expected outputs of one of its dispatches in the pipeline on a crop (store.py); and the
expected final output of the pipeline on each crop. The set "ci" has the first 1,000 frames of each crop, for the tests
on GitHub Actions, and the set "full" all the frames, for the tests on a local GPU. The data is in data/kernel_tests/ of
the repository, which git ignores.
"""

import re
from dataclasses import dataclass
from pathlib import Path

import wgpu

REPOSITORY = Path(__file__).resolve().parents[3]
CROPS_DIR = REPOSITORY / "data" / "kernel_tests" / "crops"
KERNEL_FILES_DIR = REPOSITORY / "data" / "kernel_tests" / "kernels"
PIPELINE_DIR = REPOSITORY / "data" / "kernel_tests" / "pipeline"

# the frames of each set, None for all the frames of the movie
SETS = {"ci": 1000, "full": None}


@dataclass(frozen=True)
class Movie:
    """a test movie: its raw file in data/, the rows and columns of its crop, its frame rate and its pipeline"""

    name: str
    source: str
    rows: tuple[int, int]
    cols: tuple[int, int]
    frame_rate: float
    pipeline: str


# The cells of U of the Python version (CompressionBuffers) have the side of the greatest common divisor of the block
# starts, the block sizes and the sides of the field of view, a multiple of 4. The 1p crop has 352 rows, not 350, for
# cells of 16 x 16 pixels; the 2p crop has cells of 4 x 4
MOVIES = {
    "2p": Movie("2p", "ek350_250610_00001.tif", (0, 300), (100, 500), 19.6568, "two-photon"),
    "1p": Movie("1p", "concat_1p.tiff", (200, 552), (150, 550), 20.0, "one-photon"),
}


def get_crop_path(movie: str, set_name: str) -> Path:
    """the TIFF file of the crop of movie in the set set_name"""
    return CROPS_DIR / f"{movie}_{set_name}.tif"


def get_gpu_name(adapter: wgpu.GPUAdapter) -> str:
    """the name of the GPU of adapter: its device name in lowercase, with _ between words"""
    return re.sub(r"[^a-z0-9]+", "_", adapter.info["device"].lower()).strip("_")


def get_kernel_path(set_name: str, movie: str, kernel: str) -> Path:
    """the HDF5 file of kernel, <file stem>.<entry point>, on the crop of movie in the set set_name (store.py)"""
    return KERNEL_FILES_DIR / set_name / movie / f"{kernel}.h5"


def list_kernel_files(set_name: str, movie: str) -> list[str]:
    """the kernels that have a file on the crop of movie in the set set_name"""
    return sorted(path.stem for path in (KERNEL_FILES_DIR / set_name / movie).glob("*.h5"))


def get_pipeline_path(set_name: str, movie: str) -> Path:
    """the HDF5 file of the expected final output of the pipeline on the crop of movie in the set set_name"""
    return PIPELINE_DIR / set_name / f"{movie}.h5"
