"""
The variants of the kernels that a tuning can choose (tuning.py), in place of a file, of override constants or of the
tile of the generated ring kernel: on the inputs of the file of the default kernel, each gives the expected outputs of
the file within float error (compare_outputs of replay.py).
"""

from dataclasses import dataclass, field, replace

import pygfx
import pytest
import wgpu

from w_fastophys.tuning import RING_TILES

from kernel_data import MOVIES, get_kernel_path, list_kernel_files
from references import REFERENCES
from replay import RELATIVE_TOLERANCE, compare_outputs, replay
from store import Dispatch, read_dispatches


@dataclass(frozen=True)
class Variant:
    """
    a variant of the kernel kernel: the file in place of its file, override constants in place of its own, or the tile
    of the generated ring kernel in place of its tile
    """

    kernel: str
    file: str | None = None
    constants: dict = field(default_factory=dict)
    tile: tuple[int, int] | None = None

    def __str__(self) -> str:
        if self.file is not None:
            return f"{self.kernel}-{self.file}"
        if self.tile is not None:
            return f"{self.kernel}-{self.tile[0]}x{self.tile[1]}"
        return f"{self.kernel}-{'-'.join(f'{name}={value}' for name, value in self.constants.items())}"

    def apply(self, dispatch: Dispatch) -> Dispatch:
        """dispatch with the variant in place of the default"""
        kernel = dict(dispatch.kernel)
        grid = dispatch.grid
        if self.file is not None:
            kernel["composition"] = [self.file if name == kernel["file"] else name for name in kernel["composition"]]
        if self.tile is not None:
            kernel["generator"] = {**kernel["generator"], "tile": list(self.tile)}
            width, height = dispatch.constants["width"], dispatch.constants["height"]
            grid = (-(-width // self.tile[0]), -(-height // self.tile[1]), grid[2])
        return replace(dispatch, kernel=kernel, grid=grid, constants={**dispatch.constants, **self.constants})


VARIANTS = (
    Variant("gram.gram", file="gram_loop.wgsl"),
    Variant("cell_spmm_t.cell_spmm_t", file="cell_spmm_t_unrolled.wgsl"),
    Variant("trace_statistics.trace_statistics", file="trace_statistics_unrolled.wgsl"),
    Variant("trace_statistics_workgroup.trace_statistics_workgroup", file="trace_statistics_workgroup_unrolled.wgsl"),
    Variant("block_products.block_sketch", constants={"prefetch_words": False}),
    Variant("block_products.block_projection", constants={"prefetch_rows": False}),
    *(Variant("generated.ring", tile=tile) for tile in RING_TILES),
)


@pytest.mark.parametrize("variant", VARIANTS, ids=str)
@pytest.mark.parametrize("movie", list(MOVIES))
def test_variant(movie, variant, kernel_tests):
    if variant.kernel not in list_kernel_files(kernel_tests.set_name, movie):
        pytest.skip(f"no file of {variant.kernel}")
    dispatches = read_dispatches(get_kernel_path(kernel_tests.set_name, movie, variant.kernel), variant.kernel)
    expected_gpu = dispatches[0].kernel["gpu"]
    if variant.tile is not None:
        limits = pygfx.renderers.wgpu.get_shared().device.limits
        max_width = min(limits["max-compute-workgroup-size-x"], limits["max-compute-invocations-per-workgroup"])
        if variant.tile[0] > max_width:
            pytest.skip(f"the tile {variant.tile} is wider than a workgroup of the device")
    tolerance = max(RELATIVE_TOLERANCE, REFERENCES[variant.kernel].tolerance if variant.kernel in REFERENCES else 0.0)
    failures = []
    for dispatch in dispatches:
        try:
            outputs = replay(variant.apply(dispatch))
        except wgpu.GPUError as error:
            if expected_gpu == kernel_tests.gpu:
                raise
            pytest.skip(f"the kernel config of {expected_gpu} does not fit this device: {error}")
        for index, values in outputs.items():
            binding = dispatch.bindings[index]
            reason = compare_outputs(values, binding.after, tolerance)
            if reason is not None:
                failures.append(f"dispatch {dispatch.index}, binding {index} ({binding.name}): {reason}")
    assert not failures, "\n".join(failures)
