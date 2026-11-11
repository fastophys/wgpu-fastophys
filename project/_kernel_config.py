"""
The parameters of the kernels that depend on the GPU, from a yaml file per GPU in configs/: 780m.yaml for the Radeon
780M, rtx3080.yaml for the RTX 3080. select_adapter loads one, 780m.yaml by default.
"""

from dataclasses import dataclass
from pathlib import Path

import yaml

CONFIG_DIR = Path(__file__).parent / "configs"


@dataclass(frozen=True)
class GramConfig:
    max_invocations_per_workgroup: int


@dataclass(frozen=True)
class MaximinConfig:
    max_segment_frames: int


@dataclass(frozen=True)
class SubtractTrendConfig:
    traces_per_invocation: int


@dataclass(frozen=True)
class SplineCoefficientsConfig:
    two_passes: bool


@dataclass(frozen=True)
class HALSConfig:
    partials_wg_size: int
    partials_superblock_size: int
    diff_chunk4: int
    temporal_hals_wg_size: int


@dataclass(frozen=True)
class KernelConfig:
    """the sections of a kernel config file, see configs/780m.yaml"""

    gram: GramConfig
    maximin: MaximinConfig
    subtract_trend: SubtractTrendConfig
    spline_coefficients: SplineCoefficientsConfig
    hals: HALSConfig
    # shader files that replace those of the repo, by file name
    shaders: dict[str, str]


def load_kernel_config(path: str | Path) -> KernelConfig:
    """the kernel config of a yaml file: every key is required, unknown keys and shader files that do not exist raise"""
    sections = yaml.safe_load(Path(path).read_text())
    names = {"gram", "maximin", "subtract_trend", "spline_coefficients", "hals", "shaders"}
    if not isinstance(sections, dict) or set(sections) != names:
        raise ValueError(f"{path}: the sections must be {sorted(names)}")
    shaders = sections["shaders"] or {}
    for filename in (*shaders, *shaders.values()):
        if not Path(__file__).parent.joinpath(filename).is_file():
            raise ValueError(f"{path}: no shader file {filename}")
    try:
        return KernelConfig(
            gram=GramConfig(**sections["gram"]),
            maximin=MaximinConfig(**sections["maximin"]),
            subtract_trend=SubtractTrendConfig(**sections["subtract_trend"]),
            spline_coefficients=SplineCoefficientsConfig(**sections["spline_coefficients"]),
            hals=HALSConfig(**sections["hals"]),
            shaders=dict(shaders),
        )
    except TypeError as e:
        raise ValueError(f"{path}: {e}") from e


_kernel_config = load_kernel_config(CONFIG_DIR / "780m.yaml")


def set_kernel_config(path: str | Path):
    """use the kernel config of a yaml file for the kernels created from now on"""
    global _kernel_config
    _kernel_config = load_kernel_config(path)


def get_kernel_config() -> KernelConfig:
    """the kernel config of select_adapter, configs/780m.yaml before it is called"""
    return _kernel_config
