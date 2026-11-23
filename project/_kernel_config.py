"""
The parameters of the kernels that depend on the GPU, in the KernelConfig of the adapter of select_adapter. The tuner
measures them on an adapter and stores its config in configs/tuned/, a yaml file per adapter key. Without a stored
config, the parameters are the values of the kernels before the tuning, bounded by the limits of the device.
"""

import hashlib
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

import wgpu
import yaml

TUNED_DIR = Path(__file__).parent / "configs" / "tuned"
# part of the adapter key, changed when a kernel or a list of candidates of the tuner changes, so that the configs of
# older tunings are not used
TUNING_VERSION = 3
# the segment length of maximin.wgsl at most without tuned values: 1536 was the fastest on the Radeon 780M for windows
# of 221 and 441 frames
DEFAULT_SEGMENT_FRAMES = 1536


@dataclass(frozen=True)
class TunedSegment:
    """the fastest segment length of maximin.wgsl that the tuner measured for a layout, a window and a frame count"""

    tiled: bool
    window: int
    n_frames: int
    segment_frames: int


def get_equal_segment_frames(n_frames: int, max_frames: int) -> int:
    """the length of the fewest equal segments of at most max_frames frames that cover n_frames frames"""
    return -(-n_frames // -(-n_frames // max_frames))


@dataclass(frozen=True)
class KernelConfig:
    """the parameters of the kernels that depend on the GPU, by default the values before the tuning"""

    # the tuned segment lengths of maximin.wgsl, see get_segment_frames
    maximin_segments: tuple[TunedSegment, ...] = ()
    # traces of an invocation of the kernel that subtracts the spline trends from traces in rows: 1 for
    # subtract_trend.wgsl, 4 for subtract_trend_rows.wgsl. Traces in tiles always use subtract_trend.wgsl
    subtract_trend_traces_per_invocation: int = 1
    # the coefficients of the spline trends: false for the GEMM, true for the two passes of spline_coefficients.wgsl
    spline_two_passes: bool = False
    # invocations in a workgroup of gram.wgsl at most, None for the device limit, see Gram.supports
    gram_max_invocations: int | None = None
    # the kernel of the ring term of HALS, "gemm_nn" (subgroups of 64 only) or "gemm_nt", None for gemm_nn with
    # subgroups of 64
    ring_term_kernel: str | None = None
    # shader files that replace those of this directory, by file name, see load_shader
    shaders: dict[str, str] = field(default_factory=dict)
    # the hardware values that the tuner measured, see _tuning.py
    hardware: dict = field(default_factory=dict)
    # the times in ms of the candidates that the tuner measured, by parameter, and whether their bits were equal
    measurements: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.subtract_trend_traces_per_invocation not in (1, 4):
            raise ValueError(
                f"subtract_trend_traces_per_invocation must be 1 or 4, got {self.subtract_trend_traces_per_invocation}"
            )
        if self.ring_term_kernel not in (None, "gemm_nn", "gemm_nt"):
            raise ValueError(f"ring_term_kernel must be None, gemm_nn or gemm_nt, got {self.ring_term_kernel}")

    def get_segment_frames(self, tiled: bool, window: int, n_frames: int, max_frames: int) -> int:
        """
        the segment length of maximin.wgsl for traces of n_frames frames in equal segments of at most max_frames: of
        the tuned segment of the layout nearest to window, then to n_frames, by ratio, the available length nearest to
        its length by ratio, the longer of two equally near. Without tuned segments of the layout, the length of the
        fewest segments of at most DEFAULT_SEGMENT_FRAMES
        """
        tuned = [s for s in self.maximin_segments if s.tiled == tiled]
        if not tuned:
            return get_equal_segment_frames(n_frames, min(DEFAULT_SEGMENT_FRAMES, max_frames))
        nearest_window = min({s.window for s in tuned}, key=lambda w: abs(math.log(w / window)))
        nearest = min(
            (s for s in tuned if s.window == nearest_window), key=lambda s: abs(math.log(s.n_frames / n_frames))
        )
        # the lengths of the fewest segments and of one, two, ... more, down to the first of at most the tuned length
        lengths = []
        n_segments = -(-n_frames // max_frames)
        while not lengths or (lengths[-1] > nearest.segment_frames and n_segments <= n_frames):
            lengths.append(-(-n_frames // n_segments))
            n_segments += 1
        return min(lengths, key=lambda length: (abs(math.log(length / nearest.segment_frames)), -length))


def get_adapter_key(adapter: wgpu.GPUAdapter) -> str:
    """
    the key of the tuned config of adapter: its vendor and device IDs, and a hash of what changes the compiled kernels
    or the candidates: its backend and driver, the version of wgpu and TUNING_VERSION
    """
    info = adapter.info
    text = "|".join(str(part) for part in (info["backend_type"], info["description"], wgpu.__version__, TUNING_VERSION))
    return f"{info['vendor_id']:04x}_{info['device_id']:04x}_{hashlib.sha256(text.encode()).hexdigest()[:12]}"


def load_kernel_config(adapter: wgpu.GPUAdapter) -> KernelConfig | None:
    """the tuned config of adapter in TUNED_DIR, None if there is none"""
    path = TUNED_DIR / f"{get_adapter_key(adapter)}.yaml"
    if not path.is_file():
        return None
    sections = yaml.safe_load(path.read_text())
    segments = tuple(TunedSegment(**s) for s in sections.get("maximin_segments", ()))
    try:
        return KernelConfig(**{**sections, "maximin_segments": segments})
    except TypeError as e:
        raise ValueError(f"{path}: {e}") from e


def save_kernel_config(adapter: wgpu.GPUAdapter, config: KernelConfig):
    """stores config as the tuned config of adapter in TUNED_DIR"""
    sections = asdict(config)
    sections["maximin_segments"] = list(sections["maximin_segments"])
    TUNED_DIR.mkdir(parents=True, exist_ok=True)
    (TUNED_DIR / f"{get_adapter_key(adapter)}.yaml").write_text(yaml.safe_dump(sections, sort_keys=False))


_kernel_config = KernelConfig()


def set_kernel_config(config: KernelConfig):
    """use config for the kernels created from now on"""
    global _kernel_config
    _kernel_config = config


def get_kernel_config() -> KernelConfig:
    """the kernel config of the adapter of select_adapter, the values before the tuning until it is called"""
    return _kernel_config
