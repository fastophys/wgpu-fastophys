"""
The parameters of the kernels that depend on the GPU, in the KernelConfig of the adapter of select_adapter. The tuner
measures them on an adapter and stores its config in python/configs/tuned/, a yaml file per adapter key. A config holds
the WGSL files that its tuning ran and their hash (get_kernel_hash): after a change of one of them, load_kernel_config
does not return it, and select_adapter tunes the adapter again. Without a config, the parameters are the values of the
kernels before the tuning, bounded by the limits of the device.
"""

import hashlib
import math
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from pathlib import Path

import wgpu
import yaml

# the WGSL files of the kernels
SHADER_DIR = Path(__file__).resolve().parents[3] / "kernels"
# the tuned configs, in python/configs/tuned/
TUNED_DIR = Path(__file__).resolve().parents[2] / "configs" / "tuned"
# part of the adapter key, changed when the code or a list of candidates of the tuner changes, so that the configs of
# older tunings are not used; a change of a kernel changes the hash of the kernels instead
TUNING_VERSION = 10
# the segment length of maximin.wgsl at most without tuned values: 1536 was the fastest on the Radeon 780M for windows
# of 221 and 441 frames
DEFAULT_SEGMENT_FRAMES = 1536
# the parameters of the kernels of the motion correction (motion_correct/) that the tuner measures for each FFT
# length, and their values without tuned values: the invocations of a workgroup of real_fft_rows.wgsl, of fft_columns
# and ifft_columns of fft_columns.wgsl, of subpixel_sums of subpixel_shifts.wgsl, of shift_rows, shift_rows_forward and
# shift_rows_inverse of apply_rigid_shifts.wgsl and of patch_peaks of patch_shifts.wgsl, and the chunk of
# subpixel_shifts.wgsl
MOTION_CORRECTION_DEFAULTS = {
    "real_fft_rows_workgroup": 128,
    "fft_columns_workgroup": 256,
    "subpixel_sums_workgroup": 64,
    "subpixel_chunk": 64,
    "shift_rows_workgroup": 256,
    "patch_peaks_workgroup": 64,
}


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
    # invocations in a workgroup of gram.wgsl at most, None for the device limit, see Gram.supports. 0, the GEMM only,
    # without a tuning: gram.wgsl gave wrong sums on an Apple M4 with each WGSL compiler, and the tuner enables it only
    # where its bits equal those of the GEMM
    gram_max_invocations: int | None = 0
    # the kernel of the ring term of HALS, "gemm_nn" (subgroups of 64 only) or "gemm_nt", None for gemm_nn with
    # subgroups of 64
    ring_term_kernel: str | None = None
    # whether block_sketch of block_products.wgsl loads the words of the next step of frames during the products of a
    # step (prefetch_words): the faster on some GPUs only, the same values either way
    block_sketch_prefetch: bool = True
    # whether block_projection of block_products.wgsl loads the words of the next row of a block during the products of
    # a row (prefetch_rows): the faster on some GPUs only, the same values either way
    block_projection_prefetch: bool = True
    # the tile of the ring kernel of the background of the demixing, (columns, rows) (ring_wgsl): 64 x 16 without a
    # tuning, a single wave of an AMD GPU
    ring_tile: tuple[int, int] = (64, 16)
    # the tuned values of the parameters of MOTION_CORRECTION_DEFAULTS, [FFT length, value] each, by parameter, see
    # get_motion_correction_value
    motion_correction: dict[str, list[list[int]]] = field(default_factory=dict)
    # shader files that replace those of kernels/, by file name, see load_shader
    shaders: dict[str, str] = field(default_factory=dict)
    # the hardware values that the tuner measured, see tuning.py
    hardware: dict = field(default_factory=dict)
    # the times in ms of the candidates that the tuner measured, by parameter, and whether their bits were equal
    measurements: dict = field(default_factory=dict)
    # the WGSL files that the tuning ran and their hash (get_kernel_hash), None without a tuning
    kernel_files: tuple[str, ...] = ()
    kernel_hash: str | None = None

    def __post_init__(self):
        if self.subtract_trend_traces_per_invocation not in (1, 4):
            raise ValueError(
                f"subtract_trend_traces_per_invocation must be 1 or 4, got {self.subtract_trend_traces_per_invocation}"
            )
        if self.ring_term_kernel not in (None, "gemm_nn", "gemm_nt"):
            raise ValueError(f"ring_term_kernel must be None, gemm_nn or gemm_nt, got {self.ring_term_kernel}")
        if len(self.ring_tile) != 2 or not all(isinstance(size, int) and size >= 1 for size in self.ring_tile):
            raise ValueError(f"ring_tile must be (columns, rows) of positive integers, got {self.ring_tile}")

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

    def get_motion_correction_value(self, parameter: str, length: int) -> int:
        """
        the value of a parameter of MOTION_CORRECTION_DEFAULTS for FFTs of length: the value of the tuned length nearest
        to length, by ratio, the longer of two equally near; without tuned values the default
        """
        tuned = self.motion_correction.get(parameter, [])
        if not tuned:
            return MOTION_CORRECTION_DEFAULTS[parameter]
        return min(tuned, key=lambda entry: (abs(math.log(entry[0] / length)), -entry[0]))[1]


def get_adapter_key(adapter: wgpu.GPUAdapter) -> str:
    """
    the key of the tuned config of adapter: its vendor and device IDs, and a hash of what changes the compiled kernels
    or the candidates: its backend and driver, the version of wgpu and TUNING_VERSION
    """
    info = adapter.info
    text = "|".join(str(part) for part in (info["backend_type"], info["description"], wgpu.__version__, TUNING_VERSION))
    return f"{info['vendor_id']:04x}_{info['device_id']:04x}_{hashlib.sha256(text.encode()).hexdigest()[:12]}"


def get_kernel_hash(filenames: Iterable[str]) -> str:
    """
    the first 12 hex digits of the SHA-256 of the WGSL files filenames of SHADER_DIR: of each name and its text, a line
    break after each, in the order of the names, as hashShaders of the browser version
    """
    text = "".join(f"{name}\n{SHADER_DIR.joinpath(name).read_text()}\n" for name in sorted(filenames))
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def load_kernel_config(adapter: wgpu.GPUAdapter) -> KernelConfig | None:
    """
    the tuned config of adapter in TUNED_DIR, None if there is none or if a WGSL file of its tuning changed or is gone
    since then (kernel_files and kernel_hash)
    """
    path = TUNED_DIR / f"{get_adapter_key(adapter)}.yaml"
    if not path.is_file():
        return None
    sections = yaml.safe_load(path.read_text())
    segments = tuple(TunedSegment(**s) for s in sections.get("maximin_segments", ()))
    kernel_files = tuple(sections.get("kernel_files", ()))
    ring_tile = tuple(sections.get("ring_tile", KernelConfig.ring_tile))
    try:
        config = KernelConfig(
            **{**sections, "maximin_segments": segments, "kernel_files": kernel_files, "ring_tile": ring_tile}
        )
    except TypeError as e:
        raise ValueError(f"{path}: {e}") from e
    try:
        current = get_kernel_hash(config.kernel_files)
    except FileNotFoundError:
        return None
    return config if config.kernel_hash == current else None


def save_kernel_config(adapter: wgpu.GPUAdapter, config: KernelConfig):
    """stores config as the tuned config of adapter in TUNED_DIR"""
    sections = asdict(config)
    sections["maximin_segments"] = list(sections["maximin_segments"])
    sections["kernel_files"] = list(sections["kernel_files"])
    sections["ring_tile"] = list(sections["ring_tile"])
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
