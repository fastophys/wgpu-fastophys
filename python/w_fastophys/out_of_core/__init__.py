"""
The out-of-core compression of long movies (docs/out_of_core/out_of_core_svd.pdf): masknmf's compression with the
movie read twice in chunks of frames, and buffers in VRAM whose sizes do not depend on the number of frames, and
masknmf's filters and demixing of such a compression, which read its V from its file in chunks
"""

from ._compressor import OutOfCoreCompression, OutOfCoreCompressor
from ._demixer import OutOfCoreDemixer, OutOfCoreSignals
from ._detrend import OutOfCoreSplineDetrender
from ._filters import OutOfCoreFilters, get_spatial_buffers
from ._first_read import FirstRead
from ._motion_correction import OutOfCoreMotionCorrection
from ._second_read import SecondRead, TemporalSums
from ._thresholds import NoiseFrames, get_roughness_statistics
from ._trend import OutOfCoreDetrender, TrendSums
