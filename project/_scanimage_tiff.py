"""
ScanImage's BigTIFF files of raw frames, see ScanImageTiff
"""

import json
import re
from pathlib import Path

import numpy as np

# the number after the header of ScanImage's BigTIFF files, followed by the version of ScanImage's header, the length of
# the frame-invariant metadata (from byte 32 on) and the length of the ROI group (JSON, after the metadata)
SCANIMAGE_MAGIC = 117637889

# the TIFF tags that ScanImageTiff reads
IMAGE_WIDTH = 256
IMAGE_LENGTH = 257
BITS_PER_SAMPLE = 258
COMPRESSION = 259
IMAGE_DESCRIPTION = 270
STRIP_OFFSETS = 273
SAMPLES_PER_PIXEL = 277
STRIP_BYTE_COUNTS = 279
PLANAR_CONFIGURATION = 284
SAMPLE_FORMAT = 339

# the bytes of the values of the TIFF types: BYTE, ASCII, SHORT, LONG, RATIONAL, ..., LONG8
TYPE_BYTES = {1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 6: 1, 7: 1, 8: 2, 9: 4, 10: 8, 11: 4, 12: 8, 16: 8, 17: 8, 18: 8}

# the dtype of (BitsPerSample, SampleFormat): unsigned or signed integers of 8 or 16 bits
DTYPES = {(8, 1): np.dtype("<u1"), (8, 2): np.dtype("<i1"), (16, 1): np.dtype("<u2"), (16, 2): np.dtype("<i2")}


def parse_scanimage_metadata(text: str) -> dict[str, str]:
    """the frame-invariant metadata of a ScanImage file, lines 'SI.key = value', as the value text of each key"""
    metadata = {}
    for line in text.splitlines():
        key, separator, value = line.partition(" = ")
        if separator:
            metadata[key.strip()] = value.strip()
    return metadata


def read_matlab_numbers(value: str) -> list[float]:
    """the numbers of a MATLAB scalar, vector or logical of ScanImage's metadata: '2', '[1 2]', '[1;2]', 'true'"""
    words = [word for word in re.split(r"[\s,;\[\]]+", value) if word]
    return [1.0 if word == "true" else 0.0 if word == "false" else float(word) for word in words]


class ScanImageTiff:
    """
    The frames of one channel of a ScanImage BigTIFF file, [n_frames, height, width] in the 8-bit or 16-bit integers of
    the file, read through a memory map of the file with numpy's indexing. ScanImage writes the IFD and the description
    of each page in a fixed size, so the pages follow each other at a constant stride: the constructor checks the IFD
    of every page against that of the first page and raises if one differs. Files of one plane and one scan field only.
    With several saved channels, the pages of the channels alternate.

    Parameters
    ----------
    path: str | Path
        the file
    channel: int
        the index of the channel among the saved channels, SI.hChannels.channelSave
    """

    def __init__(self, path: str | Path, channel: int = 0):
        self._path = Path(path)
        file = np.memmap(self._path, dtype=np.uint8, mode="r")
        header = bytes(file[:32])
        if header[:4] != b"II\x2b\x00" or int.from_bytes(header[4:6], "little") != 8:
            raise ValueError(f"{self._path} is not a little-endian BigTIFF file")
        magic, _, metadata_length, roi_group_length = np.frombuffer(header[16:32], dtype="<u4")
        if magic != SCANIMAGE_MAGIC:
            raise ValueError(f"{self._path} is not a ScanImage BigTIFF file: it has no ScanImage header")
        metadata_end = 32 + int(metadata_length)
        self._metadata = parse_scanimage_metadata(bytes(file[32:metadata_end]).decode("utf-8", "replace"))
        roi_group = bytes(file[metadata_end : metadata_end + int(roi_group_length)]).rstrip(b"\0")
        self._roi_group = json.loads(roi_group) if roi_group else {}
        self._check_metadata()

        # the first IFD, entries of tag, type, count, value or offset
        first_ifd = int.from_bytes(header[8:16], "little")
        n_entries = int.from_bytes(bytes(file[first_ifd : first_ifd + 8]), "little")
        ifd_bytes = 8 + 20 * n_entries + 8
        ifd = bytes(file[first_ifd : first_ifd + ifd_bytes])
        entries = {}
        for i in range(n_entries):
            entry = ifd[8 + 20 * i : 28 + 20 * i]
            tag, type_ = int.from_bytes(entry[:2], "little"), int.from_bytes(entry[2:4], "little")
            count = int.from_bytes(entry[4:12], "little")
            value_bytes = count * TYPE_BYTES.get(type_, 8)
            value = int.from_bytes(entry[12 : 12 + min(value_bytes, 8)], "little") if value_bytes <= 8 else None
            entries[tag] = (count, value, int.from_bytes(entry[12:20], "little"), 8 + 20 * i + 12)

        def get_value(tag: int, default: int | None = None) -> int:
            if tag not in entries:
                if default is None:
                    raise ValueError(f"{self._path}: the first page has no TIFF tag {tag}")
                return default
            count, value, _, _ = entries[tag]
            if count != 1 or value is None:
                raise ValueError(f"{self._path}: TIFF tag {tag} of the first page has {count} values, not one")
            return value

        height, width = get_value(IMAGE_LENGTH), get_value(IMAGE_WIDTH)
        bits, sample_format = get_value(BITS_PER_SAMPLE), get_value(SAMPLE_FORMAT, 1)
        if (bits, sample_format) not in DTYPES:
            raise ValueError(f"{self._path} has {bits}-bit samples of format {sample_format}, not 8 or 16-bit integers")
        layout = (get_value(COMPRESSION), get_value(SAMPLES_PER_PIXEL, 1), get_value(PLANAR_CONFIGURATION, 1))
        if layout != (1, 1, 1):
            raise ValueError(f"{self._path} must be uncompressed, with one sample per pixel")
        self._dtype = DTYPES[(bits, sample_format)]
        frame_bytes = height * width * self._dtype.itemsize
        first_data = get_value(STRIP_OFFSETS)
        if get_value(STRIP_BYTE_COUNTS) != frame_bytes:
            raise ValueError(f"{self._path}: the strip of the first page has not the {frame_bytes} bytes of a frame")

        # the pages at a constant stride: the IFD of page k at first_ifd + k stride, its frame at first_data + k stride,
        # the last frame at the end of the file
        second_ifd = int.from_bytes(ifd[-8:], "little")
        if second_ifd == 0:
            stride, n_pages, remainder = frame_bytes, 1, file.size - first_data - frame_bytes
        else:
            stride = second_ifd - first_ifd
            n_pages, remainder = divmod(file.size - first_data - frame_bytes, max(stride, 1))
            n_pages += 1
        last_ifd_end = first_ifd + (n_pages - 1) * stride + ifd_bytes
        if stride < frame_bytes or remainder != 0 or n_pages < 1 or last_ifd_end > file.size:
            raise ValueError(f"{self._path}: the pages do not follow each other at the stride of the first two")
        ifds = np.lib.stride_tricks.as_strided(file[first_ifd:], shape=(n_pages, ifd_bytes), strides=(stride, 1))
        # the offsets that differ between the IFDs: the strip, the description and the next IFD
        steps = np.arange(n_pages, dtype=np.uint64) * np.uint64(stride)
        next_ifds = np.where(np.arange(n_pages) < n_pages - 1, np.uint64(first_ifd + stride) + steps, np.uint64(0))
        offsets = {entries[STRIP_OFFSETS][3]: np.uint64(first_data) + steps, ifd_bytes - 8: next_ifds}
        if IMAGE_DESCRIPTION in entries and entries[IMAGE_DESCRIPTION][1] is None:
            offsets[entries[IMAGE_DESCRIPTION][3]] = np.uint64(entries[IMAGE_DESCRIPTION][2]) + steps
        same = np.ones(ifd_bytes, dtype=bool)
        for position, expected in offsets.items():
            same[position : position + 8] = False
            values = np.ascontiguousarray(ifds[:, position : position + 8]).view("<u8")[:, 0]
            if not np.array_equal(values, expected):
                page = int(np.argmax(values != expected))
                raise ValueError(f"{self._path}: page {page} is not at the stride of the first two pages")
        mismatch = np.any(ifds[:, same] != ifds[0, same], axis=1)
        if mismatch.any():
            raise ValueError(f"{self._path}: the IFD of page {int(np.argmax(mismatch))} differs from the first")

        channels = read_matlab_numbers(self._metadata.get("SI.hChannels.channelSave", "1"))
        self._n_channels = len(channels)
        if not 0 <= channel < self._n_channels:
            raise ValueError(f"{self._path} has {self._n_channels} saved channels, there is no channel {channel}")
        if n_pages % self._n_channels != 0:
            raise ValueError(f"{self._path} has {n_pages} pages, not a multiple of its {self._n_channels} channels")
        self._channel = channel
        n_frames = n_pages // self._n_channels
        itemsize = self._dtype.itemsize
        self._frames = np.ndarray(
            (n_frames, height, width),
            dtype=self._dtype,
            buffer=file,
            offset=first_data + channel * stride,
            strides=(self._n_channels * stride, width * itemsize, itemsize),
        )

    def _check_metadata(self):
        """raises for the files that ScanImageTiff does not read: several planes or several scan fields"""
        metadata = self._metadata
        planes = metadata.get("SI.hStackManager.actualNumSlices", metadata.get("SI.hStackManager.numSlices", "1"))
        if read_matlab_numbers(planes)[0] > 1:
            raise ValueError(f"{self._path} has several planes, ScanImageTiff reads files of one plane only")
        rois = self._roi_group.get("RoiGroups", {}).get("imagingRoiGroup", {}).get("rois", {})
        mroi = read_matlab_numbers(metadata.get("SI.hRoiManager.mroiEnable", "false"))[0] == 1
        if mroi and isinstance(rois, list) and len(rois) > 1:
            raise ValueError(f"{self._path} has {len(rois)} scan fields, ScanImageTiff reads files of one only")

    @property
    def path(self) -> Path:
        return self._path

    @property
    def shape(self) -> tuple[int, int, int]:
        return self._frames.shape

    @property
    def dtype(self) -> np.dtype:
        return self._dtype

    @property
    def ndim(self) -> int:
        return 3

    @property
    def channel(self) -> int:
        return self._channel

    @property
    def n_channels(self) -> int:
        """the saved channels"""
        return self._n_channels

    @property
    def metadata(self) -> dict[str, str]:
        """ScanImage's frame-invariant metadata, the value text of each key, such as 'SI.hRoiManager.scanFrameRate'"""
        return self._metadata

    @property
    def roi_group(self) -> dict:
        """ScanImage's ROI group"""
        return self._roi_group

    @property
    def frame_rate(self) -> float | None:
        """frames per second: SI.hRoiManager.scanFrameRate over SI.hScan2D.logAverageFactor, None if not in the file"""
        if "SI.hRoiManager.scanFrameRate" not in self._metadata:
            return None
        rate = read_matlab_numbers(self._metadata["SI.hRoiManager.scanFrameRate"])[0]
        return rate / read_matlab_numbers(self._metadata.get("SI.hScan2D.logAverageFactor", "1"))[0]

    def __len__(self) -> int:
        return self._frames.shape[0]

    def __getitem__(self, key) -> np.ndarray:
        return self._frames[key]
