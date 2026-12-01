"""
The frames of masknmf's compression of a movie next to the frames of the movie, with one frame slider for both: the
compressed reconstruction of a CompressionArray that masknmf exported to HDF5 (CompressionArray.export), rescaled to the
units of the movie with its noise and mean images, without the trend; and the movie, memory-mapped from its TIFF file.
The compression stays on the CPU: msCam's takes 5.2 GiB on a GPU, which leaves an RTX A1000 (6 GB) no memory to compute
frames. A frame takes about 55 ms on the CPU.

Usage, from the root of the repository:
    python python/scripts/run/view_masknmf_compression.py data/msCam_MC_compression_32x32.hdf5 data/msCam_MC.tiff
"""

import sys

import fastplotlib as fpl
import masknmf
import tifffile

compression_path, movie_path = sys.argv[1:3]
compressed = masknmf.CompressionArray.from_hdf5(compression_path, device="cpu")
movie = tifffile.memmap(movie_path)

iw = fpl.ImageWidget([movie, compressed], names=["movie", "compressed reconstruction"], figure_kwargs={"size": (1500, 650)})
iw.show()

if __name__ == "__main__":
    fpl.loop.run()
