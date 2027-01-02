"""
The sums on the host of the values that the reads of OutOfCoreDemixer download for each chunk of frames: add_to_sums
"""

from concurrent.futures import ThreadPoolExecutor

import numpy as np

# the threads that add blocks of rows of a large array at once, and the values of an array at least for them
SUM_THREADS = 4
MIN_PARALLEL_VALUES = 1 << 20

# the threads of add_to_sums, made at the first large sum
_threads: ThreadPoolExecutor | None = None


def add_to_sums(sums: np.ndarray, values: np.ndarray):
    """
    np.add(sums, values, out=sums), for arrays of at least MIN_PARALLEL_VALUES values by blocks of rows on SUM_THREADS
    threads, while numpy does not hold the GIL: each value is added once, as by one np.add, so the sums are the same
    """
    global _threads
    if sums.size < MIN_PARALLEL_VALUES:
        np.add(sums, values, out=sums)
        return
    if _threads is None:
        _threads = ThreadPoolExecutor(max_workers=SUM_THREADS, thread_name_prefix="sums")
    step = -(-sums.shape[0] // SUM_THREADS)
    blocks = [
        _threads.submit(np.add, sums[i : i + step], values[i : i + step], out=sums[i : i + step])
        for i in range(0, sums.shape[0], step)
    ]
    for block in blocks:
        block.result()
