"""
The reference of a kernel: a function of the inputs of a captured dispatch (KernelInputs) that gives, with numpy, scipy
or masknmf, the values that the kernel writes, by binding name, and the tolerance of their comparison with the captured
values (replay.compare): integers equal, floats within the tolerance times the largest magnitude of the expected values.
"""

import re
from dataclasses import dataclass
from typing import Callable

import numpy as np

from replay import compose
from store import Dispatch, get_dtype


class KernelInputs:
    """
    the inputs of a captured dispatch: the values of its bindings before it, by binding name (a uniform as its 32-bit
    words, a cleared buffer as zeros), the values of its override constants, its grid and its code; and the captured
    values after it, from which a reference takes only the free choices of the kernel, such as the sign of a vector
    """

    def __init__(self, dispatch: Dispatch):
        self.dispatch = dispatch
        self.code = compose(dispatch.kernel)
        self.grid = dispatch.grid
        self.constants = get_constants(self.code, dispatch.constants)
        self.before = {}
        self.after = {}
        for binding in dispatch.bindings.values():
            values = binding.before
            if values is None and binding.clear:
                dtype = get_dtype(self.code, binding.type)
                values = np.zeros(binding.nbytes // dtype.itemsize, dtype=dtype)
            self.before[binding.name] = values
            self.after[binding.name] = binding.after


@dataclass(frozen=True)
class Reference:
    """
    the function that gives the expected outputs of a kernel from its inputs, and their tolerance. For a binding whose
    values have different magnitudes, such as the fields of a struct, it can give (expected values, scales): then the
    tolerance applies to each value relative to its scale, not to the largest magnitude of the binding
    """

    compute: Callable[[KernelInputs], dict[str, np.ndarray | tuple[np.ndarray, np.ndarray]]]
    tolerance: float = 1e-5


# the layouts of the views of the bindings in the viewers:
#   "images": (n, height, width), an image with a slider over n: frames, spatial components, blocks
#   "image": (height, width), an image: a field of view or a matrix
#   "lines": (n, length), n lines one above the other: traces, rows of V
#   "line": (length,), one line
#   "values": the values as text: a uniform, a few scalars
LAYOUTS = ("images", "image", "lines", "line", "values")


@dataclass(frozen=True)
class View:
    """
    how the viewers show the values of a binding: the values from offset on, of the shape shape, in the layout layout;
    with complex, the last axis of shape holds the real and the imaginary parts, and the viewers show the magnitude.
    dtype is the type of the values in the words of the binding, if it differs from that of the binding: "int16" for
    two int16 values per u32 word, "float32" for an array<u32> of float32 values. offset and shape count these values
    """

    layout: str
    shape: tuple[int, ...]
    offset: int = 0
    complex: bool = False
    dtype: str | None = None


def get_constants(code: str, constants: dict) -> dict:
    """
    the value of each override constant of code: its value in constants, else its default; none for an override
    without a default that the entry point leaves unset, or whose default depends on such an override
    """
    code = re.sub(r"//.*", "", code)
    expressions = dict(re.findall(r"\b(?:const|override)\s+(\w+)[^=;]*=([^;]*);", code))
    values = dict(constants)
    names = {
        "max": max,
        "min": min,
        "select": lambda false_value, true_value, condition: true_value if condition else false_value,
        "u32": int,
        "i32": int,
        "f32": float,
        "true": True,
        "false": False,
    }

    def evaluate(name: str):
        if name not in values:
            expression = expressions[name]
            for other in re.findall(r"\b[A-Za-z_]\w*", expression):
                if other in expressions:
                    evaluate(other)
            # literals without their suffix; integer division between integers
            python = re.sub(r"\b(\d+(?:\.\d*)?(?:e-?\d+)?)[iufh]\b", r"\1", expression)
            if "." not in python:
                python = python.replace("/", "//")
            values[name] = eval(python, {"__builtins__": {}, **names}, values)
        return values[name]

    overrides = {}
    for name in re.findall(r"\boverride\s+(\w+)", code):
        try:
            overrides[name] = evaluate(name)
        except (KeyError, NameError):
            continue
    return overrides
