"""
The references and the views of the kernels (common.py), by kernel name, from a module per group of kernels: the
module of the package that dispatches them.
"""

from references import (
    background,
    browser,
    compression,
    correlation,
    deconvolution,
    detrend,
    filters,
    hals,
    linalg,
    local_correlation,
    motion_correction,
)

GROUPS = (
    background,
    browser,
    compression,
    correlation,
    deconvolution,
    detrend,
    filters,
    hals,
    linalg,
    local_correlation,
    motion_correction,
)
REFERENCES = {name: reference for group in GROUPS for name, reference in group.REFERENCES.items()}
VIEWS = {name: views for group in GROUPS for name, views in group.VIEWS.items()}
