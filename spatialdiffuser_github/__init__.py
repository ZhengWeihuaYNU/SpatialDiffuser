"""SpatialDiffuser: reconstructing spatial information of scRNA-seq data
with Laplacian positional embeddings and conditional diffusion models.

This package exposes the main entry point :func:`spatialdiffuser.scd`
for reconstructing the spatial coordinates of dissociated single-cell
transcriptomes using a spatial transcriptomics section as reference.
"""

from . import spatialdiffuser
from .spatialdiffuser import scd

__all__ = ["scd", "spatialdiffuser"]

__version__ = "1.0.0"
