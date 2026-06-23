"""
refinement/semantic.py

Operations on the collapsed 2D semantic map (all channels merged).
Per-channel steps can't see gaps that sit on the boundary between two
adjacent parts — this handles those.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import binary_fill_holes, distance_transform_edt


def fill_semantic_gaps(semantic_map: np.ndarray) -> np.ndarray:
    """Fill background pixels that are enclosed by foreground on all sides.

    When you collapse multiple channels into one 2D map, you sometimes get
    1-2px background strips sitting between two adjacent parts (e.g. DOOR
    and WINDOW touching). These aren't visible at the per-channel level
    since each channel has an open boundary there, so FillHolesStep misses them.

    This function fills those gaps by:
    1. building a combined foreground mask
    2. using binary_fill_holes to find fully-enclosed background
    3. assigning each gap pixel the class of its nearest foreground neighbour

    Background that touches the image border is never touched.
    Raises ValueError if input isn't 2D.
    """
    if semantic_map.ndim != 2:
        raise ValueError(f"Expected 2D semantic map, got shape {semantic_map.shape}")

    fg_mask = semantic_map > 0
    if not fg_mask.any():
        return semantic_map.copy()

    filled_fg = binary_fill_holes(fg_mask)
    gap_mask = filled_fg & ~fg_mask

    if not gap_mask.any():
        return semantic_map.copy()

    # For each gap pixel, get the row/col of its nearest foreground neighbour
    _, nearest_idx = distance_transform_edt(~fg_mask, return_indices=True)

    out = semantic_map.copy()
    out[gap_mask] = semantic_map[nearest_idx[0][gap_mask], nearest_idx[1][gap_mask]]
    return out
