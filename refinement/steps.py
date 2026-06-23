"""
refinement/steps.py

Each refinement operation is its own class with one method: apply(mask) -> mask.
Keeping them separate means you can mix and match in the pipeline without touching
anything else. Steps only see a single 2D binary mask — no class IDs, no channels.
If you need to operate across multiple channels at once, see semantic.py instead.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
from scipy.ndimage import binary_closing, binary_fill_holes, binary_opening, gaussian_filter
from skimage.measure import label
from skimage.morphology import convex_hull_image


class RefinementStep(ABC):
    """Base class for all refinement steps. Just implement apply()."""

    @abstractmethod
    def apply(self, mask: np.ndarray) -> np.ndarray:
        """Takes a 2D binary mask (H, W), returns a cleaned 2D binary mask."""
        raise NotImplementedError

    def __repr__(self) -> str:
        return self.__class__.__name__


class FillHolesStep(RefinementStep):
    """Fills any background holes that are completely enclosed by foreground.

    Useful when the model punches holes in a part due to reflections or glare
    (e.g. a bright spot on a car door that gets predicted as background).
    """

    def apply(self, mask: np.ndarray) -> np.ndarray:
        if not mask.any():
            return mask
        return binary_fill_holes(mask).astype(mask.dtype)


class RemoveSmallComponentsStep(RefinementStep):
    """Drops disconnected blobs that are too small to be a real part.

    The model sometimes predicts a few stray pixels far from the actual object.
    This labels all connected regions and removes any that are smaller than
    min_area_px. You can also set min_area_ratio to drop blobs that are tiny
    *relative* to the biggest region in the same mask — handy when part sizes
    vary a lot across images (a mirror vs a door are very different scales).
    """

    def __init__(self, min_area_px: int = 32, min_area_ratio: float | None = None):
        self.min_area_px = min_area_px
        self.min_area_ratio = min_area_ratio

    def apply(self, mask: np.ndarray) -> np.ndarray:
        if not mask.any():
            return mask

        labeled, num_components = label(mask, return_num=True)
        if num_components <= 1:
            return mask

        areas = np.bincount(labeled.ravel())
        areas[0] = 0  # label 0 is background, ignore it
        largest_area = areas.max()

        threshold = self.min_area_px
        if self.min_area_ratio is not None:
            threshold = max(threshold, self.min_area_ratio * largest_area)

        keep_labels = np.where(areas >= threshold)[0]
        cleaned = np.isin(labeled, keep_labels) & (labeled > 0)
        return cleaned.astype(mask.dtype)


class KeepLargestComponentStep(RefinementStep):
    """Keeps only the single biggest connected region, drops everything else.

    More aggressive than RemoveSmallComponentsStep. Good for parts that are
    always one solid piece (e.g. a single mirror or door handle), but avoid
    using it on parts that can be split by occlusion (like a pillar behind a mirror).
    Included here as a swappable alternative — not in the default pipeline.
    """

    def apply(self, mask: np.ndarray) -> np.ndarray:
        if not mask.any():
            return mask
        labeled, num_components = label(mask, return_num=True)
        if num_components <= 1:
            return mask
        areas = np.bincount(labeled.ravel())
        areas[0] = 0
        largest_label = int(np.argmax(areas))
        return (labeled == largest_label).astype(mask.dtype)


class MorphologicalSmoothingStep(RefinementStep):
    """Smooths jagged edges using morphological close then open.

    Close fills small gaps and connects near-touching bits, open removes
    small spurs. Keep kernel_size small (3 is fine) or you'll start eating
    into thin parts like pillars and door handles.
    """

    def __init__(self, kernel_size: int = 3):
        self.kernel_size = kernel_size
        self._struct = np.ones((kernel_size, kernel_size), dtype=bool)

    def apply(self, mask: np.ndarray) -> np.ndarray:
        if not mask.any():
            return mask
        closed = binary_closing(mask, structure=self._struct)
        opened = binary_opening(closed, structure=self._struct)
        return opened.astype(mask.dtype)


class ConvexHullStep(RefinementStep):
    """Replaces the mask with its convex hull.

    Works great for parts that are roughly round or convex in shape — wheels,
    mirrors, lights. Fills boundary dents cleanly in one shot.

    Don't use this on non-convex parts like fenders (wheel arch cutout) or
    pillars (thin strip). For those, GaussianEdgeSmoothingStep is safer.
    Falls back to the original mask if the hull computation fails.
    """

    def apply(self, mask: np.ndarray) -> np.ndarray:
        if not mask.any():
            return mask
        try:
            return convex_hull_image(mask.astype(bool)).astype(mask.dtype)
        except Exception:
            return mask  # degenerate shape, just leave it


class GaussianEdgeSmoothingStep(RefinementStep):
    """Smooths edges by blurring the mask and re-thresholding.

    Blurs the binary mask with a Gaussian, then cuts at 0.5. Produces
    rounder, more natural-looking edges compared to morphological ops.
    Unlike morphological opening it doesn't eat thin parts — it only
    rounds sharp corners. Safe to use on non-convex parts.

    sigma controls how much smoothing: 1.0-2.0 works well at 284x340.
    """

    def __init__(self, sigma: float = 1.5, threshold: float = 0.5):
        self.sigma = sigma
        self.threshold = threshold

    def apply(self, mask: np.ndarray) -> np.ndarray:
        if not mask.any():
            return mask
        blurred = gaussian_filter(mask.astype(np.float32), sigma=self.sigma)
        return (blurred >= self.threshold).astype(mask.dtype)
