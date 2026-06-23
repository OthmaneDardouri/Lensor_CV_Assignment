"""
refinement/pipeline.py

Runs a list of RefinementStep objects on a mask or a batch of masks.
"""

from __future__ import annotations

import logging
from concurrent.futures import ProcessPoolExecutor
from typing import Sequence

import numpy as np

from .steps import RefinementStep

logger = logging.getLogger(__name__)


class MaskRefinementPipeline:
    """Runs a list of steps on a mask in order.

    Example:
        pipeline = MaskRefinementPipeline([
            FillHolesStep(),
            RemoveSmallComponentsStep(min_area_px=50),
            GaussianEdgeSmoothingStep(),
        ])
        clean = pipeline.refine(raw_mask)
    """

    def __init__(self, steps: Sequence[RefinementStep]):
        if not steps:
            logger.warning("Pipeline has no steps — refine() will return the mask unchanged.")
        self.steps = list(steps)

    def refine(self, mask: np.ndarray) -> np.ndarray:
        """Run a single 2D mask through all steps. Raises if mask isn't 2D."""
        mask = np.asarray(mask)
        if mask.ndim != 2:
            raise ValueError(f"Expected a 2D mask, got shape {mask.shape}")

        refined = mask
        for step in self.steps:
            refined = step.apply(refined)
        return refined

    def refine_batch(
        self,
        masks: Sequence[np.ndarray],
        n_workers: int | None = 4,
    ) -> list[np.ndarray]:
        """Refine a list of masks, optionally in parallel.

        Masks are independent of each other so this parallelises well.
        Set n_workers=1 to run sequentially (easier for debugging or small batches
        where spawning processes would cost more than the actual work).
        """
        if not masks:
            return []

        if n_workers is None or n_workers <= 1:
            return [self.refine(m) for m in masks]

        with ProcessPoolExecutor(max_workers=n_workers) as executor:
            results = list(executor.map(self.refine, masks))
        return results

    def __repr__(self) -> str:
        step_names = " -> ".join(repr(s) for s in self.steps) or "(empty)"
        return f"MaskRefinementPipeline[{step_names}]"
