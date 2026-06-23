"""
tests/test_pipeline.py

Run with: pytest tests/ -v
"""

import numpy as np
import pytest

from refinement import (
    ConvexHullStep,
    FillHolesStep,
    GaussianEdgeSmoothingStep,
    KeepLargestComponentStep,
    MaskRefinementPipeline,
    MorphologicalSmoothingStep,
    RemoveSmallComponentsStep,
    fill_semantic_gaps,
)


# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------

def make_square_mask(shape=(64, 64), top_left=(16, 16), size=32):
    """A clean filled square — the 'already good' baseline mask."""
    mask = np.zeros(shape, dtype=np.uint8)
    r, c = top_left
    mask[r:r + size, c:c + size] = 1
    return mask


def make_square_with_hole(shape=(64, 64), top_left=(16, 16), size=32, hole_size=6):
    """A square with a small hole punched in the middle (reflection-style artifact)."""
    mask = make_square_mask(shape, top_left, size)
    r, c = top_left
    hr = r + size // 2 - hole_size // 2
    hc = c + size // 2 - hole_size // 2
    mask[hr:hr + hole_size, hc:hc + hole_size] = 0
    return mask


def make_square_with_noise(shape=(64, 64), top_left=(16, 16), size=32):
    """A clean square plus a handful of tiny disconnected noise pixels far away."""
    mask = make_square_mask(shape, top_left, size)
    mask[0, 0] = 1
    mask[1, 1] = 1
    mask[2, 0] = 1
    return mask


def default_pipeline():
    return MaskRefinementPipeline([
        FillHolesStep(),
        RemoveSmallComponentsStep(min_area_px=10),
        MorphologicalSmoothingStep(kernel_size=3),
    ])


# ---------------------------------------------------------------------------
# Edge cases (explicitly requested in the brief)
# ---------------------------------------------------------------------------

class TestEdgeCases:
    def test_empty_mask_stays_empty(self):
        """All-zero mask should come out unchanged, no crashes."""
        empty = np.zeros((100, 100), dtype=np.uint8)
        pipeline = default_pipeline()
        result = pipeline.refine(empty)
        assert result.shape == empty.shape
        assert result.sum() == 0

    def test_fully_foreground_mask(self):
        """All-ones mask — no holes to fill, single component. Morphological
        opening trims a border pixel or two at the edges so we just check
        the bulk is still there."""
        full = np.ones((50, 50), dtype=np.uint8)
        pipeline = default_pipeline()
        result = pipeline.refine(full)
        assert result.sum() / full.size > 0.9

    def test_single_pixel_mask(self):
        """A single isolated foreground pixel shouldn't crash any step."""
        tiny = np.zeros((30, 30), dtype=np.uint8)
        tiny[15, 15] = 1
        pipeline = default_pipeline()
        result = pipeline.refine(tiny)
        assert result.shape == tiny.shape

    def test_non_2d_mask_raises(self):
        """Should raise immediately on a 3D input rather than silently break."""
        bad_mask = np.zeros((5, 64, 64), dtype=np.uint8)
        pipeline = default_pipeline()
        with pytest.raises(ValueError):
            pipeline.refine(bad_mask)

    def test_empty_batch_returns_empty_list(self):
        pipeline = default_pipeline()
        assert pipeline.refine_batch([]) == []


# ---------------------------------------------------------------------------
# FillHolesStep
# ---------------------------------------------------------------------------

class TestFillHolesStep:
    def test_fills_internal_hole(self):
        mask = make_square_with_hole()
        step = FillHolesStep()
        result = step.apply(mask)
        # the hole region should now be foreground
        assert result.sum() > mask.sum()
        # and the result should be a single solid square with no holes left
        assert result.sum() == 32 * 32

    def test_does_not_touch_already_clean_mask(self):
        """Holes step must not degrade a mask that has no holes."""
        clean = make_square_mask()
        result = FillHolesStep().apply(clean)
        np.testing.assert_array_equal(result, clean)

    def test_empty_mask_noop(self):
        empty = np.zeros((20, 20), dtype=np.uint8)
        result = FillHolesStep().apply(empty)
        assert result.sum() == 0


# ---------------------------------------------------------------------------
# RemoveSmallComponentsStep
# ---------------------------------------------------------------------------

class TestRemoveSmallComponentsStep:
    def test_removes_small_noise_blobs(self):
        mask = make_square_with_noise()
        step = RemoveSmallComponentsStep(min_area_px=10)
        result = step.apply(mask)
        # the 3 stray noise pixels should be gone, the square intact
        assert result.sum() == 32 * 32
        assert result[0, 0] == 0
        assert result[1, 1] == 0

    def test_keeps_components_above_threshold(self):
        """Two separate, both-large components should both survive."""
        mask = np.zeros((100, 100), dtype=np.uint8)
        mask[10:30, 10:30] = 1   # 400 px
        mask[60:80, 60:80] = 1   # 400 px, disconnected
        step = RemoveSmallComponentsStep(min_area_px=50)
        result = step.apply(mask)
        assert result.sum() == 800

    def test_relative_threshold(self):
        """A blob that passes the absolute threshold but is tiny relative to
        the main region should still get dropped."""
        mask = np.zeros((100, 100), dtype=np.uint8)
        mask[0:40, 0:40] = 1     # 1600 px - dominant part
        mask[80:85, 80:85] = 1   # 25 px - small relative fragment
        step = RemoveSmallComponentsStep(min_area_px=5, min_area_ratio=0.05)
        result = step.apply(mask)
        assert result.sum() == 1600  # the 25px blob (1.5% of 1600) is dropped

    def test_does_not_degrade_single_component_mask(self):
        clean = make_square_mask()
        result = RemoveSmallComponentsStep(min_area_px=10).apply(clean)
        np.testing.assert_array_equal(result, clean)


# ---------------------------------------------------------------------------
# KeepLargestComponentStep
# ---------------------------------------------------------------------------

class TestKeepLargestComponentStep:
    def test_keeps_only_largest(self):
        mask = np.zeros((100, 100), dtype=np.uint8)
        mask[10:30, 10:30] = 1   # 400 px - largest
        mask[60:65, 60:65] = 1   # 25 px
        result = KeepLargestComponentStep().apply(mask)
        assert result.sum() == 400


# ---------------------------------------------------------------------------
# MorphologicalSmoothingStep
# ---------------------------------------------------------------------------

class TestMorphologicalSmoothingStep:
    def test_does_not_destroy_solid_region(self):
        clean = make_square_mask(size=40)
        result = MorphologicalSmoothingStep(kernel_size=3).apply(clean)
        # should remain mostly intact; allow minor boundary changes
        overlap = np.logical_and(clean, result).sum()
        assert overlap / clean.sum() > 0.9

    def test_removes_thin_spurs(self):
        """Single-pixel spike sticking out should get removed by the open step."""
        mask = make_square_mask(size=30)
        mask[0, 20] = 1  # isolated single-pixel spur near the blob, disconnected
        result = MorphologicalSmoothingStep(kernel_size=3).apply(mask)
        assert result[0, 20] == 0


# ---------------------------------------------------------------------------
# Full pipeline / batch behavior
# ---------------------------------------------------------------------------

class TestPipelineIntegration:
    def test_pipeline_fixes_holes_and_noise_together(self):
        mask = make_square_with_hole()
        mask[0, 0] = 1  # add stray noise pixel too
        pipeline = default_pipeline()
        result = pipeline.refine(mask)
        assert result[0, 0] == 0          # noise removed
        assert result.sum() == 32 * 32    # hole filled, square solid

    def test_refine_batch_sequential(self):
        masks = [make_square_mask(), make_square_with_hole(), np.zeros((64, 64), dtype=np.uint8)]
        pipeline = default_pipeline()
        results = pipeline.refine_batch(masks, n_workers=1)
        assert len(results) == 3
        assert results[2].sum() == 0  # empty mask stayed empty

    def test_refine_batch_parallel_matches_sequential(self):
        masks = [make_square_with_noise(), make_square_with_hole()]
        pipeline = default_pipeline()
        sequential = pipeline.refine_batch(masks, n_workers=1)
        parallel = pipeline.refine_batch(masks, n_workers=2)
        for s, p in zip(sequential, parallel):
            np.testing.assert_array_equal(s, p)

    def test_empty_pipeline_is_identity(self):
        mask = make_square_with_hole()
        pipeline = MaskRefinementPipeline([])
        result = pipeline.refine(mask)
        np.testing.assert_array_equal(result, mask)


# ---------------------------------------------------------------------------
# ConvexHullStep
# ---------------------------------------------------------------------------

def make_ring_mask(shape=(60, 60), center=(30, 30), r_outer=22, r_inner=12):
    """A ring (donut) shape — concave, so the convex hull fills the centre."""
    mask = np.zeros(shape, dtype=np.uint8)
    for r in range(shape[0]):
        for c in range(shape[1]):
            d = np.sqrt((r - center[0]) ** 2 + (c - center[1]) ** 2)
            if r_inner <= d <= r_outer:
                mask[r, c] = 1
    return mask


class TestConvexHullStep:
    def test_fills_concave_region(self):
        """Ring shape should become a filled disc after convex hull."""
        ring = make_ring_mask()
        result = ConvexHullStep().apply(ring)
        assert result.sum() > ring.sum()
        # The filled disc must fully contain the original ring pixels
        assert np.all(result[ring > 0] > 0)

    def test_never_removes_foreground(self):
        """Convex hull can only add pixels, never remove existing foreground."""
        mask = make_square_with_hole()
        result = ConvexHullStep().apply(mask)
        assert np.all(result[mask > 0] > 0)

    def test_convex_input_unchanged(self):
        """A solid square is already convex; result must equal input."""
        mask = make_square_mask()
        result = ConvexHullStep().apply(mask)
        np.testing.assert_array_equal(result, mask)

    def test_empty_mask_noop(self):
        empty = np.zeros((30, 30), dtype=np.uint8)
        result = ConvexHullStep().apply(empty)
        assert result.sum() == 0


# ---------------------------------------------------------------------------
# GaussianEdgeSmoothingStep
# ---------------------------------------------------------------------------

class TestGaussianEdgeSmoothingStep:
    def test_solid_region_mostly_preserved(self):
        """A solid square must remain mostly intact — only boundary pixels change."""
        mask = make_square_mask(size=40)
        result = GaussianEdgeSmoothingStep(sigma=1.5).apply(mask)
        overlap = np.logical_and(mask, result).sum()
        assert overlap / mask.sum() > 0.85

    def test_output_shape_preserved(self):
        mask = make_square_mask()
        result = GaussianEdgeSmoothingStep(sigma=2.0).apply(mask)
        assert result.shape == mask.shape

    def test_empty_mask_noop(self):
        empty = np.zeros((30, 30), dtype=np.uint8)
        result = GaussianEdgeSmoothingStep(sigma=1.5).apply(empty)
        assert result.sum() == 0

    def test_output_is_binary(self):
        """Output must only contain 0 and 1 values (re-binarized)."""
        mask = make_square_with_noise()
        result = GaussianEdgeSmoothingStep(sigma=1.5).apply(mask)
        assert set(np.unique(result)).issubset({0, 1})


# ---------------------------------------------------------------------------
# fill_semantic_gaps
# ---------------------------------------------------------------------------

class TestFillSemanticGaps:
    def test_fills_enclosed_gap_between_two_parts(self):
        """Background pixels enclosed between two parts should get filled."""
        smap = np.zeros((20, 20), dtype=np.float32)
        smap[5:15, 2:9] = 1   # part A (class 1)
        smap[5:15, 11:18] = 2  # part B (class 2)
        # pixels at column 9-10 are background, enclosed top/bottom by parts
        # but open to border — so they are NOT enclosed; add top+bottom walls
        smap[4, 2:18] = 1
        smap[15, 2:18] = 2
        # Now col 9-10 rows 5-14 are truly enclosed background
        result = fill_semantic_gaps(smap)
        # All formerly-background enclosed pixels must now be non-zero
        enclosed = (smap == 0) & (result != 0)
        assert enclosed.any(), "Expected at least one gap pixel to be filled"

    def test_never_touches_border_background(self):
        """Background connected to the image border should be left alone."""
        smap = np.zeros((20, 20), dtype=np.float32)
        smap[5:15, 5:15] = 1  # centre square
        result = fill_semantic_gaps(smap)
        # All four corners should still be 0
        assert result[0, 0] == 0
        assert result[0, -1] == 0
        assert result[-1, 0] == 0
        assert result[-1, -1] == 0

    def test_gap_gets_nearest_class(self):
        """Gap pixels must be assigned the class of the nearest foreground."""
        smap = np.zeros((10, 10), dtype=np.float32)
        smap[1:9, 1:4] = 1   # class 1 on the left
        smap[1:9, 6:9] = 2   # class 2 on the right
        smap[0, 1:9] = 1     # top wall (close gap)
        smap[9, 1:9] = 2     # bottom wall
        result = fill_semantic_gaps(smap)
        # Column 4 is closer to class 1 (cols 1-3), col 5 closer to class 2 (cols 6-8)
        assert result[4, 4] == 1
        assert result[4, 5] == 2

    def test_all_foreground_is_identity(self):
        """No background at all — should return unchanged."""
        smap = np.ones((10, 10), dtype=np.float32) * 3
        result = fill_semantic_gaps(smap)
        np.testing.assert_array_equal(result, smap)

    def test_all_background_is_identity(self):
        """All-zero map — should return unchanged."""
        smap = np.zeros((10, 10), dtype=np.float32)
        result = fill_semantic_gaps(smap)
        assert result.sum() == 0

    def test_output_contains_no_new_class_ids(self):
        """Filled pixels should only use class ids that already exist in the map."""
        smap = np.zeros((30, 30), dtype=np.float32)
        smap[5:25, 5:25] = 7   # a donut ring (class 7)
        smap[10:20, 10:20] = 0  # punch a hole
        result = fill_semantic_gaps(smap)
        present_before = set(np.unique(smap).tolist())
        present_after = set(np.unique(result).tolist())
        assert present_after.issubset(present_before)

    def test_3d_input_raises(self):
        bad = np.zeros((3, 10, 10), dtype=np.float32)
        with pytest.raises(ValueError):
            fill_semantic_gaps(bad)
