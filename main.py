"""
main.py

Runs the refinement pipeline on all .npz files in data/ and saves
before/after comparison images to outputs/.

Each .npz is a stack of per-instance channels (N x H x W). We refine each
channel separately — mixing them together would break the noise filter since
adjacent parts like DOOR and WINDOW would look like one big blob.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # safe for headless / script execution
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

from refinement import (
    ConvexHullStep,
    FillHolesStep,
    GaussianEdgeSmoothingStep,
    MaskRefinementPipeline,
    RemoveSmallComponentsStep,
    fill_semantic_gaps,
)
from visualize import CLASS_MAP

DATA_DIR = Path("data")
OUTPUT_DIR = Path("outputs")


# Round/convex parts get ConvexHullStep — much cleaner than smoothing for these shapes.
# MIRROR=8, WHEEL=10, DOOR_HANDLE=12, HEAD_LIGHT=15, TAIL_LIGHT=17
_CONVEX_PART_IDS = frozenset([8, 10, 12, 15, 17])

# Parts with a legitimate concavity (fender has a wheel arch, pillar is a thin strip etc.)
# — convex hull would incorrectly fill those in, so just use Gaussian smoothing.
# FENDER=16, PILLAR_A=7, SILL=13, ROOF_RAILS=4, SPOILER=5
_NON_CONVEX_PART_IDS = frozenset([4, 5, 7, 13, 16])


def build_pipeline_for_class(class_id: int) -> MaskRefinementPipeline:
    """Pick the right pipeline for a given part class.

    Convex parts get ConvexHullStep, everything else gets Gaussian smoothing.
    The base steps (fill holes, remove noise) are the same for all classes.
    """
    base = [
        FillHolesStep(),
        RemoveSmallComponentsStep(min_area_px=30, min_area_ratio=0.05),
    ]
    if class_id in _CONVEX_PART_IDS:
        return MaskRefinementPipeline(base + [ConvexHullStep()])
    return MaskRefinementPipeline(base + [GaussianEdgeSmoothingStep(sigma=1.5)])


def build_default_pipeline() -> MaskRefinementPipeline:
    """Fallback pipeline with no class awareness — used when class_id is unknown."""
    return MaskRefinementPipeline([
        FillHolesStep(),
        RemoveSmallComponentsStep(min_area_px=30, min_area_ratio=0.05),
        GaussianEdgeSmoothingStep(sigma=1.5),
    ])


def load_instance_channels(npz_path: Path) -> np.ndarray:
    """Load the N x H x W mask stack from an npz file."""
    with np.load(npz_path) as data:
        return data[data.files[0]]


def refine_instance_stack(
    channels: np.ndarray, pipeline: MaskRefinementPipeline | None = None
) -> np.ndarray:
    """Refine each channel independently and rebuild the stack.

    Each channel is binarized, cleaned, then the original class_id is
    re-stamped on the kept pixels. Pass a pipeline to override the
    class-aware default (useful for testing).
    """
    refined = np.zeros_like(channels)
    for i, channel in enumerate(channels):
        class_id = int(channel.max())
        if class_id == 0:
            continue
        binary = (channel > 0).astype(np.uint8)
        per_class_pipeline = pipeline if pipeline is not None else build_pipeline_for_class(class_id)
        clean_binary = per_class_pipeline.refine(binary)
        refined[i][clean_binary.astype(bool)] = class_id
    return refined


def collapse(channels: np.ndarray) -> np.ndarray:
    """Merge all channels into a single 2D map by stamping each channel's class_id."""
    collapsed = np.zeros(channels.shape[1:], dtype=np.float32)
    for channel in channels:
        class_id = np.max(channel)
        if class_id > 0:
            collapsed[channel > 0] = class_id
    return collapsed


def plot_side_by_side(raw_2d: np.ndarray, refined_2d: np.ndarray, title: str, save_path: Path):
    cmap = plt.get_cmap("tab20", 20)
    diff_mask = raw_2d != refined_2d
    changed_px = int(diff_mask.sum())
    total_px = raw_2d.size

    fig, axes = plt.subplots(1, 3, figsize=(22, 7))
    for ax, mask_2d, subtitle in (
        (axes[0], raw_2d, "Raw (model output)"),
        (axes[1], refined_2d, "Refined"),
    ):
        display = mask_2d.copy()
        display[display == 0] = np.nan
        ax.imshow(display, cmap=cmap, interpolation="nearest", vmin=0, vmax=19)
        ax.set_title(subtitle)
        ax.axis("off")

    # Third panel: show exactly which pixels changed (red on a faint grey silhouette)
    ax = axes[2]
    backdrop = (raw_2d > 0).astype(float) * 0.15  # faint silhouette for context
    ax.imshow(backdrop, cmap="gray_r", vmin=0, vmax=1)
    highlight = np.where(diff_mask, 1.0, np.nan)
    ax.imshow(highlight, cmap="autumn_r", vmin=0, vmax=1)
    pct = 100 * changed_px / total_px
    ax.set_title(f"Changed pixels: {changed_px} / {total_px} ({pct:.2f}%)")
    ax.axis("off")

    present_ids = np.unique(
        np.concatenate([raw_2d[raw_2d > 0], refined_2d[refined_2d > 0]])
    ).astype(int)
    legend_elements = [
        Patch(facecolor=cmap(i / 20), label=CLASS_MAP.get(i, str(i))) for i in present_ids
    ]
    fig.legend(handles=legend_elements, bbox_to_anchor=(1.0, 1.0), loc="upper left")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(save_path, bbox_inches="tight", dpi=120)
    plt.close(fig)
    print(f"  saved {save_path}")


def main():
    OUTPUT_DIR.mkdir(exist_ok=True)
    print("Using class-aware pipelines (ConvexHullStep for convex parts, "
          "GaussianEdgeSmoothingStep for others)\n")

    npz_files = sorted(DATA_DIR.glob("*.npz"))
    if not npz_files:
        print(f"No .npz files found in {DATA_DIR}/. Put your mask files there.")
        return

    for npz_path in npz_files:
        print(f"Processing {npz_path.name} ...")
        try:
            channels = load_instance_channels(npz_path)
        except Exception as exc:
            print(f"  SKIPPED - could not load file: {exc}")
            continue

        raw_2d = collapse(channels)
        refined_channels = refine_instance_stack(channels)
        refined_2d = collapse(refined_channels)
        # Fill gaps on the collapsed map that per-channel steps couldn't see
        refined_2d = fill_semantic_gaps(refined_2d).astype(refined_2d.dtype)

        changed_px = int(np.sum(raw_2d != refined_2d))
        print(f"  {channels.shape[0]} instances | {changed_px} pixels changed by refinement")

        save_path = OUTPUT_DIR / f"{npz_path.stem}_before_after.png"
        plot_side_by_side(raw_2d, refined_2d, npz_path.name, save_path)

    print(f"\nDone. See {OUTPUT_DIR}/ for before/after images.")


if __name__ == "__main__":
    main()
