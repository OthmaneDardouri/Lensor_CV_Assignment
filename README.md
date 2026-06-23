# Mask Refinement Pipeline

## Setup

```bash
pip install -r requirements.txt
python main.py    # saves before/after images to outputs/
pytest tests/ -v  # run tests
```

## Architecture

Each refinement op is a small class with one method: `apply(mask) -> mask`. The pipeline is just a list of them run in order. Adding a step means writing a class and dropping it in the list — nothing else changes. I also pick a different pipeline per part class (e.g. wheels get convex hull since they're near-circular, fenders don't since they have a wheel arch cutout that shouldn't be filled). After per-channel refinement, there's a second pass on the collapsed 2D map to close any seam gaps between adjacent parts that individual channels can't see.

## Scaling to 10x data

`refine_batch()` already parallelises across masks with `ProcessPoolExecutor` — first step is just raising `n_workers` to use all cores. Beyond that, move the batch loop to a job queue (Ray, Celery) to spread across machines. At that scale I/O becomes the bottleneck before CPU does, so switching from one `.npz` per file to a sharded format helps. If GPU is available, `kornia.morphology` handles batched morphological ops in a single kernel call.

## Adding steps

Subclass `RefinementStep`, implement `apply()`, add it to the pipeline list. Obvious next things for this domain would be shape priors per class (e.g. reject a window mask with a weird aspect ratio), cross-channel overlap checks, or confidence-weighted thresholds if the model exposes per-pixel scores.
