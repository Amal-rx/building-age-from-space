"""Set aside ~20% of Madrid (whole 2 km blocks) as a LOCKED final exam.

The locked blocks are excluded from every comparison, tuning and DANN experiment.
They are opened exactly once, at the end, to confirm the chosen pipeline's score.
Run once; the block list is written to results/lockbox_blocks.json and reused.

Usage (repo root):  python work/make_lockbox.py
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compare_models as cm  # noqa: E402

OUT = cm.ROOT / "work" / "results" / "lockbox_blocks.json"

if OUT.exists():
    sys.exit(f"{OUT} already exists - the lockbox is fixed; not overwriting.")

X, y, pid = cm.load()
groups = cm.block_ids(pid)
# 5 class-balanced spatial folds with a dedicated seed; fold 0 becomes the lockbox (~20%)
_, lock_idx = next(iter(cm.spatial_folds(y, groups, 5, seed=2026)))
lock_blocks = sorted(int(g) for g in np.unique(groups[lock_idx]))
info = {
    "seed": 2026,
    "block_size_pixels": cm.BLOCK,
    "n_blocks_locked": len(lock_blocks),
    "n_pixels_locked": int(len(lock_idx)),
    "share_locked": round(len(lock_idx) / len(y), 4),
    "class_mix_locked": {int(c): round(float((y[lock_idx] == c).mean()), 3) for c in cm.CLASSES},
    "class_mix_all": {int(c): round(float((y == c).mean()), 3) for c in cm.CLASSES},
    "blocks": lock_blocks,
}
OUT.write_text(json.dumps(info, indent=2))
print({k: v for k, v in info.items() if k != "blocks"})
