"""Manifest utilities for the mouse/rat histopathology patch dataset
(data/hist_classification/*.zip).

See docs/plan.md for the experimental design. Key points encoded here:

- Class = organ (7 classes: brain/heart/kidney/liver/lung/pancreas/spleen).
- mouse liver and rat liver are merged into a single "liver" class
  (species is kept as a separate metadata column for reference).
- Stain (HE / MT) is kept as a metadata column, not collapsed away: HE only
  covers brain/heart/liver, MT covers all 7 organs. Downstream experiments
  treat stain as a stratification axis (docs/plan.md section on scope).
- Patches are never extracted to disk; they are read directly out of the
  zip archives (load_patch_image) to avoid duplicating ~10GB of data.
"""

from __future__ import annotations

import re
import zipfile
from io import BytesIO
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

# zip filename -> (organ, species, stain)
DATASET_FILES: dict[str, tuple[str, str, str]] = {
    "he_mouse_brain.zip": ("brain", "mouse", "he"),
    "he_mouse_heart.zip": ("heart", "mouse", "he"),
    "he_mouse_liver.zip": ("liver", "mouse", "he"),
    "he_rat_liver.zip": ("liver", "rat", "he"),
    "mt_mouse_brain.zip": ("brain", "mouse", "mt"),
    "mt_mouse_heart.zip": ("heart", "mouse", "mt"),
    "mt_mouse_kidney.zip": ("kidney", "mouse", "mt"),
    "mt_mouse_liver.zip": ("liver", "mouse", "mt"),
    "mt_mouse_lung.zip": ("lung", "mouse", "mt"),
    "mt_mouse_pancreas.zip": ("pancreas", "mouse", "mt"),
    "mt_mouse_spleen.zip": ("spleen", "mouse", "mt"),
    "mt_rat_liver.zip": ("liver", "rat", "mt"),
}

# Patch filenames end in "..._<x>_<y>.png"; everything before that is the
# slide identifier. Verified to match 100% of files across all 12 archives
# (0 unmatched) with a regex sweep during development.
_PATCH_NAME_RE = re.compile(r"^(?P<slide>.+)_(?P<x>\d+)_(?P<y>\d+)\.png$")


def parse_patch_name(member_name: str) -> tuple[str, int, int]:
    """Split a patch filename into (slide_stub, x, y)."""
    m = _PATCH_NAME_RE.match(member_name)
    if not m:
        raise ValueError(f"Unexpected patch filename format: {member_name!r}")
    return m.group("slide"), int(m.group("x")), int(m.group("y"))


def build_manifest(data_dir: Path) -> pd.DataFrame:
    """Scan the zip archives under data_dir and build a per-patch manifest.

    Only reads zip directory listings (namelist()); no file is extracted.
    """
    rows = []
    for zip_name, (organ, species, stain) in DATASET_FILES.items():
        zip_path = data_dir / zip_name
        with zipfile.ZipFile(zip_path) as zf:
            for member in zf.namelist():
                slide_stub, x, y = parse_patch_name(member)
                # Slide stubs are only unique within one archive, so prefix
                # with the zip name to get a globally unique slide_id.
                slide_id = f"{zip_name}::{slide_stub}"
                rows.append(
                    {
                        "zip_file": zip_name,
                        "member": member,
                        "organ": organ,
                        "species": species,
                        "stain": stain,
                        "slide_id": slide_id,
                        "x": x,
                        "y": y,
                    }
                )
    df = pd.DataFrame(rows)
    df.insert(0, "patch_id", range(len(df)))
    return df


def assign_outer_folds(
    df: pd.DataFrame, n_splits: int = 5, seed: int = 42
) -> pd.DataFrame:
    """Add an `outer_fold` column via slide-level StratifiedGroupKFold.

    Computed independently per stain (docs/plan.md: HE and MT have
    different class sets, so pooling them into one stratification would be
    meaningless). Every patch from the same slide always gets the same
    fold (data-leak guard: no slide ever appears in two folds).

    Note: some organs have very few slides within one stain (e.g. brain has
    only 6 slides under HE), so with n_splits=5 a handful of folds will be
    backed by a single slide for that class. This is a property of the raw
    dataset, not a bug; it means per-fold variance for those classes will be
    high, which is exactly what the hierarchical bootstrap (see
    lib/probe_eval.py) is meant to surface rather than hide.
    """
    df = df.copy()
    df["outer_fold"] = -1
    for stain, sub in df.groupby("stain"):
        slide_labels = sub.groupby("slide_id")["organ"].agg(lambda s: s.mode().iloc[0])
        slide_ids = slide_labels.index.to_numpy()
        y = slide_labels.to_numpy()
        skf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        fold_of_slide: dict[str, int] = {}
        for fold_idx, (_, test_idx) in enumerate(skf.split(slide_ids, y, groups=slide_ids)):
            for sid in slide_ids[test_idx]:
                fold_of_slide[sid] = fold_idx
        stain_mask = df["stain"] == stain
        df.loc[stain_mask, "outer_fold"] = df.loc[stain_mask, "slide_id"].map(fold_of_slide)
    assert (df["outer_fold"] >= 0).all(), "Every patch must receive an outer_fold."
    return df


def load_patch_image(data_dir: Path, zip_file: str, member: str):
    """Read one patch as a PIL Image directly from its zip archive."""
    from PIL import Image

    zip_path = data_dir / zip_file
    with zipfile.ZipFile(zip_path) as zf:
        with zf.open(member) as f:
            return Image.open(BytesIO(f.read())).convert("RGB")
