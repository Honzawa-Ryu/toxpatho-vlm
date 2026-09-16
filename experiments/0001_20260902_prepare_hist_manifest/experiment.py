"""Build the per-patch manifest for data/hist_classification/*.zip.

Output: manifest.parquet with columns
    patch_id, zip_file, member, organ, species, stain, slide_id, x, y, outer_fold
one row per patch, no images extracted. See docs/plan.md for the dataset
scope decisions (organ = class, mouse/rat liver merged, stain kept as a
metadata/stratification column) and section 5.2 for the fold design.
"""

import json
import logging
import os
import sys
from pathlib import Path

import yaml


def _get_project_root() -> Path:
    project_root = os.environ.get("PROJECT_ROOT")
    if not project_root:
        print("Error: PROJECT_ROOT is not set. Run via run_slurm.sh.", file=sys.stderr)
        sys.exit(1)
    return Path(project_root)


def setup_logger(run_dir: Path, name: str = "experiment") -> logging.Logger:
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")

    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    fh = logging.FileHandler(run_dir / "experiment.log")
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    return logger


def load_config(exp_dir: Path) -> dict:
    config_path = exp_dir / "config.yml"
    if not config_path.exists():
        return {}
    with open(config_path) as f:
        return yaml.safe_load(f) or {}


def main() -> None:
    project_root = _get_project_root()
    sys.path.insert(0, str(project_root))

    from lib.hist_data import assign_outer_folds, build_manifest
    from lib.output_utils import complete_run, get_run_dir, write_run_metadata

    exp_name = os.environ["EXP_NAME"]
    data_dir = Path(os.environ.get("DATASET_DIR", str(project_root / "data"))) / "hist_classification"
    output_root = os.environ.get("OUTPUT_ROOT")

    variant_key = "default"
    run_dir = get_run_dir(project_root, __file__, variant_key, output_root=output_root)
    logger = setup_logger(run_dir, exp_name)

    config = load_config(Path(__file__).parent)
    seed: int = config.get("seed", 42)
    n_outer_splits: int = config.get("n_outer_splits", 5)

    write_run_metadata(run_dir, exp_name=exp_name, variant_key=variant_key)

    logger.info(f"Starting: {exp_name} / {variant_key}")
    logger.info(f"data_dir: {data_dir}")

    df = build_manifest(data_dir)
    logger.info(f"Built manifest: {len(df)} patches across {df['slide_id'].nunique()} slides.")

    df = assign_outer_folds(df, n_splits=n_outer_splits, seed=seed)

    manifest_path = run_dir / "manifest.parquet"
    df.to_parquet(manifest_path, index=False)
    logger.info(f"Wrote {manifest_path}")

    summary = {
        "n_patches": int(len(df)),
        "n_slides": int(df["slide_id"].nunique()),
        "by_stain_organ": (
            df.groupby(["stain", "organ"])
            .agg(n_patches=("patch_id", "size"), n_slides=("slide_id", "nunique"))
            .reset_index()
            .to_dict(orient="records")
        ),
        "by_stain_organ_fold_slide_counts": (
            df.groupby(["stain", "organ", "outer_fold"])["slide_id"]
            .nunique()
            .reset_index(name="n_slides")
            .to_dict(orient="records")
        ),
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    logger.info(json.dumps(summary["by_stain_organ"], indent=2, ensure_ascii=False))

    complete_run(run_dir)
    logger.info("Done.")


if __name__ == "__main__":
    main()
