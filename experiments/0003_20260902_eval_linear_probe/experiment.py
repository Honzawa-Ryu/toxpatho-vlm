"""Linear Probe evaluation for one (model, pooling, stain) combination.

Reads:
  - the manifest from experiment 0001 (organ/species/stain/slide_id/outer_fold)
  - the feature shards from experiment 0002 for the given model

Runs the nested Group-CV linear probe + hierarchical bootstrap
(lib/probe_eval.py) and a UMAP plot, per docs/plan.md 5.2-5.5.

`--model-pooling` is a single "model:pooling" token (instead of two separate
--model/--pooling GRID dimensions) so that the GRID_ARGS x GRID_VALUES direct
product in run_slurm.sh only enumerates (model, pooling) pairs that actually
exist (see lib.vlm_features.FEATURE_KEYS_BY_MODEL) -- crossing every model
with every pooling naively would include nonexistent combinations (e.g.
siglip-vit-b has no vision_cls) and blow past make preflight's 50-combination
safety limit.
"""

import argparse
import json
import logging
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="config.yml")
    parser.add_argument("--model-pooling", required=True, dest="model_pooling", help="'<model_key>:<pooling>'")
    parser.add_argument("--stain", required=True, choices=["he", "mt", "all"])
    return parser.parse_args()


def load_feature_matrix(embeddings_run_dir: Path, pooling: str) -> pd.DataFrame:
    """Concatenate all shards for one model into a (patch_id, feature) DataFrame."""
    index = json.loads((embeddings_run_dir / "shards_index.json").read_text())
    patch_ids = []
    vectors = []
    for shard_name in index["shard_paths"]:
        shard = np.load(embeddings_run_dir / shard_name)
        patch_ids.append(shard["patch_id"])
        vectors.append(shard[pooling])
    patch_id = np.concatenate(patch_ids)
    X = np.concatenate(vectors, axis=0)
    return pd.DataFrame({"patch_id": patch_id, "_feature_row": range(len(patch_id))}), X


def main() -> None:
    project_root = _get_project_root()
    sys.path.insert(0, str(project_root))

    from lib.output_utils import complete_run, get_run_dir, write_run_metadata
    from lib.probe_eval import (
        C_GRID,
        hierarchical_bootstrap,
        per_class_report,
        plot_umap,
        run_nested_linear_probe,
    )
    from lib.vlm_features import FEATURE_KEYS_BY_MODEL

    exp_name = os.environ["EXP_NAME"]
    output_root = os.environ.get("OUTPUT_ROOT")

    args = parse_args()
    model_key, pooling = args.model_pooling.split(":")
    variant_key = f"{model_key}__{pooling}__{args.stain}"

    run_dir = get_run_dir(project_root, __file__, variant_key, output_root=output_root)
    logger = setup_logger(run_dir, exp_name)

    config = load_config(Path(__file__).parent)
    seed = config.get("seed", 42)
    n_bootstrap = config.get("n_bootstrap", 1000)

    write_run_metadata(run_dir, exp_name=exp_name, variant_key=variant_key, model=model_key, pooling=pooling, stain=args.stain)
    logger.info(f"Starting: {exp_name} / {variant_key}")

    if pooling not in FEATURE_KEYS_BY_MODEL[model_key]:
        logger.warning(f"Model {model_key!r} does not produce pooling {pooling!r}; skipping.")
        (run_dir / "results.json").write_text(
            json.dumps({"skipped": True, "reason": "pooling_not_available_for_model"}, indent=2)
        )
        complete_run(run_dir)
        return

    manifest_path = project_root / config["manifest_path"]
    manifest = pd.read_parquet(manifest_path)
    if args.stain != "all":
        manifest = manifest[manifest["stain"] == args.stain].reset_index(drop=True)

    embeddings_run_dir = project_root / "outputs" / config["embeddings_exp"] / model_key
    feature_index, X_all = load_feature_matrix(embeddings_run_dir, pooling)

    # Inner-join manifest (filtered by stain) with available embeddings (some
    # patches were skipped as background in experiment 0002).
    merged = manifest.merge(feature_index, on="patch_id", how="inner")
    n_dropped = len(manifest) - len(merged)
    if n_dropped:
        logger.info(f"{n_dropped} manifest rows had no embedding (skipped as background upstream).")

    X = X_all[merged["_feature_row"].to_numpy()]
    y = merged["organ"].to_numpy()
    groups = merged["slide_id"].to_numpy()
    outer_fold = merged["outer_fold"].to_numpy()

    logger.info(f"n_patches={len(merged)} n_slides={merged['slide_id'].nunique()} n_classes={merged['organ'].nunique()}")

    result = run_nested_linear_probe(X, y, groups, outer_fold, seed=seed)
    boot = hierarchical_bootstrap(y, groups, result, n_bootstrap=n_bootstrap, seed=seed)
    class_report = per_class_report(y, result)

    # Warn rather than fail: a boundary hit is still a usable number, but it
    # means the reported score is not the best this embedding can do, so the
    # between-model comparison it feeds is suspect (docs/plan.md 5.4).
    boundary = {c for c in result.per_fold_best_c if c in (min(C_GRID), max(C_GRID))}
    if boundary:
        logger.warning(
            f"Selected C hit the grid boundary {sorted(boundary)} "
            f"(grid: {min(C_GRID)}..{max(C_GRID)}); consider widening C_GRID."
        )

    plot_umap(
        X,
        y,
        title=f"{model_key} / {pooling} / {args.stain}",
        out_path=run_dir / "umap.png",
        seed=seed,
    )

    # Out-of-fold predictions + bootstrap replicates, so that paired
    # between-model tests (docs/plan.md 5.5), confusion analyses and metric
    # changes can be done afterwards without re-fitting every probe.
    np.savez_compressed(
        run_dir / "oof_predictions.npz",
        patch_id=merged["patch_id"].to_numpy(),
        slide_id=groups,
        y_true=y,
        oof_pred=result.oof_pred,
        oof_proba=result.oof_proba.astype(np.float32),
        classes=result.classes_,
    )
    np.savez_compressed(
        run_dir / "bootstrap_replicates.npz",
        slides_fingerprint=boot.slides_fingerprint,
        **boot.replicates,
    )

    results = {
        "model": model_key,
        "pooling": pooling,
        "stain": args.stain,
        "n_patches": int(len(merged)),
        "n_slides": int(merged["slide_id"].nunique()),
        "n_classes": int(merged["organ"].nunique()),
        "feature_dim": int(X.shape[1]),
        "c_grid": list(C_GRID),
        "per_fold_best_c": result.per_fold_best_c,
        "c_grid_boundary_hit": sorted(boundary),
        "slides_fingerprint": boot.slides_fingerprint,
        "bootstrap": boot.summary,
        **class_report,
    }
    (run_dir / "results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False))
    logger.info(json.dumps(boot.summary, indent=2, ensure_ascii=False))

    complete_run(run_dir)
    logger.info("Done.")


if __name__ == "__main__":
    main()
