"""Are the between-model rankings an artifact of one particular fold split?

Experiment 0003 evaluates every model against a single slide-level fold
assignment (lib/hist_data.assign_outer_folds, seed 42). That matters more here
than it usually would: in the MT stratum six of the seven organs are backed by
6-18 slides each, so a 5-fold split puts only 1-4 slides of those classes in
each test fold. A ranking separated by ~0.01 balanced accuracy could plausibly
be produced by which particular slides happened to land where.

This experiment re-runs the same nested probe under `n_seeds` independent fold
assignments and reports the spread of each variant's score, plus how often each
contested ordering holds. It reuses the embeddings from 0002 -- no GPU, no
re-extraction.

No bootstrap and no UMAP here: the question is only whether the point estimate
and the ordering move when the split moves, and those two steps dominate the
runtime of 0003. Results are written after every seed so a job that runs out of
time still reports the seeds it finished.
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


def load_feature_matrix(embeddings_run_dir: Path, pooling: str):
    index = json.loads((embeddings_run_dir / "shards_index.json").read_text())
    patch_ids, vectors = [], []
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

    from lib.hist_data import assign_outer_folds
    from lib.output_utils import complete_run, get_run_dir, write_run_metadata
    from lib.probe_eval import run_nested_linear_probe
    from lib.vlm_features import FEATURE_KEYS_BY_MODEL
    from sklearn.metrics import balanced_accuracy_score, f1_score
    from sklearn.preprocessing import LabelEncoder

    exp_name = os.environ["EXP_NAME"]
    output_root = os.environ.get("OUTPUT_ROOT")

    args = parse_args()
    model_key, pooling = args.model_pooling.split(":")
    variant_key = f"{model_key}__{pooling}__{args.stain}"

    run_dir = get_run_dir(project_root, __file__, variant_key, output_root=output_root)
    logger = setup_logger(run_dir, exp_name)

    config = load_config(Path(__file__).parent)
    n_seeds = config.get("n_seeds", 10)
    n_splits = config.get("n_splits", 5)

    write_run_metadata(run_dir, exp_name=exp_name, variant_key=variant_key,
                       model=model_key, pooling=pooling, stain=args.stain)
    logger.info(f"Starting: {exp_name} / {variant_key} ({n_seeds} fold seeds)")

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
    merged = manifest.merge(feature_index, on="patch_id", how="inner")

    X = X_all[merged["_feature_row"].to_numpy()]
    y = merged["organ"].to_numpy()
    groups = merged["slide_id"].to_numpy()
    n_slides_per_class = merged.groupby("organ")["slide_id"].nunique().to_dict()
    logger.info(
        f"n_patches={len(merged)} n_slides={merged['slide_id'].nunique()} "
        f"slides/class={n_slides_per_class}"
    )

    label_encoder = LabelEncoder().fit(y)
    y_enc = label_encoder.transform(y)

    per_seed = []
    for seed in range(n_seeds):
        # Re-derive the whole fold assignment from this seed. assign_outer_folds
        # stratifies per stain, so it needs the stain column alongside the rows
        # actually being evaluated.
        refolded = assign_outer_folds(merged[["slide_id", "organ", "stain"]], n_splits=n_splits, seed=seed)
        outer_fold = refolded["outer_fold"].to_numpy()

        result = run_nested_linear_probe(X, y, groups, outer_fold, seed=seed)
        entry = {
            "fold_seed": seed,
            "balanced_accuracy": float(balanced_accuracy_score(y_enc, result.oof_pred)),
            "macro_f1": float(f1_score(y_enc, result.oof_pred, average="macro")),
            "per_fold_best_c": result.per_fold_best_c,
        }
        per_seed.append(entry)
        logger.info(
            f"[seed {seed}] balanced_accuracy={entry['balanced_accuracy']:.4f} "
            f"macro_f1={entry['macro_f1']:.4f}"
        )

        # Written every seed: a job killed at the time limit still reports what
        # it finished, and the aggregate script can use a partial run.
        ba = np.array([e["balanced_accuracy"] for e in per_seed])
        (run_dir / "results.json").write_text(json.dumps({
            "model": model_key,
            "pooling": pooling,
            "stain": args.stain,
            "n_patches": int(len(merged)),
            "n_slides": int(merged["slide_id"].nunique()),
            "n_slides_per_class": n_slides_per_class,
            "n_splits": n_splits,
            "n_seeds_requested": n_seeds,
            "n_seeds_done": len(per_seed),
            "balanced_accuracy_mean": float(ba.mean()),
            "balanced_accuracy_sd": float(ba.std(ddof=1)) if len(ba) > 1 else None,
            "balanced_accuracy_min": float(ba.min()),
            "balanced_accuracy_max": float(ba.max()),
            "per_seed": per_seed,
        }, indent=2, ensure_ascii=False))

    complete_run(run_dir)
    logger.info("Done.")


if __name__ == "__main__":
    main()
