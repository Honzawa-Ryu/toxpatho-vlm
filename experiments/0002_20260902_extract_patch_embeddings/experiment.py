"""Extract frozen-encoder embeddings for one model across every patch in the
manifest built by experiment 0001.

For each patch, writes one row per available feature key (vision_cls,
vision_gap, llm_avg -- see lib/vlm_features.FEATURE_KEYS_BY_MODEL) into
shard files under the run directory, plus a shards_index.json describing how
to reconstruct the full (patch_id-aligned) feature matrix downstream.

CAVEAT: CONCH/UNI require a gated HuggingFace repo (license acceptance with
an institutional email) and HF_TOKEN in the environment; Gemma3/PaliGemma2
require enough GPU memory for the requested size. None of this was
downloadable/testable in the sandbox this was written in -- see
lib/vlm_features.py docstring for what to check first if a model fails to
load.
"""

import argparse
import json
import logging
import os
import sys
import time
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
    parser.add_argument("--model", required=True, help="Key into lib.vlm_features.MODEL_REGISTRY")
    return parser.parse_args()


def main() -> None:
    project_root = _get_project_root()
    sys.path.insert(0, str(project_root))

    from lib.hist_data import load_patch_image
    from lib.output_utils import complete_run, get_run_dir, write_run_metadata
    from lib.stain_norm import is_background, macenko_normalize
    from lib.vlm_features import FEATURE_KEYS_BY_MODEL, build_extractor

    exp_name = os.environ["EXP_NAME"]
    data_dir = Path(os.environ.get("DATASET_DIR", str(project_root / "data"))) / "hist_classification"
    output_root = os.environ.get("OUTPUT_ROOT")

    args = parse_args()
    variant_key = args.model

    run_dir = get_run_dir(project_root, __file__, variant_key, output_root=output_root)
    logger = setup_logger(run_dir, exp_name)

    config = load_config(Path(__file__).parent)
    shard_size = config.get("shard_size", 500)
    apply_macenko_for_he = config.get("apply_macenko_for_he", True)
    white_threshold = config.get("background_white_threshold", 235)
    max_white_frac = config.get("background_max_white_frac", 0.9)
    llm_prompt = config.get("llm_prompt", "Extract features for pathology tissue classification.")
    seed = config.get("seed", 42)

    write_run_metadata(run_dir, exp_name=exp_name, variant_key=variant_key, model=args.model)

    manifest_path = project_root / config["manifest_path"]
    logger.info(f"Loading manifest: {manifest_path}")
    manifest = pd.read_parquet(manifest_path)
    expected_keys = FEATURE_KEYS_BY_MODEL[args.model]
    logger.info(f"Model: {args.model} -> expected feature keys: {expected_keys}")

    # Applied only to the follow-up `*-probe` variants: they run four LLM
    # forward passes per patch, so the full 83k-patch sweep would take a day.
    # Scoped by model name rather than plain config so that re-running any of
    # the eight main models can never silently subsample them.
    max_per_slide = config.get("probe_max_patches_per_slide") if args.model.endswith("-probe") else None
    if max_per_slide:
        # Used by the follow-up probe variants, which run several LLM forward
        # passes per patch and would otherwise take a day. Whole slides are
        # always kept (several organs have <20 slides, so dropping any would
        # gut the class); only the number of patches drawn from each is capped,
        # deterministically by seed so every model sees the same patches.
        before = len(manifest)
        # Shuffle once, then take the first `max_per_slide` rows of each slide.
        # (`groupby(...).head(n)` naturally keeps whole small groups intact,
        # and unlike `.apply` it does not drop the grouping column.)
        shuffled = manifest.sample(frac=1.0, random_state=seed)
        keep_index = shuffled.groupby("slide_id").head(max_per_slide).index
        manifest = manifest.loc[manifest.index.isin(keep_index)].reset_index(drop=True)
        logger.info(
            f"Subsampled to <={max_per_slide} patches/slide: {before} -> {len(manifest)} "
            f"({manifest['slide_id'].nunique()} slides retained)"
        )

    extractor = build_extractor(args.model, device="cuda")
    if hasattr(extractor, "llm_prompt"):
        extractor.llm_prompt = llm_prompt
    extractor.load()

    shard_paths: list[str] = []
    skipped_background = 0

    buffer_patch_ids: list[int] = []
    buffer_features: dict[str, list[np.ndarray]] = {k: [] for k in expected_keys}

    def flush(shard_idx: int) -> None:
        nonlocal buffer_patch_ids, buffer_features
        if not buffer_patch_ids:
            return
        shard_path = run_dir / f"shard_{shard_idx:05d}.npz"
        np.savez(
            shard_path,
            patch_id=np.array(buffer_patch_ids, dtype=np.int64),
            **{k: np.stack(v, axis=0) for k, v in buffer_features.items()},
        )
        shard_paths.append(shard_path.name)
        buffer_patch_ids = []
        buffer_features = {k: [] for k in expected_keys}

    n_total = len(manifest)
    t0 = time.time()
    n_processed = 0
    shard_idx = 0

    for row in manifest.itertuples(index=False):
        image = load_patch_image(data_dir, row.zip_file, row.member)
        image_arr = np.asarray(image)
        if is_background(image_arr, white_threshold, max_white_frac):
            skipped_background += 1
            continue
        if row.stain == "he" and apply_macenko_for_he:
            image = macenko_normalize(image)

        features = extractor.extract_one(image)
        for k in expected_keys:
            buffer_features[k].append(features[k])
        buffer_patch_ids.append(row.patch_id)
        n_processed += 1

        if len(buffer_patch_ids) >= shard_size:
            flush(shard_idx)
            shard_idx += 1

        if n_processed % 1000 == 0:
            elapsed = time.time() - t0
            logger.info(
                f"{n_processed}/{n_total} patches "
                f"({n_processed / elapsed:.2f} images/sec, {skipped_background} skipped as background)"
            )

    flush(shard_idx)
    elapsed = time.time() - t0
    throughput = n_processed / elapsed if elapsed > 0 else float("nan")

    index = {
        "model": args.model,
        "feature_keys": expected_keys,
        "shard_paths": shard_paths,
        "n_processed": n_processed,
        "n_skipped_background": skipped_background,
        "n_total_manifest_rows": n_total,
        "elapsed_sec": elapsed,
        "throughput_images_per_sec": throughput,
    }
    (run_dir / "shards_index.json").write_text(json.dumps(index, indent=2, ensure_ascii=False))
    logger.info(f"Done: {n_processed} patches, {throughput:.2f} images/sec.")

    complete_run(run_dir)


if __name__ == "__main__":
    main()
