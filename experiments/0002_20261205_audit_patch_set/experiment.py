"""0002 パッチ集合の監査: toxpatho-uni 0010 のパッチ集合を、この研究の評価に使ってよいかを確かめる。

学習・評価はしない。GPU は使わない（縮小は CPU の torch で 0010 と同じ手順）。holdout は分割表の照合にだけ使い、画像は読まない。
出力: results.json（監査の要約）、patches_256_uint8.npy（後の実験が WSI を読み直さずに済むように）、
      hard_negative_audit.csv、rep_points.csv、rep_points_hist.png、image_check.csv。
"""
import json
import logging
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import shapely
import yaml
from shapely.geometry import shape


def label_col(label: str) -> str:
    return "".join(c if c.isalnum() else "_" for c in label).strip("_").lower()


def norm_name(s) -> str:
    return "".join(ch for ch in str(s).lower() if ch.isalnum())


def rep_points(geojson_path: Path, labels: list[str]) -> np.ndarray:
    pts = []
    for ft in json.load(open(geojson_path))["features"]:
        if ft["properties"]["classification"]["name"] not in labels:
            continue
        g = shapely.make_valid(shape(ft["geometry"]))
        if not g.is_empty:
            p = g.representative_point()
            pts.append((p.x, p.y))
    return np.asarray(pts, dtype=float).reshape(-1, 2)


def main() -> None:
    project_root = Path(os.environ["PROJECT_ROOT"])
    sys.path.insert(0, str(project_root))
    from lib.output_utils import complete_run, get_run_dir, write_run_metadata

    config = yaml.safe_load(open(Path(__file__).parent / "config.yml"))
    run_dir = Path(get_run_dir(project_root, __file__, "default", output_root=os.environ.get("OUTPUT_ROOT")))
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(run_dir / "experiment.log")])
    log = logging.getLogger()
    write_run_metadata(run_dir, exp_name=os.environ["EXP_NAME"], variant_key="default")

    uni = Path(config["uni_root"])
    K = pd.read_parquet(uni / config["patches"])
    K["slide_id"] = K["slide_id"].astype(str)
    res: dict = {"n_patches": int(len(K)), "n_wsi": int(K["slide_id"].nunique()), "n_compounds": int(K["compound"].nunique())}
    tasks = [c[len("task__"):] for c in K.columns if c.startswith("task__")]
    res["task_counts"] = {t: int(K[f"task__{t}"].sum()) for t in tasks}
    res["n_multi_task_patches"] = int((K[[f"task__{t}" for t in tasks]].sum(axis=1) > 1).sum())
    res["duplicate_patch_rows"] = int(K.duplicated(["slide_id", "patch_idx"]).sum())

    # --- (b) 分割 ---
    S = pd.read_csv(config["split_csv"], dtype={"slide_id": str, "EXP_ID": str})
    dev, hold = S[S["split"] == "dev"], S[S["split"] == "holdout"]
    hold_cpd = {norm_name(c) for c in hold["COMPOUND_NAME"].dropna()}
    hold_exp = set(hold["EXP_ID"].dropna())
    K_exp = set(K["EXP_ID"].dropna().astype(str))
    res["split"] = {
        "patch_slides_not_in_dev": sorted(set(K["slide_id"]) - set(dev["slide_id"])),
        "patch_slides_in_holdout": sorted(set(K["slide_id"]) & set(hold["slide_id"])),
        "patch_compounds_in_holdout_normalized": sorted({c for c in K["compound"].unique() if norm_name(c) in hold_cpd}),
        "split_csv_compound_overlap_normalized": sorted({norm_name(c) for c in dev["COMPOUND_NAME"].dropna()} & hold_cpd),
        "patch_exp_ids_in_holdout": sorted(K_exp & hold_exp),
        "split_csv_exp_overlap": sorted(set(dev["EXP_ID"].dropna()) & hold_exp),
        "duplicate_wsi_files": int(K.drop_duplicates("slide_id")["wsi_file"].duplicated().sum()),
        "compounds_unknown_or_empty": sorted(c for c in K["compound"].unique() if not str(c).strip() or "unknown" in str(c).lower()),
    }

    # --- (c) fold ---
    fold_maps = {k: pd.read_csv(uni / v).set_index("compound")["fold"].to_dict() for k, v in config["folds"].items()}
    res["folds"] = {}
    for key, fm in fold_maps.items():
        cpds = set(K["compound"].unique())
        res["folds"][key] = {"n_compounds_with_fold": len(cpds & set(fm)), "missing": sorted(cpds - set(fm)),
                             "fold_sizes_in_patch_set": pd.Series([fm[c] for c in K["compound"] if c in fm]).value_counts().sort_index().to_dict()}

    # --- (d) 難陰性の共陽性 ---
    tcols = sorted({f"touch__{label_col(l)}" for ls in config["targets"].values() for l in ls})
    PT = pd.read_parquet(config["patch_table"], columns=["slide_id", "patch_idx"] + tcols)
    PT["slide_id"] = PT["slide_id"].astype(str)
    KT = K.merge(PT, on=["slide_id", "patch_idx"], how="left", validate="one_to_one")
    res["patch_table_unmatched"] = int(KT[tcols].isna().any(axis=1).sum())
    audit = []
    for t, labels in config["targets"].items():
        touch_t = KT[[f"touch__{label_col(l)}" for l in labels]].fillna(False).any(axis=1).to_numpy()
        pos = KT[f"task__{t}"].to_numpy()
        for src in [config["negative_task"]] + [o for o in config["other_tasks"] if o != t]:
            m = KT[f"task__{src}"].to_numpy() & ~pos
            audit.append({"target": t, "negative_source": src, "n": int(m.sum()), "n_co_positive": int((m & touch_t).sum()),
                          "n_also_other_source": int((m & (KT[[f"task__{o}" for o in tasks if o not in (src, t)]].sum(axis=1).to_numpy() > 0)).sum())})
        neg_any = (KT[[f"task__{s}" for s in [config["negative_task"]] + [o for o in config["other_tasks"] if o != t]]].any(axis=1).to_numpy() & ~pos)
        res.setdefault("negatives_after_rule", {})[t] = {"n_neg_candidates": int(neg_any.sum()), "n_excluded_co_positive": int((neg_any & touch_t).sum()),
                                                        "n_neg_kept": int((neg_any & ~touch_t).sum()), "n_pos": int(pos.sum()),
                                                        "n_pos_wsi": int(KT.loc[pos, "slide_id"].nunique())}
    pd.DataFrame(audit).to_csv(run_dir / "hard_negative_audit.csv", index=False)

    # --- (e) 正例パッチの中の代表点の相対座標 ---
    gdir = Path(config["geojson_dir"])
    rows = []
    for t, labels in config["targets"].items():
        P = K[K[f"task__{t}"]]
        for sid, d in P.groupby("slide_id"):
            pts = rep_points(gdir / f"{sid}.svs.geojson", labels)
            for _, r in d.iterrows():
                s = float(r["patch_size_level0"])
                inside = pts[(pts[:, 0] >= r["x"]) & (pts[:, 0] < r["x"] + s) & (pts[:, 1] >= r["y"]) & (pts[:, 1] < r["y"] + s)]
                for px, py in inside:
                    rows.append({"target": t, "slide_id": sid, "patch_idx": int(r["patch_idx"]), "n_in_patch": len(inside),
                                 "rx": (px - r["x"]) / s, "ry": (py - r["y"]) / s})
    R = pd.DataFrame(rows)
    R.to_csv(run_dir / "rep_points.csv", index=False)
    res["rep_points"] = {}
    for t, d in R.groupby("target"):
        dist = np.hypot(d["rx"] - 0.5, d["ry"] - 0.5)
        res["rep_points"][t] = {"n_points": int(len(d)), "n_patches": int(d.groupby(["slide_id", "patch_idx"]).ngroups),
                                "mean_rx": float(d["rx"].mean()), "mean_ry": float(d["ry"].mean()),
                                "frac_central_third": float(((d["rx"].between(1 / 3, 2 / 3)) & (d["ry"].between(1 / 3, 2 / 3))).mean()),
                                "median_dist_from_center": float(dist.median()),
                                "uniform_expected_central_third": 1 / 9, "uniform_expected_median_dist": 0.383}
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(config["targets"]), figsize=(4.2 * len(config["targets"]), 4), constrained_layout=True)
    for ax, (t, d) in zip(np.atleast_1d(axes), R.groupby("target")):
        h = ax.hist2d(d["rx"], d["ry"], bins=16, range=[[0, 1], [0, 1]], cmap="viridis")
        ax.set_title(f"{t} (n={len(d)})")
        ax.set_xlabel("x in patch (0-1)")
        ax.set_ylabel("y in patch (0-1)")
        ax.invert_yaxis()
        fig.colorbar(h[3], ax=ax, label="points")
    fig.savefig(run_dir / "rep_points_hist.png", dpi=150)

    # --- (a) 座標: 256 px を読み直し、224 px に縮めて 0010 の画像と照合 ---
    import openslide
    import torch
    import torch.nn.functional as Fn
    from torch.utils.data import DataLoader, Dataset

    size = config["out_size"]
    ref = np.load(uni / config["images_224"], mmap_mode="r")
    assert len(ref) == len(K), "0010 の画像と表の行数が違う"

    class Patches(Dataset):
        def __len__(self):
            return len(K)

        def __getitem__(self, i):
            r = K.iloc[i]
            s = int(r["patch_size_level0"])
            with openslide.OpenSlide(r["wsi_file"]) as ws:
                im = ws.read_region((int(r["x"]), int(r["y"])), 0, (s, s)).convert("RGB")
            a = np.asarray(im).copy()
            x = torch.from_numpy(a).permute(2, 0, 1).float()[None]
            x = Fn.interpolate(x, size=size, mode="bilinear", antialias=True, align_corners=False)[0]
            return torch.from_numpy(a), x.round().clamp(0, 255).to(torch.uint8).permute(1, 2, 0), i

    out256 = np.lib.format.open_memmap(run_dir / "patches_256_uint8.npy", mode="w+", dtype=np.uint8, shape=(len(K), 256, 256, 3))
    diffs = np.zeros(len(K), dtype=np.int16)
    t0 = time.time()
    for a, x, i in DataLoader(Patches(), batch_size=config["batch_size"], num_workers=config["num_workers"], shuffle=False):
        i = i.numpy()
        out256[i] = a.numpy()
        diffs[i] = np.abs(x.numpy().astype(np.int16) - ref[i].astype(np.int16)).reshape(len(i), -1).max(axis=1)
    out256.flush()
    pd.DataFrame({"slide_id": K["slide_id"], "patch_idx": K["patch_idx"], "max_abs_diff": diffs}).to_csv(run_dir / "image_check.csv", index=False)
    res["image_check"] = {"read_s": time.time() - t0, "n_exact": int((diffs == 0).sum()), "n_le1": int((diffs <= 1).sum()),
                          "max_abs_diff": int(diffs.max()), "n_gt_10": int((diffs > 10).sum())}

    (run_dir / "results.json").write_text(json.dumps(res, indent=2, ensure_ascii=False, default=str))
    log.info(json.dumps(res, ensure_ascii=False, default=str))
    complete_run(run_dir)


if __name__ == "__main__":
    main()
