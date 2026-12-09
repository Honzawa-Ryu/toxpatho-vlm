"""0008 RQ2: トークンのスコア最大の位置と Bayer のポリゴンの距離。対照（中心・位置の事前分布・組織内の一様）と比べる。

学習はしない。holdout は読まない。座標は元の 256 px のパッチ（level 0、20 倍）。トークン k（行優先、格子 g×g）の中心は
((k % g + 0.5)·256/g, (k // g + 0.5)·256/g)。スコア最大のトークンが複数あるときは、それらの中心の平均を使う。
"""
import json
import logging
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import shapely
import shapely.affinity
import yaml
from shapely.geometry import box, shape


def target_union_local(geojson_path: Path, labels: list[str], rows: pd.DataFrame) -> dict:
    """行ごとに、パッチ内に切り抜いて原点をパッチの左上に移したポリゴンの和。"""
    gs = []
    for ft in json.load(open(geojson_path))["features"]:
        if ft["properties"]["classification"]["name"] in labels:
            g = shapely.make_valid(shape(ft["geometry"]))
            if not g.is_empty:
                gs.append(g)
    out = {}
    for i, r in rows.iterrows():
        pb = box(r["x"], r["y"], r["x"] + 256, r["y"] + 256)
        local = [shapely.affinity.translate(g.intersection(pb), -r["x"], -r["y"]) for g in gs if g.intersects(pb)]
        out[i] = shapely.union_all(local) if local else shapely.Polygon()
    return out


def main() -> None:
    project_root = Path(os.environ["PROJECT_ROOT"])
    sys.path.insert(0, str(project_root))
    from lib.output_utils import complete_run, get_run_dir, write_run_metadata

    config = yaml.safe_load(open(Path(__file__).parent / "config.yml"))
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="", help="0009 の変種名（空なら Qwen）。Qwen の代わりにそのモデルの選んだ層のトークンのスコアを使う")
    args = ap.parse_args()
    variant_key = config.get("variant", "default")
    if args.model:
        config["sources"] = {f"{args.model}_sel": f"outputs/0009_20261206_aggregate_5fold/{args.model}/qwen_tok_sel"}
        variant_key = f"{variant_key}__{args.model}"
    run_dir = Path(get_run_dir(project_root, __file__, variant_key, output_root=os.environ.get("OUTPUT_ROOT")))
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(run_dir / "experiment.log")])
    log = logging.getLogger()
    write_run_metadata(run_dir, exp_name=os.environ["EXP_NAME"], variant_key=variant_key)
    rng = np.random.default_rng(config["seed"])

    K = pd.read_parquet(config["patches"])
    K["slide_id"] = K["slide_id"].astype(str)
    assert (K["patch_size_level0"] == 256).all()
    imgs = np.load(project_root / config["images_256"], mmap_mode="r")
    hit_px = config["hit_px"]
    gdir = Path(config["geojson_dir"])

    def centers(g):
        k = np.arange(g * g)
        return np.stack([(k % g + 0.5) * 256 / g, (k // g + 0.5) * 256 / g], 1)

    def tissue_mask(i, g):
        bg = imgs[i].mean(-1) > config["background_gray"]
        # 格子が 256 を割り切らないとき（18×18）は、各トークンの範囲を丸めて取る
        edges = np.round(np.linspace(0, 256, g + 1)).astype(int)
        frac = np.array([[bg[edges[r]:edges[r + 1], edges[c]:edges[c + 1]].mean() for c in range(g)] for r in range(g)]).ravel()
        return frac <= config["background_frac"]

    rows = []
    for task, labels in config["targets"].items():
        fm = pd.read_csv(config["folds"]["single_cell_necrosis" if task == "single_cell_necrosis" else "default"]).set_index("compound")["fold"]
        fold = K["compound"].map(fm).to_numpy()
        pos_rows = K[K[f"task__{task}"]]
        unions = {}
        for sid, d in pos_rows.groupby("slide_id"):
            unions.update(target_union_local(gdir / f"{sid}.svs.geojson", labels, d))
        log.info(f"{task}: {len(unions)} positive patches with polygons")
        for src, sdir in config["sources"].items():
            for neg in config["neg_modes"]:
                S = np.load(project_root / sdir / f"token_scores_{task}_{neg}.npy")
                g = int(round(np.sqrt(S.shape[1])))
                assert g * g == S.shape[1], S.shape
                C = centers(g)
                # 全正例でトークン中心ごとの「hit_px 以内か」を先に計算
                hitmat = {i: shapely.distance(u, shapely.points(C)) <= hit_px for i, u in unions.items()}
                for k in config["outer_folds_to_run"]:
                    train_hits = np.sum([hitmat[i] for i in unions if fold[i] != k], axis=0)
                    prior_tok = int(np.argmax(train_hits))
                    for i, u in unions.items():
                        if fold[i] != k or not np.isfinite(S[i]).all():
                            continue
                        s = S[i].astype(np.float32)
                        top = np.where(s >= s.max())[0]
                        p = C[top].mean(0)
                        dist = float(shapely.distance(u, shapely.Point(p)))
                        tm = tissue_mask(i, g)
                        rows.append({"task": task, "source": src, "neg_mode": neg, "fold": k, "row": int(i), "compound": K.at[i, "compound"],
                                     "slide_id": K.at[i, "slide_id"], "grid": g, "dist_px": dist, "hit": dist <= hit_px, "inside": dist == 0.0,
                                     "n_ties": int(len(top)),
                                     "center_hit": float(shapely.distance(u, shapely.Point(128, 128)) <= hit_px),
                                     "prior_hit": float(hitmat[i][prior_tok]),
                                     "tissue_hit": float(hitmat[i][tm].mean()) if tm.any() else float(hitmat[i].mean()),
                                     "all_token_hit": float(hitmat[i].mean())})
    R = pd.DataFrame(rows)
    R.to_csv(run_dir / "per_patch.csv", index=False)

    res = {}
    for (task, src, neg), d in R.groupby(["task", "source", "neg_mode"]):
        c = d.groupby("compound")[["hit", "inside", "center_hit", "prior_hit", "tissue_hit", "all_token_hit"]].mean()
        entry = {"n_patches": int(len(d)), "n_compounds": int(len(c)), **{m: float(c[m].mean()) for m in c.columns},
                 "median_dist_px": float(d["dist_px"].median())}
        for ctrl in ("prior_hit", "tissue_hit", "center_hit"):
            diff = (c["hit"] - c[ctrl]).to_numpy()
            bs = np.array([rng.choice(diff, len(diff), replace=True).mean() for _ in range(config["n_boot"])])
            entry[f"hit_minus_{ctrl}"] = {"diff": float(diff.mean()), "ci_lo": float(np.percentile(bs, 2.5)), "ci_hi": float(np.percentile(bs, 97.5))}
        res.setdefault(task, {}).setdefault(src, {})[neg] = entry
    (run_dir / "results.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
    log.info(json.dumps(res, ensure_ascii=False))
    complete_run(run_dir)


if __name__ == "__main__":
    main()
