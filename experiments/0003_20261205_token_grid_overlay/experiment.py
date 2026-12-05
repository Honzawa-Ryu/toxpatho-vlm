"""0003 トークンの格子とポリゴンの重ね合わせ。

- 各条件で、プロセッサの image_grid_thw から格子の大きさを確かめる（Qwen の 3 条件）。
- 正例パッチの例に、ポリゴン・代表点・格子を重ねた図を作る（目視で位置の対応を確かめる用）。
- 全正例パッチで、ポリゴンに触れるトークンの割合を格子ごとに出す（RQ2 の偶然の水準）。
GPU は使わない。holdout は読まない。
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


def target_geoms(geojson_path: Path, labels: list[str]):
    gs = []
    for ft in json.load(open(geojson_path))["features"]:
        if ft["properties"]["classification"]["name"] in labels:
            g = shapely.make_valid(shape(ft["geometry"]))
            if not g.is_empty:
                gs.append(g)
    return gs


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
    rng = np.random.default_rng(config["seed"])

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from huggingface_hub import snapshot_download
    from PIL import Image
    from transformers import AutoProcessor

    K = pd.read_parquet(config["uni_patches"])
    K["slide_id"] = K["slide_id"].astype(str)
    imgs = np.load(project_root / config["audit_dir"] / "patches_256_uint8.npy", mmap_mode="r")
    assert len(imgs) == len(K)

    # --- 格子の大きさをプロセッサで確かめる ---
    proc = AutoProcessor.from_pretrained(snapshot_download(config["model_id"]))
    res: dict = {"grids": {}}
    for name, (side, tok_px) in config["grids"].items():
        g = side // tok_px
        entry = {"side": side, "token_input_px": tok_px, "grid": g, "token_original_px": 256 / g}
        if name.startswith("qwen"):
            thw = proc.image_processor(images=[Image.fromarray(imgs[0]).resize((side, side), Image.BICUBIC)],
                                       return_tensors="pt")["image_grid_thw"][0].tolist()
            entry["image_grid_thw"] = thw
            entry["processor_matches"] = thw == [1, 2 * g, 2 * g]
        res["grids"][name] = entry
    log.info(json.dumps(res["grids"]))

    gdir = Path(config["geojson_dir"])
    ps = 256.0
    grid_cells = {}
    for name, (side, tok_px) in config["grids"].items():
        g = side // tok_px
        c = ps / g
        grid_cells[name] = np.array([box(cx * c, cy * c, (cx + 1) * c, (cy + 1) * c) for cy in range(g) for cx in range(g)])
    assert (K["patch_size_level0"] == 256).all()
    cover_rows = []
    examples = {t: [] for t in config["targets"]}
    for t, labels in config["targets"].items():
        pos = np.where(K[f"task__{t}"].to_numpy())[0]
        pick = set(rng.choice(pos, config["n_per_target"], replace=False).tolist())
        for sid, ii in pd.Series(pos).groupby(K["slide_id"].to_numpy()[pos]):
            gs = target_geoms(gdir / f"{sid}.svs.geojson", labels)
            for i in ii.to_numpy():
                r = K.iloc[i]
                s = float(r["patch_size_level0"])
                pb = box(r["x"], r["y"], r["x"] + s, r["y"] + s)
                local = [shapely.affinity.translate(g.intersection(pb), -r["x"], -r["y"]) for g in gs if g.intersects(pb)]
                u = shapely.union_all(local) if local else shapely.Polygon()
                row = {"target": t, "row": int(i), "polygon_area_frac": u.area / (s * s)}
                for name, cells in grid_cells.items():
                    row[f"touch_frac__{name}"] = float(shapely.intersects(u, cells).mean())
                cover_rows.append(row)
                if i in pick:
                    examples[t].append((i, local))
    C = pd.DataFrame(cover_rows)
    C.to_csv(run_dir / "token_coverage.csv", index=False)
    res["chance_touch_frac"] = C.groupby("target")[[c for c in C.columns if c.startswith("touch_frac__")] + ["polygon_area_frac"]].mean().round(4).to_dict(orient="index")

    # --- 重ね合わせの図 ---
    names = list(config["grids"])
    for t, ex in examples.items():
        fig, axes = plt.subplots(len(ex), len(names), figsize=(3 * len(names), 3 * len(ex)), constrained_layout=True)
        for ri, (i, local) in enumerate(ex):
            for ci, name in enumerate(names):
                ax = axes[ri, ci]
                ax.imshow(imgs[i], extent=(0, 256, 256, 0))
                g = config["grids"][name][0] // config["grids"][name][1]
                for k in range(1, g):
                    ax.axhline(k * 256 / g, color="white", lw=0.4, alpha=0.7)
                    ax.axvline(k * 256 / g, color="white", lw=0.4, alpha=0.7)
                for geom in local:
                    for poly in getattr(geom, "geoms", [geom]):
                        if hasattr(poly, "exterior"):
                            xs, ys = poly.exterior.xy
                            ax.plot(xs, ys, color="yellow", lw=1.2)
                ax.set_xlim(0, 256)
                ax.set_ylim(256, 0)
                ax.set_xticks([])
                ax.set_yticks([])
                if ri == 0:
                    ax.set_title(f"{name} ({g}x{g})", fontsize=9)
                if ci == 0:
                    ax.set_ylabel(f"row {i}", fontsize=8)
        fig.savefig(run_dir / f"overlay_{t}.png", dpi=110)
        plt.close(fig)

    (run_dir / "results.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
    log.info(json.dumps(res, ensure_ascii=False))
    complete_run(run_dir)


if __name__ == "__main__":
    main()
