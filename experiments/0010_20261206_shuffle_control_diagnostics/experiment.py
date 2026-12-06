"""0010 入れ替えの対照の診断（config.yml の説明を参照）。holdout は読まない。"""
import json
import logging
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


def label_col(label: str) -> str:
    return "".join(c if c.isalnum() else "_" for c in label).strip("_").lower()


def main() -> None:
    project_root = Path(os.environ["PROJECT_ROOT"])
    sys.path.insert(0, str(project_root))
    from lib.output_utils import complete_run, get_run_dir, write_run_metadata
    from lib.probe import eval_sets, fit_logreg_multi, predict_logreg, to_device
    from lib.within_wsi_eval import compound_capped_weights, within_wsi_auroc

    import torch

    config = yaml.safe_load(open(Path(__file__).parent / "config.yml"))
    run_dir = Path(get_run_dir(project_root, __file__, "default", output_root=os.environ.get("OUTPUT_ROOT")))
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(run_dir / "experiment.log")])
    log = logging.getLogger()
    write_run_metadata(run_dir, exp_name=os.environ["EXP_NAME"], variant_key="default")
    rng = np.random.default_rng(config["seed"])
    torch.manual_seed(config["seed"])
    mp, mn = config["min_pos_per_wsi"], config["min_neg_per_wsi"]

    ex = project_root / config["extract_dir"]
    index = pd.read_parquet(ex / "index.parquet")
    index["slide_id"] = index["slide_id"].astype(str)
    chosen_all = json.load(open(project_root / config["chosen_from"]))
    tcols = sorted({f"touch__{label_col(l)}" for ls in config["targets"].values() for l in ls})
    PT = pd.read_parquet(config["patch_table"], columns=["slide_id", "patch_idx"] + tcols)
    PT["slide_id"] = PT["slide_id"].astype(str)
    KT = index[["slide_id", "patch_idx"]].merge(PT, on=["slide_id", "patch_idx"], how="left", validate="one_to_one")
    sid_all = index["slide_id"].to_numpy()

    def wsi_score(rows_df, s):
        pw = within_wsi_auroc(rows_df.assign(s=s), "s", "y", mp, mn)
        return pw

    rows, per_wsi = [], []
    for task, labels in config["targets"].items():
        F = np.load(ex / f"last_{task}.npy", mmap_mode="r")
        fm = pd.read_csv(config["folds"]["single_cell_necrosis" if task == "single_cell_necrosis" else "default"]).set_index("compound")["fold"]
        co = KT[[f"touch__{label_col(l)}" for l in labels]].fillna(False).any(axis=1).to_numpy()
        S = eval_sets(index, task, config["other_tasks"], co)
        y = S["pos"].astype(int)
        fold = index["compound"].map(fm).to_numpy()
        comp = index["compound"].to_numpy()
        usable = S["pos"] | S["N1"]
        evalmask = S["pos"] | S["N1"]
        for k in range(config["n_folds"]):
            ch = chosen_all[task]["chosen"]["probe_a"][str(k)]
            layer, C = ch["layer"], ch["C"]
            X = np.asarray(F[:, layer], dtype=np.float32)
            # WSI ごとの平均（0010 の全パッチ）を引いた特徴
            Xc = X.copy()
            for s_ in np.unique(sid_all):
                ii = sid_all == s_
                Xc[ii] -= X[ii].mean(0)
            Xd, Xcd = to_device(X), to_device(Xc)
            tr = np.where(usable & (fold != k))[0]
            te = np.where(evalmask & (fold == k))[0]
            te_df = pd.DataFrame({"compound": comp[te], "slide_id": sid_all[te], "y": y[te]})

            def fit_pred(Xdev, ylab, w):
                m = fit_logreg_multi(Xdev[tr], to_device(ylab.astype(np.float32))[tr], to_device(w), [C])
                return predict_logreg(m, Xdev[te])[:, 0].cpu().numpy()

            def perm_labels():
                yp = y.copy()
                for s_ in np.unique(sid_all[tr]):
                    ii = tr[sid_all[tr] == s_]
                    yp[ii] = rng.permutation(y[ii])
                return yp

            def capw(ylab):
                return compound_capped_weights(comp[tr], ylab[tr], config["compound_cap"])

            def balw(ylab):
                w = np.zeros(len(tr))
                for s_ in np.unique(sid_all[tr]):
                    for c in (0, 1):
                        ii = (sid_all[tr] == s_) & (ylab[tr] == c)
                        if ii.any():
                            w[ii] = 1.0 / ii.sum()
                for c in (0, 1):
                    w[ylab[tr] == c] *= len(tr) / 2 / w[ylab[tr] == c].sum()
                return w

            variants = [("real", Xd, y, capw(y)), ("center_real", Xcd, y, capw(y)), ("wsi_bal_real", Xd, y, balw(y))]
            for p in range(config["n_perm"]):
                yp = perm_labels()
                variants += [(f"perm{p}", Xd, yp, capw(yp)), (f"center_perm{p}", Xcd, yp, capw(yp))]
            for name, Xdev, ylab, w in variants:
                s = fit_pred(Xdev, ylab, w)
                pw = wsi_score(te_df, s)
                v = float(pw.groupby("compound")["auroc"].mean().mean()) if len(pw) else float("nan")
                rows.append({"task": task, "fold": k, "layer": layer, "C": C, "variant": name, "within_wsi_N1": v})
                per_wsi += [{"task": task, "fold": k, "variant": name, **r} for r in pw.to_dict("records")]
            log.info(f"{task} fold {k} L{layer} C{C}: " + ", ".join(f"{r['variant']}={r['within_wsi_N1']:.3f}" for r in rows[-len(variants):][:5]))
            del Xd, Xcd
            torch.cuda.empty_cache()

    R = pd.DataFrame(rows)
    R.to_csv(run_dir / "per_fold.csv", index=False)
    pd.DataFrame(per_wsi).to_csv(run_dir / "per_wsi.csv", index=False)
    R["family"] = R["variant"].str.replace(r"\d+$", "", regex=True)
    # fold 平均（perm は各くり返しで 5 fold 平均を取り、その分布）
    R["rep"] = R["variant"].str.extract(r"(\d+)$")[0].fillna("0")
    fm_ = R.groupby(["task", "family", "rep"])["within_wsi_N1"].mean().reset_index()
    res = {}
    for (task, fam), d in fm_.groupby(["task", "family"]):
        v = d["within_wsi_N1"].to_numpy()
        res.setdefault(task, {})[fam] = {"mean": float(v.mean()), "min": float(v.min()), "max": float(v.max()), "n": int(len(v))}
    (run_dir / "results.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
    log.info(json.dumps(res, ensure_ascii=False))
    complete_run(run_dir)


if __name__ == "__main__":
    main()
