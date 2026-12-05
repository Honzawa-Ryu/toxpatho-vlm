"""0007 UNI2-h を MLLM と同じ手順で学習し直す（CLS の線形、パッチトークンのヘッド）。docs/preregistration.md 4 節。holdout は読まない。"""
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


def label_col(label: str) -> str:
    return "".join(c if c.isalnum() else "_" for c in label).strip("_").lower()


def main() -> None:
    project_root = Path(os.environ["PROJECT_ROOT"])
    sys.path.insert(0, str(project_root))
    from lib.output_utils import complete_run, get_run_dir, write_run_metadata
    from lib.probe import eval_sets, evaluate_sets, fit_logreg_multi, inner_folds, predict_logreg, to_device
    from lib.token_head import cv_token_head
    from lib.uni2h import IMAGENET_MEAN, IMAGENET_STD, load_uni2h
    from lib.within_wsi_eval import compound_capped_weights, within_wsi_auroc

    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", default="")
    args = ap.parse_args()
    config = yaml.safe_load(open(Path(__file__).parent / "config.yml"))
    if args.folds:
        config["outer_folds_to_run"] = [int(f) for f in args.folds.split(",")]
    run_folds = config["outer_folds_to_run"]
    variant_key = f"folds{''.join(map(str, run_folds))}"
    run_dir = Path(get_run_dir(project_root, __file__, variant_key, output_root=os.environ.get("OUTPUT_ROOT")))
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(run_dir / "experiment.log")])
    log = logging.getLogger()
    write_run_metadata(run_dir, exp_name=os.environ["EXP_NAME"], variant_key=variant_key)

    import torch
    import torch.nn.functional as F

    torch.manual_seed(config["seed"])
    K = pd.read_parquet(config["patches"])
    K["slide_id"] = K["slide_id"].astype(str)
    imgs = np.load(config["images_224"], mmap_mode="r")
    N = len(K)

    # --- UNI2-h の CLS とパッチトークン（toxpatho-uni と同じ取り方）---
    t0 = time.time()
    model = load_uni2h(config["hf_hub_cache"]).to("cuda").eval()
    npt = model.num_prefix_tokens
    mean = torch.tensor(IMAGENET_MEAN, device="cuda").view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device="cuda").view(1, 3, 1, 1)
    CLS = torch.empty((N, 1536), dtype=torch.float32, device="cuda")
    T = None
    bs = config["batch_size"]
    for b0 in range(0, N, bs):
        x = torch.from_numpy(np.ascontiguousarray(imgs[b0:b0 + bs])).to("cuda").permute(0, 3, 1, 2).float().div(255)
        x = (x - mean) / std
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            f = model.forward_features(x)
            c = model.forward_head(f)
        tok = F.normalize(f[:, npt:].float(), dim=2).half()
        if T is None:
            T = torch.empty((N, tok.shape[1], tok.shape[2]), dtype=torch.float16, device="cuda")
        T[b0:b0 + len(x)] = tok
        CLS[b0:b0 + len(x)] = F.normalize(c.float(), dim=1)
    del model
    torch.cuda.empty_cache()
    log.info(f"UNI2-h features: CLS {tuple(CLS.shape)}, tokens {tuple(T.shape)} in {time.time() - t0:.0f}s")

    tcols = sorted({f"touch__{label_col(l)}" for ls in config["targets"].values() for l in ls})
    PT = pd.read_parquet(config["patch_table"], columns=["slide_id", "patch_idx"] + tcols)
    PT["slide_id"] = PT["slide_id"].astype(str)
    KT = K[["slide_id", "patch_idx"]].merge(PT, on=["slide_id", "patch_idx"], how="left", validate="one_to_one")
    mp, mn = config["min_pos_per_wsi"], config["min_neg_per_wsi"]
    comp, sid = K["compound"].to_numpy(), K["slide_id"].to_numpy()
    Cs = config["C_grid"]

    def wsi_auc(rows, y, s):
        pw = within_wsi_auroc(pd.DataFrame({"compound": comp[rows], "slide_id": sid[rows], "y": y[rows], "s": s}), "s", "y", mp, mn)
        return float(pw.groupby("compound")["auroc"].mean().mean()) if len(pw) else float("nan")

    results, per_wsi_rows, inner_rows, pred_frames = {}, [], [], []
    for task, labels in config["targets"].items():
        fm = pd.read_csv(config["folds"]["single_cell_necrosis" if task == "single_cell_necrosis" else "default"]).set_index("compound")["fold"]
        fold = K["compound"].map(fm).to_numpy()
        co = KT[[f"touch__{label_col(l)}" for l in labels]].fillna(False).any(axis=1).to_numpy()
        S = eval_sets(K, task, config["other_tasks"], co)
        y = S["pos"].astype(int)
        yt = to_device(y.astype(np.float32))
        for negmode in config["neg_modes"]:
            usable = S["pos"] | (S["N1"] if negmode == "plain" else S["N2"])
            # CLS の線形（C を内側 CV で選ぶ。同点は小さい C）
            cls_scores, chosen_c = np.full(N, np.nan), {}
            for k in run_folds:
                tr_folds = [f for f in range(config["n_folds"]) if f != k]
                aucs = []
                for itr_f, v in inner_folds(tr_folds):
                    itr = np.where(usable & np.isin(fold, itr_f))[0]
                    iv = np.where(usable & (fold == v))[0]
                    m = fit_logreg_multi(CLS[itr], yt[itr], to_device(compound_capped_weights(comp[itr], y[itr], config["compound_cap"])), Cs)
                    s = predict_logreg(m, CLS[iv]).cpu().numpy()
                    aucs.append([wsi_auc(iv, y, s[:, j]) for j in range(len(Cs))])
                mean_auc = np.nanmean(np.asarray(aucs), axis=0)
                j = int(np.where(mean_auc >= np.nanmax(mean_auc) - config["tie_eps"])[0][0])
                chosen_c[k] = {"C": Cs[j], "inner_auroc": float(np.nanmax(mean_auc)), "at_edge": j in (0, len(Cs) - 1)}
                tr, te = np.where(usable & (fold != k))[0], np.where(fold == k)[0]
                m = fit_logreg_multi(CLS[tr], yt[tr], to_device(compound_capped_weights(comp[tr], y[tr], config["compound_cap"])), [Cs[j]])
                cls_scores[te] = predict_logreg(m, CLS[te])[:, 0].cpu().numpy()
            # パッチトークンのヘッド（CLS なし）
            chosen_t, tok_scores_patch, tok_scores, rows_ = cv_token_head(
                T, y, usable, fold, run_folds, config["n_folds"], comp, config["head"], config["compound_cap"], config["tie_eps"],
                wsi_auc, inner_folds, compound_capped_weights, log)
            inner_rows += [{"task": task, "neg_mode": negmode, **r} for r in rows_]
            np.save(run_dir / f"token_scores_{task}_{negmode}.npy", tok_scores)
            P = pd.DataFrame({"row": np.arange(N), "task": task, "neg_mode": negmode, "fold": fold, "y": y, "compound": comp, "slide_id": sid,
                              "cls_lr": cls_scores, "tok_head": tok_scores_patch, "is_N1": S["N1"], "is_N2": S["N2"], "is_N3": S["N3"]})
            P = P[np.isin(P["fold"], run_folds) & (S["pos"] | S["N2"])]
            pred_frames.append(P)
            for mth in ("cls_lr", "tok_head"):
                summ, rows = evaluate_sets(P, mth, run_folds, within_wsi_auroc, mp, mn)
                results.setdefault(task, {}).setdefault(negmode, {})[mth] = summ
                per_wsi_rows += [{"task": task, "neg_mode": negmode, "method": mth, **r} for r in rows]
            results[task][negmode]["chosen"] = {"cls_lr": chosen_c, "tok_head": chosen_t}
            log.info(f"{task} {negmode} {json.dumps({m: results[task][negmode][m]['N1'] for m in ('cls_lr', 'tok_head')})}")

    pd.DataFrame(per_wsi_rows).to_csv(run_dir / "per_wsi.csv", index=False)
    pd.DataFrame(inner_rows).to_csv(run_dir / "inner_cv.csv", index=False)
    pd.concat(pred_frames).to_parquet(run_dir / "predictions.parquet", index=False)
    results.update({"reference": config["reference"], "elapsed_s": time.time() - t0, "outer_folds": run_folds})
    (run_dir / "results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False, default=float))
    complete_run(run_dir)


if __name__ == "__main__":
    main()
