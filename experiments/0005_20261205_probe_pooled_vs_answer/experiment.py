"""0005 RQ1: 回答スコア 対 まとめた内部表現への線形プローブ（Qwen2.5-VL-7B、504 px、dev の外側 5 fold）。

docs/preregistration.md の 2〜4 節に従う。holdout は読まない。
内側 CV: 外側の学習側 4 fold の中で 1 fold ずつ検証にし、層 × C の内側 AUROC（同じ WSI の中、学習時の負例の集合）の平均で選ぶ。
同点（差 tie_eps 未満）は浅い層・小さい C（強い正則化）を選ぶ。選んだ設定で外側の学習側 4 fold 全体で学習し直す。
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
from sklearn.metrics import roc_auc_score


def label_col(label: str) -> str:
    return "".join(c if c.isalnum() else "_" for c in label).strip("_").lower()


def main() -> None:
    project_root = Path(os.environ["PROJECT_ROOT"])
    sys.path.insert(0, str(project_root))
    from lib.output_utils import complete_run, get_run_dir, write_run_metadata
    from lib.probe import eval_sets, fit_logreg_multi, inner_folds, predict_logreg, to_device
    from lib.within_wsi_eval import compound_capped_weights, within_wsi_auroc

    import torch

    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", default="")
    ap.add_argument("--extract-variant", default="", help="0004 の変種名（空なら config の extract_dir、size504）")
    args = ap.parse_args()
    config = yaml.safe_load(open(Path(__file__).parent / "config.yml"))
    variant_key = "default"
    if args.folds:
        config["outer_folds_to_run"] = [int(f) for f in args.folds.split(",")]
        variant_key = f"folds{''.join(map(str, config['outer_folds_to_run']))}"
    if args.extract_variant:
        config["extract_dir"] = str(Path(config["extract_dir"]).parent / args.extract_variant)
        variant_key = f"{args.extract_variant}__{variant_key}"
    run_dir = Path(get_run_dir(project_root, __file__, variant_key, output_root=os.environ.get("OUTPUT_ROOT")))
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(run_dir / "experiment.log")])
    log = logging.getLogger()
    write_run_metadata(run_dir, exp_name=os.environ["EXP_NAME"], variant_key=variant_key)
    rng = np.random.default_rng(config["seed"])
    torch.manual_seed(config["seed"])

    ex = project_root / config["extract_dir"]
    index = pd.read_parquet(ex / "index.parquet")
    index["slide_id"] = index["slide_id"].astype(str)
    A = pd.read_parquet(ex / "answer_scores.parquet")
    t0 = time.time()
    feats = {"probe_a": None, "probe_neutral": np.load(ex / "last_neutral.npy"),
             "probe_imgmean": np.load(ex / "image_mean.npy"), "probe_imgmax": np.load(ex / "image_max.npy")}
    last_task = {t: np.load(ex / f"last_{t}.npy") for t in config["targets"]}
    n_layers = feats["probe_neutral"].shape[1]
    log.info(f"loaded features in {time.time() - t0:.0f}s, layers {n_layers}")

    # 有限でない次元を落とす（2026-12-16）。0004 は float16 で保存しており、Gemma 3 27B・MedGemma 27B の深い層には
    # 上限 65504 を超える「巨大な活性」の次元があって inf になっている。落とす列は tools/scan_nonfinite.py が
    # 全行・全配列・全層を走査して作った表で決め打ちにする（ラベルは使わない。学習・予測・対照に同じ表を当てる）。
    nf_path = ex.parent / "nonfinite" / f"{ex.name}.json"
    if not nf_path.exists():
        raise FileNotFoundError(f"{nf_path} が無い。先に tools/scan_nonfinite.py を流す")
    sys.path.insert(0, str(project_root / "tools"))
    from scan_nonfinite import table_sha256
    nf = json.loads(nf_path.read_text())
    if nf["sha256"] != table_sha256(nf):
        raise ValueError(f"{nf_path}: sha256 が中身と合わない")
    if nf["variant"] != ex.name:
        raise ValueError(f"{nf_path}: 変種が違う（{nf['variant']} 対 {ex.name}）")
    if nf["n_rows"] != len(index):
        raise ValueError(f"{nf_path}: 行数が違う（{nf['n_rows']} 対 {len(index)}）")
    if set(nf["files"]) != {f.name for f in ex.glob("*.npy")}:
        raise ValueError(f"{nf_path}: 走査した配列の顔ぶれが今の出力と違う")
    nonfinite = nf["files"]
    dropped = {}

    def Xdev(F, fname, layer):
        """層 layer の特徴を GPU に載せる。決め打ちの表にある次元は落とす。"""
        cols = nonfinite[fname].get(str(layer), [])
        x = F[R, layer]
        if cols:
            x = np.delete(x, cols, axis=1)
            dropped[f"{fname}__L{layer}"] = cols
        X = to_device(x)
        if not bool(torch.isfinite(X).all()):
            raise ValueError(f"{fname} 層 {layer}: 列を落とした後にも有限でない値がある")
        return X

    tcols = sorted({f"touch__{label_col(l)}" for ls in config["targets"].values() for l in ls})
    PT = pd.read_parquet(config["patch_table"], columns=["slide_id", "patch_idx"] + tcols)
    PT["slide_id"] = PT["slide_id"].astype(str)
    KT = index[["slide_id", "patch_idx"]].merge(PT, on=["slide_id", "patch_idx"], how="left", validate="one_to_one")

    Cs = config["C_grid"]
    run_folds = config["outer_folds_to_run"]
    layers_main = list(range(n_layers)) if config["layers_main"] == "all" else config["layers_main"]
    if config["layers_secondary"] == "linspace8":
        config["layers_secondary"] = sorted({int(round(x)) for x in np.linspace(0, n_layers - 1, 8)})
    mp, mn = config["min_pos_per_wsi"], config["min_neg_per_wsi"]

    def inner_auc(score, y, comp, sid):
        d = pd.DataFrame({"compound": comp, "slide_id": sid, "y": y, "score": score})
        pw = within_wsi_auroc(d, "score", "y", mp, mn)
        return float(pw.groupby("compound")["auroc"].mean().mean()) if len(pw) else float("nan")

    all_results, per_wsi_rows, inner_rows, curve_rows, pred_frames = {}, [], [], [], []
    for task, labels in config["targets"].items():
        fm = pd.read_csv(config["folds"]["single_cell_necrosis" if task == "single_cell_necrosis" else "default"]).set_index("compound")["fold"]
        co = KT[[f"touch__{label_col(l)}" for l in labels]].fillna(False).any(axis=1).to_numpy()
        S = eval_sets(index, task, config["other_tasks"], co)
        R = np.where(S["pos"] | S["N2"])[0]
        y = S["pos"][R].astype(np.float32)
        fold = index["compound"].map(fm).to_numpy()[R]
        comp = index["compound"].to_numpy()[R]
        sid = index["slide_id"].to_numpy()[R]
        negs = {k: S[k][R] for k in ("N1", "N2", "N3")}
        preds = pd.DataFrame({"row": R, "task": task, "fold": fold, "y": y, "compound": comp, "slide_id": sid,
                              **{f"is_{k}": v for k, v in negs.items()}})
        a = A[A.prompt == task].set_index("row")["score"]
        preds["answer"] = a.reindex(R).to_numpy()
        yt = to_device(y)

        specs = [("probe_a", "plain", layers_main), ("probe_a", "hard", layers_main)] + \
                [(m, "plain", config["layers_secondary"]) for m in ("probe_neutral", "probe_imgmean", "probe_imgmax")]
        fname_of = {"probe_a": f"last_{task}.npy", "probe_neutral": "last_neutral.npy",
                    "probe_imgmean": "image_mean.npy", "probe_imgmax": "image_max.npy"}
        for method, negmode, layers in specs:
            F = last_task[task] if method == "probe_a" else feats[method]
            fname = fname_of[method]
            train_neg = negs["N1"] if negmode == "plain" else negs["N2"]
            usable = (y == 1) | train_neg
            name = method if negmode == "plain" else f"{method}_hard"
            test_by_layer = {l: np.full(len(R), np.nan) for l in layers}
            chosen = {}
            # 内側 CV の表: [fold][layer] -> 各 C の平均 AUROC
            table = {k: {} for k in run_folds}
            for l in layers:
                X = Xdev(F, fname, l)
                for k in run_folds:
                    tr_folds = [f for f in range(config["n_folds"]) if f != k]
                    aucs = []
                    for itr_f, v in inner_folds(tr_folds):
                        itr = np.where(usable & np.isin(fold, itr_f))[0]
                        iv = np.where(usable & (fold == v))[0]
                        w = to_device(compound_capped_weights(comp[itr], y[itr].astype(int), config["compound_cap"]))
                        m = fit_logreg_multi(X[itr], yt[itr], w, Cs)
                        s = predict_logreg(m, X[iv]).cpu().numpy()
                        aucs.append([inner_auc(s[:, j], y[iv], comp[iv], sid[iv]) for j in range(len(Cs))])
                    mean = np.nanmean(np.asarray(aucs), axis=0)
                    table[k][l] = mean
                    inner_rows += [{"task": task, "method": name, "fold": k, "layer": l, "C": C, "inner_auroc": float(v)} for C, v in zip(Cs, mean)]
                    # この層の中で C を選び（同点は小さい C）、学習側 4 fold 全体で学習し直して test に当てる
                    best = float(np.nanmax(mean))
                    j = int(np.where(mean >= best - config["tie_eps"])[0][0])
                    tr = np.where(usable & (fold != k))[0]
                    te = np.where(fold == k)[0]
                    w = to_device(compound_capped_weights(comp[tr], y[tr].astype(int), config["compound_cap"]))
                    m = fit_logreg_multi(X[tr], yt[tr], w, [Cs[j]])
                    test_by_layer[l][te] = predict_logreg(m, X[te])[:, 0].cpu().numpy()
                del X
                torch.cuda.empty_cache()
                log.info(f"{task} {name} layer {l} done ({time.time() - t0:.0f}s)")
            # 層の選択（fold ごと）: 内側の最良の C での平均 AUROC が最大の層、同点は浅い層
            sel = np.full(len(R), np.nan)
            for k in run_folds:
                best_per_layer = {l: float(np.nanmax(table[k][l])) for l in layers}
                top = max(best_per_layer.values())
                l_star = min(l for l, v in best_per_layer.items() if v >= top - config["tie_eps"])
                j_star = int(np.where(table[k][l_star] >= np.nanmax(table[k][l_star]) - config["tie_eps"])[0][0])
                chosen[k] = {"layer": int(l_star), "C": Cs[j_star], "inner_auroc": top}
                te = fold == k
                sel[te] = test_by_layer[l_star][te]
                if method == "probe_a" and negmode == "plain":
                    # 対照: 同じ層・C で、学習側のラベルを WSI の中で入れ替える
                    X = Xdev(F, fname, l_star)
                    tr = np.where(usable & (fold != k))[0]
                    yperm = y.copy()
                    for s_ in np.unique(sid[tr]):
                        ii = tr[sid[tr] == s_]
                        yperm[ii] = rng.permutation(y[ii])
                    w = to_device(compound_capped_weights(comp[tr], yperm[tr].astype(int), config["compound_cap"]))
                    m = fit_logreg_multi(X[tr], to_device(yperm)[tr], w, [Cs[j_star]])
                    preds.loc[te, "control_shuffle"] = predict_logreg(m, X[np.where(te)[0]])[:, 0].cpu().numpy()
                    del X
            preds[name] = sel
            for l in layers:
                preds[f"{name}__L{l}"] = test_by_layer[l]
            all_results.setdefault(task, {}).setdefault("chosen", {})[name] = chosen
            log.info(f"{task} {name} chosen {chosen}")
        pred_frames.append(preds[np.isin(preds["fold"], run_folds)])

        # --- 評価 ---
        methods = ["answer", "probe_a", "probe_a_hard", "probe_neutral", "probe_imgmean", "probe_imgmax", "control_shuffle"]
        curve_methods = [c for c in preds.columns if "__L" in c]
        summ = {}
        for neg in ("N1", "N2", "N3"):
            keep = (preds["y"] == 1) | preds[f"is_{neg}"]
            P = preds[keep]
            for mth in methods + curve_methods:
                fold_vals, pooled_vals = [], []
                for k in run_folds:
                    Pk = P[P.fold == k]
                    pw = within_wsi_auroc(Pk.rename(columns={mth: "s"}), "s", "y", mp, mn)
                    if len(pw):
                        fold_vals.append(pw.groupby("compound")["auroc"].mean().mean())
                        if mth in methods:
                            per_wsi_rows += [{"task": task, "neg": neg, "method": mth, "fold": k, **r} for r in pw.to_dict("records")]
                    if Pk["y"].nunique() == 2:
                        pooled_vals.append(roc_auc_score(Pk["y"], Pk[mth]))
                summ.setdefault(neg, {})[mth] = {"within_wsi": float(np.mean(fold_vals)) if fold_vals else float("nan"),
                                                 "pooled": float(np.mean(pooled_vals)) if pooled_vals else float("nan")}
                if mth in curve_methods and neg == "N1":
                    base, l = mth.split("__L")
                    curve_rows.append({"task": task, "method": base, "layer": int(l), "within_wsi_N1": summ[neg][mth]["within_wsi"]})
        all_results[task]["summary"] = {neg: {m: v for m, v in d.items() if m in methods} for neg, d in summ.items()}

    # --- 区間: 化合物単位の対応ブートストラップ（方式 − 回答スコア） ---
    W = pd.DataFrame(per_wsi_rows)
    W.to_csv(run_dir / "per_wsi.csv", index=False)
    boot = []
    for (task, neg), d in W.groupby(["task", "neg"]):
        c = d.groupby(["method", "compound"])["auroc"].mean().unstack(0)
        for mth in c.columns:
            if mth == "answer":
                continue
            diff = (c[mth] - c["answer"]).dropna().to_numpy()
            bs = np.array([rng.choice(diff, len(diff), replace=True).mean() for _ in range(config["n_boot"])])
            boot.append({"task": task, "neg": neg, "method": mth, "n_compounds": len(diff), "diff_vs_answer": float(diff.mean()),
                         "ci_lo": float(np.percentile(bs, 2.5)), "ci_hi": float(np.percentile(bs, 97.5))})
    B = pd.DataFrame(boot)
    B.to_csv(run_dir / "bootstrap_vs_answer.csv", index=False)
    pd.DataFrame(inner_rows).to_csv(run_dir / "inner_cv.csv", index=False)
    pd.DataFrame(curve_rows).to_csv(run_dir / "layer_curve.csv", index=False)
    pd.concat(pred_frames).to_parquet(run_dir / "predictions.parquet", index=False)
    all_results["bootstrap_vs_answer"] = B.to_dict("records")
    all_results["elapsed_s"] = time.time() - t0
    all_results["nonfinite_dropped"] = {"source": str(nf_path.relative_to(project_root)), "sha256": nf["sha256"],
                                        "per_feature_layer": dropped,
                                        "max_cols": max((len(v) for v in dropped.values()), default=0)}
    (run_dir / "results.json").write_text(json.dumps(all_results, indent=2, ensure_ascii=False, default=float))
    log.info(json.dumps({t: all_results[t]["summary"]["N1"] for t in config["targets"]}, ensure_ascii=False))
    complete_run(run_dir)


if __name__ == "__main__":
    main()
