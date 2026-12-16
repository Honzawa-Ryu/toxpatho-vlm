"""0009 5 fold の集計（層の選択、方式の突き合わせ、化合物単位の対応ブートストラップ、RQ1 の判定）。学習はしない。holdout は読まない。"""
import json
import logging
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


def main() -> None:
    project_root = Path(os.environ["PROJECT_ROOT"])
    sys.path.insert(0, str(project_root))
    from lib.output_utils import complete_run, get_run_dir, write_run_metadata
    from lib.probe import evaluate_sets
    from lib.within_wsi_eval import within_wsi_auroc

    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="", help="config.yml の variants の名前（空なら Qwen2.5-VL-7B）。variants に無い名前は <名前>__size504__folds01234 と 0006 の <名前>__ を読む")
    args = ap.parse_args()
    config = yaml.safe_load(open(Path(__file__).parent / "config.yml"))
    variant_key = "default"
    qprefix = ""
    use_tok = True
    if args.model:
        v = config.get("variants", {}).get(args.model, {"pooled": f"{args.model}__size504__folds01234", "tok": args.model})
        config["pooled_dir"] = str(Path(config["pooled_dir"]).parent / v["pooled"])
        assert v["pooled"].endswith("__folds01234"), v["pooled"]
        config["extract_dir"] = str(Path(config["extract_dir"]).parent / v["pooled"][: -len("__folds01234")])
        use_tok = v["tok"] is not None
        if use_tok:
            qprefix = f"{v['tok']}__"
            config["qwen_tok"]["layers"] = config["qwen_tok"].get("model_layers", {}).get(v["tok"], config["qwen_tok"]["layers"])
            config["qwen_tok"]["fold_groups"] = config["qwen_tok"].get("model_fold_groups", {}).get(v["tok"], config["qwen_tok"]["fold_groups"])
        variant_key = args.model
    run_dir = Path(get_run_dir(project_root, __file__, variant_key, output_root=os.environ.get("OUTPUT_ROOT")))
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(run_dir / "experiment.log")])
    log = logging.getLogger()
    write_run_metadata(run_dir, exp_name=os.environ["EXP_NAME"], variant_key=variant_key)
    rng = np.random.default_rng(config["seed"])
    folds = list(range(config["n_folds"]))
    mp, mn, eps = config["min_pos_per_wsi"], config["min_neg_per_wsi"], config["tie_eps"]

    def group_of(groups, k):
        g = [g for g in groups if str(k) in g]
        assert len(g) == 1, (groups, k)
        return g[0]

    # --- 0005: まとめた表現のプローブ・回答スコア ---
    P5 = pd.read_parquet(project_root / config["pooled_dir"] / "predictions.parquet")
    base_cols = ["row", "task", "fold", "y", "compound", "slide_id", "is_N1", "is_N2", "is_N3"]
    pooled_methods = ["answer", "probe_a", "probe_a_hard", "probe_neutral", "probe_imgmean", "probe_imgmax", "control_shuffle"]
    M = P5[base_cols + pooled_methods].copy()
    assert set(M["fold"].unique()) == set(folds), M["fold"].unique()

    # --- 0006: 層の選択と、選んだ層の test のスコア（use_tok が False の変種では読まない） ---
    qc = config["qwen_tok"]
    qdir = project_root / qc["dir"]
    layer_rows, tok_arrays, sel = [], {}, []
    inner = {} if not use_tok else {(l, g): pd.read_csv(qdir / f"{qprefix}layer{l}__folds{g}" / "inner_cv.csv") for l in qc["layers"] for g in qc["fold_groups"]}
    preds = {} if not use_tok else {(l, g): pd.read_parquet(qdir / f"{qprefix}layer{l}__folds{g}" / "predictions.parquet") for l in qc["layers"] for g in qc["fold_groups"]}
    for task in (M["task"].unique() if use_tok else []):
        for neg in config["neg_modes"]:
            col = f"qwen_tok_{neg}"
            arr = None
            for k in folds:
                g = group_of(qc["fold_groups"], k)
                best = {}
                for l in qc["layers"]:
                    d = inner[(l, g)]
                    d = d[(d.task == task) & (d.neg_mode == neg) & (d.fold == k)]
                    best[l] = float(d["inner_auroc"].max())
                top = max(best.values())
                l_star = min(l for l, v in best.items() if v >= top - eps)
                layer_rows.append({"task": task, "neg_mode": neg, "fold": k, "layer": l_star, "inner_auroc": top,
                                   **{f"inner_L{l}": v for l, v in best.items()}})
                for l in qc["layers"] + ["sel"]:
                    ll = l_star if l == "sel" else l
                    p = preds[(ll, g)]
                    p = p[(p.task == task) & (p.neg_mode == neg) & (p.fold == k)][["row", "score"]]
                    sel.append(p.assign(task=task, col=col if l == "sel" else f"{col}_L{l}"))
                ts = np.load(qdir / f"{qprefix}layer{l_star}__folds{g}" / f"token_scores_{task}_{neg}.npy")
                if arr is None:
                    arr = np.full_like(ts, np.nan)
                te = M.loc[(M.task == task) & (M.fold == k), "row"].to_numpy()
                assert np.isfinite(ts[te].astype(np.float32)).all()
                arr[te] = ts[te]
            tok_arrays[f"qwen_tok_sel/token_scores_{task}_{neg}.npy"] = arr
    if use_tok:
        S = pd.concat(sel).pivot_table(index=["task", "row"], columns="col", values="score").reset_index()
        S.columns.name = None
        M = M.merge(S, on=["task", "row"], how="left", validate="one_to_one")
    else:
        log.info("この変種は 0006 を読まない（config.yml の variants で tok: null）。0006 由来の方式と組は出さない")

    # --- 0007: UNI2-h ---
    uc = config["uni"]
    udir = project_root / uc["dir"]
    U = []
    for g in uc["fold_groups"]:
        p = pd.read_parquet(udir / f"folds{g}" / "predictions.parquet")
        ks = [int(c) for c in g]
        U.append(p[p.fold.isin(ks)])
        for task in M["task"].unique():
            for neg in config["neg_modes"]:
                ts = np.load(udir / f"folds{g}" / f"token_scores_{task}_{neg}.npy")
                key = f"uni_tok/token_scores_{task}_{neg}.npy"
                if key not in tok_arrays:
                    tok_arrays[key] = np.full_like(ts, np.nan)
                te = M.loc[(M.task == task) & M.fold.isin(ks), "row"].to_numpy()
                tok_arrays[key][te] = ts[te]
    U = pd.concat(U)
    U = U.pivot_table(index=["task", "row"], columns="neg_mode", values=["cls_lr", "tok_head"])
    U.columns = [f"uni_{'cls' if m == 'cls_lr' else 'tok'}_{n}" for m, n in U.columns]
    M = M.merge(U.reset_index(), on=["task", "row"], how="left", validate="one_to_one")

    # --- 分割の検査（所見ごとに、化合物と WSI がちょうど 1 つの fold に属すること。2026-12-16 追加） ---
    for task, P in M.groupby("task"):
        assert set(P["fold"].unique()) == set(folds), (task, sorted(P["fold"].unique()))
        for key in ("compound", "slide_id"):
            n = P.groupby(key)["fold"].nunique()
            assert (n == 1).all(), (task, key, n[n > 1].to_dict())
        log.info(f"{task}: fold ごとの化合物 {P.groupby('fold')['compound'].nunique().to_dict()}, "
                 f"WSI {P.groupby('fold')['slide_id'].nunique().to_dict()}")

    methods = [c for c in M.columns if c not in base_cols]
    miss = M[methods].isna().sum()
    log.info(f"missing scores per method: {miss[miss > 0].to_dict()}")
    assert (miss == 0).all(), miss[miss > 0]
    M.to_parquet(run_dir / "predictions.parquet", index=False)
    for key, a in tok_arrays.items():
        (run_dir / key).parent.mkdir(parents=True, exist_ok=True)
        np.save(run_dir / key, a)
    LC = pd.DataFrame(layer_rows, columns=["task", "neg_mode", "fold", "layer", "inner_auroc"] if not layer_rows else None)
    LC.to_csv(run_dir / "layer_choice.csv", index=False)

    # --- 評価 ---
    summary, W = [], []
    for task, P in M.groupby("task"):
        for m in methods:
            summ, rows = evaluate_sets(P, m, folds, within_wsi_auroc, mp, mn)
            summary += [{"task": task, "method": m, "neg": n, **v} for n, v in summ.items()]
            W += [{"task": task, "method": m, **r} for r in rows]
    summary, W = pd.DataFrame(summary), pd.DataFrame(W)
    summary.to_csv(run_dir / "summary.csv", index=False)
    W.to_csv(run_dir / "per_wsi.csv", index=False)

    # --- 化合物単位の対応ブートストラップ（化合物は 1 つの fold にだけ属する。5 fold の化合物をまとめて引き直す） ---
    def paired_boot(W, pairs):
        C = W.groupby(["task", "neg", "method", "compound"])["auroc"].mean().unstack("method")
        boot = []
        for (task, neg), c in C.groupby(level=["task", "neg"]):
            for a, b in pairs:
                diff = (c[a] - c[b]).dropna().to_numpy()
                if len(diff) == 0:  # 感度の確認で WSI が残らない場合だけ起きる。乱数は使わないので本番の列は変わらない
                    boot.append({"task": task, "neg": neg, "a": a, "b": b, "n_compounds": 0, "diff": float("nan"),
                                 "ci_lo": float("nan"), "ci_hi": float("nan"), "p_le_margin": float("nan")})
                    continue
                bs = np.array([rng.choice(diff, len(diff), replace=True).mean() for _ in range(config["n_boot"])])
                boot.append({"task": task, "neg": neg, "a": a, "b": b, "n_compounds": len(diff), "diff": float(diff.mean()),
                             "ci_lo": float(np.percentile(bs, 2.5)), "ci_hi": float(np.percentile(bs, 97.5)),
                             "p_le_margin": float((bs <= config["rq1_margin"]).mean())})
        return pd.DataFrame(boot)

    # 使えない方式を含む組は出さない（0006 を読まない変種）。乱数の列が変わるので、
    # 同じ変種を 0006 ありとなしの両方で出して並べることはしない（config.yml の variants を参照）。
    pairs = [[a, b] for a, b in config["pairs"] if a in methods and b in methods]
    dropped = [p_ for p_ in config["pairs"] if list(p_) not in pairs]
    assert ["probe_a", "answer"] in pairs, "RQ1 の主の組が無い"
    assert use_tok or all("qwen_tok" in a or "qwen_tok" in b for a, b in dropped), dropped
    if dropped:
        log.info(f"出さない組: {dropped}")
    B = paired_boot(W, pairs)

    # --- RQ1 の判定（主: 単細胞壊死 N1 の probe_a − answer。副は Holm 法、片側「差 ≤ 0.05」のブートストラップ p） ---
    margin = config["rq1_margin"]
    R1 = B[(B.a == "probe_a") & (B.b == "answer")].copy()

    def verdict(r):
        return "支持" if r.ci_lo > margin else ("基準に届かない" if r.ci_hi < margin else "保留")

    R1["verdict"] = R1.apply(verdict, axis=1)
    sec = R1[~((R1.task == "single_cell_necrosis") & (R1.neg == "N1"))].sort_values("p_le_margin")
    m_ = len(sec)
    adj, run_max = [], 0.0
    for i, p in enumerate(sec["p_le_margin"]):
        run_max = max(run_max, min(1.0, (m_ - i) * p))
        adj.append(run_max)
    R1.loc[sec.index, "p_holm"] = adj
    # 副は Holm 調整後の片側 p が 0.025 未満のときだけ「支持」（事前登録 4 節）。
    # 0.025 は 95% 両側区間の下端で判定する主の検定と同じ水準（2026-12-09、Agy のレビューで 0.05 から直した）
    R1.loc[sec.index[(R1.loc[sec.index, "verdict"] == "支持") & (R1.loc[sec.index, "p_holm"] >= config["holm_alpha_one_sided"])], "verdict"] = "保留"
    B.to_csv(run_dir / "bootstrap.csv", index=False)
    R1.to_csv(run_dir / "rq1.csv", index=False)

    # --- 感度の確認（2026-12-09、事前登録 1 節。判定規則は置かない探索的な報告）:
    #     その所見の指示文で、答えの位置の Yes と No の確率の合計が sensitivity_mass_min 以上のパッチだけで、回答スコアとプローブ (a) を比べ直す。
    #     本番の判定（rq1.csv）には使わない。ブートストラップは本番の後に行うので、本番の乱数の列は変わらない。
    A4 = pd.read_parquet(project_root / config["extract_dir"] / "answer_scores.parquet")
    mass = A4.set_index(["prompt", "row"])["yes_no_mass"]
    M["yes_no_mass"] = mass.reindex(pd.MultiIndex.from_arrays([M["task"], M["row"]])).to_numpy()
    assert M["yes_no_mass"].notna().all()
    keep = M["yes_no_mass"] >= config["sensitivity_mass_min"]
    sens_n = M.assign(keep=keep).groupby(["task", "y"])["keep"].agg(["size", "sum"]).reset_index().rename(columns={"size": "n", "sum": "n_kept"})
    S2, W2 = [], []
    for task, P in M[keep].groupby("task"):
        for m in ("answer", "probe_a"):
            summ, rows = evaluate_sets(P, m, folds, within_wsi_auroc, mp, mn)
            S2 += [{"task": task, "method": m, "neg": n, **v} for n, v in summ.items()]
            W2 += [{"task": task, "method": m, **r} for r in rows]
    W2 = pd.DataFrame(W2)
    B2 = paired_boot(W2, [["probe_a", "answer"]]) if len(W2) else pd.DataFrame()
    # 残った WSI と化合物の数（選択の偏りと数の減少を並べて読むため。事前登録 1 節）
    n_left = (W2.groupby(["task", "method", "neg"]).agg(n_wsi=("slide_id", "nunique"), n_compounds_wsi=("compound", "nunique")).reset_index()
              if len(W2) else pd.DataFrame(columns=["task", "method", "neg", "n_wsi", "n_compounds_wsi"]))
    S2 = pd.DataFrame(S2)
    if len(S2):
        S2 = S2.merge(n_left, on=["task", "method", "neg"], how="left")
    S2.to_csv(run_dir / "sensitivity_mass_summary.csv", index=False)
    B2.to_csv(run_dir / "sensitivity_mass_bootstrap.csv", index=False)
    sens_n.to_csv(run_dir / "sensitivity_mass_counts.csv", index=False)

    curve = summary[summary.method.str.contains("_L") & (summary.neg == "N1")][["task", "method", "within_wsi", "pooled"]]
    curve.to_csv(run_dir / "layer_curve.csv", index=False)
    piv = summary[(summary.neg == "N1") & ~summary.method.str.contains("_L")].pivot(index="method", columns="task", values="within_wsi")
    res = {"N1_within_wsi": piv.round(4).to_dict(), "rq1": R1.to_dict("records"),
           "yes_no_mass": {pr: {"median": float(x.median()), "frac_lt_0.9": float((x < 0.9).mean())}
                           for pr, x in A4.groupby("prompt")["yes_no_mass"]},
           "sensitivity_mass": {"min_mass": config["sensitivity_mass_min"], "counts": sens_n.to_dict("records"),
                                "n_left": n_left.to_dict("records"),
                                "probe_a_minus_answer": B2.to_dict("records")},
           "layer_choice": LC[["task", "neg_mode", "fold", "layer"]].to_dict("records")}
    (run_dir / "results.json").write_text(json.dumps(res, indent=2, ensure_ascii=False, default=float))
    log.info("\n" + piv.round(3).to_string())
    log.info("\n" + R1.to_string())
    complete_run(run_dir)


if __name__ == "__main__":
    main()
