"""0015 の A・B・C を 1 つの表にまとめ、docs/report.md に載せる形で書き出す。

入力は outputs/0015_20261216_study_identity_probe/<変種>/{a,b,c}_summary.csv。
動作確認・やり直しの変種（*_pre_astra1、*_smoke、*__A、*__A_B_C、*__B_C）は読まない。
置換（*__perm__*）は results.json の perm_power だけを読む。

手元の WSL で回す想定（軽い集計）。
  ~/workspace/.venv-analysis/bin/python experiments/0015_.../analyze.py
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "0015_20261216_study_identity_probe"
# 本番の変種だけ。順番はレポートの表の並び。
VARIANTS = ["uni2h", "qwen25_vl_7b", "patho_r1_7b", "qwen35_9b", "qwen35_27b",
            "gemma3_27b", "medgemma_27b__A_B_C", "gemma4_26b_a4b", "medgemma2_26b_a4b"]
PERM = ["medgemma_27b__perm__last_neutral", "medgemma_27b__perm__image_mean"]
LABEL = {"uni2h": "UNI2-h", "qwen25_vl_7b": "Qwen2.5-VL 7B", "patho_r1_7b": "Patho-R1 7B",
         "qwen35_9b": "Qwen3.5 9B", "qwen35_27b": "Qwen3.5 27B", "gemma3_27b": "Gemma 3 27B",
         "medgemma_27b": "MedGemma 27B", "gemma4_26b_a4b": "Gemma 4 26B-A4B",
         "medgemma2_26b_a4b": "MedGemma 2 26B-A4B"}
POS = ["uni_cls", "image_mean", "image_max", "last_neutral"]


def load(name: str) -> pd.DataFrame:
    frames = []
    for v in VARIANTS:
        p = OUT / v / f"{name}_summary.csv"
        if not p.exists():
            raise FileNotFoundError(f"{p} が無い（その変種のジョブが終わっていない）")
        frames.append(pd.read_csv(p))
    d = pd.concat(frames, ignore_index=True)
    d["model"] = d["model"].map(lambda m: LABEL.get(m, m))
    return d


def best(d: pd.DataFrame, value: str, by: list[str]) -> pd.DataFrame:
    """by ごとに value が最大の行（層をまたいだ最大）。"""
    return d.loc[d.groupby(by, sort=False)[value].idxmax()].reset_index(drop=True)


def md(d: pd.DataFrame) -> str:
    return d.to_markdown(index=False, floatfmt=".3f")


def main() -> None:
    order = [LABEL[m] for m in ["uni2h", "qwen25_vl_7b", "patho_r1_7b", "qwen35_9b", "qwen35_27b",
                                "gemma3_27b", "medgemma_27b", "gemma4_26b_a4b", "medgemma2_26b_a4b"]]

    # --- A: EXP_ID（24 試験）の当てやすさ。C は外側 fold ごとの入れ子 CV ---
    a_all = load("a")
    a = a_all[a_all["C_scheme"] == "cv"]
    fix = a_all[a_all["C_scheme"] == "fixed"].set_index(["model", "position", "layer"])["A_prime"]
    ab = best(a, "A_prime", ["model", "position"])
    ab["A_fixed"] = [fix.get((r["model"], r["position"], r["layer"]), float("nan")) for _, r in ab.iterrows()]
    print("## A: 試験＋化合物の背景差（EXP_ID 24 クラス）の A' の最大（層をまたぐ）\n")
    print("A_fixed は同じ層で C = 1.0 に固定したときの A'（頑健性の確認）。\n")
    print(md(ab.assign(model=lambda d_: pd.Categorical(d_["model"], order, ordered=True))
             .sort_values(["position", "model"])
             [["model", "position", "layer", "A_prime", "ci_lo", "ci_hi", "A_fixed"]]))

    print("\n## A: 層ごとの A'（位置ごと）\n")
    for pos in POS:
        s = a[a["position"] == pos]
        if s.empty:
            continue
        t = s.pivot_table(index="model", columns="layer", values="A_prime").reindex(order).dropna(how="all")
        print(f"\n### {pos}\n")
        print(md(t.reset_index()))

    # --- B: 所見の WSI 内 AUROC（0005・0007 の予測を読み直したもの） ---
    b = load("b")
    bb = best(b, "B_prime", ["model", "position", "task"])
    print("\n\n## B: 所見の B'（= 2·AUROC − 1、WSI 内・負例 N1）の最大（層をまたぐ）\n")
    print("対象は所見ごとの陽性＋N1 で、分割は事前登録の化合物 5 fold。")
    print("A（正常実質 3,598 枚・leave-one-WSI-out）とは対象も分割も違う。\n")
    print(md(b.groupby("task")[["n_compounds", "n_folds"]].max().reset_index()))
    for task in sorted(b["task"].unique()):
        s = bb[bb["task"] == task].assign(model=lambda d_: pd.Categorical(d_["model"], order, ordered=True))
        print(f"\n### {task}\n")
        print(md(s.sort_values(["position", "model"])[["model", "position", "layer", "B_prime", "ci_lo", "ci_hi"]]))

    # --- A と B を同じ層で並べる（身元と所見のトレードオフ） ---
    print("\n\n## A と B を同じ層で（B' が最大の層での A'）\n")
    rows = []
    for _, r in bb.iterrows():
        m = a[(a["model"] == r["model"]) & (a["position"] == r["position"]) & (a["layer"] == r["layer"])]
        if m.empty:
            continue
        rows.append({"model": r["model"], "task": r["task"], "position": r["position"],
                     "layer": int(r["layer"]), "B_prime": r["B_prime"], "A_prime": m["A_prime"].iloc[0]})
    # 比（B'/A'）は取らない。design_study_effect.md 51-52 行で、次元数と分類の難しさの差が
    # 消えず A' が偶然付近だと発散するため採らないと決めてある（2026-12-18 の両者の指摘）。
    ab2 = pd.DataFrame(rows)
    ab2["model"] = pd.Categorical(ab2["model"], order, ordered=True)
    print(md(ab2.sort_values(["task", "model", "position"])))

    # --- 層の選び方の感度（UNI2-h は 1 条件、MLLM は 8 層から最大を取るので上に偏る）---
    print("\n\n## 層の選び方の感度（最大 / 最終層固定 / 層 0 固定）\n")
    print("UNI2-h は CLS の 1 条件しかないのに MLLM は 8 層から最大を取るため、"
          "層をまたいだ最大は MLLM の側に偏る。固定の層でも並べる（2026-12-18 の両者の指摘）。\n")
    for name, d, val in [("A'", a, "A_prime"), ("B' mitosis", b[b["task"] == "mitosis"], "B_prime"),
                         ("B' single_cell_necrosis", b[b["task"] == "single_cell_necrosis"], "B_prime")]:
        print(f"\n### {name}\n")
        out = []
        for how in ["最大", "最終層", "層0"]:
            if how == "最大":
                s = d.loc[d.groupby(["model", "position"], sort=False)[val].idxmax()]
            elif how == "最終層":
                s = d.loc[d.groupby(["model", "position"], sort=False)["layer"].idxmax()]
            else:
                s = d[d["layer"] == 0]
            t_ = s.pivot_table(index="model", columns="position", values=val).reindex(order)
            t_.columns = pd.MultiIndex.from_product([[how], t_.columns])
            out.append(t_)
        w = pd.concat(out, axis=1)
        w.columns = [f"{a_}/{b_}" for a_, b_ in w.columns]
        print(md(w.reset_index()))

    # --- C: k 近傍で所見を共有する割合 ÷ 試験を共有する割合 ---
    # last_neutral の層 0 は中立プロンプトの最終トークンの埋め込みそのもので、画像の情報が入らない。
    # 全パッチが同一の点に縮退するので近傍は同点の解き方だけで決まり、A' = -0.024（偶然水準）・
    # share_exp = 0.0009 が 8 モデルすべてで小数点以下まで一致して ratio が 315 になる。
    # 構造的な退化なので C の最大からは外す（2026-12-18、両者の指摘）。
    c = load("c")
    deg = (c["position"] == "last_neutral") & (c["layer"] == 0)
    print(f"\n（C から外した退化条件: last_neutral L0 を {int(deg.sum())} 行。"
          f"ratio={c.loc[deg, 'ratio'].unique().round(1)}、share_exp={c.loc[deg, 'share_exp'].unique().round(4)}）")
    c = c[~deg]
    cb = best(c, "ratio", ["model", "position"])
    print("\n\n## C: 近傍 k=50 の ratio（所見の共有 ÷ 試験の共有）の最大（層をまたぐ）\n")
    t = cb.pivot(index="model", columns="position", values="ratio").reindex(order)
    print(md(t.reindex(columns=[c_ for c_ in POS if c_ in t.columns]).reset_index()))
    print("\nそのときの share_label / share_exp / 層:\n")
    print(md(cb[["model", "position", "layer", "share_label", "share_exp", "ratio"]]
             .assign(model=lambda d_: pd.Categorical(d_["model"], order, ordered=True))
             .sort_values(["model", "position"])))

    # --- 置換（帰無の検出力） ---
    print("\n\n## 置換（EXP_ID を WSI 単位で入れ替えた帰無 200 回）\n")
    pw = {}
    for v in PERM:
        p = OUT / v / "results.json"
        if not p.exists():
            raise FileNotFoundError(f"{p} が無い（置換のジョブが終わっていない）")
        d = json.load(open(p))
        pw.update(d["perm_power"])
        print(f"- {v}: perm_positions_run={d['perm_positions_run']}, perm_power={d['perm_power']}, "
              f"elapsed={d['elapsed_s'] / 3600:.1f} h")
    print(f"\n**両方そろったので判定できます: min(検出力) = {min(pw.values()):.2f} "
          f"（>= 0.8 なら予備の検出力は足りている）**")


if __name__ == "__main__":
    main()
