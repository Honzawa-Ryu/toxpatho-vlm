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
    a = load("a")
    a = a[a["C_scheme"] == "cv"]
    ab = best(a, "A_prime", ["model", "position"])
    pa = ab.pivot(index="model", columns="position", values="A_prime").reindex(order)
    pl = ab.pivot(index="model", columns="position", values="layer").reindex(order)
    print("## A: 試験の身元（EXP_ID 24 クラス）の A' の最大（層をまたぐ）\n")
    print(md(pa.reindex(columns=[c for c in POS if c in pa.columns]).reset_index()))
    print("\n最大を取った層:\n")
    print(pl.reindex(columns=[c for c in POS if c in pl.columns]).reset_index().to_markdown(index=False))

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
    for task in sorted(b["task"].unique()):
        t = bb[bb["task"] == task].pivot(index="model", columns="position", values="B_prime").reindex(order)
        print(f"\n### {task}\n")
        print(md(t.reindex(columns=[c for c in POS if c in t.columns]).reset_index()))

    # --- A と B を同じ層で並べる（身元と所見のトレードオフ） ---
    print("\n\n## A と B を同じ層で（B' が最大の層での A'）\n")
    rows = []
    for _, r in bb.iterrows():
        m = a[(a["model"] == r["model"]) & (a["position"] == r["position"]) & (a["layer"] == r["layer"])]
        if m.empty:
            continue
        rows.append({"model": r["model"], "task": r["task"], "position": r["position"],
                     "layer": int(r["layer"]), "B_prime": r["B_prime"], "A_prime": m["A_prime"].iloc[0]})
    ab2 = pd.DataFrame(rows)
    ab2["B/A"] = ab2["B_prime"] / ab2["A_prime"]
    ab2["model"] = pd.Categorical(ab2["model"], order, ordered=True)
    print(md(ab2.sort_values(["task", "model", "position"])))

    # --- C: k 近傍で所見を共有する割合 ÷ 試験を共有する割合 ---
    # last_neutral の層 0 は中立プロンプトの最終トークンの埋め込みそのもので、画像の情報が入らない。
    # 実際 A' = -0.024（偶然水準）・share_exp = 0.0009 が 8 モデルすべてで小数点以下まで一致し、
    # ratio は 315 になる。近傍が無作為に散っているだけなので、C の最大からは外す（2026-12-18）。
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
