"""単独で読める確認スライド（docs/progress_deck/standalone/report/）に載せる図を作る。

docs/figures/ の図 1〜6 は tools/report_figures.py が作る。ここで作るのは、
スライドにだけ要る 3 枚（評価の作りの模式図、UNI2-h との比較、0015 の試験間差）。

    ~/workspace/.venv-analysis/bin/python tools/standalone_deck_figures.py

数値の加工はしない。元の集計をそのまま描く。
"""

import json
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import matplotlib_fontja  # noqa: F401  日本語フォント
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

matplotlib.use("Agg")

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "progress_deck" / "standalone" / "report" / "figures"
A8 = ROOT / "outputs" / "0008_20261205_rq2_token_map_vs_polygon"
A9 = ROOT / "outputs" / "0009_20261206_aggregate_5fold"
A15 = ROOT / "outputs" / "0015_20261216_study_identity_probe"

# Okabe-Ito（色覚の多様性に配慮）。report_figures.py と同じ。
C = {"orange": "#E69F00", "skyblue": "#56B4E9", "green": "#009E73",
     "blue": "#0072B2", "vermillion": "#D55E00", "purple": "#CC79A7", "grey": "#999999"}

# (0009 の変種名, 0008 の変種名, 表示名)
MODELS = [("default", "5fold", "Qwen2.5-VL-7B"),
          ("patho_r1_7b", "5fold__patho_r1_7b", "Patho-R1-7B"),
          ("qwen35_9b", "5fold__qwen35_9b", "Qwen3.5-9B"),
          ("qwen35_27b", "5fold__qwen35_27b", "Qwen3.5-27B")]
TASKS = [("mitosis", "核分裂像"), ("single_cell_necrosis", "単細胞壊死")]

# 0015 の本番の変種（experiments/0015_.../analyze.py の VARIANTS と同じ）
V15 = ["uni2h", "qwen25_vl_7b", "patho_r1_7b", "qwen35_9b", "qwen35_27b",
       "gemma3_27b", "medgemma_27b__A_B_C", "gemma4_26b_a4b", "medgemma2_26b_a4b"]
LABEL15 = {"uni2h": "UNI2-h", "qwen25_vl_7b": "Qwen2.5-VL 7B", "patho_r1_7b": "Patho-R1 7B",
           "qwen35_9b": "Qwen3.5 9B", "qwen35_27b": "Qwen3.5 27B", "gemma3_27b": "Gemma 3 27B",
           "medgemma_27b": "MedGemma 27B", "gemma4_26b_a4b": "Gemma 4 26B-A4B",
           "medgemma2_26b_a4b": "MedGemma 2 26B-A4B"}

plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
                     "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "figure.facecolor": "white", "savefig.facecolor": "white"})


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / f"{name}.png"
    fig.savefig(p, dpi=200)
    plt.close(fig)
    print("書き出し:", p.relative_to(ROOT))


# ---------------------------------------------------------------- S1 評価の作り（模式図）
def fig_s1_schematic():
    fig, ax = plt.subplots(figsize=(7.8, 3.9), layout="constrained")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 56)
    ax.axis("off")

    def box(x, y, w, h, text, face, edge, fs=8.5, weight="normal"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.6",
                                    facecolor=face, edgecolor=edge, linewidth=1.2))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                fontsize=fs, fontweight=weight, linespacing=1.45)

    def arrow(x1, y1, x2, y2):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                     mutation_scale=11, linewidth=1.0, color="#444444"))

    blue_f, blue_e = "#DCEBF5", C["blue"]        # モデルの中で起きること
    grey_f, grey_e = "#EDEDED", "#777777"        # 評価スクリプトがすること

    box(1, 24, 15, 11, "病理画像\nパッチ\n504 px", "#FFFFFF", "#444444")

    box(21, 36, 24, 15, "MLLM\n（例 Qwen2.5-VL-7B）\n「核分裂像はありますか」", blue_f, blue_e)
    box(21, 7, 24, 13, "UNI2-h\n病理専用の基盤モデル\n（比較の相手）", blue_f, blue_e)
    arrow(16.5, 32, 20.5, 42)
    arrow(16.5, 27, 20.5, 15)

    box(50, 44, 25, 9, "答え: Yes / No の確率", blue_f, blue_e)
    box(50, 31, 25, 9, "内部の表現\n（回答直前の隠れ状態）", blue_f, blue_e)
    box(50, 7, 25, 9, "内部の表現\n（CLS・画像トークン）", blue_f, blue_e)
    arrow(45.5, 46, 49.5, 48)
    arrow(45.5, 41, 49.5, 36)
    arrow(45.5, 13, 49.5, 12)

    box(79, 44, 20, 9, "回答スコア\nlogit(Yes) − logit(No)", grey_f, grey_e)
    box(79, 29, 20, 11, "線形プローブ\n評価スクリプトが\n別に学習する", grey_f, grey_e)
    box(79, 7, 20, 9, "同じ形のヘッド\n（同じ手順で学習）", grey_f, grey_e)
    arrow(75.5, 48, 78.5, 48)
    arrow(75.5, 35, 78.5, 35)
    arrow(75.5, 11, 78.5, 11)

    ax.text(50, 0.5,
            "どれも WSI 内 AUROC で比べる: 同じ WSI の中で、所見ありのパッチを所見なしより"
            "上位に並べられた割合（偶然 0.5、1 が最良）",
            ha="center", va="bottom", fontsize=8.2,
            bbox=dict(boxstyle="round,pad=0.45", facecolor="#FFF6E0", edgecolor=C["orange"]))

    ax.text(1, 54, "青 = モデルの中で起きること　　灰 = 評価スクリプトがすること",
            ha="left", va="center", fontsize=8, color="#444444")
    ax.set_title("評価の作り: 同じ画像から 3 通りの読み出しを作り、同じ指標で比べる", fontsize=10)
    save(fig, "s1_readout_schematic")


# ---------------------------------------------------------------- S2 UNI2-h との比較
def fig_s2_vs_uni():
    # UNI2-h の RQ2 は最初の変種にしか入っていない（全モデル共通の参考値）
    uni8 = json.loads((A8 / "5fold" / "results.json").read_text())
    rows = []
    for v9, v8, name in MODELS:
        s = pd.read_csv(A9 / v9 / "summary.csv")
        r8 = json.loads((A8 / v8 / "results.json").read_text())
        for task, tname in TASKS:
            q = s[(s.task == task) & (s.neg == "N1")].set_index("method")["within_wsi"]
            # モデル側の鍵は変種ごとに名前が違う（qwen_sel / patho_r1_7b_sel など）
            sel = [k for k in r8[task] if k.endswith("_sel")]
            assert len(sel) == 1, f"{v8} {task}: モデルの鍵が 1 つでない {list(r8[task])}"
            rows.append({"model": name, "task": tname, "auroc_mllm": q["qwen_tok_plain"],
                         "auroc_uni": q["uni_tok_plain"],
                         "hit_mllm": r8[task][sel[0]]["plain"]["hit"],
                         "hit_uni": uni8[task]["uni2h"]["plain"]["hit"]})
    d = pd.DataFrame(rows)
    # UNI2-h は全モデル共通の参考値。取り違えていないかを確かめる。
    for col in ("auroc_uni", "hit_uni"):
        for task, _ in TASKS:
            u = d[d.task == dict(TASKS)[task]][col].round(6).unique()
            assert len(u) == 1, f"{col} {task} が変種で食い違う: {u}"

    fig, axes = plt.subplots(1, 2, figsize=(7.8, 3.5), layout="constrained")
    panels = [("auroc_mllm", "auroc_uni", "所見を当てる\nWSI 内 AUROC（負例 N1）", (0.4, 1.0)),
              ("hit_mllm", "hit_uni", "病変の位置を指す\n当たり（20 px 以内）の割合", (0.0, 1.0))]
    x = range(len(MODELS))
    for ax, (cm, cu, title, ylim) in zip(axes, panels):
        for i, (task, tname) in enumerate(TASKS):
            dd = d[d.task == tname]
            off = -0.19 if i == 0 else 0.19
            ax.bar([v + off for v in x], dd[cm], width=0.36,
                   color=[C["blue"], C["skyblue"]][i], label=f"MLLM: {tname}")
            ax.hlines(dd[cu].iloc[0], -0.5, len(MODELS) - 0.5,
                      color=[C["vermillion"], C["orange"]][i], linestyle="--", linewidth=1.4)
            ax.text(-0.45, dd[cu].iloc[0], f"UNI2-h {tname} {dd[cu].iloc[0]:.3f}",
                    va="bottom", ha="left", fontsize=7.5,
                    color=[C["vermillion"], C["orange"]][i],
                    bbox=dict(boxstyle="square,pad=0.15", facecolor="white",
                              edgecolor="none", alpha=0.85))
        ax.set_xticks(list(x))
        ax.set_xticklabels([m[2] for m in MODELS], rotation=20, ha="right")
        ax.set_ylim(*ylim)
        ax.set_xlim(-0.5, len(MODELS) - 0.5)
        ax.set_title(title)
    axes[0].set_ylabel("WSI 内 AUROC（5 fold の平均）")
    axes[1].set_ylabel("正例のパッチに占める割合")
    axes[0].legend(loc="lower right", framealpha=0.95)
    fig.suptitle("病理専用の UNI2-h（破線）と MLLM（棒）: どちらも同じ形のヘッドで学習", fontsize=10)
    save(fig, "s2_vs_uni2h")


# ---------------------------------------------------------------- S3 0015 試験間差
def fig_s3_study_identity():
    frames = [pd.read_csv(A15 / v / "a_summary.csv") for v in V15]
    d = pd.concat(frames, ignore_index=True)
    d = d[d.C_scheme == "cv"]                       # 正則化は入れ子 CV で選んだ側
    d["model"] = d["model"].map(lambda m: LABEL15.get(m, m))
    # 位置ごとに層をまたいだ最大（analyze.py の best と同じ）
    best = d.loc[d.groupby(["model", "position"], sort=False)["A_prime"].idxmax()]
    order = [LABEL15[m] for m in ["uni2h", "qwen25_vl_7b", "patho_r1_7b", "qwen35_9b",
                                  "qwen35_27b", "gemma3_27b", "medgemma_27b",
                                  "gemma4_26b_a4b", "medgemma2_26b_a4b"]]
    pos = [("uni_cls", "CLS", C["vermillion"]), ("image_mean", "画像トークンの平均", C["blue"]),
           ("image_max", "画像トークンの最大", C["skyblue"]), ("last_neutral", "指示文の最終トークン", C["green"])]

    fig, ax = plt.subplots(figsize=(7.8, 4.0), layout="constrained")
    for name in order:
        y = order.index(name)
        for j, (p, plabel, col) in enumerate(pos):
            r = best[(best.model == name) & (best.position == p)]
            if r.empty:
                continue
            r = r.iloc[0]
            off = 0.0 if p == "uni_cls" else (j - 2) * 0.22
            ax.plot([r.ci_lo, r.ci_hi], [y + off] * 2, color=col, linewidth=1.5,
                    solid_capstyle="butt")
            ax.plot(r.A_prime, y + off, "o", color=col, markersize=5)
    # 凡例は位置ごとに 1 つだけ出す
    for p, plabel, col in pos:
        ax.plot([], [], "o-", color=col, label=plabel, markersize=5)
    uni = best[(best.model == "UNI2-h") & (best.position == "uni_cls")].iloc[0]
    ax.axvline(uni.ci_lo, color=C["vermillion"], linestyle=":", linewidth=1.2)
    ax.text(uni.ci_lo - 0.004, len(order) - 0.55, "UNI2-h の区間の下端 ", color=C["vermillion"],
            fontsize=7.5, va="bottom", ha="right")
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels(order)
    ax.set_ylim(len(order) - 0.5, -1.2)   # 上に凡例のすき間を空ける（y は上が 0）
    ax.set_xlabel("A′ = 正常実質のパッチから試験（24 試験）を当てる正解率を、偶然 0・完全 1 に直した値\n"
                  "（横軸は 0.28 から描いている）")
    ax.set_title("試験＋化合物の背景差の読み出しやすさ（0015・A、層をまたいだ最大、95% 区間）",
                 fontsize=10)
    ax.legend(loc="upper left", framealpha=0.95, ncol=4, fontsize=7.5)
    ax.set_xlim(0.28, None)
    save(fig, "s3_study_identity")


if __name__ == "__main__":
    fig_s1_schematic()
    fig_s2_vs_uni()
    fig_s3_study_identity()
