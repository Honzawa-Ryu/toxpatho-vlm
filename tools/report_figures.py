"""docs/report.md に載せる図を作る。

入力は 0008・0009・0013 の集計と、Gemma 系の 0005 の結果。
出力は docs/figures/*.png（リポジトリに入れる）。

    ~/workspace/.venv-analysis/bin/python tools/report_figures.py

数値の加工はしない。元の集計をそのまま描く。
"""

import json
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import matplotlib_fontja  # noqa: F401  日本語フォント
import pandas as pd

matplotlib.use("Agg")

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "figures"
A9 = ROOT / "outputs" / "0009_20261206_aggregate_5fold"
A8 = ROOT / "outputs" / "0008_20261205_rq2_token_map_vs_polygon"
A13 = ROOT / "outputs" / "0013_20261209_bayer_label_survey_local" / "analysis"
A5 = ROOT / "outputs" / "0005_20261205_probe_pooled_vs_answer"

# Okabe-Ito（色覚の多様性に配慮した 8 色）
C = {
    "black": "#000000", "orange": "#E69F00", "skyblue": "#56B4E9",
    "green": "#009E73", "yellow": "#F0E442", "blue": "#0072B2",
    "vermillion": "#D55E00", "purple": "#CC79A7", "grey": "#999999",
}

MODELS = [("default", "Qwen2.5-VL-7B"), ("patho_r1_7b", "Patho-R1-7B"),
          ("qwen35_9b", "Qwen3.5-9B"), ("qwen35_27b", "Qwen3.5-27B")]
TASKS = [("mitosis", "核分裂像"), ("single_cell_necrosis", "単細胞壊死")]

GEMMA = [("gemma3_27b__size504", "Gemma 3 27B\n（書式あり）"),
         ("gemma3_27b__size504__nofmt", "Gemma 3 27B\n（書式なし）"),
         ("medgemma_27b__size504", "MedGemma 27B\n（書式あり）"),
         ("medgemma_27b__size504__nofmt", "MedGemma 27B\n（書式なし）"),
         ("gemma4_26b_a4b__size504", "Gemma 4 26B-A4B"),
         ("medgemma2_26b_a4b__size504", "MedGemma 2 26B-A4B\n（280）"),
         ("medgemma2_26b_a4b__size504__mst1120", "MedGemma 2 26B-A4B\n（1120、既定）")]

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


def fig1_auroc():
    """負例 N1 の WSI 内 AUROC。回答スコア・プローブ (a)・入れ替えの対照。"""
    methods = [("answer", "回答スコア", C["grey"]),
               ("control_shuffle", "入れ替えの対照", C["skyblue"]),
               ("probe_a", "プローブ (a)", C["blue"])]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1), layout="constrained", sharey=True)
    for ax, (task, tj) in zip(axes, TASKS):
        for i, (m, mj, col) in enumerate(methods):
            ys = []
            for key, _ in MODELS:
                s = pd.read_csv(A9 / key / "summary.csv")
                r = s[(s.task == task) & (s.method == m) & (s.neg == "N1")]
                ys.append(float(r.within_wsi.iloc[0]))
            x = [j + (i - 1) * 0.26 for j in range(len(MODELS))]
            ax.bar(x, ys, width=0.24, color=col, label=mj if ax is axes[0] else None)
        ax.axhline(0.5, color=C["black"], lw=0.8, ls="--")
        ax.text(len(MODELS) - 0.45, 0.505, "偶然 0.5", fontsize=7, va="bottom", ha="right")
        ax.set_xticks(range(len(MODELS)))
        ax.set_xticklabels([n for _, n in MODELS], rotation=20, ha="right")
        ax.set_title(tj)
        ax.set_ylim(0, 1.0)
    axes[0].set_ylabel("WSI 内 AUROC（5 fold の平均）")
    fig.legend(loc="outside lower center", ncol=3, frameon=False)
    fig.suptitle("図 1　内部の表現からの読み出しと、モデルの答え（負例 N1）", fontsize=10)
    save(fig, "fig1_rq1_auroc")


# 判定ごとの色と印。色だけに頼らないよう印も変える。
VERDICT = {"支持": (C["blue"], "o"), "保留": (C["orange"], "s"),
           "基準に届かない": (C["vermillion"], "^"), "—": (C["grey"], "o")}


def _forest(ax, rows, labels, title, xlim=None, stars=None):
    """rows: (diff, lo, hi, 判定) の列。上から順に描く。stars は ★ を付ける行の番号。"""
    y = list(range(len(rows)))[::-1]
    for yy, (d, lo, hi, v) in zip(y, rows):
        c, mk = VERDICT.get(v, (C["grey"], "o"))
        ax.plot([lo, hi], [yy, yy], color=c, lw=1.6, solid_capstyle="butt")
        ax.plot([d], [yy], mk, color=c, ms=4.5)
    ax.axvline(0, color=C["black"], lw=0.8)
    ax.axvline(0.05, color=C["black"], lw=0.8, ls=":")
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_ylim(-0.7, len(rows) - 0.3)
    if xlim:
        ax.set_xlim(*xlim)
    for i in stars or []:
        ax.annotate("★", (0.012, y[i]), xycoords=("axes fraction", "data"),
                    va="center", ha="left", fontsize=8)
    ax.set_title(title)


def fig2_forest():
    """プローブ (a) − 回答スコアの差と 95% 区間（主 1 つ・副 5 つ）。"""
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 4.4), layout="constrained", sharex=True)
    for ax, (task, tj) in zip(axes, TASKS):
        rows, labels = [], []
        for key, name in MODELS:
            d = pd.read_csv(A9 / key / "rq1.csv")
            for neg in ("N1", "N2", "N3"):
                r = d[(d.task == task) & (d.neg == neg) & (d.a == "probe_a") & (d.b == "answer")]
                if r.empty:
                    continue
                r = r.iloc[0]
                rows.append((r["diff"], r.ci_lo, r.ci_hi, r.verdict))
                labels.append(f"{name}  {neg}")
        stars = [i for i, lab in enumerate(labels)
                 if task == "single_cell_necrosis" and lab.endswith("N1")]
        _forest(ax, rows, labels, tj, xlim=(-0.12, 0.38), stars=stars)
        ax.set_xlabel("プローブ (a) − 回答スコア（AUROC の差）")
    axes[1].tick_params(labelleft=False)
    handles = [plt.Line2D([], [], color=VERDICT[k][0], marker=VERDICT[k][1], ms=4.5,
                          lw=1.6, label=k)
               for k in ("支持", "保留", "基準に届かない")]
    handles.append(plt.Line2D([], [], color=C["black"], lw=0.8, ls=":", label="判定の基準 +0.05"))
    fig.legend(handles=handles, loc="outside lower center", ncol=4, frameon=False)
    fig.suptitle("図 2　プローブは答えをどれだけ上回るか（化合物を等重みにした差、95% 区間）\n"
                 "★ は事前に決めた主の検定。ほかの 5 つは副で、Holm 法で調整している",
                 fontsize=10)
    save(fig, "fig2_rq1_forest")


def fig3_layer():
    """画像トークンのヘッドの、層ごとの WSI 内 AUROC（学習時の負例は plain）。"""
    cols = [C["blue"], C["vermillion"], C["green"], C["purple"]]
    marks = ["o", "s", "^", "D"]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), layout="constrained", sharey=True)
    for ax, (task, tj) in zip(axes, TASKS):
        for (key, name), c, mk in zip(MODELS, cols, marks):
            d = pd.read_csv(A9 / key / "layer_curve.csv")
            d = d[(d.task == task) & d.method.str.startswith("qwen_tok_plain_L")].copy()
            d["layer"] = d.method.str.extract(r"_L(\d+)$").astype(int)
            d = d.sort_values("layer")
            depth = d.layer / d.layer.max()
            lab = f"{name}（0〜{int(d.layer.max())} 層）" if ax is axes[0] else None
            ax.plot(depth, d.within_wsi, marker=mk, ms=4, color=c, label=lab)
        ax.set_xlabel("層の深さ（最終層を 1 とした割合）")
        ax.set_title(tj)
    axes[0].set_ylabel("WSI 内 AUROC")
    axes[0].set_ylim(0.5, 1.0)  # 偶然の 0.5 を下端にする（切り取らない）
    fig.legend(loc="outside lower center", ncol=2, frameon=False)
    fig.suptitle("図 3　層ごとの分類の成績（画像トークンのヘッド、学習時の負例は plain）",
                 fontsize=10)
    save(fig, "fig3_layer_curve")


def fig4_rq2():
    """RQ2: 最大のトークンがポリゴンの近くを指す割合と、3 つの対照。"""
    dirs = [("5fold", "Qwen2.5-VL-7B"), ("5fold__patho_r1_7b", "Patho-R1-7B"),
            ("5fold__qwen35_9b", "Qwen3.5-9B"), ("5fold__qwen35_27b", "Qwen3.5-27B")]
    keys = [("hit", "当たり（20 px 以内）", C["blue"]),
            ("inside", "ポリゴンの内側", C["skyblue"]),
            ("prior_hit", "対照: 事前分布", C["grey"]),
            ("tissue_hit", "対照: 組織内の一様", C["orange"]),
            ("center_hit", "対照: 画像の中心", C["vermillion"])]
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.2), layout="constrained", sharey=True)
    for ax, (task, tj) in zip(axes, TASKS):
        for i, (k, kj, col) in enumerate(keys):
            ys = []
            for d, _ in dirs:
                r = json.loads((A8 / d / "results.json").read_text())[task]
                (sel,) = [v for kk, v in r.items() if kk.endswith("_sel")]
                ys.append(sel["plain"][k])
            x = [j + (i - 2) * 0.17 for j in range(len(dirs))]
            ax.bar(x, ys, width=0.16, color=col, label=kj if ax is axes[0] else None)
        ax.set_xticks(range(len(dirs)))
        ax.set_xticklabels([n for _, n in dirs], rotation=20, ha="right")
        ax.set_title(tj)
        ax.set_ylim(0, 1.0)
    axes[0].set_ylabel("正例のパッチに占める割合")
    fig.legend(loc="outside lower center", ncol=3, frameon=False)
    fig.suptitle("図 4　スコアが最大の画像トークンは病変を指す（学習時の負例は plain）",
                 fontsize=10)
    save(fig, "fig4_rq2_polygon")


def fig5_label_task():
    """0013 のラベル当て。マクロ再現率と 95% 区間。"""
    d = pd.read_csv(A13 / "summary.csv").sort_values("macro_recall")
    d = d[d.n >= 272]
    closed = d.source.str.contains("closed")
    fig, ax = plt.subplots(figsize=(6.6, 0.22 * len(d) + 1.4), layout="constrained")
    y = range(len(d))
    for yy, (_, r) in zip(y, d.iterrows()):
        c = C["vermillion"] if "closed" in str(r.source) else C["blue"]
        ax.plot([r.ci_low, r.ci_high], [yy, yy], color=c, lw=1.4)
        ax.plot([r.macro_recall], [yy], "o" if "closed" in str(r.source) else "s",
                color=c, ms=4)
    ax.set_yticks(list(y))
    ax.set_yticklabels(d.model, fontsize=6.5)
    ax.set_xlabel("マクロ再現率（10 ラベルの等重み平均）")
    ax.set_xlim(0, 1.0)
    handles = [plt.Line2D([], [], color=C["vermillion"], marker="o", ms=4, lw=1.4,
                          label="閉じたモデル"),
               plt.Line2D([], [], color=C["blue"], marker="s", ms=4, lw=1.4,
                          label="ローカル")]
    ax.legend(handles=handles, loc="lower right", frameon=False)
    ax.set_title("図 5　ラベル当ての課題（0013、272 枚、95% 区間）", fontsize=10)
    print(f"  （閉じたモデル {int(closed.sum())} 件・ローカル {int((~closed).sum())} 件）")
    save(fig, "fig5_label_task")


def fig6_gemma():
    """Gemma 系（事後群）の 0005。プローブ (a) − 回答スコア。"""
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 4.2), layout="constrained", sharex=True)
    missing = []
    for ax, (task, tj) in zip(axes, TASKS):
        rows, labels = [], []
        for key, name in GEMMA:
            f = A5 / f"{key}__folds01234" / "results.json"
            if not f.exists():
                if ax is axes[0]:
                    missing.append(key)
                continue
            b = json.loads(f.read_text())["bootstrap_vs_answer"]
            for neg in ("N1", "N2", "N3"):
                x = next(z for z in b if z["method"] == "probe_a"
                         and z["task"] == task and z["neg"] == neg)
                rows.append((x["diff_vs_answer"], x["ci_lo"], x["ci_hi"], "—"))
                labels.append(f"{name.replace(chr(10), ' ')}  {neg}")
        _forest(ax, rows, labels, tj, xlim=(-0.12, 0.42))
        ax.set_xlabel("プローブ (a) − 回答スコア（AUROC の差）")
    axes[1].tick_params(labelleft=False)
    handles = [plt.Line2D([], [], color=C["grey"], marker="o", ms=4.5, lw=1.6,
                          label="未判定（0006・0009 が未了）"),
               plt.Line2D([], [], color=C["black"], lw=0.8, ls=":", label="判定の基準 +0.05")]
    fig.legend(handles=handles, loc="outside lower center", ncol=2, frameon=False)
    fig.suptitle("図 6　Gemma 系（事後に足した群）の 0005（5 fold、95% 区間）", fontsize=10)
    if missing:
        print("  （未取得のため図に入れていない変種:", ", ".join(missing), "）")
    save(fig, "fig6_gemma_forest")


if __name__ == "__main__":
    fig1_auroc()
    fig2_forest()
    fig3_layer()
    fig4_rq2()
    fig5_label_task()
    fig6_gemma()
