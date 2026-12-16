#!/usr/bin/env python3
"""0009 の per_wsi.csv からモデル間の対応差と 95% 区間を出す（事後の探索的な比較）。

0009 の集計と同じ順（WSI → 化合物 → fold）で平均し、化合物単位の対応ブートストラップ
（2,000 回、既定のシード 0）で区間を出す。モデル間で共通の化合物だけを使う。

使い方:
  # 0009 の 4 モデルで「プローブ (a) − 回答スコア」を比べる
  python3 tools/cross_model_diff.py --root outputs/0009_20261206_aggregate_5fold \
      --task single_cell_necrosis --neg N1

  # 指定した 2 つ以上の実行を、同じ指標の水準で比べる（0005 の組 A・組 B など）
  python3 tools/cross_model_diff.py --method answer --task mitosis --neg N1 \
      --runs "Gemma 4=outputs/0005_.../gemma4_26b_a4b__size504__folds01234" \
             "MedGemma 2=outputs/0005_.../medgemma2_26b_a4b__size504__folds01234"
"""

from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import numpy as np
import pandas as pd

MODELS = {
    "default": "Qwen2.5-VL-7B",
    "patho_r1_7b": "Patho-R1-7B",
    "qwen35_9b": "Qwen3.5-9B",
    "qwen35_27b": "Qwen3.5-27B",
}


def per_compound_auroc(per_wsi: pd.DataFrame, task: str, neg: str, method: str) -> pd.Series:
    """化合物ごとの AUROC。WSI → 化合物 → fold の順に平均する。"""
    d = per_wsi[(per_wsi.task == task) & (per_wsi.neg == neg) & (per_wsi.method == method)]
    assert len(d), f"該当なし: {task} {neg} {method}"
    by_fold = d.groupby(["fold", "compound"], as_index=False).auroc.mean()
    return by_fold.groupby("compound").auroc.mean()


def per_compound_diff(per_wsi: pd.DataFrame, task: str, neg: str, a: str, b: str) -> pd.Series:
    """化合物ごとの (a − b)。"""
    w = pd.concat({a: per_compound_auroc(per_wsi, task, neg, a),
                   b: per_compound_auroc(per_wsi, task, neg, b)}, axis=1).dropna()
    return w[a] - w[b]


def boot_ci(x: np.ndarray, n: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n, len(x)))
    m = x[idx].mean(axis=1)
    return float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, help="0009 の集計ディレクトリ（4 モデルを自動で読む）")
    p.add_argument("--runs", nargs="+", default=None,
                   help="'表示名=per_wsi.csv のあるディレクトリ' を 2 つ以上")
    p.add_argument("--method", default=None,
                   help="--runs のとき、比べる指標（answer, probe_a など）")
    p.add_argument("--task", default="single_cell_necrosis")
    p.add_argument("--neg", default="N1")
    p.add_argument("--a", default="probe_a")
    p.add_argument("--b", default="answer")
    p.add_argument("--boot", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    if (a.root is None) == (a.runs is None):
        p.error("--root か --runs のどちらか一方を指定してください")

    per_model = {}
    if a.runs:
        if not a.method:
            p.error("--runs には --method が要ります")
        for spec in a.runs:
            name, _, path = spec.partition("=")
            f = Path(path) / "per_wsi.csv"
            assert f.exists(), f
            per_model[name] = per_compound_auroc(pd.read_csv(f), a.task, a.neg, a.method)
        head = f"# {a.task} {a.neg}: {a.method} の水準"
    else:
        for key, name in MODELS.items():
            f = a.root / key / "per_wsi.csv"
            assert f.exists(), f
            per_model[name] = per_compound_diff(pd.read_csv(f), a.task, a.neg, a.a, a.b)
        head = f"# {a.task} {a.neg}: {a.a} − {a.b}"

    print(head)
    for name, s in per_model.items():
        m, lo, hi = boot_ci(s.to_numpy(), a.boot, a.seed)
        print(f"{name:16s} n={len(s):3d}  {m:+.3f} [{lo:+.3f}, {hi:+.3f}]")

    print("\n# 対応差（共通の化合物のみ）")
    for x, y in itertools.combinations(per_model, 2):
        w = pd.concat({x: per_model[x], y: per_model[y]}, axis=1).dropna()
        m, lo, hi = boot_ci((w[x] - w[y]).to_numpy(), a.boot, a.seed)
        print(f"{x:16s} − {y:16s} n={len(w):3d}  {m:+.3f} [{lo:+.3f}, {hi:+.3f}]")


if __name__ == "__main__":
    main()
