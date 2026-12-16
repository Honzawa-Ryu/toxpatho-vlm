#!/usr/bin/env python3
"""0009 の per_wsi.csv からモデル間の対応差と 95% 区間を出す（事後の探索的な比較）。

0009 の集計と同じ順（WSI → 化合物 → fold）で平均し、化合物単位の対応ブートストラップ
（2,000 回、既定のシード 0）で区間を出す。モデル間で共通の化合物だけを使う。

使い方:
  python3 tools/cross_model_diff.py --root outputs/0009_20261206_aggregate_5fold \
      --task single_cell_necrosis --neg N1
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


def per_compound_diff(per_wsi: pd.DataFrame, task: str, neg: str, a: str, b: str) -> pd.Series:
    """化合物ごとの (a − b)。WSI → 化合物 → fold の順に平均する。"""
    d = per_wsi[(per_wsi.task == task) & (per_wsi.neg == neg) & (per_wsi.method.isin([a, b]))]
    by_fold = d.groupby(["method", "fold", "compound"], as_index=False).auroc.mean()
    by_comp = by_fold.groupby(["method", "compound"], as_index=False).auroc.mean()
    w = by_comp.pivot(index="compound", columns="method", values="auroc").dropna()
    return w[a] - w[b]


def boot_ci(x: np.ndarray, n: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n, len(x)))
    m = x[idx].mean(axis=1)
    return float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--task", default="single_cell_necrosis")
    p.add_argument("--neg", default="N1")
    p.add_argument("--a", default="probe_a")
    p.add_argument("--b", default="answer")
    p.add_argument("--boot", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    per_model = {}
    for key, name in MODELS.items():
        f = a.root / key / "per_wsi.csv"
        assert f.exists(), f
        per_model[name] = per_compound_diff(pd.read_csv(f), a.task, a.neg, a.a, a.b)

    print(f"# {a.task} {a.neg}: {a.a} − {a.b}")
    for name, s in per_model.items():
        m, lo, hi = boot_ci(s.to_numpy(), a.boot, a.seed)
        print(f"{name:16s} n={len(s):3d}  {m:+.3f} [{lo:+.3f}, {hi:+.3f}]")

    print("\n# モデル間の対応差（共通の化合物のみ）")
    for x, y in itertools.combinations(per_model, 2):
        w = pd.concat({x: per_model[x], y: per_model[y]}, axis=1).dropna()
        m, lo, hi = boot_ci((w[x] - w[y]).to_numpy(), a.boot, a.seed)
        print(f"{x:16s} − {y:16s} n={len(w):3d}  {m:+.3f} [{lo:+.3f}, {hi:+.3f}]")


if __name__ == "__main__":
    main()
