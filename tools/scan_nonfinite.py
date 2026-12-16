#!/usr/bin/env python3
"""0004 の特徴（float16）に有限でない値がある次元を、全行・全配列・全層について数える。

Gemma 3 27B と MedGemma 27B の深い層に、float16 の上限（65504）を超える「巨大な活性」の次元があり、
保存の時点で inf になっている（2026-12-16、ジョブ 29944・29946 で発見）。
この道具が書き出す一覧を、0005・0006 が落とす列の決め打ちの表として使う。ラベルは一切読まない。

出力: outputs/0004_.../nonfinite/<変種>.json
  {"variant", "n_rows", "dtype", "files": {"<配列>.npy": {"<層>": [次元の番号, ...]}}, "n_dropped_max"}

使い方（ジョブの中で）:
  python tools/scan_nonfinite.py --variant gemma3_27b__size504
  python tools/scan_nonfinite.py --variant gemma3_27b__size504 --chunk 512
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

EXP = "0004_20261205_extract_pooled_qwen25vl7b"


def nonfinite_cols(path: Path, chunk: int) -> tuple[dict[str, list[int]], int]:
    """(層 → 有限でない値を含む次元の番号, 行数)。float16 のビット列で判定する（指数部が全 1 なら inf か nan）。"""
    a = np.load(path, mmap_mode="r")
    assert a.dtype == np.float16, (path, a.dtype)
    n, n_layer, n_dim = a.shape
    bad = np.zeros((n_layer, n_dim), dtype=bool)
    for i in range(0, n, chunk):
        b = np.asarray(a[i:i + chunk]).view(np.uint16)
        bad |= ((b & 0x7FFF) >= 0x7C00).any(axis=0)
    return {str(L): np.where(bad[L])[0].tolist() for L in range(n_layer) if bad[L].any()}, n


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--variant", required=True)
    p.add_argument("--chunk", type=int, default=256, help="一度に読む行数")
    a = p.parse_args()

    root = Path(os.environ["PROJECT_ROOT"]) / "outputs" / EXP
    d = root / a.variant
    assert d.is_dir(), d
    out = {"variant": a.variant, "files": {}}
    for f in sorted(p_.name for p_ in d.glob("*.npy")):
        cols, n = nonfinite_cols(d / f, a.chunk)
        out["files"][f] = cols
        out["n_rows"] = n
        print(f"{a.variant} {f}: 行 {n}、有限でない値を含む層 {len(cols)}、"
              f"落とす次元は最大 {max((len(v) for v in cols.values()), default=0)} 本", flush=True)
    out["n_dropped_max"] = max((len(v) for c in out["files"].values() for v in c.values()), default=0)

    (root / "nonfinite").mkdir(exist_ok=True)
    (root / "nonfinite" / f"{a.variant}.json").write_text(json.dumps(out, indent=2))
    print(json.dumps({k: v for k, v in out.items() if k != "files"}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
