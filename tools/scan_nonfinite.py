#!/usr/bin/env python3
"""0004 の特徴（float16）に有限でない値がある次元を、全行・全配列・全層について数える。

Gemma 3 27B と MedGemma 27B の深い層に、float16 の上限（65504）を超える「巨大な活性」の次元があり、
保存の時点で inf になっている（2026-12-16、ジョブ 29944・29946 で発見）。
この道具が書き出す表を、0005・0006 が落とす列の決め打ちの一覧として使う。ラベルは一切読まない。

出力: outputs/0004_.../nonfinite/<変種>.json
  {"variant", "n_rows", "dtype", "files": {"<配列>.npy": {"<層>": [次元の番号, ...]}},
   "n_dropped_max", "sha256"}
  sha256 は "sha256" を除いた中身を並べ替えた JSON の SHA-256。0005 はこれを記録して、
  使った表を後から特定できるようにする。

使い方（ジョブの中で）:
  python tools/scan_nonfinite.py --variant gemma3_27b__size504
  python tools/scan_nonfinite.py --variant gemma3_27b__size504 --chunk 512 --force
  python tools/scan_nonfinite.py --variant qwen35_27b__size504 --expect-clean   # 1 本でも見つかれば異常終了
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np

EXP = "0004_20261205_extract_pooled_qwen25vl7b"


def table_sha256(payload: dict) -> str:
    """"sha256" を除いた中身の SHA-256（キーを並べ替えた JSON）。"""
    body = {k: v for k, v in payload.items() if k != "sha256"}
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()


def nonfinite_cols(path: Path, chunk: int) -> tuple[dict[str, list[int]], int]:
    """(層 → 有限でない値を含む次元の番号, 行数)。float16 のビット列で判定する（指数部が全 1 なら inf か nan）。"""
    a = np.load(path, mmap_mode="r")
    if a.dtype != np.float16:
        raise TypeError(f"{path}: float16 を想定しているが {a.dtype}")
    if a.ndim != 3:
        raise ValueError(f"{path}: (行, 層, 次元) を想定しているが {a.shape}")
    n, n_layer, n_dim = a.shape
    if n == 0:
        raise ValueError(f"{path}: 行が 0")
    bad = np.zeros((n_layer, n_dim), dtype=bool)
    for i in range(0, n, chunk):
        b = np.asarray(a[i:i + chunk]).view(np.uint16)
        bad |= ((b & 0x7FFF) >= 0x7C00).any(axis=0)
    return {str(L): np.where(bad[L])[0].tolist() for L in range(n_layer) if bad[L].any()}, n


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--variant", required=True)
    p.add_argument("--chunk", type=int, default=256, help="一度に読む行数")
    p.add_argument("--force", action="store_true", help="既にある表を上書きする")
    p.add_argument("--expect-clean", action="store_true",
                   help="有限でない次元が 1 本でもあれば、表を書いたうえで異常終了する（本流 4 モデル用）")
    a = p.parse_args()
    if a.chunk <= 0:
        raise ValueError(f"--chunk は 1 以上: {a.chunk}")

    root = Path(os.environ["PROJECT_ROOT"]) / "outputs" / EXP
    d = root / a.variant
    if not d.is_dir():
        raise FileNotFoundError(d)
    out_path = root / "nonfinite" / f"{a.variant}.json"
    if out_path.exists() and not a.force:
        raise FileExistsError(f"{out_path} が既にある。上書きするなら --force")

    files = sorted(f.name for f in d.glob("*.npy"))
    if not files:
        raise FileNotFoundError(f"{d} に .npy が無い")

    out: dict = {"variant": a.variant, "dtype": "float16", "files": {}}
    n_rows = None
    for f in files:
        cols, n = nonfinite_cols(d / f, a.chunk)
        if n_rows is None:
            n_rows = n
        elif n != n_rows:
            raise ValueError(f"{f}: 行数が揃っていない（{n} 対 {n_rows}）")
        out["files"][f] = cols
        print(f"{a.variant} {f}: 行 {n}、有限でない値を含む層 {len(cols)}、"
              f"落とす次元は最大 {max((len(v) for v in cols.values()), default=0)} 本", flush=True)
    out["n_rows"] = n_rows
    out["n_dropped_max"] = max((len(v) for c in out["files"].values() for v in c.values()), default=0)
    out["sha256"] = table_sha256(out)

    out_path.parent.mkdir(exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2))
    print(json.dumps({k: v for k, v in out.items() if k != "files"}, ensure_ascii=False), flush=True)
    if a.expect_clean and out["n_dropped_max"] > 0:
        raise SystemExit(f"{a.variant}: 有限でない次元が見つかった（最大 {out['n_dropped_max']} 本）。"
                         "この変種は清浄な前提なので止める。既存の結果の読み直しが要る")


if __name__ == "__main__":
    main()
