# 再レビュー依頼（段階 2: 実装、第 3 回）

対象: `tools/scan_nonfinite.py`（コミット 39c6dfd）。前回は 951701e。残っていた 1 点だけ直しました。

- **`--expect-clean` を足しました**。付けると、有限でない次元が 1 本でもあった時点で、表を書いたうえで `SystemExit` で異常終了します。本流 4 モデル（Qwen2.5-VL-7B・Patho-R1-7B・Qwen3.5-9B・Qwen3.5-27B と Qwen3.5-27B の書式あり）の走査にこれを付けて投入するので、運用の注意ではなくコードで止まります。

```python
    p.add_argument("--expect-clean", action="store_true",
                   help="有限でない次元が 1 本でもあれば、表を書いたうえで異常終了する（本流 4 モデル用）")
...
    if a.expect_clean and out["n_dropped_max"] > 0:
        raise SystemExit(f"{a.variant}: 有限でない次元が見つかった（最大 {out['n_dropped_max']} 本）。"
                         "この変種は清浄な前提なので止める。既存の結果の読み直しが要る")
```

手元の確認（合成データ）: 清浄な変種は終了コード 0、inf を 1 つ入れた変種は終了コード 1 で、どちらも表は書き出されます。

判定（承認・条件付き承認・差し戻し）でお願いします。残る指摘があれば最大 3 点（各 2 行まで）。
