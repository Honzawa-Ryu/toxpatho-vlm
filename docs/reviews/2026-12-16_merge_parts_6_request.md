# 再レビュー依頼（0004 の結合スクリプト、第 6 回）

対象: `experiments/0004_20261205_extract_pooled_qwen25vl7b/merge_parts.py`（コミット 14bd1c7）
前回: 3699268。報告（`docs/report.md`）は変えていません。スクリプトだけ、指摘どおり直しました。

- **末尾欠損の検出**: 行番号の照合を `np.arange(len(x))` から `np.arange(total)` に変えました（`total = R[-1]["rows"][1]`）。合わせて `len(A) == total * A.prompt.nunique()` と `len(index) == total` も確かめます。
- **検証の位置**: `R` の設定一致（`n_image_tokens`・`revision` など）と上の行数の確認を、ファイルを書き出す**前**に移しました。途中で失敗しても壊れた出力を残しません。
- **dtype と形**: `.npy` をつなぐ前に `a.dtype == arrs[0].dtype and a.shape[1:] == arrs[0].shape[1:]` と、行数の合計が `total` に等しいことを確かめます。

```python
    total = R[-1]["rows"][1]
    for k in ("n_image_tokens", "format_suffix", "image_processor", "batch_size", "image_mean_from", "revision"):
        assert all(r.get(k) == R[0].get(k) for r in R), k
    I = pd.concat([pd.read_parquet(d / "index.parquet") for d in parts], ignore_index=True)
    A = pd.concat([pd.read_parquet(d / "answer_scores.parquet") for d in parts], ignore_index=True)
    assert len(I) == total, (len(I), total)
    assert A.groupby("prompt")["row"].apply(lambda x: (np.sort(x.values) == np.arange(total)).all()).all(), "行が欠けているか重複している"
    assert len(A) == total * A.prompt.nunique(), (len(A), total, A.prompt.nunique())
    ...
    for f in names:
        arrs = [np.load(d / f, mmap_mode="r") for d in parts]
        assert all(a.dtype == arrs[0].dtype and a.shape[1:] == arrs[0].shape[1:] for a in arrs), f
        assert sum(len(a) for a in arrs) == total, (f, total)
```

この版で `medgemma2_26b_a4b__size504__mst1120` の 3 分割をつなぐジョブを投入してよいか、判定（承認・条件付き承認・差し戻し）でお願いします。残る指摘があれば最大 5 点（各 2 行まで）。
