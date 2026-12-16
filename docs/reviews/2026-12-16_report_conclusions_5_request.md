# 再レビュー依頼（段階 3 と、0004 の結合の段階 2、第 5 回）

対象: `docs/report.md` と `experiments/0004_20261205_extract_pooled_qwen25vl7b/merge_parts.py`（コミット 3699268、ブランチ mllm）
前回: b9b1075。残っていた 3 点を直しました。それだけを示します。

1. **報告 6 節**: 「モデルの大きさは効いていません」→「**モデルの大きさだけでは成績を説明できません**」。
2. **報告 9 節**: 「Gemma 系 4 モデルの 0005 | Creator で実行中」を、ジョブごとの状態（29925 完了、29928 完了、29926・29927・29929・29930 失敗、29931 失敗）に差し替え、失敗の中身を本文に書きました。float16（上限 65504）保存で Gemma 3 系の深い層が inf になっている疑いと確認ジョブ 29938、結合の glob の取り違えと `merge_parts.py` の修正です。
3. **`merge_parts.py`**: つなぐ前に、各 part の `results.json` の行の範囲と、`index.parquet`・すべての `.npy` の行数が一致することを確かめる assert を足しました。

```python
    names = sorted(f.name for f in parts[0].glob("*.npy"))
    for d, r in zip(parts, R):
        want = r["rows"][1] - r["rows"][0]
        assert len(pd.read_parquet(d / "index.parquet")) == want, (d.name, "index.parquet", want)
        assert sorted(f.name for f in d.glob("*.npy")) == names, (d.name, "npy の顔ぶれが違う")
        for f in names:
            assert len(np.load(d / f, mmap_mode="r")) == want, (d.name, f, want)
```

判定（承認・条件付き承認・差し戻し）と、残る指摘があれば最大 5 点（各 2 行まで）でお願いします。
