# 再レビュー依頼（0004 の結合スクリプト、第 7 回）

対象: `experiments/0004_20261205_extract_pooled_qwen25vl7b/merge_parts.py`（コミット 4b37c5f）
前回: 14bd1c7。指摘 2 点を直しました。

1. **`.npy` の dtype・形の検証を書き出し前に移した**: part ごとの行数の確認と同じ場所（`get_run_dir()` の前）で、`parts[0]` と dtype・shape[1:] が一致することを確かめます。連結のループからは外しました。
2. **指示文が丸ごと落ちる場合の検出**: `config.yml` の `prompts` から `neutral` を除いた集合と `set(A["prompt"])` の一致を確かめます。合わせて `len(A) == total * len(want_prompts)` と、`.npy` の顔ぶれ（`last_<指示文>.npy` ×3・`image_mean.npy`・`image_max.npy`）の一致も確かめます。

```python
        for f in names:
            a = np.load(d / f, mmap_mode="r")
            assert len(a) == want, (d.name, f, want)
            a0 = np.load(parts[0] / f, mmap_mode="r")
            assert a.dtype == a0.dtype and a.shape[1:] == a0.shape[1:], (d.name, f, a.dtype, a.shape)
...
    want_prompts = set(yaml.safe_load(open(Path(__file__).parent / "config.yml"))["prompts"]) - {"neutral"}
    assert set(A["prompt"]) == want_prompts, (sorted(set(A["prompt"])), sorted(want_prompts))
    assert A.groupby("prompt")["row"].apply(lambda x: (np.sort(x.values) == np.arange(total)).all()).all(), "行が欠けているか重複している"
    assert len(A) == total * len(want_prompts), (len(A), total, len(want_prompts))
    assert names == sorted([f"last_{p}.npy" for p in want_prompts | {"neutral"}] + ["image_mean.npy", "image_max.npy"]), names
```

この版で 3 分割をつなぐジョブを投入してよいか、判定でお願いします。残る指摘があれば最大 3 点（各 2 行まで）。
