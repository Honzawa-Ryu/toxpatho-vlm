# レビュー依頼（段階 2: 実装）— 有限でない次元を落とす処理

対象: コミット abd8c64（ブランチ mllm）。方針（案 A）は第 1 回で両者から条件付き承認をいただきました。その条件を入れた実装です。
前提の経緯は `docs/reviews/2026-12-16_gemma3_float16_overflow_request.md`。

## いただいた条件と、入れたもの

| 条件 | 入れたもの |
|---|---|
| 400 行の間引きで決めず、全行・全配列・全層を検査する | `tools/scan_nonfinite.py` を新設。float16 のビット列で判定し（`(x & 0x7FFF) >= 0x7C00`）、行を分けて読む。 |
| 落とす列を事前に固定し、学習・予測・対照に同じ表を当てる | 走査の結果を `outputs/0004_.../nonfinite/<変種>.json` に書き、0005 はそれを読むだけ。表が無ければ assert で止まる。 |
| 学習時と予測時で次元が食い違わないようにする | 列を落とすのは `Xdev()` 1 か所。`X` を学習・予測・`control_shuffle` が共有するので食い違いません。 |
| 将来の holdout でも同じ列を使う | 表はファイルなので、holdout の評価でも同じ `<変種>.json` を読みます。 |
| 落とした数を記録する | `results.json` の `nonfinite_dropped`（表のパス、特徴 × 層ごとの本数、最大本数）。 |

## 差分（要点）

`tools/scan_nonfinite.py`（新規 64 行）:

```python
def nonfinite_cols(path: Path, chunk: int) -> tuple[dict[str, list[int]], int]:
    a = np.load(path, mmap_mode="r")
    assert a.dtype == np.float16, (path, a.dtype)
    n, n_layer, n_dim = a.shape
    bad = np.zeros((n_layer, n_dim), dtype=bool)
    for i in range(0, n, chunk):
        b = np.asarray(a[i:i + chunk]).view(np.uint16)
        bad |= ((b & 0x7FFF) >= 0x7C00).any(axis=0)
    return {str(L): np.where(bad[L])[0].tolist() for L in range(n_layer) if bad[L].any()}, n
```

`experiments/0005_.../experiment.py`:

```python
    nf_path = ex.parent / "nonfinite" / f"{ex.name}.json"
    assert nf_path.exists(), f"{nf_path} が無い。先に tools/scan_nonfinite.py を流す"
    nonfinite = json.loads(nf_path.read_text())["files"]
    dropped = {}

    def Xdev(F, fname, layer):
        cols = nonfinite.get(fname, {}).get(str(layer), [])
        x = F[R, layer]
        if cols:
            x = np.delete(x, cols, axis=1)
            dropped[f"{fname}__L{layer}"] = len(cols)
        X = to_device(x)
        assert bool(torch.isfinite(X).all()), (fname, layer, "落とした後にも有限でない値がある")
        return X
```

呼び出しは 2 か所（層ごとの内側 CV の `X = Xdev(F, fname, l)` と、対照の `X = Xdev(F, fname, l_star)`）。特徴の種類と配列の対応は
`fname_of = {"probe_a": f"last_{task}.npy", "probe_neutral": "last_neutral.npy", "probe_imgmean": "image_mean.npy", "probe_imgmax": "image_max.npy"}`。
記録は `all_results["nonfinite_dropped"] = {"source": ..., "per_feature_layer": dropped, "max_cols": ...}`。

手元の確認: `python3 -m py_compile` は両方通り、`nonfinite_cols` は inf・−inf・nan を入れた小さな配列で期待どおりの列を返し、65504（有限の上限）は拾わないことを確かめました。

## これから流すもの

1. 走査のジョブ（GPU 不要、small/large-creator）: 0005 で使う全変種（qwen25vl_7b・patho_r1_7b・qwen35_9b・qwen35_27b・qwen35_27b__fmt・gemma3_27b・gemma3_27b__nofmt・gemma4_26b_a4b・medgemma_27b・medgemma_27b__nofmt・medgemma2_26b_a4b・medgemma2_26b_a4b__mst1120）。NFS 越しに合計数百 GB 読むので、変種ごとに分けて投入します。
2. その後、失敗した 4 本（Gemma 3 27B・MedGemma 27B の書式あり・なし）の 0005 を回し直します。**走査で本流 4 モデル（Qwen2.5-VL-7B・Patho-R1-7B・Qwen3.5-9B・Qwen3.5-27B）に落とす列が 1 本でも見つかった場合は、そこで止めて報告します**（既存の結果の読み直しが要るため）。

## 補足（前回の指摘への回答）

Slurm が `COMPLETED` と出る件は、テンプレート（`scripts/slurm_entry.sh`）が `run_metadata.yaml` に `status: "FAILED"`・`fail_reason: "NONZERO_EXIT_1"` を正しく書いていることを確かめました（29926 で確認）。終了コードの扱いはテンプレート共通の設計なので変えず、**ジョブの成否は `sacct` ではなく `run_metadata.yaml` で見る**ことにします。今後の新規抽出を bfloat16（`uint16` のビット列）で保存する案は、0004 を流し直すときの課題として記録します。

判定（承認・条件付き承認・差し戻し）と、重要な順に最大 5 点の指摘（各 2 行まで）でお願いします。
