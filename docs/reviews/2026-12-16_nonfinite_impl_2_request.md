# 再レビュー依頼（段階 2: 実装、第 2 回）— 有限でない次元を落とす処理

対象: `tools/scan_nonfinite.py` と `experiments/0005_.../experiment.py`（コミット d063e6e）
前回: a7427b8。指摘を全部入れました。

1. **表の完全性を検証する**: 0005 は走査の表について、(1) sha256 が中身と合う、(2) `variant` が読み込む変種と同じ、(3) `n_rows` が `index` の行数と同じ、(4) 走査した配列の顔ぶれが今の出力ディレクトリの `.npy` と一致、の 4 つを確かめます。列の引き方も `nonfinite.get(fname, {})` から `nonfinite[fname]` に変え、表に無い配列は KeyError で止まるようにしました。
2. **固定した列の再現性**: 表に `sha256`（"sha256" を除いた中身を並べ替えた JSON のハッシュ）を持たせ、`results.json` の `nonfinite_dropped` に **パス・sha256・実際に落とした列の番号**（本数ではなく番号そのもの）を記録します。走査の道具は既存の表を上書きせず、`--force` が要ります。
3. **走査漏れで正常終了しない**: `--chunk <= 0`、`.npy` が 0 件、行が 0 件、dtype が float16 でない、次元が 3 でない、配列ごとに行数が違う、のいずれも例外で止まります。
4. **`assert` をやめる**: dtype・形・落とした後の有限性は `TypeError`・`ValueError` で止めます（`python -O` でも効きます）。

```python
# tools/scan_nonfinite.py
def table_sha256(payload: dict) -> str:
    body = {k: v for k, v in payload.items() if k != "sha256"}
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()

# experiments/0005_.../experiment.py
    nf = json.loads(nf_path.read_text())
    if nf["sha256"] != table_sha256(nf):
        raise ValueError(f"{nf_path}: sha256 が中身と合わない")
    if nf["variant"] != ex.name:  ...
    if nf["n_rows"] != len(index):  ...
    if set(nf["files"]) != {f.name for f in ex.glob("*.npy")}:  ...
    def Xdev(F, fname, layer):
        cols = nonfinite[fname].get(str(layer), [])
        x = F[R, layer]
        if cols:
            x = np.delete(x, cols, axis=1)
            dropped[f"{fname}__L{layer}"] = cols
        X = to_device(x)
        if not bool(torch.isfinite(X).all()):
            raise ValueError(f"{fname} 層 {layer}: 列を落とした後にも有限でない値がある")
        return X
```

手元の確認（合成データ、`~/workspace/.venv-analysis`）: inf・nan を入れた小さな配列で期待どおりの列と行数を返し、sha256 が往復し、改竄すると合わなくなること、既存の表があると `--force` 無しでは止まること、`--chunk 0` で止まること、を確かめました。`py_compile` も両方通ります。

**本流 4 モデルに落とす列が 1 本でも見つかったら、そこで止めて報告する**方針は前回のままです。判定（承認・条件付き承認・差し戻し）と、残る指摘があれば最大 3 点（各 2 行まで）でお願いします。
