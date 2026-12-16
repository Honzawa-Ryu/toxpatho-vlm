# レビュー依頼（0006 の Gemma 対応、段階 2 第 3 回）

- 日付: 2026-12-16
- 段階: 2（本番のジョブを投入する前）
- 第 2 回: Neon **承認**、Astra **条件付き承認**（`docs/reviews/2026-12-16_0006_gemma_impl_2_{neon,astra}.md`、コミット `2ac3eb0`）
- 第 2 回からの差分だけを見てください。

## 直した点

### 1. 0006 側にも分割の検査を足した（Astra の条件 1）

第 2 回の検査は 0009（集計側）だけでした。0006 の `experiment.py` で `fold` を作る直後に足しました。

```python
        fm = pd.read_csv(config["folds"][...]).set_index("compound")["fold"]
        # 分割の検査（2026-12-16、Astra のレビュー）。黙って欠損を受け入れないよう、学習の前に止める。
        assert fm.index.is_unique, f"{task}: 化合物が fold の表に重複している"
        assert set(fm.unique()) <= set(range(config["n_folds"])), f"{task}: fold が範囲外 {sorted(fm.unique())}"
        miss = sorted(set(K["compound"]) - set(fm.index))
        assert not miss, f"{task}: fold の表に無い化合物 {miss}"
        fold = K["compound"].map(fm).to_numpy()
        assert pd.notna(fold).all(), f"{task}: fold が欠損した行がある"
        sid_fold = pd.DataFrame({"slide_id": sid_all, "fold": fold}).groupby("slide_id")["fold"].nunique()
        assert (sid_fold == 1).all(), f"{task}: WSI が複数の fold にまたがる {sid_fold[sid_fold > 1].to_dict()}"
        log.info(f"{task}: fold ごとの化合物 {pd.Series(fold).groupby(fold).size().to_dict()}")
```

### 2. Andre と grace01 の特徴量一致の確認を計画に入れた（Astra の条件 2、Neon の指摘 1）

事前登録 49 行目の「Andre と Grace で回したものは、0006 の 27B と同じく、少数のパッチで特徴量の
一致を確かめる」を、投入計画の先頭に置きました。手順は 0006 の 27B と同じ
`experiments/0006_.../check_device_parity.py` を使います。

- **全 20 本の前に**、MedGemma 27B（dense）と Gemma 4 26B-A4B（MoE）の 2 モデルについて、
  grace01 と Andre（`--device-map auto`）で同じ少数パッチの特徴量を取り、一致を確かめます。
  MoE は深い層で系列の形に依存する（事前登録 1 節、0014 の診断）ので、層 0・15・22・30 を見ます。
- 一致しなければ、そのモデルは**片方のノードだけ**で 5 層とも回します（混在させません）。
- 結果は `docs/STATUS.md` と `logs/parity/` に残します。

### 3. 資源の見積もりを直し、ピーク使用量を記録するようにした（Astra の指摘 3）

- 見積もりの表記を直しました。**ジョブ時間の合計 約 250 時間**で、Andre は 1 本が GPU 2 枚なので
  そのぶんは GPU 時間が倍（全部 Andre なら 約 480 GPU 時間、全部 grace01 なら 約 250 GPU 時間）です。
- 学習時のピークメモリを実測するため、0006 の最後に次を足しました。

```python
    log.info("GPU のピーク使用量 " + ", ".join(f"cuda:{i} {torch.cuda.max_memory_allocated(i) / 1024 ** 3:.1f} GB"
                                              for i in range(torch.cuda.device_count())))
```

- 既にある材料: Qwen3.5-27B の 0006 は `T` が `(9710, 256, 5120)` fp16 = **25.4 GB** で、Andre の
  A6000（48 GB）1 枚に `T` と学習部分集合の複製（`lib/token_head.py:36` の `Ttr`）を載せて
  完走しています（ジョブ 29681・29683、各 約 6 時間）。Gemma 3 系は `(9710, 256, 5376)` = **26.7 GB** で
  5% 増、Gemma 4 系は `(9710, 256, 2816)` = **14.0 GB** です。
- そのうえで、**最初の 1 本（MedGemma 27B、層 31、5 fold）を grace01 で回し、ログのピーク使用量が
  A6000 の 48 GB に収まることを確かめてから**、Andre に残りを流します。収まらなければ Gemma 3 系は
  grace01 専用にします。

## 見てほしい点

上の 3 点が条件を満たしているか。ほかに本番投入を止める点があるか。
判定（承認・条件付き承認・差し戻し）と、重要な順に最大 5 点の指摘（各 2 行まで）でお願いします。
