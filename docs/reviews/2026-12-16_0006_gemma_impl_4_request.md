# レビュー依頼（0006 の Gemma 対応、段階 2 第 4 回）

- 日付: 2026-12-16
- 段階: 2（本番のジョブを投入する前）
- 第 3 回: Neon **承認**、Astra **条件付き承認**（`docs/reviews/2026-12-16_0006_gemma_impl_3_{neon,astra}.md`、コミット `5631d15`）
- 第 3 回からの差分だけを見てください。

## 直した点（4 点、どれも第 3 回の指摘そのまま）

### 1. 学習時のピークが測れていなかった（Astra 1）

`empty_cache()` の直後は抽出時のピーク（grace01 で約 59 GB）が残っているので、
そこで一度ピークを記録してからリセットし、`T` を載せてからの分を別に測るようにしました。

```python
    torch.cuda.empty_cache()
    log.info("抽出のピーク使用量 " + ", ".join(f"cuda:{i} {torch.cuda.max_memory_allocated(i) / 1024 ** 3:.1f} GB"
                                             for i in range(torch.cuda.device_count())))
    for i in range(torch.cuda.device_count()):   # ここから先（T と学習）のピークを別に測る（2026-12-16、Astra のレビュー）
        torch.cuda.reset_peak_memory_stats(i)
    T = T.to("cuda")
```

最後のログも「学習のピーク使用量（T を載せてから）」に直しました。

### 2. 特徴量の照合対象が足りなかった（Astra 2）

両ノードを使う可能性があるのは 4 モデルとも同じなので、**照合も 4 モデルすべてに広げました**
（第 3 回は MedGemma 27B と Gemma 4 26B-A4B の 2 つだけでした）。層は Gemma 3 系が
0・15・31・46・62、Gemma 4 系が 0・7・15・22・30（本番と同じ層）です。
一致しなかったモデルは、そのモデルだけ片方のノードに固定して 5 層とも回します。

### 3. GPU 時間の算術が合っていなかった（Astra 3）

「全部 Andre なら 約 480 GPU 時間」は誤りでした。ジョブ時間 250 時間
（Gemma 3 系 10 本 × 15 時間 ＋ Gemma 4 系 10 本 × 10 時間）なので、
**全部 Andre なら 500 GPU 時間**、最初の 1 本（15 時間）だけ grace01 なら 485 GPU 時間、
全部 grace01 なら 250 GPU 時間です。計画の表を直しました。

### 4. ログの表記が中身と合っていなかった（Neon 4）

`fold` は行（パッチ）単位の配列なので、「fold ごとの化合物」と書いて出していたのは
パッチ数でした。両方を出すようにしました。

```python
        f_ = pd.DataFrame({"fold": fold, "compound": comp_all})
        log.info(f"{task}: fold ごとのパッチ数 {f_.groupby('fold').size().to_dict()}, "
                 f"化合物 {f_.groupby('fold')['compound'].nunique().to_dict()}")
```

## 見てほしい点

上の 4 点が指摘を満たしているか。ほかに本番投入を止める点があるか。
判定（承認・条件付き承認・差し戻し）と、重要な順に最大 5 点の指摘（各 2 行まで）でお願いします。
