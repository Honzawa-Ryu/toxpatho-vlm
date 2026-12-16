# レビュー依頼（0006 の Gemma 対応、段階 2 第 2 回）

- 日付: 2026-12-16
- 段階: 2（本番のジョブを投入する前）
- 第 1 回: `docs/reviews/2026-12-16_0006_gemma_impl_1_{neon,astra}.md`（Astra 差し戻し、Neon 条件付き承認）
- 対象コミット: このファイルを含むコミット（`git log -1`）。第 1 回は `7e9e933`

## 第 1 回の指摘と、それへの対応

### 1. 層の取り方が事前登録と不一致（Astra、差し戻し）

事前登録 46 行目は「0006 の層は 0・1/4・1/2・3/4・最後（四捨五入、端数 0.5 は浅い側）。Gemma 4
26B-A4B 系（30 層）は 0・7・15・22・30、Gemma 3 27B 系（62 層）は 0・15・31・46・62」と値そのものを
書いています。当初入れた `[0,15,31,47,62]`・`[0,8,15,22,30]` は読み落としでした。
事前登録の値に直しました（コミット `0e91872`）。

Neon は第 1 回で「層の取り方は妥当」としましたが、事前登録の原文に当たると Astra の指摘が正しいので、
事前登録を正本として直しています。

### 2. 案 A（0006 を待たずに MedGemma 27B だけ集計する）は採らない

両者とも案 A を推しましたが、本人の判断で**案 C（4 モデルとも 0006 を回してから集計する）**にしました。
理由:

- 事前登録 48・68 行目が「RQ2 から外したモデルでも画像トークンのヘッドの AUROC は報告する」と
  決めているので、4 モデルぶんの 0006（230〜400 GPU 時間）はどのみち要ります。案 A が買えるのは
  「判定が数日早く出ること」だけです。
- 一方で案 A は、Astra・Neon の両方が指摘したとおり 0009 の `paired_boot` の乱数の作りを変えることに
  なります。`rng` は 1 本で、`for (task, neg)` が外側・`for a, b in pairs` が内側なので、0006 由来の組を
  飛ばすと後続の (所見, 負例) の再標本がずれます。直すと承認済みの報告 3.2 節の区間が小数第 3 位で動き
  （Qwen2.5-VL-7B の核分裂像 N3 は下端 0.0504）、判定が変わりうるので段階 3 を取り直すことになります。

したがって `paired_boot` には手を入れていません。既存 4 モデルの数値は変わりません（下の 5 を参照）。

### 3. 残る 3 モデルの 0006 を選択的に足さない（Neon・Astra）

4 モデルとも回すので、選択的追加は起きません。投入の順は MedGemma 27B → Gemma 3 27B →
Gemma 4 26B-A4B → MedGemma 2（280）です。これは RQ2 の対象（MedGemma 27B だけ）を先に出すためで、
結果を見てから残りを止めることはしません。

### 4. 変種と fold の対応が未実装（Neon・Astra）

`config.yml` に `variants` を足しました。

```yaml
variants:
  gemma3_27b:                {pooled: gemma3_27b__size504__folds01234,                tok: gemma3_27b}
  gemma3_27b_nofmt:          {pooled: gemma3_27b__size504__nofmt__folds01234,          tok: gemma3_27b}
  medgemma_27b:              {pooled: medgemma_27b__size504__folds01234,               tok: medgemma_27b}
  medgemma_27b_nofmt:        {pooled: medgemma_27b__size504__nofmt__folds01234,        tok: medgemma_27b}
  gemma4_26b_a4b:            {pooled: gemma4_26b_a4b__size504__folds01234,             tok: gemma4_26b_a4b}
  medgemma2_26b_a4b:         {pooled: medgemma2_26b_a4b__size504__folds01234,          tok: medgemma2_26b_a4b}
  medgemma2_26b_a4b_mst1120: {pooled: medgemma2_26b_a4b__size504__mst1120__folds01234, tok: null}
```

- `pooled` が 0005 の出力名、`tok` が 0006 の変種名の接頭辞です。書式あり（`gemma3_27b`）と
  書式なし（`gemma3_27b_nofmt`）は 0005 が別で 0006 が同じ、という対応になります。0006 は中立の
  指示文しか使わないので同じ出力でよい、というのが事前登録 2 節の判断です。
- 0004 の出力名は `pooled` の末尾 `__folds01234` を取った名前なので、そこから導いています。
- `variants` に無い名前は今までどおり `<名前>__size504__folds01234`・`tok=<名前>` と解釈するので、
  既存 4 モデル（default・patho_r1_7b・qwen35_9b・qwen35_27b）の経路は変わりません。
- `tok: null` は MedGemma 2 の 1120 だけです。1120 は 1 層の特徴が約 60 GB で 0006 に載せられず
  （事前登録 1 節）、280 の 0006 と混ぜると解像度の違う条件の比較になるためです。この変種では
  0006 由来の方式と組を出しません。残る組のブートストラップは 280 の変種と別の乱数の列になりますが、
  比べているデータ自体が違うので再標本を共有する意味はありません（280 の変種の数値は変わりません）。
- fold の分け方も設定に書きました。Gemma 系は `model_fold_groups: ["01234"]`（1 ジョブ = 1 層 × 5 fold）。
  1 ジョブ 1 fold にすると同じ層の抽出を 5 回やり直すためです。

### 5. 化合物の fold が欠損したとき黙って受け入れる経路がある（Astra）

学習前（集計前）に、所見ごとに次を検査するようにしました。落ちたら `AssertionError` で止まります。

```python
    for task, P in M.groupby("task"):
        assert set(P["fold"].unique()) == set(folds), (task, sorted(P["fold"].unique()))
        for key in ("compound", "slide_id"):
            n = P.groupby(key)["fold"].nunique()
            assert (n == 1).all(), (task, key, n[n > 1].to_dict())
        log.info(f"{task}: fold ごとの化合物 ..., WSI ...")
```

### 回帰の確認（実機）

既存の `default`（Qwen2.5-VL-7B）を同じ入力で回し直し、以前の出力（`default_prevariants` に退避）と
比べました（ジョブ 30030、creator、27 秒、State=COMPLETED）。

```
same bootstrap.csv / rq1.csv / summary.csv / layer_choice.csv / per_wsi.csv / results.json
same layer_curve.csv / predictions.parquet
```

全ファイルがバイト一致です。differ は `experiment.log` だけで、増えたのは上の検査の 2 行です。

```
mitosis: fold ごとの化合物 {0: 4, 1: 6, 2: 6, 3: 7, 4: 9}, WSI {0: 16, 1: 22, 2: 35, 3: 31, 4: 30}
single_cell_necrosis: fold ごとの化合物 {0: 8, 1: 8, 2: 5, 3: 5, 4: 6}, WSI {0: 28, 1: 28, 2: 20, 3: 22, 4: 36}
```

## 0006 本体（第 1 回から変えていない）

`experiments/0006_20261205_token_head_qwen25vl7b/experiment.py` の Gemma 対応は第 1 回の版のままです
（両者とも「データ漏洩・隠れた代替処理・計画外の簡略化は無い」と判定）。動作確認はジョブ 30015
（grace01、COMPLETED、19:59）で、Gemma 3 27B（62 層）と Gemma 4 26B-A4B（30 層）の両方で
8 枚 × 256 トークン、D=5376 / 2816 の npz が出ることを確かめています。

## 投入計画（これを見てください）

| 項目 | 内容 |
|---|---|
| ジョブの単位 | 1 モデル × 1 層 × 5 fold（`--layer L --folds 0,1,2,3,4 --model <名前>`） |
| 本数 | 4 モデル × 5 層 = **20 本** |
| 層 | Gemma 3 系 0・15・31・46・62、Gemma 4 系 0・7・15・22・30（事前登録 46 行目） |
| 置き場 | Andre（`x-large-andre01`、`--gres=gpu:2 --device-map auto`）を主にし、grace01（`x-large-grace`、`--gres=gpu:1 --mem=110g`）も並行して使う |
| 順 | MedGemma 27B → Gemma 3 27B → Gemma 4 26B-A4B → MedGemma 2（280） |
| 見積もり | 1 本あたり Gemma 3 系 約 15 時間、Gemma 4 系 約 10 時間。**ジョブ時間の合計 約 250 時間**で、Andre は 1 本が GPU 2 枚なので**そのぶんは GPU 時間が倍**（全部 Andre なら **500 GPU 時間**、最初の 1 本 15 時間だけ grace01 なら 485 GPU 時間、全部 grace01 なら 250 GPU 時間）。実時間で 4〜6 日 |
| 事前にやること | Gemma 系 4 モデルの重み（約 220 GB）を Andre の HF キャッシュへ複写（Andre の空きは 4.1 TB）。Andre の計算ノードから filesrv02 は見えないので `INPUT_DIR` で入力を差し替える（Qwen3.5-27B で使った仕組みをそのまま使う） |

- 置き場の制約: Gemma 3 27B・MedGemma 27B は bf16 で約 54 GB、Gemma 4 26B-A4B・MedGemma 2 は
  約 52 GB で、A6000 1 枚（48 GB）に載りません。Creator は 1 ノード 1 GPU なので使えず、
  Grace（統合メモリ、動作確認で 59.0 GB）か Andre（A6000 2 枚）になります。grace02 は
  2026-12-10 に熱で停止した実績があるので外します。
- 学習の段では、モデルを消したあと `T`（Gemma 3 系 26.7 GB、Gemma 4 系 14.0 GB）を 1 枚に載せるので
  A6000 1 枚に収まります。
- Preemption: `x-large-andre01` と `x-large-grace` は通常枠で `PreemptMode=OFF` です。
  ただし 1 人あたりの通常枠を超えると `-extra` に回され中断されうるので、投入後に
  `squeue` で実際のパーティションを確かめ、`-extra` に入ったぶんは本数を減らして出し直します。
  テンプレートは完了済みの run をスキップするので（実機で確認）、ジョブ単位の再投入は安全です。

## 見てほしい点

- 事前登録・設定・コードの三つが食い違っていないか（とくに層と fold の分け方、変種の対応）。
- 案 C に切り替えた判断（0009 の乱数に手を入れず、承認済みの数値を動かさない）が妥当か。
- `tok: null` の変種（MedGemma 2 の 1120）の扱いが、事前登録 1 節の「1120 は別に報告する」と合っているか。
- 投入計画の資源・本数・置き場・順に無理が無いか。計画にない簡略化が混じっていないか。

判定（承認・条件付き承認・差し戻し）と、重要な順に最大 5 点の指摘（各 2 行まで）でお願いします。
