# 投入前の確認: 0004（回答スコアとまとめた内部表現の抽出）の Gemma 対応と、書式の副の条件

計画: docs/preregistration.md 1 節（Gemma 系 2 組、2026-12-11 の「各モデルを既定の条件で比べる」と 0014 の結果。Neon 承認 docs/reviews/2026-12-11_native_conditions_neon-api.md）。

## 計画から変えた点
無し（事前登録の範囲）。全 9,710 パッチ、指示文 3 つ（核分裂像・単細胞壊死・中立）、層は全層、bf16。

## 投入（grace01、x-large-grace、110g、VENV_FLAVOR=tf5、USE_HUB_KERNELS=NO）
- 主: gemma4_26b_a4b（280、書式なし、MoE は 1 パッチずつ）、medgemma2_26b_a4b（280、副扱いの同条件比較用）、gemma3_27b・medgemma_27b（書式あり＝0014 の規則）。各約 3.8 時間。
- MedGemma 2 の 1120（0004・0005 の主）: --max-soft-tokens=1120 を --part=0/2・1/2 に分けて各約 9 時間、終わったら merge_parts.py でつなぐ。
- 副: gemma3_27b・medgemma_27b の --format=off（書式なし）、qwen35_27b の --format=on（書式あり、約 7 時間）。Qwen3.5-27B は今の結果が主のまま。

## 差分の要所（experiments/0004_20261205_extract_pooled_qwen25vl7b/experiment.py、コミット 5829bc1）
```python
suffix = {"default": config.get("format_suffix", ""), "on": FORMAT_SUFFIX, "off": ""}[args.format]
prompts = {p: (t if p == "neutral" else t + suffix) for p, t in config["prompts"].items()}
img_prompt = "neutral" if config.get("moe") else next(iter(prompts))   # 画像トークンの平均・最大を取る指示文
bs = 1 if config.get("moe") else config["batch_size"]
image_token_id = processor.tokenizer.image_token_id if gemma else model.config.image_token_id
for k_, v_ in config.get("image_processor", {}).items(): assert hasattr(...); setattr(processor.image_processor, k_, v_)
inp = processor(text=..., images=[[b] for b in batch] if gemma else batch, ...); assert inp["attention_mask"].all()
# --part k/n: rows_all = np.array_split(np.arange(N), n)[k]。出力は __part<k>of<n>。行番号は全体の番号で記録
```
変種名: 既定は <model>__size504。--format=off で __nofmt、on で __fmt（format_suffix を持たないモデルのとき）、--max-soft-tokens で __mst1120。Qwen2.5・Patho-R1・Qwen3.5 の既定の動き（指示文・バッチ・画像トークンの id・平均を取る指示文）は変わらない。
merge_parts.py: 全 part の completion を確かめ、行の範囲が連続していることと、行の欠け・重複が無いことを assert してから連結する（手元の偽データで、分けずに作った配列と完全に一致を確認）。

## 動作確認（判断に使わない、29719・29720、各 10 枚）
gemma3_27b: 書式あり、batch 8、画像トークン 256、平均は mitosis から、Yes/No の確率の合計の中央値 1.0・1.0。gemma4_26b_a4b: 書式なし、batch 1、平均は neutral から、中央値 0.9999・0.992。速度は 10 枚約 14 秒。

## 見てほしい点
隠れた代替処理、計画にない簡略化、事前登録との食い違い（書式の主副、MoE の扱い、1120 の位置づけ）、--part の分け方と連結の正しさ、既存モデルの既定の動きを変えていないか。

## 返答の形
判定（承認・条件付き承認・差し戻し）と、重要な順に最大 3 点の指摘を各 2 行まで。
