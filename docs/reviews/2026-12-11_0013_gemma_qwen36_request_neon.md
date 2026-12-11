# 投入前の確認: 0013 に 4 条件を足す（コミット cdfd638）

0013 は Bayer の専門家ラベル当て（patch-prototype-making 0045 と同じ 272 枚・同じ指示文・同じ選択肢）をローカルの MLLM で解く。既存 17 モデルは完了（Neon 承認 docs/reviews/2026-12-09_0013_neon_2.md）。今回の追加は、計画の承認 docs/reviews/2026-12-10_gemma_neon-api_2.md（事前登録 1 節の Gemma 系 2 組）に沿う。

## 計画から変えた点
無し。枚数 272・指示文・選択肢・bf16・貪欲法・max_new_tokens は既存と同じ。足すのは次の 4 条件だけ（どれも grace01、x-large-grace、110g、8 時間。grace02 は熱で除外中）。
- gemma3_27b（google/gemma-3-27b-it、rev 005ad34。MedGemma 27B の元のモデル。思考モード無し）
- qwen36_27b（Qwen/Qwen3.6-27B、rev 1cda14d、enable_thinking false）、qwen36_35b_a3b（Qwen/Qwen3.6-35B-A3B、rev 345d467、同）: 本流には入れず 0013 だけ
- medgemma2_26b_a4b__mst280: MedGemma 2 を、比べる元の Gemma 4 26B-A4B と同じ視覚トークンの上限 280 で回す（MedGemma 2 の処理器の既定は 1120。既定で回した結果は別キーで残る）

## 差分の要所（experiment.py）
```python
for k_, v_ in m.get("image_processor", {}).items():
    assert hasattr(processor.image_processor, k_), f"image_processor に {k_} が無い"
    setattr(processor.image_processor, k_, v_)
res["image_processor_overrides"] = m.get("image_processor", {})
img_tok = getattr(processor, "image_token_id", None)
...
"n_image_tokens": None if img_tok is None else int((inputs["input_ids"] == img_tok).sum()),
```
config.yml: `medgemma2_26b_a4b__mst280: {..., base: gemma4_26b_a4b, chat_kwargs: {enable_thinking: false}, image_processor: {max_soft_tokens: 280}}`。medgemma_27b に `base: gemma3_27b` を足した（対の対応づけだけ）。

## 動作確認（判断に使わない、ジョブ 29670、2 枚）
mst280 で n_input_tokens 787・n_image_tokens 253。既存の gemma4_26b_a4b と gemma4_31b は 272 枚とも n_input_tokens 787 で一致（MedGemma 2 の既定では 1615）。上限 280 のとき、この画像の実際の画像トークンは 253 と読む。

## 投入
`MODEL=<名前> sbatch -p x-large-grace -x grace02 --mem=110g --time=08:00:00 --job-name=0013_<名前> experiments/0013_.../run_slurm.sh`（既存の 17 と同じ。初めて読む重みは取得済み）。run_slurm.sh は HF_HUB_OFFLINE=1・VENV_FLAVOR=tf5・USE_HUB_KERNELS=NO。

## ファイル
/home/benze/workspace/toxpatho-vlm/experiments/0013_20261209_bayer_label_survey_local/{experiment.py,config.yml}

## 返答の形
判定（承認・条件付き承認・差し戻し）と、重要な順に最大 3 点の指摘を各 2 行まで。見る点: 計画にない簡略化、隠れた代替処理、比較の公平性、計画書・設定・コードの食い違い。
