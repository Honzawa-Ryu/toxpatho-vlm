あなたは機械学習の実験コードのレビュー役です。本番ジョブ投入前のゲートとして、以下の変更を判定してください。日本語で答えてください。
返答の形: 判定（承認・条件付き承認・差し戻し）と、重要な順に最大 5 点の指摘、各 2 行まで。

## 実験の概要（0013、リポジトリ toxpatho-vlm、ブランチ mllm）
- 目的: 専門家ラベル付きのラット肝の病理画像 272 枚を、ローカルの MLLM 17 個に同じ指示文・同じ 11 選択肢で答えさせ、別リポジトリ（patch-prototype-making 0045）で取った閉じたモデル（Gemini・Claude・GPT）と macro recall（10 ラベル、失敗は不正解）で並べる探索的比較。学習はしない（推論のみ）。判定規則は置かない。
- 生成は全モデル共通で貪欲法（do_sample なし）、bf16、max_new_tokens 2048。指示文のハッシュを assert で確認、272 枚を assert で確認、例外は握りつぶさない。
- 計画とコードは Neon（Agy 経由、gemini-4-neon-medium）が承認済み（docs/reviews/2026-12-09_0013_neon_2.md、対象 60ee03c..2949ab5）。

## 今回の経緯
- 17 モデルのうち 16 モデルは全 272 枚で完了した（Creator の A6000 48GB で 7〜9B の 6 モデル、Grace の GB10・ジョブのメモリ 110 GB で残り）。
- InternVL3.5-38B（bf16 で約 77 GB）だけ、Grace で重みの読み込み中にメモリ不足（OOM、exit 137）で 2 回落ちた（ジョブ 29453・29509）。
- そこで InternVL3.5-38B だけを Andre（RTX A6000 48GB × 4、x86_64）の GPU 2 枚に device_map: auto で分けて載せて回す。

## 計画から変えた点
- サンプル数・データ・指示文・選択肢・生成設定・指標・判定: 無し。
- 変わるのは InternVL3.5-38B の実行場所（GB10 → A6000 × 2）と、モデルを 2 枚の GPU に分けること。ほかの 16 モデルの結果・設定は変えない（再実行もしない）。

## 差分（コミット 3a52bfb..ff53c4a、experiments/0013_20261209_bayer_label_survey_local/ の 3 ファイル、全行）
config.yml:
```
-  internvl35_38b: {model_id: OpenGVLab/InternVL3_5-38B-HF, revision: 7c830fc25e874f9a861087e3c70587f2b9b555f3, group: general, node: grace}
+  # InternVL3.5-38B は Grace（110 GB）で重みの読み込み中にメモリ不足で 2 回落ちた（29453・29509）。Andre の A6000 2 枚に分けて載せる（device_map: auto、2026-12-10）。
+  internvl35_38b: {model_id: OpenGVLab/InternVL3_5-38B-HF, revision: 7c830fc25e874f9a861087e3c70587f2b9b555f3, group: general, node: andre, device_map: auto}
```
experiment.py（m は config のモデルの辞書。ほかのモデルは device_map を持たないので今までどおり "cuda"）:
```
-    model = getattr(transformers, arch).from_pretrained(model_dir, dtype=torch.bfloat16, device_map="cuda").eval()
+    model = getattr(transformers, arch).from_pretrained(model_dir, dtype=torch.bfloat16, device_map=m.get("device_map", "cuda")).eval()
-            inputs = encode(processor, image, prompt, ck).to("cuda")
+            inputs = encode(processor, image, prompt, ck).to(model.device)
-                "max_memory_gb": torch.cuda.max_memory_allocated() / 1e9})
+                "max_memory_gb": sum(torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count())) / 1e9})
```
run_slurm.sh（既定は今までの filesrv02 のパス。投入時の環境変数で上書きできるようにしただけ）:
```
-export PROJECT_ROOT="/workspace/filesrv02/honzawa/01-toxpatho/toxpatho-vlm"
+export PROJECT_ROOT="${PROJECT_ROOT:-/workspace/filesrv02/honzawa/01-toxpatho/toxpatho-vlm}"   # Andre では投入時に上書きする
-export APPTAINER_BIND="/workspace/filesrv02/honzawa"
+export APPTAINER_BIND="${APPTAINER_BIND:-/workspace/filesrv02/honzawa}"
-export HF_HUB_CACHE="/workspace/filesrv02/honzawa/data/models/hf_hub"
+export HF_HUB_CACHE="${HF_HUB_CACHE:-/workspace/filesrv02/honzawa/data/models/hf_hub}"
```
投入側の環境（parent の .workspace_rc と ~/.bashrc）は PROJECT_ROOT・APPTAINER_BIND・HF_HUB_CACHE を export していないことを確認済み（既定が意図せず変わらない）。

## 投入予定のコマンド（Andre 側の作業ルートで）
```
PROJECT_ROOT=/workspace/andre01/honzawa/01-toxpatho/toxpatho-vlm APPTAINER_BIND=/workspace/andre01/honzawa \
HF_HUB_CACHE=/workspace/andre01/honzawa/data/models/hf_hub HF_HUB_OFFLINE=0 MODEL=internvl35_38b \
sbatch -p large-andre01 --gres=gpu:2 --mem=120g --output=<Andre 側の logs>/%j.out run_slurm.sh
```
- Andre の計算ノードからは filesrv02 が見えないので、同じコミットのコードと同じ 272 枚の画像（data/bayer_label_survey、件数 272 を確認）を Andre 側に写した。重みは同じ revision を Andre 側の HF キャッシュに取得する。
- Andre 側の venv（transformers 5.27.0 の env/tf5）は、同じ uv.lock から x86_64 用に作った（ジョブ 29548）。Creator（x86_64、A6000）の 6 モデルと同じ環境の組み合わせ。

## 見てほしい点
- 計画にない簡略化、隠れた代替処理、データの漏れ（推論のみ）、結果を見た後の判定の変更、ハードコードや外した確認、計画・設定・コードの食い違い。
- GPU の種類（GB10 と A6000）とモデルの 2 枚への分割で、ほかのモデルと比べたときの公平さに問題が出ないか。
- 既定の動作（ほかの 16 モデル）が変わらないか。
