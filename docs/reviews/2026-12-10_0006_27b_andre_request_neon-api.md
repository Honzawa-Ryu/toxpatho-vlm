あなたは機械学習の実験コードのレビュー役です。本番ジョブ投入前のゲートとして、以下の変更を判定してください。日本語で答えてください。
返答の形: 判定（承認・条件付き承認・差し戻し）と、重要な順に最大 5 点の指摘、各 2 行まで。

## 実験の概要（0006、リポジトリ toxpatho-vlm、ブランチ mllm）
- ラット肝の病理パッチ 9,710 枚を MLLM（Qwen3.5-27B）に通し、指定した 1 層の画像トークン（1 枚 256 トークン × 5120 次元、L2 正規化して fp16）を取り出し、トークンごとの線形スコアをまとめるヘッドを学習して、所見（核分裂像・単細胞壊死）を当てる。外側は化合物単位の 5 fold、内側の CV で学習率・温度・ステップを選ぶ。評価は同じ WSI の中の AUROC。
- この計画・手順は Neon が承認済み（Qwen3.5 の追加、docs/reviews/2026-12-09_qwen35_neon_2.md）。Qwen2.5-VL-7B・Patho-R1-7B・Qwen3.5-9B では全層・全 fold が完了している。
- 27B は 1 本 8 時間前後かかり、Grace（GB10、統合メモリ）2 台のうち grace02 が熱で停止したため（2026-12-10）、grace01 だけで 1 本ずつ流している。残り 14 本（層 0・16・32・48・64 × fold を「0,1」「2,3」「4」に分けたもの。1 本は grace01 で実行中）。本人の許可で、Andre（RTX A6000 48GB × 4、x86_64）にも振り分ける。

## 計画から変えた点
- サンプル数・fold・層・探索範囲・シード・指標・判定: 無し。
- 変わるのは一部のジョブの実行場所（GB10 → A6000 × 2）と、27B（bf16 で約 54 GB、A6000 1 枚に載らない）を GPU 2 枚に分けて載せること。Grace で走るジョブは今までどおり（既定の動作は変えない）。

## 差分（コミット 0b36666、experiments/0006_20261205_token_head_qwen25vl7b/ の 2 ファイル、全行）
```
+    ap.add_argument("--device-map", default="cuda", help="cuda（既定、GPU 1 枚）か auto（27B を Andre の A6000 2 枚に分ける。2026-12-10）")
+    if os.environ.get("INPUT_DIR"):  # Andre: 計算ノードから filesrv02 が見えないので、同じ入力を写した置き場から読む（ファイル名は同じ。2026-12-10）
+        d = Path(os.environ["INPUT_DIR"])
+        config["patches"], config["patch_table"] = str(d / Path(config["patches"]).name), str(d / Path(config["patch_table"]).name)
+        config["folds"] = {k: str(d / Path(v).name) for k, v in config["folds"].items()}
-    model = AutoModelForImageTextToText.from_pretrained(
-        model_dir, dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda").eval()
+    if args.device_map == "cuda":
+        model = AutoModelForImageTextToText.from_pretrained(
+            model_dir, dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda").eval()
+    else:
+        model = AutoModelForImageTextToText.from_pretrained(
+            model_dir, dtype=torch.bfloat16, attn_implementation="sdpa", device_map=args.device_map).eval()
+        assert all(str(v) not in ("cpu", "disk") for v in model.hf_device_map.values()), model.hf_device_map  # CPU に逃がさない
+        log.info(f"device_map {sorted(set(map(str, model.hf_device_map.values())))}")
-        inp = processor(text=[text] * len(idx), images=batch, return_tensors="pt").to("cuda")
+        inp = processor(text=[text] * len(idx), images=batch, return_tensors="pt").to(model.device)
-        h = F.normalize(out.hidden_states[args.layer][:, pos].float(), dim=-1).half()
+        hs = out.hidden_states[args.layer]  # GPU 2 枚に分けたときは層によって置き場が違う
+        h = F.normalize(hs[:, pos.to(hs.device)].float(), dim=-1).half()
+    log.info(f"inputs {config['patches']} {config['patch_table']} {config['folds']}")
-export PROJECT_ROOT="/workspace/filesrv02/honzawa/01-toxpatho/toxpatho-vlm"
+export PROJECT_ROOT="${PROJECT_ROOT:-/workspace/filesrv02/honzawa/01-toxpatho/toxpatho-vlm}"   # Andre では投入時に上書きする
-export APPTAINER_BIND="/workspace/filesrv02/honzawa"
+export APPTAINER_BIND="${APPTAINER_BIND:-/workspace/filesrv02/honzawa}"
-export HF_HUB_CACHE="/workspace/filesrv02/honzawa/data/models/hf_hub"
+export HF_HUB_CACHE="${HF_HUB_CACHE:-/workspace/filesrv02/honzawa/data/models/hf_hub}"
-RUN_COMMAND="python ${PYTHON_PATH} --layer ${LAYER:-14} --folds=${FOLDS:-} --model=${MODEL:-} --size=${SIZE:-0}"
+RUN_COMMAND="python ${PYTHON_PATH} --layer ${LAYER:-14} --folds=${FOLDS:-} --model=${MODEL:-} --size=${SIZE:-0} --device-map=${DEVICE_MAP:-cuda}"
```
補足:
- 抽出したトークン T は CPU に溜め、モデルを消してから T を cuda（GPU 0）に移してヘッドを学習する（この部分は変えていない）。Andre では T は約 25 GB で A6000 1 枚に載る。
- INPUT_DIR には filesrv02 の入力 4 つ（patches.parquet、dev_patch_table.parquet、compounds.csv、compound_folds.csv）を写した。md5 で filesrv02 の原本と一致を確認した。Andre の共通の置き場にある patches.parquet は原本と md5 が違ったので使わない。256 px の画像（patches_256_uint8.npy、1.9 GB）も Andre 側の同じ相対パスに写し、md5 一致を確認した。
- 投入側の環境（.workspace_rc と ~/.bashrc）は PROJECT_ROOT・APPTAINER_BIND・HF_HUB_CACHE・INPUT_DIR・DEVICE_MAP を export していない。
- Grace のジョブは USE_HUB_KERNELS を設定していないが、aarch64 では Hub のカーネルが無く、ログに「causal_conv1d / flash-linear-attention は PyTorch の参照実装に戻る」と出ている。Andre でも USE_HUB_KERNELS=NO で投入し、参照実装にそろえる。Qwen3.5-9B では、カーネルあり・なしで 33 層の隠れ状態とロジットが完全に一致することを Grace・Creator の両方で確認済み。
- 同じ層・同じ fold を Grace と Andre の両方で回すことはしない（ジョブを振り分けるだけ）。

## 投入予定（Andre 側の作業ルートで、1 本ずつ）
```
PROJECT_ROOT=/workspace/andre01/honzawa/01-toxpatho/toxpatho-vlm APPTAINER_BIND=/workspace/andre01/honzawa \
HF_HUB_CACHE=/workspace/andre01/honzawa/data/models/hf_hub HF_HUB_OFFLINE=0 USE_HUB_KERNELS=NO \
INPUT_DIR=/workspace/andre01/honzawa/01-toxpatho/toxpatho-vlm/data/inputs_0006 DEVICE_MAP=auto VENV_FLAVOR=tf5 \
MODEL=qwen35_27b LAYER=<層> FOLDS=<fold> sbatch -p x-large-andre01 --gres=gpu:2 --mem=120g --time=12:00:00 --output=<Andre の logs> run_slurm.sh
```
結果（outputs/0006_.../qwen35_27b__layer<L>__folds<F>/）は filesrv02 側へ rsync して、0009 で集計する。

## 見てほしい点
- 計画にない簡略化、隠れた代替処理（特に device_map: auto で CPU に逃げる場合を assert で止めているか）、データの漏れ、結果を見た後の判定の変更、ハードコードや外した確認、計画・設定・コードの食い違い。
- GB10 と A6000 × 2 で同じ層の値が混ざることによる問題（fold ごとに別の機械で回る）。
- 既定の動作（Grace のジョブ）が変わらないか。
