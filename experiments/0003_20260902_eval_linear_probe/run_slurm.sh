#!/bin/bash
#SBATCH --job-name=0003_20260902_eval_linear_probe
#SBATCH --partition=x-large-grace-i
#SBATCH --output=/workspace/filesrv02/honzawa/02-playground/toxpatho-vlm/logs/0003_20260902_eval_linear_probe/%j_0003_20260902_eval_linear_probe.out
#SBATCH --error=/workspace/filesrv02/honzawa/02-playground/toxpatho-vlm/logs/0003_20260902_eval_linear_probe/%j_0003_20260902_eval_linear_probe.out
#SBATCH --signal=B:USR1@300
#SBATCH --export=ALL
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64g
#SBATCH --time=06:00:00
# ⚠️ Linear Probe(scikit-learn)とUMAPのみのCPUジョブなのでGPU不要。
#    --partition名は推測（README記載の命名規則）なので投入前に実在名を確認すること。

# 他の実験のジョブに依存させたい場合、有効化してjob_idを埋める
# （job_idは outputs/{依存先exp}/latest_job_id.txt を参照。投入のたびに
#  変わりうる値なので、都度手動で書き換えること）:
# #SBATCH --dependency=afterok:<job_id>

# Array run にする場合、上の3行の --output/--error/この直後の --array を
# 以下の2行に置き換える（%j→%A_%a、--array=0-N を追加。Nの決め方は下記参照）:
# #SBATCH --output=/workspace/filesrv02/honzawa/02-playground/toxpatho-vlm/logs/0003_20260902_eval_linear_probe/%A_%a_0003_20260902_eval_linear_probe.out
# #SBATCH --error=/workspace/filesrv02/honzawa/02-playground/toxpatho-vlm/logs/0003_20260902_eval_linear_probe/%A_%a_0003_20260902_eval_linear_probe.out
# #SBATCH --array=0-N
#
# ⚠️ 注意: リソース(--gres/--cpus-per-task/--mem/--time)を変更したら、
#          --partition と --signal のマージンも合わせて手動で見直すこと
#          （make create_exp 実行時に一度だけ計算されたもので、自動追従しない）。
# ⚠️ 注意: シェル上での for/while ループによる複数組み合わせ実行は推奨しない。
#          下記の Array run / Seq run の使用を推奨。

export PROJECT_ROOT="/workspace/filesrv02/honzawa/02-playground/toxpatho-vlm"
export EXP_NAME="0003_20260902_eval_linear_probe"

# =====================================================
# Storage
# /workspace はNFS（遅い）、/scratch はノード付属のm.2 SSD（速い・ジョブ終了時に
# 自動削除）。デフォルトで有効。NFS越しに直接読み書きしたい場合のみ0にする
# （例: 出力を実行中にリアルタイムで/workspace側から監視したい等）。
# =====================================================

USE_LOCAL_SSD_INPUT=0
USE_LOCAL_SSD_OUTPUT=0

# =====================================================
# python path
# =====================================================

PYTHON_PATH="${PROJECT_ROOT}/experiments/${EXP_NAME}/experiment.py"

# =====================================================
# Seq run: 1ジョブ内で (model:pooling) x stain の直積(15x3=45件、
# make preflightの上限50件以内)を逐次実行する。
#
# --model-pooling は "model:pooling" を1トークンにまとめたもの。
# lib.vlm_features.FEATURE_KEYS_BY_MODEL に存在する組み合わせだけを列挙している
# (例: siglip-vit-bはvision_cls非対応なので含めない)。
# stainを別のGRID_ARGSに分けず組み合わせに含めていないのは、この直積の外側で
# 独立させても構わないため。CPU-only・GPU不要のジョブなのでseq modeで十分。
# =====================================================

RUN_MODE="seq"
BASE_COMMAND="python ${PYTHON_PATH}"
GRID_ARGS=(
    "--model-pooling"
    "--stain"
)
GRID_VALUES=(
    # seq実行は最初の失敗で打ち切られる（slurm_entry.sh）。抽出がまだ完了して
    # いない/失敗しうるモデルほど後ろに置き、確実な組み合わせを先に回し切る。
    "conch:vision_cls conch:vision_gap uni:vision_cls uni:vision_gap clip-vit-b:vision_cls clip-vit-b:vision_gap siglip-vit-b:vision_gap paligemma2-3b:vision_gap paligemma2-3b:llm_avg paligemma2-10b:vision_gap paligemma2-10b:llm_avg gemma3-4b:vision_gap gemma3-4b:llm_avg gemma3-12b:vision_gap gemma3-12b:llm_avg"
    "he mt all"
)

# =====================================================
# Entry point
# =====================================================

source "${PROJECT_ROOT}/scripts/slurm_entry.sh"
