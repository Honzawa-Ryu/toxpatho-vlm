#!/bin/bash
#SBATCH --job-name=0002_20260902_extract_patch_embeddings
#SBATCH --partition=x-large-grace-i
#SBATCH --output=/workspace/filesrv02/honzawa/02-playground/toxpatho-vlm/logs/0002_20260902_extract_patch_embeddings/%A_%a_0002_20260902_extract_patch_embeddings.out
#SBATCH --error=/workspace/filesrv02/honzawa/02-playground/toxpatho-vlm/logs/0002_20260902_extract_patch_embeddings/%A_%a_0002_20260902_extract_patch_embeddings.out
#SBATCH --array=0-8
#SBATCH --signal=B:USR1@7056
#SBATCH --export=ALL
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=20
#SBATCH --mem=110g
#SBATCH --time=48:00:00
# ⚠️ このマシンはGPUが1枚(NVIDIA GB10)しかないため、Array jobでも実質は
#    Slurmスケジューラによる逐次実行になる。8モデル分をまとめて投入して構わない。

# 他の実験のジョブに依存させたい場合、有効化してjob_idを埋める
# （job_idは outputs/{依存先exp}/latest_job_id.txt を参照。投入のたびに
#  変わりうる値なので、都度手動で書き換えること）:
# #SBATCH --dependency=afterok:<job_id>

# Array run にする場合、上の3行の --output/--error/この直後の --array を
# 以下の2行に置き換える（%j→%A_%a、--array=0-N を追加。Nの決め方は下記参照）:
# #SBATCH --output=/workspace/filesrv02/honzawa/02-playground/toxpatho-vlm/logs/0002_20260902_extract_patch_embeddings/%A_%a_0002_20260902_extract_patch_embeddings.out
# #SBATCH --error=/workspace/filesrv02/honzawa/02-playground/toxpatho-vlm/logs/0002_20260902_extract_patch_embeddings/%A_%a_0002_20260902_extract_patch_embeddings.out
# #SBATCH --array=0-N
#
# ⚠️ 注意: リソース(--gres/--cpus-per-task/--mem/--time)を変更したら、
#          --partition と --signal のマージンも合わせて手動で見直すこと
#          （make create_exp 実行時に一度だけ計算されたもので、自動追従しない）。
# ⚠️ 注意: シェル上での for/while ループによる複数組み合わせ実行は推奨しない。
#          下記の Array run / Seq run の使用を推奨。

export PROJECT_ROOT="/workspace/filesrv02/honzawa/02-playground/toxpatho-vlm"
export EXP_NAME="0002_20260902_extract_patch_embeddings"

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
# Array run: 1モデル = 1 array task（lib/vlm_features.MODEL_REGISTRYのキー）
# GRID_VALUESの個数(9) - 1 = 8 が #SBATCH --array の上限とmake preflightで一致確認される。
# =====================================================

RUN_MODE="array"
BASE_COMMAND="python ${PYTHON_PATH}"
GRID_ARGS=(
    "--model"
)
GRID_VALUES=(
    "conch uni clip-vit-b siglip-vit-b gemma3-4b gemma3-12b paligemma2-3b paligemma2-10b paligemma2-3b-probe"
)

# =====================================================
# Seq run にしたい場合（1ジョブ内でGRIDを順次実行）
#
# 上と同様に RUN_MODE="seq" にし、BASE_COMMAND/GRID_ARGS/GRID_VALUES を設定する。
# こちらは #SBATCH --array は不要（1ジョブでループするため）。
# =====================================================

# RUN_MODE="seq"
# BASE_COMMAND="python ${PYTHON_PATH}"
# GRID_ARGS=(
#     "--model"
# )
# GRID_VALUES=(
#     "bert roberta"
# )

# =====================================================
# Entry point
# =====================================================

source "${PROJECT_ROOT}/scripts/slurm_entry.sh"
