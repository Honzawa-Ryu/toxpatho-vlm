#!/bin/bash
# ==========================================
# [EDIT] Resource Configuration
# ==========================================
#SBATCH --job-name=0013_20261209_bayer_label_survey_local
#SBATCH --partition=large-grace
#SBATCH --output=/workspace/filesrv02/honzawa/01-toxpatho/toxpatho-vlm/logs/0013_20261209_bayer_label_survey_local/%j_0013_20261209_bayer_label_survey_local.out
#SBATCH --error=/workspace/filesrv02/honzawa/01-toxpatho/toxpatho-vlm/logs/0013_20261209_bayer_label_survey_local/%j_0013_20261209_bayer_label_survey_local.out
#SBATCH --signal=B:USR1@300
#SBATCH --export=ALL
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=110g
#SBATCH --time=03:50:00

# 他の実験のジョブに依存させたい場合、有効化してjob_idを埋める
# （job_idは outputs/{依存先exp}/latest_job_id.txt を参照。投入のたびに
#  変わりうる値なので、都度手動で書き換えること）:
# #SBATCH --dependency=afterok:<job_id>

# Array run にする場合、上の3行の --output/--error/この直後の --array を
# 以下の2行に置き換える（%j→%A_%a、--array=0-N を追加。Nの決め方は下記参照）:
# #SBATCH --output=/workspace/filesrv02/honzawa/01-toxpatho/toxpatho-vlm/logs/0013_20261209_bayer_label_survey_local/%A_%a_0013_20261209_bayer_label_survey_local.out
# #SBATCH --error=/workspace/filesrv02/honzawa/01-toxpatho/toxpatho-vlm/logs/0013_20261209_bayer_label_survey_local/%A_%a_0013_20261209_bayer_label_survey_local.out
# #SBATCH --array=0-N
#
# ⚠️ 注意: リソース(--gres/--cpus-per-task/--mem/--time)を変更したら、
#          --partition と --signal のマージンも合わせて手動で見直すこと
#          （make create_exp 実行時に一度だけ計算されたもので、自動追従しない）。
# ⚠️ 注意: シェル上での for/while ループによる複数組み合わせ実行は推奨しない。
#          下記の Array run / Seq run の使用を推奨。

export PROJECT_ROOT="${PROJECT_ROOT:-/workspace/filesrv02/honzawa/01-toxpatho/toxpatho-vlm}"   # Andre では投入時に上書きする
export EXP_NAME="0013_20261209_bayer_label_survey_local"

# 共通の置き場（data/・toxpatho-uni の出力・HF キャッシュ）をコンテナに見せる。
# 渡し忘れてもエラーにならず「0 件」に見えるだけなので、消さないこと。
export APPTAINER_BIND="${APPTAINER_BIND:-/workspace/filesrv02/honzawa}"
# 重みは共通の HF キャッシュから読む。初めて取得するジョブだけ HF_HUB_OFFLINE=0 にし、
# 投入前に `source /workspace/filesrv02/honzawa/.workspace_rc` でトークンを渡す。
export HF_HUB_CACHE="${HF_HUB_CACHE:-/workspace/filesrv02/honzawa/data/models/hf_hub}"
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}   # 初回の取得は HF_HUB_OFFLINE=0 で投入する
export VENV_FLAVOR=tf5                      # transformers 5 系の環境（env/tf5）
export USE_HUB_KERNELS=NO                   # transformers 5 系は既定で HF Hub のカーネル（外から取る実行コード）を使う。全モデルを PyTorch の実装にそろえる

# =====================================================
# Storage
# /workspace はNFS（遅い）、/scratch はノード付属のm.2 SSD（速い・ジョブ終了時に
# 自動削除）。デフォルトで有効。NFS越しに直接読み書きしたい場合のみ0にする
# （例: 出力を実行中にリアルタイムで/workspace側から監視したい等）。
# =====================================================

USE_LOCAL_SSD_INPUT=0
USE_LOCAL_SSD_OUTPUT=1

# =====================================================
# python path
# =====================================================

PYTHON_PATH="${PROJECT_ROOT}/experiments/${EXP_NAME}/experiment.py"

# =====================================================
# Single run（デフォルト）
#
# config.yml は experiment.py が自分の隣から自動で読むため、ここで渡さない
# （渡すと experiment.py の argparse が未知の引数として exit 2 で落ちる）。
# ここに足してよいのは GRID_ARGS と同じく experiment.py 側で
# add_argument() 済みの引数だけ。
# =====================================================

RUN_MODE="single"
# モデルは投入時に渡す: MODEL=gemma4_31b sbatch -p <partition> --mem=<...> run_slurm.sh。動作確認は EXTRA_ARGS=--limit=12
RUN_COMMAND="python ${PYTHON_PATH} --model=${MODEL} ${EXTRA_ARGS:-}"

# =====================================================
# Array run にしたい場合
#
# 1. 上の RUN_MODE="single" と RUN_COMMAND=... をコメントアウトする
# 2. 下のブロックを有効化する
# 3. ファイル先頭の --output/--error/--array の3行を%A_%a版に切り替える
#    （Nは GRID_VALUES の組み合わせ数-1。make preflight が一致を検証する）
#
# GRID_ARGS[i] と GRID_VALUES[i] が対応し、直積が CONFIGS として展開される。
# 例:
#   GRID_ARGS=("--model" "--dataset")
#   GRID_VALUES=("bert roberta" "pubmed pmc")
#   → --model bert --dataset pubmed / --model bert --dataset pmc / ...
# =====================================================

# RUN_MODE="array"
# BASE_COMMAND="python ${PYTHON_PATH}"
# GRID_ARGS=(
#     "--model"
#     "--dataset"
# )
# GRID_VALUES=(
#     "google/gemma-4-31b-it meta-llama/Llama-3-8b-it"
#     "BC5CDR BIORED"
# )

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
