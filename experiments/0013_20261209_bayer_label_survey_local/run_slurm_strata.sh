#!/bin/bash
# experiment_strata.py（Qwen3.8-Flash-Next Q8_0 を論文の方式の Strata で）を grace01 で流す。
# grace01 のローカル NVMe（/scratch/honzawa/strata-uma、tools/strata_uma/prepare.sh が作る）を読むので grace01 に固定し、ノードを丸ごと使う。
# transformers を使わないので slurm_entry.sh（tf5 の venv）は通さず、env SIF と .venv-aarch64 で直接動かす（tools/strata_uma/run_slurm.sh と同じ）。
#SBATCH --job-name=0013_qwen38_strata
#SBATCH --partition=large-grace
#SBATCH -w grace01
#SBATCH --output=/workspace/filesrv02/honzawa/01-toxpatho/toxpatho-vlm/logs/0013_20261209_bayer_label_survey_local/%j_strata.out
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=20
#SBATCH --mem=115g
#SBATCH --time=04:00:00
set -euo pipefail
export PROJECT_ROOT=/workspace/filesrv02/honzawa/01-toxpatho/toxpatho-vlm
export EXP_NAME=0013_20261209_bayer_label_survey_local
cd $PROJECT_ROOT/experiments/$EXP_NAME
apptainer exec --nv --bind /workspace/filesrv02/honzawa,/scratch/honzawa $PROJECT_ROOT/env/env-aarch64.sif \
  env PROJECT_ROOT=$PROJECT_ROOT EXP_NAME=$EXP_NAME $PROJECT_ROOT/.venv-aarch64/bin/python experiment_strata.py ${EXTRA_ARGS:-}
