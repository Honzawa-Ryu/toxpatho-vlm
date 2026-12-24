#!/bin/bash
# ホストのメモリの段階別の計測（tools/miyabi/check_host_mem.py）。MedGemma 27B、debug-g、10 分。
# 投入（clone のルートで）: qsub -W group_list=<課題グループ> -v HF_HUB_CACHE=<HF キャッシュ> tools/miyabi/check_host_mem.sh
#PBS -N host_mem
#PBS -q debug-g
#PBS -l select=1
#PBS -l walltime=00:10:00
#PBS -j oe
#PBS -o logs/parity/
set -euo pipefail
: "${HF_HUB_CACHE:?HF_HUB_CACHE を -v で渡す}"
cd "$PBS_O_WORKDIR"
module load apptainer/1.3.5
echo "== $(date -Is) job ${PBS_JOBID:-} on $(hostname)"
apptainer exec --nv --bind "$PWD" --bind "${HF_HUB_CACHE}" \
    --env HF_HUB_CACHE="${HF_HUB_CACHE}",HF_HUB_OFFLINE=1,TOKEN_HEAD_FAST_CV=1,CUDA_HOME=/usr/local/cuda \
    env/env-aarch64.sif "$PWD/.venv-tf5-aarch64/bin/python" tools/miyabi/check_host_mem.py \
    google/medgemma-27b-it 2d3e00ea38b50018bf5dd3aa1009457cd2d5a48f 5376
echo "== $(date -Is) 終了"
