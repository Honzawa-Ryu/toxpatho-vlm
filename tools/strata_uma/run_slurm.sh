#!/bin/bash
# grace01 で prepare.sh → smoke.py を続けて流す（ローカル NVMe を使うので grace01 に固定）。
#SBATCH -p x-large-grace
#SBATCH -w grace01
#SBATCH --cpus-per-task=20
#SBATCH --mem=115g
#SBATCH --gres=gpu:1
#SBATCH --time=08:00:00
#SBATCH --job-name=strata_uma_smoke
#SBATCH --output=logs/strata_uma/%j_smoke.out
set -euo pipefail
P=/workspace/filesrv02/honzawa/01-toxpatho/toxpatho-vlm
cd $P
A="apptainer exec --nv --bind /workspace/filesrv02/honzawa,/scratch/honzawa env/env-aarch64.sif"
$A bash tools/strata_uma/prepare.sh
$A .venv-aarch64/bin/python tools/strata_uma/smoke.py --out outputs/strata_uma/smoke_${SLURM_JOB_ID} --n-images ${N_IMAGES:-1} ${SMOKE_ARGS:-}
