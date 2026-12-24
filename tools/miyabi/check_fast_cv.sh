#!/bin/bash
#PBS -N cv_parity
#PBS -q debug-g
#PBS -l select=1
#PBS -l walltime=00:05:00
#PBS -j oe
#PBS -o logs/parity/
set -euo pipefail
cd "$PBS_O_WORKDIR"
module load apptainer/1.3.5
apptainer exec --nv --bind "$PWD" --env PYTHONPATH="$PWD",CUDA_HOME=/usr/local/cuda \
    env/env-aarch64.sif "$PWD/.venv-tf5-aarch64/bin/python" tools/miyabi/check_fast_cv.py
