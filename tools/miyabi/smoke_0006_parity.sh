#!/bin/bash
# 0006 を Miyabi-G で回す前の小さな動作確認（2026-12-18）。結果は判断に使わない。
# check_device_parity.py --n 8 を MedGemma 27B（dense）と Gemma 4 26B-A4B（MoE）で流し、
# コンテナ・venv・重み・kernels-community・入力が Miyabi で読めて、画像トークンが取れるかと
# GPU の最大使用量を見る（grace01 の 30015 と同じ確認。層は投入計画の値）。
# run_pbs_miyabi.sh と同じ呼び方（SIF の中で .venv-tf5-<arch>/bin/python を直接呼ぶ）。
#
# 投入（clone のルートで。実パスと課題グループはこのリポジトリに書かない）:
#   mkdir -p logs/parity
#   qsub -W group_list=<課題グループ> -v HF_HUB_CACHE=<HF キャッシュ>,MODEL=medgemma_27b tools/miyabi/smoke_0006_parity.sh
#   （debug-g は上限 30 分なので 1 モデル 1 ジョブ。MODEL を省くと 2 モデルを続けて流す）
#
#PBS -N 0006_parity_smoke
#PBS -q debug-g
#PBS -l select=1
#PBS -l walltime=00:30:00
#PBS -j oe
#PBS -o logs/parity/

set -euo pipefail
: "${HF_HUB_CACHE:?HF_HUB_CACHE を -v で渡す}"

export PROJECT_ROOT="${PROJECT_ROOT:-${PBS_O_WORKDIR}}"
SIF="${PROJECT_ROOT}/env/env-$(uname -m).sif"
PY="${PROJECT_ROOT}/.venv-tf5-$(uname -m)/bin/python"
OUT="${PROJECT_ROOT}/logs/parity/${PBS_JOBID%%.*}"
mkdir -p "${OUT}"

module load apptainer/1.3.5
echo "== $(date -Is) job ${PBS_JOBID:-} on $(hostname)"
echo "== git $(git -C "${PROJECT_ROOT}" rev-parse HEAD)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

run() {  # $1 モデル名、$2 層
  echo "== $(date -Is) $1 層 $2"
  apptainer exec --nv --bind "${PROJECT_ROOT}" --bind "${HF_HUB_CACHE}" \
    --env PROJECT_ROOT="${PROJECT_ROOT}",HF_HUB_CACHE="${HF_HUB_CACHE}",HF_HUB_OFFLINE=1,CUDA_HOME=/usr/local/cuda \
    "${SIF}" \
    bash -c "cd '${PROJECT_ROOT}' && '${PY}' experiments/0006_20261205_token_head_qwen25vl7b/check_device_parity.py \
      --model '$1' --device-map cuda --n 8 --layers '$2' --out '${OUT}/$1.npz' \
      && '${PY}' -c 'import numpy as np, sys; z = np.load(sys.argv[1]); [print(k, z[k].shape, z[k].dtype) for k in z.files]' '${OUT}/$1.npz'"
}

status=0
case "${MODEL:-all}" in
  medgemma_27b)   run medgemma_27b   0,15,31,46,62 || status=1 ;;
  gemma4_26b_a4b) run gemma4_26b_a4b 0,7,15,22,30  || status=1 ;;
  medgemma2_26b_a4b) run medgemma2_26b_a4b 0,7,15,22,30 || status=1 ;;
  all) run medgemma_27b   0,15,31,46,62 || status=1
       run gemma4_26b_a4b 0,7,15,22,30  || status=1 ;;
  *) echo "!! MODEL は medgemma_27b・gemma4_26b_a4b・medgemma2_26b_a4b のどれか" >&2; exit 1 ;;
esac

rm -rf "${OUT}"   # npz は判断に使わないので残さない
echo "== $(date -Is) 終了 status=${status}"
exit "${status}"
