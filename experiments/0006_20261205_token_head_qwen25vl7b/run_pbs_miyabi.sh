#!/bin/bash
# 0006（画像トークンのヘッド）を Miyabi-G（PBS、GH200、H100 96 GB × 1）で回す（2026-12-18）。
# run_slurm.sh と scripts/slurm_entry.sh は Slurm 専用なので、ここでは同じ引数・環境変数を
# 直接渡す。1 ジョブ = 1 モデル × 1 層 × 指定した外側 fold。
#
# 投入（clone のルートで。実パスと課題グループはこのリポジトリに書かない）:
#   mkdir -p logs/0006_20261205_token_head_qwen25vl7b
#   qsub -W group_list=<課題グループ> \
#        -v MODEL=medgemma_27b,LAYER=0,FOLDS=0:1:2:3:4,HF_HUB_CACHE=<HF キャッシュ> \
#        experiments/0006_20261205_token_head_qwen25vl7b/run_pbs_miyabi.sh
#
#   MODEL         config.yml の alt_models の名前（必須）
#   LAYER         層（必須）
#   FOLDS         外側 fold を : 区切りで（必須）。qsub -v はコンマで変数を区切るので、0,1,2,3,4 と書くと
#                 FOLDS=0 だけが渡る。config の outer_folds_to_run は [0] なので、5 fold は 0:1:2:3:4 と
#                 明示する（出力名は folds01234）
#   HF_HUB_CACHE  重みの置き場（必須。HF_HUB_OFFLINE=1 で読む）
#   INPUT_DIR     入力の表の置き場（省略時は <clone>/data/inputs_0006）
#   DEVICE_MAP    cuda（既定。H100 1 枚に載せる）
#   SIZE          画像の大きさ（省略時は config の size）
#
# 出力は outputs/0006_20261205_token_head_qwen25vl7b/<MODEL>__layer<L>__folds<F>/ に直接書く
# （Miyabi にはノードの /scratch が無いので、run_slurm.sh の USE_LOCAL_SSD_OUTPUT は使わない）。
# completion.json があれば experiment.py（lib/output_utils.get_run_dir）が自分で止まる。
#
#PBS -N 0006_token_head
#PBS -q regular-g
#PBS -l select=1
#PBS -l walltime=24:00:00
#PBS -j oe
#PBS -o logs/0006_20261205_token_head_qwen25vl7b/

set -euo pipefail

: "${MODEL:?MODEL を -v で渡す（config の alt_models の名前）}"
: "${LAYER:?LAYER を -v で渡す}"
: "${FOLDS:?FOLDS を -v で渡す（5 fold なら 0:1:2:3:4）}"
FOLDS="${FOLDS//:/,}"   # experiment.py の --folds はコンマ区切り
[[ "${FOLDS}" =~ ^[0-4](,[0-4])*$ ]] || { echo "!! FOLDS の形が違う: ${FOLDS}" >&2; exit 1; }
: "${HF_HUB_CACHE:?HF_HUB_CACHE を -v で渡す}"

# qsub は clone のルートで叩く（PBS_O_WORKDIR = clone）
export PROJECT_ROOT="${PROJECT_ROOT:-${PBS_O_WORKDIR}}"
export EXP_NAME="0006_20261205_token_head_qwen25vl7b"
export INPUT_DIR="${INPUT_DIR:-${PROJECT_ROOT}/data/inputs_0006}"
export HF_HUB_CACHE
export HF_HUB_OFFLINE=1
export VENV_FLAVOR=tf5                      # Gemma 系は transformers 5 系の環境（results.json に残る）
SIF="${PROJECT_ROOT}/env/env-$(uname -m).sif"
PY="${PROJECT_ROOT}/.venv-${VENV_FLAVOR}-$(uname -m)/bin/python"   # activate は使わない（filesrv02 の絶対パスを持つ）

for p in "${SIF}" "${PY}" "${INPUT_DIR}" "${HF_HUB_CACHE}"; do
  [ -e "${p}" ] || { echo "!! 見つからない: ${p}" >&2; exit 1; }
done

module load apptainer/1.3.5

echo "== $(date -Is) job ${PBS_JOBID:-} on $(hostname) queue ${PBS_QUEUE:-}"
echo "== git $(git -C "${PROJECT_ROOT}" rev-parse HEAD) $(git -C "${PROJECT_ROOT}" status --porcelain | wc -l) 件の未コミット変更"
echo "== MODEL=${MODEL} LAYER=${LAYER} FOLDS=${FOLDS} SIZE=${SIZE:-0} DEVICE_MAP=${DEVICE_MAP:-cuda}"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

# clone・入力・HF キャッシュを見せる（どれも /work の下だが、置き場を変えても動くように個別に渡す）
apptainer exec --nv \
  --bind "${PROJECT_ROOT}" --bind "${INPUT_DIR}" --bind "${HF_HUB_CACHE}" \
  --env TOKEN_HEAD_FAST_CV="${TOKEN_HEAD_FAST_CV:-0}" --env PROJECT_ROOT="${PROJECT_ROOT}",EXP_NAME="${EXP_NAME}",INPUT_DIR="${INPUT_DIR}" \
  --env HF_HUB_CACHE="${HF_HUB_CACHE}",HF_HUB_OFFLINE=1,VENV_FLAVOR="${VENV_FLAVOR}",CUDA_HOME=/usr/local/cuda \
  "${SIF}" \
  bash -c "cd '${PROJECT_ROOT}' && exec '${PY}' experiments/${EXP_NAME}/experiment.py \
    --layer '${LAYER}' --folds='${FOLDS}' --model='${MODEL}' --size='${SIZE:-0}' --device-map='${DEVICE_MAP:-cuda}'"

echo "== $(date -Is) 終了"
