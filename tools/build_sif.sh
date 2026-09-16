#!/bin/bash
#SBATCH --job-name=build_sif
#SBATCH --gres=gpu:0
#SBATCH --cpus-per-task=8
#SBATCH --mem=16g
#SBATCH --time=04:00:00
#SBATCH --output=logs/build-sif-log_%j.out
#SBATCH --error=logs/build-sif-log_%j.out
# ⚠️ --partition はクラスタの実在名を投入前に確認すること（例: `sinfo` で
#    確認できる *-grace-o 系）。env.def のビルドは必ず実行時ターゲットと
#    同じCPUアーキテクチャのノード上で行うこと（今回はaarch64/Graceノード）。
#    x86_64ノード上でビルドしたsifをGraceノードに持ち込むと、Docker側の
#    マルチアーチイメージ解決がホストのアーキテクチャに引っ張られて起動時に
#    "executable file not found in $PATH" のような分かりにくい失敗になる。

set -euo pipefail

# Resolve absolute path of the project root
PROJECT_ROOT="${SLURM_SUBMIT_DIR}"

DEF_PATH="${PROJECT_ROOT}/env/env.def"
SIF_PATH="${PROJECT_ROOT}/env/env.sif"
SIF_BUILD_PATH="${SIF_PATH}.new"

echo "=========================================="
echo "Building Apptainer image on compute node..."
echo "Project Root: ${PROJECT_ROOT}"
echo "Def file:     ${DEF_PATH}"
echo "Target sif:   ${SIF_PATH}"
echo "Host arch:    $(uname -m)"
echo "=========================================="

if [ "$(uname -m)" != "aarch64" ]; then
    echo "❌ This node is not aarch64 (Grace). Building here would reproduce the" >&2
    echo "   original CPU-architecture mismatch. Submit to a Grace partition instead." >&2
    exit 1
fi

if [ ! -f "${DEF_PATH}" ]; then
    echo "❌ Def file not found: ${DEF_PATH}" >&2
    exit 1
fi

# No node-local /scratch on this cluster; use /workspace/grace01/honzawa
# instead (still off the job's own PROJECT_ROOT so a failed build doesn't
# leave cache/tmp cruft inside the repo).
BUILD_SCRATCH="/workspace/grace01/honzawa/.apptainer_build/build_sif_${SLURM_JOB_ID:-$$}"
mkdir -p "${BUILD_SCRATCH}/tmp" "${BUILD_SCRATCH}/cache"
export APPTAINER_TMPDIR="${BUILD_SCRATCH}/tmp"
export APPTAINER_CACHEDIR="${BUILD_SCRATCH}/cache"

cleanup() {
    rm -rf "${BUILD_SCRATCH}"
}
trap cleanup EXIT

rm -f "${SIF_BUILD_PATH}"

# Build to a side file first so a failed/interrupted build never clobbers a
# currently-working env.sif.
apptainer build --fakeroot "${SIF_BUILD_PATH}" "${DEF_PATH}"

echo "=========================================="
echo "Build succeeded, verifying architecture..."
apptainer inspect --labels "${SIF_BUILD_PATH}" 2>/dev/null | grep -i arch || true

mv -f "${SIF_BUILD_PATH}" "${SIF_PATH}"

echo "=========================================="
echo "Apptainer image built: ${SIF_PATH}"
echo "=========================================="
