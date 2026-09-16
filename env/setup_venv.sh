#!/bin/bash
#SBATCH --partition=small-creator
#SBATCH --time=01:00:00
#SBATCH --output=setup_%j.log
#SBATCH --mem=100G
#SBATCH --cpus-per-task=16


CONTAINER_IMAGE="env/env.sif"

# uvのキャッシュディレクトリをホスト側に固定（高速化のため）
export UV_CACHE_DIR="$(pwd)/.uv_cache"
mkdir -p "$UV_CACHE_DIR"

echo "=== uv syncing (creating .venv) ==="

# apptainer exec でコンテナ内の uv を呼び出す
apptainer exec --nv "$CONTAINER_IMAGE" \
    bash -c "uv venv .venv --clear && \
             uv sync"

echo "=== Setup Complete ==="
echo "To activate the environment, run: source .venv/bin/activate"
