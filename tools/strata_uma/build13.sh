#!/bin/bash
# build.sh の CUDA 13 版（論文と同じ nvcc 13.0・sm_121）。CUDA 12.8・sm_120 の版は長いプロンプトの prefill で
# "illegal memory access" になった（29815・29816）。nvidia/cuda:13.0.2-devel-ubuntu24.04（digest 固定）の中で動かす。
# cmake はイメージに無いので Kitware の 3.31.12（aarch64、SHA-256 確認済み）を使う。
# 出力: engine/strata-p1d-cu13、engine/strata-vision-cu13（画像の部品も GPU。ggml が 121 を 121a にする）と、
# 実行時に env SIF から読ませる CUDA 13 の実行ライブラリ（cuda13-lib/）。
# 使い方: apptainer exec --nv --bind ... cuda13-devel.sif bash tools/strata_uma/build13.sh <作業ディレクトリ> [並列数]
set -euo pipefail
W=$1; J=${2:-16}
export PATH=$W/cmake-3.31.12-linux-aarch64/bin:$PATH
cd "$W/strata-p1d"
grep -q F16_TENSORS tools/iq_pack.py
grep -q 'if (ARCH MATCHES "^12\[0-9\](-real|-virtual)?\$")' third_party/llama.cpp/ggml/src/ggml-cuda/CMakeLists.txt   # 29806 の書き換えが戻っていること
LL=$PWD/third_party/llama.cpp
nvcc --version | tail -1; cmake --version | head -1
cmake -S . -B build13 -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_TESTS=OFF \
  -DCMAKE_CUDA_ARCHITECTURES=121 -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc -DSTRATA_GGML_DIR="$LL"
cmake --build build13 --target strata -j "$J"
cmake -S tools/vision -B build13-vision -DCMAKE_BUILD_TYPE=Release -DLLAMA_DIR="$LL" \
  -DSTRATA_VISION_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=121 -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc
cmake --build build13-vision --target strata-vision -j "$J"
cp build13/strata engine/strata-p1d-cu13
cp build13-vision/bin/strata-vision engine/strata-vision-cu13
mkdir -p "$W/cuda13-lib"
cp -a /usr/local/cuda/lib64/libcudart.so.13* /usr/local/cuda/lib64/libcublas.so.13* /usr/local/cuda/lib64/libcublasLt.so.13* "$W/cuda13-lib/"
ls -la engine "$W/cuda13-lib"
