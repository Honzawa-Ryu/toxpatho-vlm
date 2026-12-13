#!/bin/bash
# 論文 arXiv 2612.15161（NVMe から expert を読みながら Q8_0 を GB10 で動かす）のエンジンを grace01 で作る。
# 元: Strata v0.1.27 + dsc-chiba-u/uma-moe の patches/strata-0.1.27-p1d.diff と p1d-newfiles.tgz（論文の Q8_0 の全結果の版）。
# 画像は Strata の strata-vision（同梱 llama.cpp 3cf0325 の mtmd）。llama-gguf-split は分割 GGUF の結合に使う。
# SIF の nvcc は 12.8 で sm_121 を知らないので sm_120 で作る（Strata の既定。同じ世代なので GB10 で動く見込み）。
# 使い方: apptainer exec --nv env/env-aarch64.sif bash tools/strata_uma/build.sh <作業ディレクトリ> [並列数]
set -euo pipefail
W=$1; J=${2:-3}
cd "$W/strata-p1d"
grep -q F16_TENSORS tools/iq_pack.py   # p1d の packer であること
LL=$PWD/third_party/llama.cpp
nvcc --version | tail -1
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_TESTS=OFF \
  -DCMAKE_CUDA_ARCHITECTURES=120 -DSTRATA_GGML_DIR="$LL"
cmake --build build --target strata -j "$J"
# ggml の CMake は 12X を 12Xa（FP4 用、前方互換なし）に書き換え、sm_120a のコードは GB10（sm_121）で動かない（29805 で
# "no kernel image"）。画像の部品（BF16）は FP4 を使わないので、この書き換えを止めて素の sm_120 で作る。
sed -i 's/if (ARCH MATCHES "^12\[0-9\](-real|-virtual)?\$")/if (FALSE AND ARCH MATCHES "^12[0-9](-real|-virtual)?$")/' "$LL/ggml/src/ggml-cuda/CMakeLists.txt"
grep -q 'if (FALSE AND ARCH MATCHES' "$LL/ggml/src/ggml-cuda/CMakeLists.txt"
cmake -S tools/vision -B build-vision -DCMAKE_BUILD_TYPE=Release -DLLAMA_DIR="$LL" \
  -DSTRATA_VISION_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120
cmake --build build-vision --target strata-vision -j "$J"
! grep -q "120a" build-vision/CMakeCache.txt
cmake -S "$LL" -B build-llama -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=OFF -DLLAMA_CURL=OFF
cmake --build build-llama --target llama-gguf-split -j "$J"
mkdir -p engine
cp build/strata engine/strata-p1d
cp build-vision/bin/strata-vision engine/strata-vision
cp build-llama/bin/llama-gguf-split engine/
ls -la engine
