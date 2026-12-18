#!/usr/bin/env bash
# 0006 を Miyabi で回す Gemma 系の重みを、config.yml と同じ revision で HF キャッシュへ取る。
# Miyabi のログインノード（重い処理の禁止に触れるならプリポストのジョブ）で、clone のルートから実行する。
# Gemma 系は利用規約への同意が要るので、同意済みのアカウントのトークンを HF_TOKEN に入れておく。
#
#   HF_TOKEN=... HF_HUB_CACHE=/work/<group>/<user>/data/models/hf_hub \
#   bash tools/miyabi/download_weights.sh [モデル名 ...]
#
# モデル名を省くと Miyabi に移す 3 モデル（Andre に残す gemma3_27b は除く）。
# 1 モデル 約 52 GB。取り直しても取得済みのファイルは飛ばす。
set -euo pipefail
: "${HF_TOKEN:?HF_TOKEN を指定する}"
: "${HF_HUB_CACHE:?HF_HUB_CACHE を指定する（ジョブに渡すのと同じ場所）}"

CONFIG=experiments/0006_20261205_token_head_qwen25vl7b/config.yml
declare -A REPO=(
  [medgemma_27b]="google/medgemma-27b-it 2d3e00ea38b50018bf5dd3aa1009457cd2d5a48f"
  [gemma4_26b_a4b]="google/gemma-4-26B-A4B-it 4d7ae4984b7db7de8f8457170b3f1a419ee76d52"
  [medgemma2_26b_a4b]="google/medgemma-2-26B-A4B-it 7b3cfd24a9016d61812993108993b225c840f38e"
  [gemma3_27b]="google/gemma-3-27b-it 005ad3404e59d6023443cb575daa05336842228a"
)
models=("$@")
[ ${#models[@]} -gt 0 ] || models=(medgemma_27b gemma4_26b_a4b medgemma2_26b_a4b)

# 取得用の小さな venv（SIF はログインノードのアーキテクチャに左右されるので使わない）
mkdir -p "${HF_HUB_CACHE}"
DL_VENV="${HF_HUB_CACHE}/.download-venv"   # キャッシュの中に置く（1 つ上はグループ共通で書けないことがある）
if [ ! -x "${DL_VENV}/bin/python" ]; then
  python3 -m venv "${DL_VENV}"
  "${DL_VENV}/bin/pip" install -q -U "huggingface_hub[hf_xet]"
fi

for m in "${models[@]}"; do
  read -r repo rev <<< "${REPO[$m]}"
  # config.yml と食い違っていたら止める
  grep -qF "${m}: {model_id: ${repo}, revision: ${rev}" "${CONFIG}" \
    || { echo "!! ${m} の repo/revision が ${CONFIG} と違う"; exit 1; }
  echo "== ${m}: ${repo}@${rev}"
  "${DL_VENV}/bin/python" -c "
import sys
from huggingface_hub import snapshot_download
print(snapshot_download(sys.argv[1], revision=sys.argv[2], cache_dir=sys.argv[3]))
" "${repo}" "${rev}" "${HF_HUB_CACHE}"
done
echo "== 完了。ジョブは HF_HUB_CACHE=${HF_HUB_CACHE}、HF_HUB_OFFLINE=1 で回す"
