#!/usr/bin/env bash
# 0006（画像トークンのヘッド）を Miyabi-G で回すために、git に入っていないものを写す。
# WSL で実行する（parent と Miyabi の両方に ssh できるのは WSL だけ）。
# データは WSL のディスクに置かず、parent → WSL → Miyabi へ tar でそのまま流す。
#
# 使い方（WSL、リポジトリのルートで）:
#   MIYABI_HOST=miyabi-g \
#   MIYABI_ROOT=/work/<group>/<user>/toxpatho-vlm \
#   MIYABI_HF_CACHE=/work/<group>/<user>/data/models/hf_hub \
#   bash tools/miyabi/transfer_0006.sh
#
#   MIYABI_HOST     ~/.ssh/config の Miyabi-G の別名
#   MIYABI_ROOT     Miyabi 上の clone の場所
#   MIYABI_HF_CACHE Miyabi 上の HF キャッシュ（ジョブの HF_HUB_CACHE。重みもここへ取る）
#
# 最初に 1 回だけワンタイムパスワードを聞かれる（接続を 8 時間使い回す）。
# 写すもの（合計 約 11 GB）:
#   filesrv02: env/env-aarch64.sif（5.7 GB）、.venv-tf5-aarch64（3.5 GB）、
#              outputs/0002_20261205_audit_patch_set/default/patches_256_uint8.npy（1.9 GB）、
#              HF キャッシュの kernels--kernels-community--*（7.8 MB、Gemma 4 系の MoE が読む）
#   Andre:     data/inputs_0006/（12 MB、md5 で原本と一致を確認済みの写し。2026-12-10）
# 重みは写さない。Miyabi で tools/miyabi/download_weights.sh を回して取る。
set -euo pipefail

: "${MIYABI_HOST:?MIYABI_HOST を指定する}"
: "${MIYABI_ROOT:?MIYABI_ROOT を指定する}"
: "${MIYABI_HF_CACHE:?MIYABI_HF_CACHE を指定する}"

FS_ROOT=/workspace/filesrv02/honzawa/01-toxpatho/toxpatho-vlm
ANDRE_ROOT=/workspace/andre01/honzawa/01-toxpatho/toxpatho-vlm
FS_HF=/workspace/filesrv02/honzawa/data/models/hf_hub
NPY=outputs/0002_20261205_audit_patch_set/default/patches_256_uint8.npy

CTL="${HOME}/.ssh/cm-miyabi-%C"
M() { ssh -o ControlPath="${CTL}" "${MIYABI_HOST}" "$@"; }

echo "== 1. Miyabi に接続（ワンタイムパスワードを入れる）"
ssh -o ControlMaster=auto -o ControlPath="${CTL}" -o ControlPersist=8h -fN "${MIYABI_HOST}"

echo "== 2. Miyabi の clone のコミットを確かめる"
local_head=$(git rev-parse HEAD)
remote_head=$(M "git -C '${MIYABI_ROOT}' rev-parse HEAD")
echo "WSL ${local_head} / Miyabi ${remote_head}"
[ "${local_head}" = "${remote_head}" ] || echo "!! コミットが違う。Miyabi で git pull してから投入する"

echo "== 3. filesrv02 から SIF・venv・画像の配列"
ssh parent_h "tar -C '${FS_ROOT}' -cf - env/env-aarch64.sif .venv-tf5-aarch64 '${NPY}'" \
  | M "mkdir -p '${MIYABI_ROOT}' && tar -C '${MIYABI_ROOT}' -xf -"

echo "== 4. Andre から入力の表"
ssh parent_h "tar -C '${ANDRE_ROOT}' -cf - data/inputs_0006" \
  | M "tar -C '${MIYABI_ROOT}' -xf -"

echo "== 5. filesrv02 から HF の kernels-community"
ssh parent_h "cd '${FS_HF}' && tar -cf - kernels--kernels-community--*" \
  | M "mkdir -p '${MIYABI_HF_CACHE}' && tar -C '${MIYABI_HF_CACHE}' -xf -"

echo "== 6. 照合（画像の配列と入力の表は md5、SIF と venv は大きさとファイル数）"
src=$(ssh parent_h "cd '${FS_ROOT}' && md5sum '${NPY}' && stat -c '%s %n' env/env-aarch64.sif && find .venv-tf5-aarch64 | wc -l && cd '${ANDRE_ROOT}' && md5sum data/inputs_0006/*")
dst=$(M "cd '${MIYABI_ROOT}' && md5sum '${NPY}' && stat -c '%s %n' env/env-aarch64.sif && find .venv-tf5-aarch64 | wc -l && md5sum data/inputs_0006/*")
if [ "${src}" = "${dst}" ]; then
  echo "一致"
else
  echo "!! 不一致"; diff <(echo "${src}") <(echo "${dst}") || true; exit 1
fi

echo "== 完了。次は Miyabi で tools/miyabi/download_weights.sh を回す"
echo "接続を閉じるとき: ssh -o ControlPath='${CTL}' -O exit ${MIYABI_HOST}"
