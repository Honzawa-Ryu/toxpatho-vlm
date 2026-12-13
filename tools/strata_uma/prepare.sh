#!/bin/bash
# 論文の Q8_0 を grace01 のローカル NVMe に用意する（uma-moe の bench/p1/prepare.sh と Strata の setup.py の 6 の手順を写した）。
# 1. 分割 GGUF を 1 つに結合（--native と --ple-gguf がこれを読む。PLE の表は NVMe から直接読まれる）
# 2. p1d の packer で pack と experts.bin（専門家の層。NVMe から O_DIRECT で読まれる）を作る
# 3. MTP の層: 元の Qwen の重みから MTP の部分だけ取り、Q2_0 の専門家で pack して実行用に変換（論文と同じく setup.py の手順）
# 済んだ段は飛ばす（再投入してよい）。
# 使い方: apptainer exec --bind ... env/env-aarch64.sif bash tools/strata_uma/prepare.sh
set -euo pipefail
SRC=/workspace/filesrv02/honzawa/00-utils/strata-uma/strata-p1d
D=/scratch/honzawa/strata-uma
HF=/workspace/filesrv02/honzawa/data/models/hf_hub
Q8=$HF/models--unsloth--Qwen3.8-Flash-Next-GGUF/snapshots/f5d175de2cf7f720d45d6064019a81fcf056e986/Q8_0
PY=/workspace/filesrv02/honzawa/01-toxpatho/toxpatho-vlm/.venv-aarch64/bin/python
export STRATA_GGUF_PY=$SRC/third_party/llama.cpp/gguf-py
mkdir -p $D/models $D/packs $D/mtp
hostname; df -h $D | tail -1
date
if [ ! -f $D/models/Q8_0-merged.done ]; then
  $SRC/build-llama/bin/llama-gguf-split --merge $Q8/Qwen3.8-Flash-Next-Q8_0-00001-of-00006.gguf \
    $D/models/Qwen3.8-Flash-Next-Q8_0.gguf 2>&1 | tail -25
  touch $D/models/Q8_0-merged.done
fi
date
if [ ! -f $D/packs/q8_0.done ]; then
  cd $SRC
  $PY tools/iq_pack.py --gguf $D/models/Qwen3.8-Flash-Next-Q8_0.gguf \
    --out $D/packs/q8_0 --compat-bf16 --experts-bin 2>&1 | tail -40
  touch $D/packs/q8_0.done
fi
# PLE の重みが F16（kind 5、4 x 10,240 で 81,920 バイト）で入っていること（uma-moe の prepare.sh と同じ確認）
grep "blk.1.ple_conv1d.weight" $D/packs/q8_0/index.txt
grep -q "blk.1.ple_conv1d.weight 0 5 .* 81920" $D/packs/q8_0/index.txt
date
if [ ! -f $D/mtp/rt.done ]; then
  cd $SRC
  $PY tools/mtp_fetch.py fetch --out $D/mtp
  $PY tools/mtp_pack.py --src $D/mtp --experts q2_0 --out $D/mtp/mtp-q2_0.gguf
  $PY tools/mtp_rt.py --gguf $D/mtp/mtp-q2_0.gguf --out $D/mtp/rt
  touch $D/mtp/rt.done
fi
[ -f $D/mtp/rt/draft_vocab.bin ] || cp $SRC/data/draft_vocab.bin $D/mtp/rt/   # setup.py の refresh_draft_vocab と同じ（無ければ写す）
du -sh $D/models $D/packs $D/mtp
ls -la $D/packs/q8_0 $D/mtp/rt
