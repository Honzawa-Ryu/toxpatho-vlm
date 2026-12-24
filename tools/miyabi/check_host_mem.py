"""0006 のホストのメモリが、どの段階でどれだけ増えるかを測る（2026-12-24）。

4589588（MedGemma 27B 層 15、TOKEN_HEAD_FAST_CV=1）で resources_used.mem が 95.2 GiB になった
（層 0 の 4568110 は 72.8 GiB）。experiment.py と同じ順（重みを読む → GPU へ → T を CPU に確保 →
モデルを消す → T を GPU へ）で、cgroup の内訳（anon・file）と最大値を段階ごとに出す。
抽出も学習もしない。T は本番と同じ形のゼロ埋め。結果は判断に使わない。
"""
import gc
import os
import sys
import time
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from transformers import AutoModelForImageTextToText

GIB = 1024 ** 3
T0 = time.time()


def cgroup_dir() -> Path | None:
    for line in Path("/proc/self/cgroup").read_text().splitlines():
        if line.startswith("0::"):
            p = Path("/sys/fs/cgroup") / line[3:].lstrip("/")
            return p if (p / "memory.current").exists() else None
    return None


CG = cgroup_dir()


def report(stage: str) -> None:
    rss = next(int(l.split()[1]) for l in Path("/proc/self/status").read_text().splitlines() if l.startswith("VmRSS")) / 1024 ** 2
    msg = f"[{time.time() - T0:6.0f}s] {stage}: RSS {rss:.1f}"
    if CG is not None:
        stat = dict(l.split() for l in (CG / "memory.stat").read_text().splitlines())
        cur = int((CG / "memory.current").read_text()) / GIB
        peak = int((CG / "memory.peak").read_text()) / GIB if (CG / "memory.peak").exists() else float("nan")
        msg += (f" | cgroup current {cur:.1f} peak {peak:.1f} anon {int(stat['anon']) / GIB:.1f} "
                f"file {int(stat['file']) / GIB:.1f} shmem {int(stat.get('shmem', 0)) / GIB:.1f}")
    if torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info()
        msg += f" | GPU 使用 {(total - free) / GIB:.1f}"
    print(msg + " GiB", flush=True)


def main() -> None:
    model_id, revision, dim = sys.argv[1], sys.argv[2], int(sys.argv[3])
    print(f"cgroup {CG} max {(CG / 'memory.max').read_text().strip() if CG else None}", flush=True)
    report("開始")
    model_dir = Path(snapshot_download(model_id, revision=revision))
    model = AutoModelForImageTextToText.from_pretrained(model_dir, dtype=torch.bfloat16, attn_implementation="sdpa")
    report("重みを CPU に読んだ")
    model = model.to("cuda").eval()
    report("モデルを GPU へ移した")
    T = torch.empty((9710, 256, dim), dtype=torch.float16)
    for i in range(0, len(T), 8):      # 抽出と同じく 8 行ずつ書き込む
        T[i:i + 8] = 0
    report(f"T を CPU に確保した（{T.nbytes / GIB:.1f} GiB）")
    del model
    gc.collect()
    torch.cuda.empty_cache()
    report("モデルを消した")
    if os.environ.get("TOKEN_HEAD_FAST_CV") == "1":
        T = T.cuda()
        torch.cuda.synchronize()
        report("T を GPU へ移した")
        gc.collect()
        report("gc のあと")
    print("OK", flush=True)


if __name__ == "__main__":
    main()
