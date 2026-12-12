"""HF Hub から重みを取得する（共通の HF_HUB_CACHE へ）。GGUF のように一部のファイルだけ要るときは --include で絞る。
使い方: python tools/hf_download.py <repo>@<revision> [--include パターン ...]
例: python tools/hf_download.py unsloth/Qwen3.8-Flash-Next-GGUF@f5d175d... --include "UD-IQ4_XS/*" mmproj-F16.gguf"""
import argparse
import os

from huggingface_hub import snapshot_download

ap = argparse.ArgumentParser()
ap.add_argument("spec", help="<repo>@<revision>（revision は commit の sha）")
ap.add_argument("--include", nargs="*", default=None)
args = ap.parse_args()
repo, rev = args.spec.split("@")
assert os.environ.get("HF_HUB_CACHE"), "HF_HUB_CACHE を設定する"
path = snapshot_download(repo, revision=rev, allow_patterns=args.include, max_workers=8)
print(path)
for root, _, files in os.walk(path):
    for f in sorted(files):
        p = os.path.join(root, f)
        print(f"{os.path.getsize(p) / 2**30:8.2f} GiB  {os.path.relpath(p, path)}")
