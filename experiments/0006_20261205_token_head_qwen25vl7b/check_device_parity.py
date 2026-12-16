"""0006 の画像トークンの抽出が、Grace（GB10、GPU 1 枚）と Andre（A6000、device_map auto で 2 枚）で一致するかを確かめる（2026-12-10、Neon の条件）。
experiment.py の抽出と同じ手順で先頭 N 枚を通し、指定した層の画像トークン（L2 正規化、fp32）を npz に保存する。本番の判断には使わない。
使い方（コンテナの中）: python check_device_parity.py --model qwen35_27b --device-map auto --n 16 --out <npz>
比較: python check_device_parity.py --compare a.npz b.npz
GPU の最大使用量も表示する（Andre で output_hidden_states を含めた推論が載るかの確認）。"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="qwen35_27b")
ap.add_argument("--device-map", default="cuda")
ap.add_argument("--n", type=int, default=16)
ap.add_argument("--layers", default="0,16,32,48,64")   # モデルごとに変える（0009 の config.yml の model_layers と同じ値）
ap.add_argument("--out")
ap.add_argument("--compare", nargs=2)
args = ap.parse_args()

if args.compare:
    a, b = np.load(args.compare[0]), np.load(args.compare[1])
    for k in a.files:
        x, y = a[k], b[k]
        cos = (x * y).sum(-1)  # どちらも L2 正規化済み
        print(f"{k}: shape {x.shape} max|diff| {np.abs(x - y).max():.2e} cos min {cos.min():.6f} mean {cos.mean():.6f}")
    sys.exit(0)

import pandas as pd
import torch
import torch.nn.functional as F
import yaml
from huggingface_hub import snapshot_download
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

project_root = Path(os.environ["PROJECT_ROOT"])
config = yaml.safe_load(open(Path(__file__).parent / "config.yml"))
config.update(config["alt_models"][args.model])
imgs = np.load(project_root / config["images_256"], mmap_mode="r")
model_dir = Path(snapshot_download(config["model_id"], revision=config["revision"]))
if args.device_map == "cuda":
    model = AutoModelForImageTextToText.from_pretrained(model_dir, dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda").eval()
else:
    model = AutoModelForImageTextToText.from_pretrained(model_dir, dtype=torch.bfloat16, attn_implementation="sdpa", device_map=args.device_map).eval()
    assert all(str(v) not in ("cpu", "disk") for v in model.hf_device_map.values()), model.hf_device_map
processor = AutoProcessor.from_pretrained(model_dir)
gemma = model.config.model_type.startswith("gemma")
image_token_id = processor.tokenizer.image_token_id if gemma else model.config.image_token_id
for k_, v_ in config.get("image_processor", {}).items():
    assert hasattr(processor.image_processor, k_), f"image_processor に {k_} が無い"
    setattr(processor.image_processor, k_, v_)
text = processor.apply_chat_template([{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": config["neutral_prompt"]}]}],
                                     tokenize=False, add_generation_prompt=True, **config.get("chat_kwargs", {}))
layers = [int(x) for x in args.layers.split(",")]
bs = 1 if config.get("moe") else config["batch_size"]
res = {f"L{l}": [] for l in layers}
for b0 in range(0, args.n, bs):
    idx = np.arange(b0, min(b0 + bs, args.n))
    batch = [Image.fromarray(imgs[i]).resize((config["size"], config["size"]), Image.BICUBIC) for i in idx]
    inp = processor(text=[text] * len(idx), images=[[b] for b in batch] if gemma else batch,
                    return_tensors="pt").to(model.device)
    with torch.inference_mode():
        out = model(**inp, output_hidden_states=True)
    pos = (inp["input_ids"][0] == image_token_id).nonzero()[:, 0]
    for l in layers:
        hs = out.hidden_states[l]
        res[f"L{l}"].append(F.normalize(hs[:, pos.to(hs.device)].float(), dim=-1).half().float().cpu().numpy())
    del out
np.savez(args.out, **{k: np.concatenate(v) for k, v in res.items()})
peak = [torch.cuda.max_memory_allocated(i) / 1e9 for i in range(torch.cuda.device_count())]
print(f"saved {args.out}; GPU {torch.cuda.get_device_name(0)} x{torch.cuda.device_count()}; peak GB {[round(p, 1) for p in peak]}; "
      f"device_map {sorted(set(map(str, getattr(model, 'hf_device_map', {'': 'cuda'}).values())))}")
