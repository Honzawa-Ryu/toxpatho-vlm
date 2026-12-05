"""0001 環境の確認: Qwen2.5-VL-7B を 0010 のパッチ数枚に当て、回答スコア・トークンの格子・指示文の影響・速度を記録する。

学習・評価はしない。holdout は読まない（0010 は dev だけ）。variant_key はアーキテクチャ（x86_64 / aarch64）。
"""
import json
import logging
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


def _get_project_root() -> Path:
    project_root = os.environ.get("PROJECT_ROOT")
    if not project_root:
        print("Error: PROJECT_ROOT is not set. Run via run_slurm.sh.", file=sys.stderr)
        sys.exit(1)
    return Path(project_root)


def setup_logger(run_dir: Path, name: str) -> logging.Logger:
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    for h in (logging.StreamHandler(sys.stdout), logging.FileHandler(run_dir / "experiment.log")):
        h.setFormatter(fmt)
        logger.addHandler(h)
    return logger


def read_patch(row) -> "Image.Image":
    import openslide

    s = int(row["patch_size_level0"])
    with openslide.OpenSlide(row["wsi_file"]) as ws:
        return ws.read_region((int(row["x"]), int(row["y"])), 0, (s, s)).convert("RGB")


def main() -> None:
    project_root = _get_project_root()
    sys.path.insert(0, str(project_root))
    from lib.output_utils import complete_run, get_run_dir, write_run_metadata

    import torch
    from huggingface_hub import snapshot_download
    from PIL import Image
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    exp_name = os.environ["EXP_NAME"]
    variant_key = platform.machine()
    run_dir = get_run_dir(project_root, __file__, variant_key, output_root=os.environ.get("OUTPUT_ROOT"))
    log = setup_logger(run_dir, exp_name)
    cfg = yaml.safe_load((Path(__file__).parent / "config.yml").read_text())
    write_run_metadata(run_dir, exp_name=exp_name, variant_key=variant_key)
    torch.manual_seed(cfg["seed"])

    env = {
        "machine": platform.machine(), "node": platform.node(), "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda, "cuda_available": torch.cuda.is_available(),
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "capability": list(torch.cuda.get_device_capability(0)) if torch.cuda.is_available() else None,
    }
    import transformers
    env["transformers"] = transformers.__version__
    log.info(f"env: {env}")

    # --- パッチ（0010 の dev パッチ集合から課題ごとに数枚）---
    P = pd.read_parquet(cfg["patches"])
    rng = np.random.default_rng(cfg["seed"])
    picks = []
    for task, n in cfg["n_per_task"].items():
        ii = np.where(P[f"task__{task}"].to_numpy())[0]
        for i in rng.choice(ii, n, replace=False):
            picks.append((task, int(i)))
    patches = [(task, i, read_patch(P.iloc[i])) for task, i in picks]
    log.info(f"patches: {[(t, i) for t, i, _ in patches]}")

    # --- モデル（revision は snapshot のディレクトリ名で記録）---
    t0 = time.time()
    model_dir = Path(snapshot_download(cfg["model_id"]))
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_dir, torch_dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda").eval()
    processor = AutoProcessor.from_pretrained(model_dir)
    tok = processor.tokenizer
    load_s = time.time() - t0
    image_token_id = model.config.image_token_id
    n_layers = model.config.num_hidden_layers if hasattr(model.config, "num_hidden_layers") else model.config.text_config.num_hidden_layers
    log.info(f"model: {model_dir.name}, layers {n_layers}, load {load_s:.1f}s")

    def single_token_ids(variants):
        out = {}
        for v in variants:
            ids = tok.encode(v, add_special_tokens=False)
            if len(ids) == 1:
                out[v] = ids[0]
        return out

    yes_ids, no_ids = single_token_ids(cfg["yes_variants"]), single_token_ids(cfg["no_variants"])
    log.info(f"yes ids {yes_ids}, no ids {no_ids}")
    yes_t = torch.tensor(sorted(set(yes_ids.values())), device="cuda")
    no_t = torch.tensor(sorted(set(no_ids.values())), device="cuda")

    def forward(img, prompt):
        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[text], images=[img], return_tensors="pt").to("cuda")
        torch.cuda.synchronize()
        t = time.time()
        with torch.inference_mode():
            out = model(**inputs, output_hidden_states=True)
        torch.cuda.synchronize()
        ids = inputs["input_ids"][0]
        img_pos = (ids == image_token_id).nonzero()[:, 0]
        return out, img_pos, inputs["image_grid_thw"][0].tolist(), time.time() - t

    def score(logits):
        lp = torch.log_softmax(logits.float(), -1)
        s = (torch.logsumexp(lp[yes_t], 0) - torch.logsumexp(lp[no_t], 0)).item()
        mass = (lp[yes_t].exp().sum() + lp[no_t].exp().sum()).item()
        top = torch.topk(lp, cfg["top_k_log"])
        return s, mass, [(tok.decode([int(i)]), round(float(v.exp()), 4)) for v, i in zip(top.values, top.indices)]

    torch.cuda.reset_peak_memory_stats()
    rows, consistency, grid = [], [], {}
    for size in cfg["image_sizes"]:
        for task, i, im in patches:
            img = im.resize((size, size), Image.BICUBIC)
            outs = {}
            for pname in ("mitosis", "single_cell_necrosis", "neutral"):
                out, img_pos, thw, dt = forward(img, cfg["prompts"][pname])
                outs[pname] = (out, img_pos)
                s, mass, top = score(out.logits[0, -1])
                grid[size] = {"image_grid_thw": thw, "n_image_tokens": int(len(img_pos))}
                rows.append({"size": size, "task": task, "row": i, "prompt": pname, "score": s, "yes_no_mass": mass,
                             "top": json.dumps(top, ensure_ascii=False), "forward_s": dt, "seq_len": int(out.logits.shape[1])})
            # 指示文を変えても、画像トークンの状態（画像は指示文より前）が同じか
            a, pa = outs["mitosis"]
            b, pb = outs["neutral"]
            assert torch.equal(pa, pb), "画像トークンの位置が指示文で変わった"
            for l in [0] + cfg["layers_to_compare"]:
                ha, hb = a.hidden_states[l][0, pa].float(), b.hidden_states[l][0, pb].float()
                consistency.append({"size": size, "row": i, "layer": l, "max_abs_diff": (ha - hb).abs().max().item(),
                                    "min_cos": torch.nn.functional.cosine_similarity(ha, hb, -1).min().item()})
            del outs, a, b
            torch.cuda.empty_cache()

    # --- トークンの並び: 既知の位置に黒い正方形を置き、層 0（視覚側の出力）で最も変わるトークンを見る ---
    order_checks = []
    base_task, base_i, base_im = next(p for p in patches if p[0] == "parenchyma")
    for size in cfg["image_sizes"]:
        g = size // 28
        base = base_im.resize((size, size), Image.BICUBIC)
        out0, pos0, _, _ = forward(base, cfg["prompts"]["neutral"])
        h0 = out0.hidden_states[0][0, pos0].float()
        for (r, c) in [(0, 0), (0, g - 1), (g - 1, 0), (g // 2, g // 3), (g - 1, g - 1)]:
            arr = np.asarray(base).copy()
            arr[r * 28:(r + 1) * 28, c * 28:(c + 1) * 28] = 0
            out1, pos1, _, _ = forward(Image.fromarray(arr), cfg["prompts"]["neutral"])
            d = (out1.hidden_states[0][0, pos1].float() - h0).norm(dim=-1)
            k = int(d.argmax())
            order_checks.append({"size": size, "grid": g, "square_rc": [r, c], "argmax_token": k,
                                 "argmax_rc_rowmajor": [k // g, k % g], "match": [k // g, k % g] == [r, c]})
        del out0
        torch.cuda.empty_cache()

    df = pd.DataFrame(rows)
    df.to_csv(run_dir / "scores.csv", index=False)
    pd.DataFrame(consistency).to_csv(run_dir / "prompt_consistency.csv", index=False)
    res = {
        "env": env, "model_id": cfg["model_id"], "revision": model_dir.name, "n_layers": int(n_layers),
        "load_s": load_s, "peak_mem_gb": torch.cuda.max_memory_allocated() / 1e9,
        "yes_ids": yes_ids, "no_ids": no_ids, "grid": {str(k): v for k, v in grid.items()},
        "forward_s_median": df.groupby("size")["forward_s"].median().to_dict(),
        "yes_no_mass": df[df.prompt != "neutral"].groupby("size")["yes_no_mass"].describe()[["min", "50%"]].to_dict(),
        "score_by_task_prompt": df[df.prompt != "neutral"].groupby(["size", "prompt", "task"])["score"].mean().round(3).to_dict(),
        "prompt_consistency_max_abs_diff": float(pd.DataFrame(consistency)["max_abs_diff"].max()),
        "token_order_checks": order_checks,
    }
    res["score_by_task_prompt"] = {"|".join(map(str, k)): v for k, v in res["score_by_task_prompt"].items()}
    res["yes_no_mass"] = {f"{s}|{size}": v for s, d in res["yes_no_mass"].items() for size, v in d.items()}
    (run_dir / "results.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
    log.info(json.dumps(res, ensure_ascii=False))
    complete_run(run_dir)


if __name__ == "__main__":
    main()
