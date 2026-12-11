"""0004 回答スコアとまとめた内部表現の抽出（Qwen2.5-VL-7B、dev 9,710 枚）。

docs/preregistration.md の 1〜3 節に従う。学習・評価はしない。holdout は読まない。
画像は指示文より前に置くので、画像トークンの状態は指示文によらない（0001 で確認）。画像トークンの平均・最大は最初の指示文の順伝播から取る。
"""
import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

FORMAT_SUFFIX = " Respond with only one word: Yes or No."  # 事前登録 1 節（2026-12-11）と同じ文


def main() -> None:
    project_root = Path(os.environ["PROJECT_ROOT"])
    sys.path.insert(0, str(project_root))
    from lib.output_utils import complete_run, get_run_dir, write_run_metadata

    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, required=True)
    ap.add_argument("--model", default="", help="config の alt_models の名前（空なら主の Qwen2.5-VL-7B）")
    # 以下は 2026-12-11 追加（事前登録 1 節「各モデルを既定の条件で比べる」）。既定では今までと同じ動き
    ap.add_argument("--format", choices=["default", "on", "off"], default="default",
                    help="書式の指示: default は config の format_suffix に従う。on は FORMAT_SUFFIX を足す（Qwen3.5-27B の副）、off は足さない（Gemma 3 系の副）")
    ap.add_argument("--max-soft-tokens", type=int, default=0, help="Gemma 4 系の視覚トークンの上限の上書き（MedGemma 2 の主は 1120）")
    ap.add_argument("--part", default="", help="行を分けて流すとき k/n（例 0/2）。出力は __part<k>of<n> に書き、merge_parts.py でつなぐ")
    args = ap.parse_args()

    config = yaml.safe_load(open(Path(__file__).parent / "config.yml"))
    if args.model:
        config.update(config["alt_models"][args.model])
    has_fmt = "format_suffix" in config
    suffix = {"default": config.get("format_suffix", ""), "on": FORMAT_SUFFIX, "off": ""}[args.format]
    if args.max_soft_tokens:
        config["image_processor"] = {**config.get("image_processor", {}), "max_soft_tokens": args.max_soft_tokens}
    variant_key = f"{args.model}__size{args.size}" if args.model else f"size{args.size}"
    variant_key += (f"__mst{args.max_soft_tokens}" if args.max_soft_tokens else "")
    variant_key += {"default": "", "on": "" if has_fmt else "__fmt", "off": "__nofmt" if has_fmt else ""}[args.format]
    if args.part:
        k_part, n_part = map(int, args.part.split("/"))
        variant_key += f"__part{k_part}of{n_part}"
    run_dir = Path(get_run_dir(project_root, __file__, variant_key, output_root=os.environ.get("OUTPUT_ROOT")))
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(run_dir / "experiment.log")])
    log = logging.getLogger()
    write_run_metadata(run_dir, exp_name=os.environ["EXP_NAME"], variant_key=variant_key)

    import torch
    from huggingface_hub import snapshot_download
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor

    torch.manual_seed(config["seed"])
    K = pd.read_parquet(config["patches"])
    imgs = np.load(project_root / config["images_256"], mmap_mode="r")
    assert len(imgs) == len(K)
    N_all = len(K)
    rows_all = np.arange(N_all)
    if args.part:  # 連続した範囲に分ける
        rows_all = np.array_split(rows_all, n_part)[k_part]
        K = K.iloc[rows_all].reset_index(drop=True)
    N = len(K)
    K[["slide_id", "patch_idx", "compound"] + [c for c in K.columns if c.startswith("task__")]].to_parquet(run_dir / "index.parquet", index=False)

    model_dir = Path(snapshot_download(config["model_id"], revision=config["revision"]))
    model = AutoModelForImageTextToText.from_pretrained(
        model_dir, dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda").eval()
    processor = AutoProcessor.from_pretrained(model_dir)
    gemma = model.config.model_type.startswith("gemma")
    # Gemma 3 の model.config.image_token_id／processor.image_token_id は画像の開始記号を指すことがあるので、Gemma はトークナイザの画像トークンを使う（0014）
    image_token_id = processor.tokenizer.image_token_id if gemma else model.config.image_token_id
    for k_, v_ in config.get("image_processor", {}).items():
        assert hasattr(processor.image_processor, k_), f"image_processor に {k_} が無い"
        setattr(processor.image_processor, k_, v_)
    n_layers = model.config.text_config.num_hidden_layers if hasattr(model.config, "text_config") else model.config.num_hidden_layers
    L, D = n_layers + 1, model.config.text_config.hidden_size if hasattr(model.config, "text_config") else model.config.hidden_size
    yes_t = torch.tensor(config["yes_ids"], device="cuda")
    no_t = torch.tensor(config["no_ids"], device="cuda")
    log.info(f"model {model_dir.name}, L={L}, D={D}, N={N}, size={args.size}, format_suffix={suffix!r}, "
             f"image_processor={config.get('image_processor', {})}, moe={config.get('moe', False)}, part={args.part}")

    # 書式の指示は質問の指示文にだけ足す（中立の指示文には足さない）
    prompts = {p: (t if p == "neutral" else t + suffix) for p, t in config["prompts"].items()}
    # MoE は系列の形で画像トークンが変わるので、画像トークンの平均・最大は中立の指示文から取る（dense は最初の指示文。指示文によらない）
    img_prompt = "neutral" if config.get("moe") else next(iter(prompts))
    mm = {}
    for p in prompts:
        mm[f"last_{p}"] = np.lib.format.open_memmap(run_dir / f"last_{p}.npy", mode="w+", dtype=np.float16, shape=(N, L, D))
    mm["image_mean"] = np.lib.format.open_memmap(run_dir / "image_mean.npy", mode="w+", dtype=np.float16, shape=(N, L, D))
    mm["image_max"] = np.lib.format.open_memmap(run_dir / "image_max.npy", mode="w+", dtype=np.float16, shape=(N, L, D))

    def chat(prompt, with_image=True):
        content = ([{"type": "image"}] if with_image else []) + [{"type": "text", "text": prompt}]
        return processor.apply_chat_template([{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True,
                                             **config.get("chat_kwargs", {}))

    def answer(logits):
        lp = torch.log_softmax(logits.float(), -1)
        s = torch.logsumexp(lp[:, yes_t], -1) - torch.logsumexp(lp[:, no_t], -1)
        mass = lp[:, yes_t].exp().sum(-1) + lp[:, no_t].exp().sum(-1)
        return s.cpu().numpy(), mass.cpu().numpy()

    # 画像なしの回答スコア（対照。全パッチで同じ値になる）
    no_image = {}
    for p in ("mitosis", "single_cell_necrosis"):
        inp = processor(text=[chat(prompts[p], with_image=False)], return_tensors="pt").to("cuda")
        with torch.inference_mode():
            s, m = answer(model(**inp).logits[:, -1])
        no_image[p] = {"score": float(s[0]), "yes_no_mass": float(m[0])}
    log.info(f"no-image: {no_image}")

    rows = []
    bs = 1 if config.get("moe") else config["batch_size"]  # MoE は 1 パッチずつ
    t0 = time.time()
    n_img_tokens = None
    for b0 in range(0, N, bs):
        idx = np.arange(b0, min(b0 + bs, N))
        batch = [Image.fromarray(imgs[rows_all[i]]).resize((args.size, args.size), Image.BICUBIC) for i in idx]
        for p in prompts:
            inp = processor(text=[chat(prompts[p])] * len(idx), images=[[b] for b in batch] if gemma else batch,
                            return_tensors="pt").to("cuda")
            assert bool(inp["attention_mask"].all()), "バッチにパディングが入った"
            with torch.inference_mode():
                out = model(**inp, output_hidden_states=True)
            hs = torch.stack(out.hidden_states, 1)  # (B, L, T, D)
            mm[f"last_{p}"][idx] = hs[:, :, -1].to(torch.float16).cpu().numpy()
            if p == img_prompt:
                pos = (inp["input_ids"][0] == image_token_id).nonzero()[:, 0]
                assert all(torch.equal((inp["input_ids"][j] == image_token_id).nonzero()[:, 0], pos) for j in range(len(idx)))
                n_img_tokens = int(len(pos))
                h = hs[:, :, pos].float()
                mm["image_mean"][idx] = h.mean(2).to(torch.float16).cpu().numpy()
                mm["image_max"][idx] = h.amax(2).to(torch.float16).cpu().numpy()
            if p != "neutral":
                s, m = answer(out.logits[:, -1])
                rows += [{"row": int(rows_all[i]), "prompt": p, "score": float(si), "yes_no_mass": float(mi)} for i, si, mi in zip(idx, s, m)]
            del out, hs
        if b0 // bs % 100 == 0:
            el = time.time() - t0
            log.info(f"{b0 + len(idx)}/{N}  {el:.0f}s  eta {el / (b0 + len(idx)) * (N - b0 - len(idx)):.0f}s")

    for a in mm.values():
        a.flush()
    A = pd.DataFrame(rows)
    A.to_parquet(run_dir / "answer_scores.parquet", index=False)
    import transformers
    res = {"model_id": config["model_id"], "revision": model_dir.name, "transformers": transformers.__version__,
           "venv_flavor": os.environ.get("VENV_FLAVOR", ""), "size": args.size, "n_patches": N, "part": args.part,
           "rows": [int(rows_all[0]), int(rows_all[-1]) + 1], "format_suffix": suffix, "image_processor": config.get("image_processor", {}),
           "batch_size": bs, "image_mean_from": img_prompt,
           "n_layers_incl_embedding": L, "hidden": D, "n_image_tokens": n_img_tokens, "elapsed_s": time.time() - t0,
           "no_image": no_image,
           "yes_no_mass_median": A.groupby("prompt")["yes_no_mass"].median().astype(float).to_dict(),
           "yes_no_mass_lt_0.9": A.groupby("prompt")["yes_no_mass"].apply(lambda x: float((x < 0.9).mean())).to_dict(),
           "frac_answer_yes": A.groupby("prompt")["score"].apply(lambda x: float((x > 0).mean())).to_dict()}
    (run_dir / "results.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
    log.info(json.dumps(res, ensure_ascii=False))
    complete_run(run_dir)


if __name__ == "__main__":
    main()
