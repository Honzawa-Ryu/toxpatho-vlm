"""0012 Qwen3.5 の取得と環境の確認（候補トークン、思考モード、画像トークンの格子、層、速度、メモリ）。"""
import argparse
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


def main() -> None:
    project_root = Path(os.environ["PROJECT_ROOT"])
    sys.path.insert(0, str(project_root))
    from lib.output_utils import complete_run, get_run_dir, write_run_metadata

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="0004 の alt_models の名前（qwen35_9b / qwen35_27b）")
    args = ap.parse_args()
    config = yaml.safe_load(open(Path(__file__).parent / "config.yml"))
    c4 = yaml.safe_load(open(project_root / config["models_from"]))
    m = c4["alt_models"][args.model]
    variant_key = f"{args.model}__{platform.machine()}"
    run_dir = Path(get_run_dir(project_root, __file__, variant_key, output_root=os.environ.get("OUTPUT_ROOT")))
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(run_dir / "experiment.log")])
    log = logging.getLogger()
    write_run_metadata(run_dir, exp_name=os.environ["EXP_NAME"], variant_key=variant_key)

    import torch
    import transformers
    from huggingface_hub import snapshot_download
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor

    torch.manual_seed(config["seed"])
    res = {"model": args.model, "model_id": m["model_id"], "arch": platform.machine(),
           "transformers": transformers.__version__, "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0)}
    t0 = time.time()
    model_dir = Path(snapshot_download(m["model_id"], revision=m["revision"]))
    res["download_s"] = time.time() - t0
    processor = AutoProcessor.from_pretrained(model_dir)
    tok = processor.tokenizer
    res["yes_decoded"] = [tok.decode([i]) for i in m["yes_ids"]]
    res["no_decoded"] = [tok.decode([i]) for i in m["no_ids"]]
    res["ids_match"] = res["yes_decoded"] == config["expected_yes"] and res["no_decoded"] == config["expected_no"]
    log.info(json.dumps(res, ensure_ascii=False))
    assert res["ids_match"], res

    t0 = time.time()
    model = AutoModelForImageTextToText.from_pretrained(model_dir, dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda").eval()
    res["load_s"] = time.time() - t0
    tc = model.config.text_config
    res["n_layers"], res["hidden"], res["image_token_id"] = tc.num_hidden_layers, tc.hidden_size, model.config.image_token_id

    def chat(prompt, with_image=True, **kw):
        content = ([{"type": "image"}] if with_image else []) + [{"type": "text", "text": prompt}]
        return processor.apply_chat_template([{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True, **kw)

    yes_t, no_t = torch.tensor(m["yes_ids"], device="cuda"), torch.tensor(m["no_ids"], device="cuda")

    def answer(logits):
        lp = torch.log_softmax(logits.float(), -1)
        s = torch.logsumexp(lp[:, yes_t], -1) - torch.logsumexp(lp[:, no_t], -1)
        mass = lp[:, yes_t].exp().sum(-1) + lp[:, no_t].exp().sum(-1)
        return s.cpu().numpy(), mass.cpu().numpy()

    prompts = c4["prompts"]
    ck = m.get("chat_kwargs", {})
    res["prompt_tail"] = chat(prompts["mitosis"], **ck)[-80:]
    imgs = np.load(project_root / config["images_256"], mmap_mode="r")
    rows_idx = np.linspace(0, len(imgs) - 1, config["n_patches"]).round().astype(int)
    torch.cuda.reset_peak_memory_stats()
    rows, t_fw = [], 0.0
    for b0 in range(0, len(rows_idx), config["batch_size"]):
        idx = rows_idx[b0:b0 + config["batch_size"]]
        batch = [Image.fromarray(imgs[i]).resize((config["size"], config["size"]), Image.BICUBIC) for i in idx]
        for p in ("mitosis", "single_cell_necrosis"):
            for thinking in ((False, True) if b0 == 0 else (False,)):
                kw = ck if not thinking else {}
                inp = processor(text=[chat(prompts[p], **kw)] * len(idx), images=batch, return_tensors="pt").to("cuda")
                torch.cuda.synchronize(); t1 = time.time()
                with torch.inference_mode():
                    out = model(**inp, output_hidden_states=True)
                torch.cuda.synchronize()
                if not thinking:
                    t_fw += time.time() - t1
                s, ms = answer(out.logits[:, -1])
                n_img = int((inp["input_ids"][0] == model.config.image_token_id).sum())
                rows += [{"row": int(i), "prompt": p, "thinking_default": thinking, "score": float(a), "yes_no_mass": float(b)} for i, a, b in zip(idx, s, ms)]
                if b0 == 0 and not thinking:
                    res["n_image_tokens"] = n_img
                    res["image_grid_thw"] = inp["image_grid_thw"][0].tolist()
                    res["n_hidden_states"] = len(out.hidden_states)
                    res["hidden_shape"] = list(out.hidden_states[-1].shape)
                    res["seq_len"] = int(inp["input_ids"].shape[1])
                del out
    no_image = {}
    for p in ("mitosis", "single_cell_necrosis"):
        inp = processor(text=[chat(prompts[p], with_image=False, **ck)], return_tensors="pt").to("cuda")
        with torch.inference_mode():
            s, ms = answer(model(**inp).logits[:, -1])
        no_image[p] = {"score": float(s[0]), "yes_no_mass": float(ms[0])}
    A = pd.DataFrame(rows)
    A.to_csv(run_dir / "per_patch.csv", index=False)
    main_ = A[~A.thinking_default]
    res.update({"no_image": no_image, "sec_per_patch_per_prompt": t_fw / (2 * len(rows_idx)),
                "peak_mem_gb": torch.cuda.max_memory_allocated() / 2**30,
                "yes_no_mass_min": main_.groupby("prompt")["yes_no_mass"].min().to_dict(),
                "yes_no_mass_median": main_.groupby("prompt")["yes_no_mass"].median().to_dict(),
                "frac_yes": main_.groupby("prompt")["score"].apply(lambda x: float((x > 0).mean())).to_dict(),
                "score_std": main_.groupby("prompt")["score"].std().to_dict(),
                "thinking_default_mass_median": A[A.thinking_default].groupby("prompt")["yes_no_mass"].median().to_dict()})
    (run_dir / "results.json").write_text(json.dumps(res, indent=2, ensure_ascii=False, default=float))
    log.info(json.dumps(res, ensure_ascii=False, default=float))
    complete_run(run_dir)


if __name__ == "__main__":
    main()
