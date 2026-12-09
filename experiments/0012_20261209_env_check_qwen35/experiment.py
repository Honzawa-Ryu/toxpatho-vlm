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
    ap.add_argument("--structure", action="store_true", help="指示文による画像トークンの不変性と、トークンの並び（行優先）だけを確かめる")
    ap.add_argument("--diagnose", action="store_true",
                    help="答えの位置の上位トークン（Yes/No の確率の合計が低い理由）と、patch_embed の出力での並びを確かめる")
    args = ap.parse_args()
    config = yaml.safe_load(open(Path(__file__).parent / "config.yml"))
    c4 = yaml.safe_load(open(project_root / config["models_from"]))
    m = c4["alt_models"][args.model]
    variant_key = f"{args.model}__{platform.machine()}" + ("__structure" if args.structure else "") + ("__diagnose" if args.diagnose else "")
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
    if args.diagnose:
        diagnose(model, processor, chat, prompts, ck, config, project_root, run_dir, res, log, answer)
        complete_run(run_dir)
        return
    if args.structure:
        structure_checks(model, processor, chat, prompts, ck, config, project_root, run_dir, res, log)
        complete_run(run_dir)
        return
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


def structure_checks(model, processor, chat, prompts, ck, config, project_root, run_dir, res, log):
    """0001 と同じ 2 つの確認を Qwen3.5 で行う。
    (1) 画像は指示文より前なので、指示文を変えても画像トークンの状態は変わらないはず（0004 は最初の指示文、0006 は中立の指示文から取る）。
    (2) 既知の位置に黒い正方形を置くと、層 0 で最も変わるトークンがその位置（行優先の並び）になるはず（0008 の格子の前提）。"""
    import torch
    from PIL import Image

    imgs = np.load(project_root / config["images_256"], mmap_mode="r")
    size = config["size"]
    n_layers = model.config.text_config.num_hidden_layers
    layers = sorted({int(round(x)) for x in np.linspace(0, n_layers, 5)})

    def forward(img, prompt):
        inp = processor(text=[chat(prompt, **ck)], images=[img], return_tensors="pt").to("cuda")
        with torch.inference_mode():
            out = model(**inp, output_hidden_states=True)
        pos = (inp["input_ids"][0] == model.config.image_token_id).nonzero()[:, 0]
        return out, pos, inp["image_grid_thw"][0].tolist()

    consistency = []
    for i in np.linspace(0, len(imgs) - 1, config["n_structure_patches"]).round().astype(int):
        img = Image.fromarray(imgs[i]).resize((size, size), Image.BICUBIC)
        a, pa, _ = forward(img, prompts["mitosis"])
        b, pb, _ = forward(img, prompts["neutral"])
        assert torch.equal(pa, pb), "画像トークンの位置が指示文で変わった"
        for l in layers:
            ha, hb = a.hidden_states[l][0, pa].float(), b.hidden_states[l][0, pb].float()
            consistency.append({"row": int(i), "layer": l, "max_abs_diff": (ha - hb).abs().max().item(),
                                "max_abs": ha.abs().max().item(),
                                "min_cos": torch.nn.functional.cosine_similarity(ha, hb, -1).min().item()})
        del a, b
    C = pd.DataFrame(consistency)
    C.to_csv(run_dir / "prompt_consistency.csv", index=False)

    base = Image.fromarray(imgs[0]).resize((size, size), Image.BICUBIC)
    out0, pos0, thw = forward(base, prompts["neutral"])
    g = int(thw[1]) // 2  # 2×2 をまとめた後の 1 辺のトークン数
    edges = np.round(np.linspace(0, size, g + 1)).astype(int)
    h0 = out0.hidden_states[0][0, pos0].float()
    order = []
    for r, c in [(0, 0), (0, g - 1), (g - 1, 0), (g // 2, g // 3), (g - 1, g - 1)]:
        arr = np.asarray(base).copy()
        arr[edges[r]:edges[r + 1], edges[c]:edges[c + 1]] = 0
        out1, pos1, _ = forward(Image.fromarray(arr), prompts["neutral"])
        k = int((out1.hidden_states[0][0, pos1].float() - h0).norm(dim=-1).argmax())
        order.append({"square_rc": [r, c], "argmax_token": k, "argmax_rc_rowmajor": [k // g, k % g], "match": [k // g, k % g] == [r, c]})
    res.update({"structure_layers": layers, "grid": g,
                "prompt_consistency_max_abs_diff_by_layer": C.groupby("layer")["max_abs_diff"].max().to_dict(),
                "prompt_consistency_min_cos_by_layer": C.groupby("layer")["min_cos"].min().to_dict(),
                "order_checks": order, "order_all_match": all(o["match"] for o in order)})
    (run_dir / "results.json").write_text(json.dumps(res, indent=2, ensure_ascii=False, default=float))
    log.info(json.dumps(res, ensure_ascii=False, default=float))


def diagnose(model, processor, chat, prompts, ck, config, project_root, run_dir, res, log, answer):
    """(1) 思考モードを切ったときの答えの位置の上位トークン。Yes/No 以外にどこへ確率が乗っているか。
    (2) トークンの並び: 視覚エンコーダは全ブロックが画像全体への attention なので、層 0 で最も変わるトークンは正方形の位置を指さないことがある。
        局所的な patch_embed（16 px の畳み込み）の出力で、2×2 をまとめる単位（連続する 4 行）ごとに変化を足し、行優先の位置と比べる。
        あわせて層 0 での、正方形の位置のトークンの変化の順位を記録する。"""
    import torch
    from PIL import Image

    imgs = np.load(project_root / config["images_256"], mmap_mode="r")
    size, k = config["size"], config["diagnose_top_k"]
    tok = processor.tokenizer
    rows = []
    for b0, i in enumerate(np.linspace(0, len(imgs) - 1, config["n_patches"]).round().astype(int)):
        img = Image.fromarray(imgs[i]).resize((size, size), Image.BICUBIC)
        for p in ("mitosis", "single_cell_necrosis"):
            inp = processor(text=[chat(prompts[p], **ck)], images=[img], return_tensors="pt").to("cuda")
            with torch.inference_mode():
                logits = model(**inp).logits[:, -1]
            _, mass = answer(logits)
            top = torch.topk(torch.softmax(logits.float(), -1)[0], k)
            for r, (v, j) in enumerate(zip(top.values.tolist(), top.indices.tolist())):
                rows.append({"row": int(i), "prompt": p, "yes_no_mass": float(mass[0]), "rank": r, "token_id": j, "token": tok.decode([j]), "prob": v})
    T = pd.DataFrame(rows)
    T.to_csv(run_dir / "top_tokens.csv", index=False)
    agg = (T.groupby(["prompt", "token"])["prob"].sum() / config["n_patches"]).rename("mean_prob").reset_index()
    res["top_tokens_mean_prob"] = {p: d.sort_values("mean_prob", ascending=False).head(k).set_index("token")["mean_prob"].round(4).to_dict()
                                   for p, d in agg.groupby("prompt")}

    captured = {}
    h = model.model.visual.patch_embed.register_forward_hook(lambda m, a, o: captured.__setitem__("pe", o.detach().float()))
    base = Image.fromarray(imgs[0]).resize((size, size), Image.BICUBIC)

    def run(img):
        inp = processor(text=[chat(prompts["neutral"], **ck)], images=[img], return_tensors="pt").to("cuda")
        with torch.inference_mode():
            out = model(**inp, output_hidden_states=True)
        pos = (inp["input_ids"][0] == model.config.image_token_id).nonzero()[:, 0]
        return captured["pe"], out.hidden_states[0][0, pos].float(), inp["image_grid_thw"][0].tolist()

    pe0, h0, thw = run(base)
    g = int(thw[1]) // 2
    edges = np.round(np.linspace(0, size, g + 1)).astype(int)
    order = []
    for r, c in [(0, 0), (0, g - 1), (g - 1, 0), (g // 2, g // 3), (g - 1, g - 1), (3, 11), (12, 4)]:
        arr = np.asarray(base).copy()
        arr[edges[r]:edges[r + 1], edges[c]:edges[c + 1]] = 0
        pe1, h1, _ = run(Image.fromarray(arr))
        dpe = (pe1 - pe0).norm(dim=-1).reshape(-1, 4).sum(-1)
        dl0 = (h1 - h0).norm(dim=-1)
        kpe, want = int(dpe.argmax()), r * g + c
        order.append({"square_rc": [r, c], "patch_embed_argmax_rc": [kpe // g, kpe % g], "patch_embed_match": kpe == want,
                      "layer0_argmax_rc": [int(dl0.argmax()) // g, int(dl0.argmax()) % g],
                      "layer0_rank_of_square": int((dl0 > dl0[want]).sum()), "layer0_ratio_square_to_max": float(dl0[want] / dl0.max())})
    h.remove()
    res.update({"grid": g, "order_checks_diagnose": order, "patch_embed_order_all_match": all(o["patch_embed_match"] for o in order)})
    (run_dir / "results.json").write_text(json.dumps(res, indent=2, ensure_ascii=False, default=float))
    log.info(json.dumps(res, ensure_ascii=False, default=float))


if __name__ == "__main__":
    main()
