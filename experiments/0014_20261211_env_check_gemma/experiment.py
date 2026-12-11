"""0014 Gemma 系 4 モデルの環境の確認（候補トークン、Yes/No の確率の合計、画像トークンの格子、指示文による不変性、並び、速度、メモリ）。
0012（Qwen3.5）の本体・--structure・--diagnose を 1 回で行う。確かめることと通過の基準は config.yml の頭と事前登録 1 節。"""
import argparse
import json
import logging
import math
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
    ap.add_argument("--model", required=True, help="0004 の alt_models の名前（medgemma2_26b_a4b / gemma4_26b_a4b / medgemma_27b / gemma3_27b）")
    ap.add_argument("--limit", type=int, default=0, help="動作確認用に (b) のパッチ数を減らす（0 = config の n_patches）")
    ap.add_argument("--max-soft-tokens", type=int, default=0,
                    help="Gemma 4 系の視覚トークンの上限を上書きして (b) だけ測る（MedGemma 2 の 1120。0004・0005 の主の条件）")
    args = ap.parse_args()
    config = yaml.safe_load(open(Path(__file__).parent / "config.yml"))
    c4 = yaml.safe_load(open(project_root / config["models_from"]))
    m = c4["alt_models"][args.model]
    if args.max_soft_tokens:
        m = {**m, "image_processor": {**m.get("image_processor", {}), "max_soft_tokens": args.max_soft_tokens}}
    variant_key = (f"{args.model}__{platform.machine()}" + (f"__mst{args.max_soft_tokens}" if args.max_soft_tokens else "")
                   + (f"__smoke{args.limit}" if args.limit else ""))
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
    res = {"model": args.model, "model_id": m["model_id"], "revision": m["revision"], "arch": platform.machine(),
           "transformers": transformers.__version__, "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0)}
    model_dir = Path(snapshot_download(m["model_id"], revision=m["revision"]))
    processor = AutoProcessor.from_pretrained(model_dir)
    # 画像の前処理の上書き（Gemma 4 系の max_soft_tokens。0013 と同じ書き方）。無い属性は止める
    for k_, v_ in m.get("image_processor", {}).items():
        assert hasattr(processor.image_processor, k_), f"image_processor に {k_} が無い"
        setattr(processor.image_processor, k_, v_)
    res["image_processor_overrides"] = m.get("image_processor", {})

    # (a) 候補トークン: 文字列が 1 トークンで、decode で同じ文字列に戻るものだけ使う
    tok = processor.tokenizer
    cand = {}
    for side in ("yes", "no"):
        rows = []
        for s in config[f"expected_{side}"]:
            ids = tok.encode(s, add_special_tokens=False)
            ok = len(ids) == 1 and tok.decode(ids) == s
            rows.append({"string": s, "ids": ids, "decoded": tok.decode(ids), "used": ok})
        cand[side] = rows
    yes_ids = [r["ids"][0] for r in cand["yes"] if r["used"]]
    no_ids = [r["ids"][0] for r in cand["no"] if r["used"]]
    assert len(set(yes_ids + no_ids)) == len(yes_ids) + len(no_ids), "候補トークンの id が重複した"
    res.update({"candidates": cand, "yes_ids": yes_ids, "no_ids": no_ids,
                "n_excluded_candidates": sum(not r["used"] for side in cand.values() for r in side)})
    log.info(json.dumps(res, ensure_ascii=False))
    assert yes_ids and no_ids, "使える候補トークンが無い"

    t0 = time.time()
    model = AutoModelForImageTextToText.from_pretrained(model_dir, dtype=torch.bfloat16, attn_implementation="sdpa", device_map="cuda").eval()
    res["load_s"] = time.time() - t0
    family = model.config.model_type
    assert family in ("gemma3", "gemma4"), family
    tc = model.config.text_config
    img_tok = tok.image_token_id  # Gemma 3 の processor.image_token_id は画像の開始記号（boi）を指すので、トークナイザの画像トークンを使う
    res.update({"family": family, "n_layers": tc.num_hidden_layers, "hidden": tc.hidden_size, "image_token_id": img_tok})

    ck = m.get("chat_kwargs", {})
    prompts = c4["prompts"]

    def chat(prompt, with_image=True, **kw):
        content = ([{"type": "image"}] if with_image else []) + [{"type": "text", "text": prompt}]
        return processor.apply_chat_template([{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True, **kw)

    def encode(prompt, images, **kw):
        # 画像は 1 文に 1 枚（入れ子のリストで渡す）
        inp = processor(text=[chat(prompt, **kw)] * len(images), images=[[im] for im in images], return_tensors="pt").to("cuda")
        assert bool(inp["attention_mask"].all()), "バッチにパディングが入った（1 枚ずつと値がずれ得る）"
        return inp

    yes_t, no_t = torch.tensor(yes_ids, device="cuda"), torch.tensor(no_ids, device="cuda")

    def answer(logits):
        lp = torch.log_softmax(logits.float(), -1)
        s = torch.logsumexp(lp[:, yes_t], -1) - torch.logsumexp(lp[:, no_t], -1)
        mass = lp[:, yes_t].exp().sum(-1) + lp[:, no_t].exp().sum(-1)
        return s.cpu().numpy(), mass.cpu().numpy(), lp

    imgs = np.load(project_root / config["images_256"], mmap_mode="r")
    size = config["size"]

    def load(i):
        return Image.fromarray(imgs[i]).resize((size, size), Image.BICUBIC)

    # (c) 格子: 画像トークンの数と、処理器が拡大した後の大きさ
    def grid_of(inp):
        n_img = int((inp["input_ids"][0] == img_tok).sum())
        g = math.isqrt(n_img)
        info = {"n_image_tokens": n_img, "grid_square": g * g == n_img, "g": g}
        if family == "gemma4":
            pos = inp["image_position_ids"][0]
            pos = pos[(pos >= 0).all(-1)]
            k = model.config.vision_config.pooling_kernel_size
            w, h = int(pos[:, 0].max()) + 1, int(pos[:, 1].max()) + 1
            ps = model.config.vision_config.patch_size
            info.update({"resized_hw": [h * ps, w * ps], "patch_px": ps, "pool_k": k, "token_grid_hw": [h // k, w // k]})
        else:
            hh, ww = inp["pixel_values"].shape[-2:]
            ps = model.config.vision_config.patch_size
            info.update({"resized_hw": [int(hh), int(ww)], "patch_px": ps, "pool_k": int(hh) // ps // g, "token_grid_hw": [g, g]})
        info["token_px_in_256"] = 256 / info["token_grid_hw"][1]
        return info

    # (b)(f) 本体: 64 パッチ × 2 指示文 × 書式の指示の有無。MoE のモデルは 1 パッチずつ流す
    bs = 1 if m.get("moe") else config["batch_size"]
    res["batch_size"] = bs
    rows_idx = np.linspace(0, len(imgs) - 1, config["n_patches"]).round().astype(int)
    if args.limit:
        rows_idx = rows_idx[:args.limit]
    torch.cuda.reset_peak_memory_stats()
    rows, tops, t_fw = [], [], 0.0
    res["prompt_tail"] = chat(prompts["mitosis"], **ck)[-120:]
    for b0 in range(0, len(rows_idx), bs):
        idx = rows_idx[b0:b0 + bs]
        batch = [load(i) for i in idx]
        for p, fmt in [(p, f) for p in ("mitosis", "single_cell_necrosis") for f in (False, True)]:
            # 思考モードの既定でも最初のバッチだけ見る（書式の指示なし。Gemma 3 系は思考モードが無いので回さない）
            for thinking in ((False, True) if (b0 == 0 and ck and not fmt) else (False,)):
                inp = encode(prompts[p] + (config["format_suffix"] if fmt else ""), batch, **({} if thinking else ck))
                torch.cuda.synchronize(); t1 = time.time()
                with torch.inference_mode():
                    out = model(**inp, output_hidden_states=not thinking)
                torch.cuda.synchronize()
                s, ms, lp = answer(out.logits[:, -1])
                rows += [{"row": int(i), "prompt": p, "format": fmt, "thinking_default": thinking, "score": float(a), "yes_no_mass": float(c)}
                         for i, a, c in zip(idx, s, ms)]
                if thinking:
                    continue
                t_fw += time.time() - t1
                top = torch.topk(lp.exp(), config["top_k"], dim=-1)
                for j, i in enumerate(idx):
                    for r, (v, t) in enumerate(zip(top.values[j].tolist(), top.indices[j].tolist())):
                        tops.append({"row": int(i), "prompt": p, "format": fmt, "rank": r, "token_id": t, "token": tok.decode([t]), "prob": v})
                if b0 == 0 and not fmt:
                    res.update(grid_of(inp))
                    res["n_hidden_states"] = len(out.hidden_states)
                    res["hidden_shape"] = list(out.hidden_states[-1].shape)
                    res["seq_len"] = int(inp["input_ids"].shape[1])
                del out
    no_image = {}
    for p in ("mitosis", "single_cell_necrosis"):
        inp = processor(text=[chat(prompts[p], with_image=False, **ck)], return_tensors="pt").to("cuda")
        with torch.inference_mode():
            s, ms, _ = answer(model(**inp).logits[:, -1])
        no_image[p] = {"score": float(s[0]), "yes_no_mass": float(ms[0])}
    A = pd.DataFrame(rows)
    A.to_csv(run_dir / "per_patch.csv", index=False)
    T = pd.DataFrame(tops)
    T.to_csv(run_dir / "top_tokens.csv", index=False)
    A["key"] = A.prompt + np.where(A.format, "|format", "")
    T["key"] = T.prompt + np.where(T.format, "|format", "")
    main_ = A[~A.thinking_default]
    agg = (T.groupby(["key", "token"])["prob"].sum() / len(rows_idx)).rename("mean_prob").reset_index()
    g_ = main_.groupby("key")
    med = g_["yes_no_mass"].median()
    # 書式の指示を足すかどうか（事前登録 1 節）: 足さない形の中央値がどちらかの指示文で 0.9 未満なら両方に足す。
    # 足した後の中央値が足す前より下がった指示文では、足さない形を主のままにする
    plain = {p: float(med[p]) for p in ("mitosis", "single_cell_necrosis")}
    fmt = {p: float(med[p + "|format"]) for p in plain}
    add = min(plain.values()) < 0.9
    res.update({"no_image": no_image, "sec_per_patch_per_prompt": t_fw / (4 * len(rows_idx)),
                "peak_mem_gb": torch.cuda.max_memory_allocated() / 2**30,
                "yes_no_mass_median": med.to_dict(),
                "yes_no_mass_min": g_["yes_no_mass"].min().to_dict(),
                "yes_no_mass_frac_below_0.9": g_["yes_no_mass"].apply(lambda x: float((x < 0.9).mean())).to_dict(),
                "frac_yes": g_["score"].apply(lambda x: float((x > 0).mean())).to_dict(),
                "score_std": g_["score"].std().to_dict(),
                "thinking_default_mass_median": A[A.thinking_default].groupby("prompt")["yes_no_mass"].median().to_dict(),
                "format_rule": {"add_format": add, "main_uses_format": {p: bool(add and fmt[p] >= plain[p]) for p in plain},
                                "median_plain": plain, "median_format": fmt},
                "top_tokens_mean_prob": {k: d.sort_values("mean_prob", ascending=False).head(config["top_k"]).set_index("token")["mean_prob"].round(4).to_dict()
                                         for k, d in agg.groupby("key")}})
    save(run_dir, res, log)
    if args.max_soft_tokens:  # 上限を上書きしたときは (b) だけ（格子が 16×16 でないので (d)(e) は 280 で見る）
        complete_run(run_dir)
        return

    # (d) 指示文を変えても画像トークンの状態が変わらない
    n = tc.num_hidden_layers
    layers = sorted({math.ceil(x * n - 0.5) for x in (0, 0.25, 0.5, 0.75, 1)})  # 四捨五入、端数 0.5 は浅い側
    cons = []
    for i in np.linspace(0, len(imgs) - 1, config["n_structure_patches"]).round().astype(int):
        img = load(i)
        a_in, b_in = encode(prompts["mitosis"], [img], **ck), encode(prompts["neutral"], [img], **ck)
        with torch.inference_mode():
            a, b = model(**a_in, output_hidden_states=True), model(**b_in, output_hidden_states=True)
        pa, pb = (a_in["input_ids"][0] == img_tok).nonzero()[:, 0], (b_in["input_ids"][0] == img_tok).nonzero()[:, 0]
        assert torch.equal(pa, pb), "画像トークンの位置が指示文で変わった"
        for l in layers:
            ha, hb = a.hidden_states[l][0, pa].float(), b.hidden_states[l][0, pb].float()
            cons.append({"row": int(i), "layer": l, "max_abs_diff": (ha - hb).abs().max().item(), "max_abs": ha.abs().max().item(),
                         "min_cos": torch.nn.functional.cosine_similarity(ha, hb, -1).min().item()})
        del a, b
    C = pd.DataFrame(cons)
    C.to_csv(run_dir / "prompt_consistency.csv", index=False)
    res.update({"structure_layers": layers,
                "prompt_consistency_min_cos_by_layer": C.groupby("layer")["min_cos"].min().to_dict(),
                "prompt_consistency_max_abs_diff_by_layer": C.groupby("layer")["max_abs_diff"].max().to_dict(),
                "prompt_invariant": bool(C["min_cos"].min() >= 0.999)})
    save(run_dir, res, log)

    # (e) 並び: 局所的な出力をトークンの単位で足したものと、層 0 の変化の順位
    name = "patch_embedder" if family == "gemma4" else "embeddings.patch_embedding"
    mods = [mod for nm, mod in model.named_modules() if nm.endswith(name)]
    assert len(mods) == 1, f"{name} が {len(mods)} 個"
    captured = {}
    hook = mods[0].register_forward_hook(lambda _m, _a, o: captured.__setitem__("pe", o.detach().float()))

    def run(img):
        inp = encode(prompts["neutral"], [img], **ck)
        with torch.inference_mode():
            out = model(**inp, output_hidden_states=True)
        pos = (inp["input_ids"][0] == img_tok).nonzero()[:, 0]
        return captured["pe"][0], out.hidden_states[0][0, pos].float(), inp

    def local_to_tokens(d, inp, g):
        """局所的な出力の変化 d をトークンの単位で足す。戻り値は行優先の (g*g,)。"""
        if family == "gemma4":  # d: (max_patches,)。image_position_ids の (x, y) から、プーリングと同じ式でトークンの番号を出す
            pos = inp["image_position_ids"][0]
            valid = (pos >= 0).all(-1)
            k = model.config.vision_config.pooling_kernel_size
            w = int(pos[valid, 0].max()) + 1
            kid = (pos[valid, 1] // k) * (w // k) + pos[valid, 0] // k
            return torch.zeros(g * g, device=d.device).index_add_(0, kid, d[valid])
        k = d.shape[0] // g  # Gemma 3: d は (64, 64) の格子。プロジェクタの平均プーリングと同じ k×k で足す
        return d.reshape(g, k, g, k).sum((1, 3)).flatten()

    base = load(0)
    pe0, h0, inp0 = run(base)
    g = res["g"]
    assert res["grid_square"] and g == 16, f"格子が 16×16 でない（{res['token_grid_hw']}）。正方形の位置を決め直す"
    edges = np.round(np.linspace(0, size, g + 1)).astype(int)
    order = []
    for r, c in config["order_squares"]:
        arr = np.asarray(base).copy()
        arr[edges[r]:edges[r + 1], edges[c]:edges[c + 1]] = 0
        pe1, h1, inp1 = run(Image.fromarray(arr))
        dpe = (pe1 - pe0).norm(dim=0 if family == "gemma3" else -1)
        dtok = local_to_tokens(dpe, inp1, g)
        dl0 = (h1 - h0).norm(dim=-1)
        want = r * g + c
        order.append({"square_rc": [r, c], "offdiag": r != c,
                      "local_argmax_rc": [int(dtok.argmax()) // g, int(dtok.argmax()) % g], "local_match": int(dtok.argmax()) == want,
                      "layer0_argmax_rc": [int(dl0.argmax()) // g, int(dl0.argmax()) % g],
                      "layer0_rank_of_square": int((dl0 > dl0[want]).sum()), "layer0_ratio_square_to_max": float(dl0[want] / dl0.max())})
    hook.remove()
    O = pd.DataFrame(order)
    top1 = O.layer0_rank_of_square == 0
    res.update({"order_checks": order,
                "order_local_all_match": bool(O.local_match.all()),
                "order_layer0_n_top1": int(top1.sum()), "order_layer0_n_top1_offdiag": int((top1 & O.offdiag).sum()),
                "order_layer0_max_rank": int(O.layer0_rank_of_square.max())})
    res["order_layer0_pass"] = (res["order_layer0_n_top1"] >= config["order_min_top1"]
                                and res["order_layer0_n_top1_offdiag"] >= config["order_min_top1_offdiag"]
                                and res["order_layer0_max_rank"] <= config["order_rank_max"])
    res["order_pass"] = res["order_local_all_match"] and res["order_layer0_pass"]

    # (g) Gemma 4 系: 視覚トークンの上限 1120 での格子（処理器だけ）
    if family == "gemma4":
        keep = processor.image_processor.max_soft_tokens
        processor.image_processor.max_soft_tokens = config["sensitivity_max_soft_tokens"]
        res["sensitivity_grid"] = grid_of(encode(prompts["mitosis"], [base], **ck))
        processor.image_processor.max_soft_tokens = keep

    res["pass"] = {"candidates_all_used": res["n_excluded_candidates"] == 0,
                   "yes_no_mass_median_ge_0.9_main": all((fmt if res["format_rule"]["main_uses_format"][p] else plain)[p] >= 0.9 for p in plain),
                   "prompt_invariant": res["prompt_invariant"], "order": res["order_pass"]}
    save(run_dir, res, log)
    complete_run(run_dir)


def save(run_dir, res, log):
    (run_dir / "results.json").write_text(json.dumps(res, indent=2, ensure_ascii=False, default=float))
    log.info(json.dumps(res, ensure_ascii=False, default=float))


if __name__ == "__main__":
    main()
