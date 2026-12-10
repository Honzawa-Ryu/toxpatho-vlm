"""0013 Bayer の専門家ラベル当て（patch-prototype-making 0045 と同じ 272 枚・同じ指示文）を、ローカルの MLLM 1 つに解かせる。

1 画像・1 会話で、選択肢から「写っているもの全部」と「最も主要なもの」を JSON で答えさせる。貪欲法（do_sample=False）で 1 回だけ生成する。
回答が読めなかった画像は失敗として記録し、集計（analyze.py）で 0045 と同じく「当たらなかった」として数える。生成の途中の例外は握りつぶさない。
出力: runs.jsonl（0045 の runs/*.jsonl と同じ列）と results.json（失敗率・時間・上限に届いた件数・環境）。
"""
import argparse
import hashlib
import json
import logging
import os
import platform
import sys
import time
from pathlib import Path

import pandas as pd
import yaml


def prompt_for(opts: dict, image_ref: str) -> str:
    """0045 の run_survey.py の prompt_for と同じ文（変えない。prompt_sha で一致を確かめる）。"""
    opts_txt = "\n".join(f"- {k}: {v}" for k, v in opts.items())
    return ("You are assisting with the review of H&E histology from rat liver (toxicity studies). Do not use any tools other than viewing the image. "
            f"The image file is {image_ref}.\n\n"
            "The image has two panels. Top: the target patch (256 x 256 px at 20x magnification, about 0.5 um/px, shown enlarged 2x). "
            "Bottom: the surrounding 1024 x 1024 px region (downscaled), with the target patch outlined by a black box. "
            "Answer about the target patch only; use the bottom panel only as context.\n\n"
            f"Options:\n{opts_txt}\n\n"
            'Answer ONLY with one JSON object, no other text: {"present": [<every option key visible in the target patch>], '
            '"main": "<the single most prominent option key, or uncertain>", "reason": "<one short sentence>"}. Use the option keys exactly.')


def parse(text: str, opts: dict) -> dict | None:
    """0045 の parse と同じ: 出力中の JSON のうち、最後の有効なもの（present がリスト）を返し、present を選択肢の名前に絞る。"""
    dec, best = json.JSONDecoder(), None
    for i, ch in enumerate(text or ""):
        if ch != "{":
            continue
        try:
            j, _ = dec.raw_decode(text[i:])
        except json.JSONDecodeError:
            continue
        if isinstance(j, dict) and isinstance(j.get("present"), list):
            best = j
    if best is not None:
        best["present"] = [p for p in best["present"] if p in opts]
    return best


def builtin_processor(model_dir: Path, spec: dict):
    """配布元の独自コードを使わずに、transformers に組み込みの部品で処理器を組む（Qwen4 用。2026-12-09）。
    tokenizer と chat template は配布元が互換のために置いた tokenizer-compat/、画像の前処理は配布元の preprocessor_config.json の値を使う。"""
    from transformers import AutoTokenizer, Qwen2VLImageProcessor, Qwen3VLProcessor, Qwen3VLVideoProcessor

    sub = model_dir / spec["tokenizer_subfolder"]
    return Qwen3VLProcessor(image_processor=Qwen2VLImageProcessor.from_pretrained(model_dir),
                            tokenizer=AutoTokenizer.from_pretrained(sub),
                            video_processor=Qwen3VLVideoProcessor.from_pretrained(model_dir),
                            chat_template=(sub / "chat_template.jinja").read_text())


def encode(processor, image, prompt: str, chat_kwargs: dict):
    msgs = [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": prompt}]}]
    return processor.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, return_dict=True,
                                         return_tensors="pt", **chat_kwargs)


def main() -> None:
    project_root = Path(os.environ["PROJECT_ROOT"])
    sys.path.insert(0, str(project_root))
    from lib.output_utils import complete_run, get_run_dir, write_run_metadata

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="config.yml の models の名前")
    ap.add_argument("--limit", type=int, default=0, help="動作確認用に、項目表から無作為に選ぶ枚数（0 = 全 272 枚）")
    ap.add_argument("--remote-code", action="store_true",
                    help="配布元の独自コード（trust_remote_code）で処理器を作る。config で remote_code_compare を付けたモデルだけ")
    ap.add_argument("--compare-processors", action="store_true",
                    help="独自コードの処理器と組み込みの処理器で、全項目の入力（トークン列・画像の値・格子）が一致するかだけを調べる。モデルは読まない")
    args = ap.parse_args()
    config = yaml.safe_load(open(Path(__file__).parent / "config.yml"))
    m = config["models"][args.model]
    if args.remote_code or args.compare_processors:
        assert m.get("remote_code_compare"), f"{args.model} は独自コードを許していない"
    variant_key = (args.model + ("__remote" if args.remote_code else "") + ("__compare_processors" if args.compare_processors else "")
                   + (f"__smoke{args.limit}" if args.limit else ""))
    run_dir = Path(get_run_dir(project_root, __file__, variant_key, output_root=os.environ.get("OUTPUT_ROOT")))
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(run_dir / "experiment.log")])
    log = logging.getLogger()
    write_run_metadata(run_dir, exp_name=os.environ["EXP_NAME"], variant_key=variant_key)

    opts = config["options"]
    prompt = prompt_for(opts, config["image_ref"])
    prompt_sha = hashlib.sha256(prompt.encode()).hexdigest()[:16]
    assert prompt_sha == config["expected_prompt_sha"], f"指示文が 0045 と違う: {prompt_sha}"

    data = project_root / config["data_dir"]
    items = pd.read_csv(data / "items.csv", dtype=str)
    assert len(items) == 272, len(items)
    if args.limit:
        items = items.sample(args.limit, random_state=config["seed"])

    if m.get("hub_kernels"):
        # run_slurm.sh は全モデルで USE_HUB_KERNELS=NO。config で許したモデル（Qwen4 の FP8）だけ HF Hub のカーネルを使う（本人の許可、2026-12-09）。
        # transformers を読む前に設定する（Neon のレビューの条件）
        os.environ["USE_HUB_KERNELS"] = "YES"

    import torch
    import transformers
    from huggingface_hub import snapshot_download
    from PIL import Image
    from transformers import AutoConfig, AutoProcessor

    t0 = time.time()
    model_dir = Path(snapshot_download(m["model_id"], revision=m["revision"]))
    res = {"model": args.model, "model_id": m["model_id"], "revision": m["revision"], "arch": platform.machine(),
           "transformers": transformers.__version__, "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0),
           "prompt_sha": prompt_sha, "max_new_tokens": config["max_new_tokens"], "chat_kwargs": m.get("chat_kwargs", {}),
           "download_s": time.time() - t0}
    ck = m.get("chat_kwargs", {})
    if args.compare_processors:
        # 本人の依頼（2026-12-09）: 独自コードを許した場合と許さない場合を比べる。生成は貪欲法なので、入力が一致すれば出力も一致する
        p_remote = AutoProcessor.from_pretrained(model_dir, trust_remote_code=True)
        p_built = builtin_processor(model_dir, m["builtin_processor"])
        rows = []
        for it in items.itertuples(index=False):
            image = Image.open(data / "img" / f"{it.rid}.jpg").convert("RGB")
            a, b = encode(p_remote, image, prompt, ck), encode(p_built, image, prompt, ck)
            same_ids = a["input_ids"].shape == b["input_ids"].shape and bool((a["input_ids"] == b["input_ids"]).all())
            same_grid = bool((a["image_grid_thw"] == b["image_grid_thw"]).all())
            pv = (float((a["pixel_values"].float() - b["pixel_values"].float()).abs().max())
                  if a["pixel_values"].shape == b["pixel_values"].shape else float("inf"))
            rows.append({"rid": it.rid, "n_ids_remote": int(a["input_ids"].shape[1]), "n_ids_builtin": int(b["input_ids"].shape[1]),
                         "same_input_ids": same_ids, "same_grid": same_grid, "pixel_max_abs_diff": pv,
                         "keys_remote": ",".join(sorted(a.keys())), "keys_builtin": ",".join(sorted(b.keys()))})
        C = pd.DataFrame(rows)
        C.to_csv(run_dir / "processor_compare.csv", index=False)
        first = items.iloc[0]
        img0 = Image.open(data / "img" / f"{first.rid}.jpg").convert("RGB")
        for name, p in (("remote", p_remote), ("builtin", p_built)):
            (run_dir / f"decoded_input_{name}.txt").write_text(p.tokenizer.decode(encode(p, img0, prompt, ck)["input_ids"][0].tolist()))
        res.update({"n_items": len(C), "all_same_input_ids": bool(C.same_input_ids.all()), "all_same_grid": bool(C.same_grid.all()),
                    "max_pixel_abs_diff": float(C.pixel_max_abs_diff.max()),
                    "same_keys": bool((C.keys_remote == C.keys_builtin).all())})
        (run_dir / "results.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
        log.info(json.dumps(res, ensure_ascii=False))
        complete_run(run_dir)
        return
    trc = bool(args.remote_code)
    res["use_hub_kernels"] = os.environ.get("USE_HUB_KERNELS", "")
    processor = (AutoProcessor.from_pretrained(model_dir, trust_remote_code=True) if args.remote_code
                 else builtin_processor(model_dir, m["builtin_processor"]) if "builtin_processor" in m
                 else AutoProcessor.from_pretrained(model_dir))
    res.update({"remote_code": trc, "builtin_processor": (not trc) and "builtin_processor" in m})
    # 画像の前処理の上書き（MedGemma 2 を Gemma 4 と同じ視覚トークン数 280 で回す条件、2026-12-10）。無い属性は止める
    for k_, v_ in m.get("image_processor", {}).items():
        assert hasattr(processor.image_processor, k_), f"image_processor に {k_} が無い"
        setattr(processor.image_processor, k_, v_)
    res["image_processor_overrides"] = m.get("image_processor", {})
    img_tok = getattr(processor, "image_token_id", None)
    arch = AutoConfig.from_pretrained(model_dir).architectures[0]
    t0 = time.time()
    model = getattr(transformers, arch).from_pretrained(model_dir, dtype=torch.bfloat16, device_map=m.get("device_map", "cuda")).eval()
    res.update({"model_class": arch, "load_s": time.time() - t0})
    log.info(json.dumps(res, ensure_ascii=False))

    out_path = run_dir / "runs.jsonl"
    n_fail, n_max, secs = 0, 0, []
    with open(out_path, "w") as f:
        for k, it in enumerate(items.itertuples(index=False)):
            src = data / "img" / f"{it.rid}.jpg"
            image = Image.open(src).convert("RGB")
            inputs = encode(processor, image, prompt, ck).to(model.device)
            inputs = {k_: (v.to(torch.bfloat16) if torch.is_floating_point(v) else v) for k_, v in inputs.items()}
            t1 = time.time()
            with torch.no_grad():
                out = model.generate(**inputs, max_new_tokens=config["max_new_tokens"], do_sample=False)
            sec = time.time() - t1
            gen = out[0, inputs["input_ids"].shape[1]:]
            text = processor.decode(gen, skip_special_tokens=True)
            j = parse(text, opts)
            n_new = int(gen.shape[0])
            rec = {"rid": it.rid, "model": f"local:{args.model}", "cli_version": f"transformers {transformers.__version__}",
                   "prompt_sha": prompt_sha, "image_sha": hashlib.sha256(src.read_bytes()).hexdigest()[:16],
                   "attempt": 1, "sec": round(sec, 1), "n_input_tokens": int(inputs["input_ids"].shape[1]), "n_new_tokens": n_new,
                   "n_image_tokens": None if img_tok is None else int((inputs["input_ids"] == img_tok).sum()),
                   "hit_max_new_tokens": n_new >= config["max_new_tokens"], "raw": text[-4000:], "err": "", "parsed": j}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            n_fail += j is None
            n_max += rec["hit_max_new_tokens"]
            secs.append(sec)
            log.info(f"{k + 1}/{len(items)} {it.rid} {it.label} -> {(j or {}).get('main')} {(j or {}).get('present')} {sec:.1f}s {n_new}tok")

    res.update({"n_items": len(items), "n_fail": n_fail, "n_hit_max_new_tokens": n_max,
                "median_sec": float(pd.Series(secs).median()), "total_s": float(sum(secs)),
                "max_memory_gb": sum(torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count())) / 1e9})
    (run_dir / "results.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
    log.info(json.dumps(res, ensure_ascii=False))
    complete_run(run_dir)


if __name__ == "__main__":
    main()
