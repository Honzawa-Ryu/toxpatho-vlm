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


def main() -> None:
    project_root = Path(os.environ["PROJECT_ROOT"])
    sys.path.insert(0, str(project_root))
    from lib.output_utils import complete_run, get_run_dir, write_run_metadata

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="config.yml の models の名前")
    ap.add_argument("--limit", type=int, default=0, help="動作確認用に、項目表から無作為に選ぶ枚数（0 = 全 272 枚）")
    args = ap.parse_args()
    config = yaml.safe_load(open(Path(__file__).parent / "config.yml"))
    m = config["models"][args.model]
    variant_key = args.model + (f"__smoke{args.limit}" if args.limit else "")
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
    processor = AutoProcessor.from_pretrained(model_dir)
    arch = AutoConfig.from_pretrained(model_dir).architectures[0]
    t0 = time.time()
    model = getattr(transformers, arch).from_pretrained(model_dir, dtype=torch.bfloat16, device_map="cuda").eval()
    res.update({"model_class": arch, "load_s": time.time() - t0})
    log.info(json.dumps(res, ensure_ascii=False))

    out_path = run_dir / "runs.jsonl"
    n_fail, n_max, secs = 0, 0, []
    with open(out_path, "w") as f:
        for k, it in enumerate(items.itertuples(index=False)):
            src = data / "img" / f"{it.rid}.jpg"
            image = Image.open(src).convert("RGB")
            msgs = [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": prompt}]}]
            inputs = processor.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, return_dict=True,
                                                   return_tensors="pt", **m.get("chat_kwargs", {})).to("cuda")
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
                   "hit_max_new_tokens": n_new >= config["max_new_tokens"], "raw": text[-4000:], "err": "", "parsed": j}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            n_fail += j is None
            n_max += rec["hit_max_new_tokens"]
            secs.append(sec)
            log.info(f"{k + 1}/{len(items)} {it.rid} {it.label} -> {(j or {}).get('main')} {(j or {}).get('present')} {sec:.1f}s {n_new}tok")

    res.update({"n_items": len(items), "n_fail": n_fail, "n_hit_max_new_tokens": n_max,
                "median_sec": float(pd.Series(secs).median()), "total_s": float(sum(secs)),
                "max_memory_gb": torch.cuda.max_memory_allocated() / 1e9})
    (run_dir / "results.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
    log.info(json.dumps(res, ensure_ascii=False))
    complete_run(run_dir)


if __name__ == "__main__":
    main()
