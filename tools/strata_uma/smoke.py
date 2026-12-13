"""論文（arXiv 2612.15161）の版の Strata で Qwen3.8-Flash-Next Q8_0 を grace01 に載せる動作確認（判断には使わない）。
(1) 論文の指示文 code_en・long5k で論文の出力と一致するか、(2) 0013 の画像を先頭から n 枚、0013 の指示文で答えさせ、読めるか。
29830（CUDA 13・sm_121）で (1) は両方一致、(2) は 3 枚とも読めた。"""
import argparse
import base64
import hashlib
import importlib.util
import json
from pathlib import Path

import pandas as pd
import yaml

from strata_server import StrataServer, meminfo_gib, paper_check, post

ROOT = Path(__file__).resolve().parents[2]
E13 = ROOT / "experiments/0013_20261209_bayer_label_survey_local"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-images", type=int, default=1)
    ap.add_argument("--tier-gib", default="66.8")
    a = ap.parse_args()
    out = Path(a.out).resolve()
    with StrataServer(out, a.tier_gib) as res:
        print(json.dumps({k: res[k] for k in ("load_s", "mem_avail_before_gib", "mem_avail_loaded_gib")}), flush=True)
        try:
            res["text_check"] = paper_check(out)
            spec = importlib.util.spec_from_file_location("e13", E13 / "experiment.py")
            e13 = importlib.util.module_from_spec(spec); spec.loader.exec_module(e13)
            c13 = yaml.safe_load((E13 / "config.yml").read_text())
            opts = c13["options"]
            prompt = e13.prompt_for(opts, c13["image_ref"])
            assert hashlib.sha256(prompt.encode()).hexdigest()[:16] == c13["expected_prompt_sha"]
            items = pd.read_csv(ROOT / c13["data_dir"] / "items.csv")
            res["images"] = []
            for it in items.head(a.n_images).itertuples(index=False):
                src = ROOT / c13["data_dir"] / "img" / f"{it.rid}.jpg"
                url = "data:image/jpeg;base64," + base64.b64encode(src.read_bytes()).decode()
                d, sec = post({"model": "x", "max_tokens": c13["max_new_tokens"], "stream": False, "temperature": 0,
                               "chat_template_kwargs": {"enable_thinking": False},
                               "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}},
                                                                         {"type": "text", "text": prompt}]}]})
                text = d["choices"][0]["message"]["content"]
                rec = {"rid": it.rid, "label": it.label, "sec": sec, "usage": d.get("usage"),
                       "finish_reason": d["choices"][0].get("finish_reason"), "raw": text, "parsed": e13.parse(text, opts)}
                res["images"].append(rec)
                print(json.dumps(rec, ensure_ascii=False), flush=True)
            res["mem_avail_end_gib"] = meminfo_gib()
        finally:
            (out / "results.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
