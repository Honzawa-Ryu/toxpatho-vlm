"""0013 に Qwen3.8-Flash-Next（125B の MoE、画像も読める）を足す（本人の依頼、2026-12-12）。
transformers の bf16（354 GB）は載らないので、arXiv 2612.15161 の方式（Strata v0.1.27 + 論文のパッチ、Q8_0 188 GB の専門家の一部を
grace01 の NVMe から読みながら計算）で動かす。ほかのモデル（transformers・bf16）と違い量子化（Q8_0）していることを報告に書く。
experiment.py と同じ 272 枚・同じ指示文（prompt_sha を確かめる）・同じ parse・同じ列の runs.jsonl。生成は temperature 0 の 1 回。
起動の直後に論文の 2 つの指示文で論文の出力と一致するかを確かめ、一致しなければ止める（論文の版として動いていることの確認）。
要求の失敗（エンジンが落ちるなど）は握りつぶさず止める。"""
import argparse
import base64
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

from experiment import parse, prompt_for


def main() -> None:
    project_root = Path(os.environ["PROJECT_ROOT"])
    sys.path.insert(0, str(project_root))
    sys.path.insert(0, str(project_root / "tools/strata_uma"))
    from lib.output_utils import complete_run, get_run_dir, write_run_metadata
    from strata_server import ENGINE_DESC, StrataServer, meminfo_gib, paper_check, post

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen38_flash_next_q8_strata")
    ap.add_argument("--limit", type=int, default=0, help="動作確認用に、項目表から無作為に選ぶ枚数（0 = 全 272 枚）")
    args = ap.parse_args()
    config = yaml.safe_load(open(Path(__file__).parent / "config.yml"))
    m = config["models"][args.model]
    assert m.get("engine") == "strata", f"{args.model} は Strata のモデルではない（experiment.py を使う）"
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
    ck = m.get("chat_kwargs", {})
    res = {"model": args.model, "model_id": m["model_id"], "revision": m["revision"], "files": m["files"], "mmproj": m["mmproj"],
           "engine": ENGINE_DESC, "quantized": m["quantized"], "arch": platform.machine(), "prompt_sha": prompt_sha,
           "max_new_tokens": config["max_new_tokens"], "chat_kwargs": ck}

    server = StrataServer(run_dir / "strata")
    # 記録（config.yml）と実際に読むファイル（strata_server.py）が同じ版であること（Neon の指摘 3）
    v = server.cfg["vision"]
    assert m["revision"] in v["model"], (m["revision"], v["model"])
    assert m["mmproj"].split("@")[1].split()[0] in v["mmproj"], (m["mmproj"], v["mmproj"])
    a_ = server.cfg["args"]
    res["strata_config"] = server.cfg   # 量子化以外の条件の違い（--kv int8、画像トークン上限 1024 など）も結果に残す
    assert a_[a_.index("--kv") + 1] == m["kv"] and v["max_tokens"] == m["vision_max_tokens"]
    with server as srv:
        res.update({k: srv[k] for k in ("load_s", "mem_avail_before_gib", "mem_avail_loaded_gib")})
        res["paper_check"] = paper_check(run_dir / "strata")
        assert all(v["same_as_paper"] for v in res["paper_check"].values()), "論文の出力と一致しない。止める"
        log.info(json.dumps(res, ensure_ascii=False))
        out_path = run_dir / "runs.jsonl"
        n_fail, n_max, secs = 0, 0, []
        with open(out_path, "w") as f:
            for k, it in enumerate(items.itertuples(index=False)):
                src = data / "img" / f"{it.rid}.jpg"
                url = "data:image/jpeg;base64," + base64.b64encode(src.read_bytes()).decode()
                d, sec = post({"model": "x", "max_tokens": config["max_new_tokens"], "stream": False, "temperature": 0,
                               "chat_template_kwargs": ck,
                               "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}},
                                                                         {"type": "text", "text": prompt}]}]})
                text = d["choices"][0]["message"]["content"]
                j = parse(text, opts)
                u = d.get("usage") or {}
                rec = {"rid": it.rid, "model": f"local:{args.model}", "cli_version": ENGINE_DESC,
                       "prompt_sha": prompt_sha, "image_sha": hashlib.sha256(src.read_bytes()).hexdigest()[:16],
                       "attempt": 1, "sec": round(sec, 1), "n_input_tokens": u.get("prompt_tokens"), "n_new_tokens": u.get("completion_tokens"),
                       "n_image_tokens": None, "hit_max_new_tokens": d["choices"][0].get("finish_reason") == "length",
                       "raw": text[-4000:], "err": "", "parsed": j}
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
                n_fail += j is None
                n_max += rec["hit_max_new_tokens"]
                secs.append(sec)
                log.info(f"{k + 1}/{len(items)} {it.rid} {it.label} -> {(j or {}).get('main')} {(j or {}).get('present')} {sec:.1f}s {u.get('completion_tokens')}tok")
        res.update({"n_items": len(items), "n_fail": n_fail, "n_hit_max_new_tokens": n_max,
                    "median_sec": float(pd.Series(secs).median()), "total_s": float(sum(secs)), "mem_avail_end_gib": meminfo_gib()})
    (run_dir / "results.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
    log.info(json.dumps(res, ensure_ascii=False))
    complete_run(run_dir)


if __name__ == "__main__":
    main()
