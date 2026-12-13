"""論文（arXiv 2612.15161）の版の Strata で Qwen3.8-Flash-Next Q8_0 を grace01 に載せる動作確認。
(1) 論文の文章の指示文 code_en・long5k を論文と同じ送り方（temperature 0、思考なし、256 トークン）で送り、論文の出力（paper_code_en.json）と一致するか。
(2) 0013 の画像を先頭から n 枚、0013 と同じ指示文で答えさせ、0013 の parse で読めるか。
設定は論文の本番（f_ours_t60_mtp: 専門家 1,024 個を GPU 側、66.8 GiB を DRAM、残りを NVMe、MTP あり）に画像の部品を足したもの。画像の部品は CPU（GPU 版は CUDA 12.8 では GB10 向けに作れなかった。build.sh）。
結果は判断に使わない動作確認。0013 に足す本番は Neon の承認の後。"""
import argparse
import base64
import importlib.util
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

SRC = Path("/workspace/filesrv02/honzawa/00-utils/strata-uma/strata-p1d")
D = Path("/scratch/honzawa/strata-uma")
HF = Path("/workspace/filesrv02/honzawa/data/models/hf_hub")
Q8 = HF / "models--unsloth--Qwen3.8-Flash-Next-GGUF/snapshots/f5d175de2cf7f720d45d6064019a81fcf056e986/Q8_0"
MMPROJ = HF / "models--ISTA-DASLab--Qwen3.8-Flash-Next-GSQ-RCO-GGUF/snapshots/ed59f92082b1e93c0e96d60a8b11aab089b52f09/mmproj-Qwen3.8-Flash-Next-BF16.gguf"
ROOT = Path(__file__).resolve().parents[2]
PORT = 8095


def meminfo_gib(key="MemAvailable"):
    for line in open("/proc/meminfo"):
        if line.startswith(key + ":"):
            return int(line.split()[1]) / 2**20


def post(body, timeout=3600):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        d = json.loads(r.read())
    return d, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-images", type=int, default=1)
    ap.add_argument("--tier-gib", default="66.8")
    ap.add_argument("--cu13", action="store_true", help="CUDA 13・sm_121 の版（build13.sh）を使う")
    a = ap.parse_args()
    out = Path(a.out).resolve(); out.mkdir(parents=True, exist_ok=True)
    merged = str(D / "models/Qwen3.8-Flash-Next-Q8_0.gguf")
    sfx = "-cu13" if a.cu13 else ""
    if a.cu13:   # CUDA 13 の実行ライブラリを、エンジンと画像の部品の両方に読ませる
        lib13 = str(SRC.parent / "cuda13-lib")
        os.environ["LD_LIBRARY_PATH"] = lib13 + os.pathsep + os.environ.get("LD_LIBRARY_PATH", "")
    args = ["--pack", str(D / "packs/q8_0"), "--native", merged, "--ple-gguf", merged,
            "--expert-profile", str(SRC / "data/expert-profile.bin"), "--expert-cache", "1024", "--prefill", "auto",
            "--spec", "4", "--spec-min-p", "0.5", "--mtp", str(D / "mtp/rt"), "--max-context", "32768", "--kv", "int8",
            "--expert-tier", "pack", "--expert-tier-gib", a.tier_gib,
            "--vision", "--vram-reserve-mib", "700"]   # setup.py が画像ありのときに足す引数（CPU 版でも 700）
    cfg = {"exe": str(SRC / f"engine/strata-p1d{sfx}"), "args": args, "cwd": str(SRC), "tokenizer": str(D / "packs/q8_0/tokenizer"),
           "model_name": "qwen3.8-flash-next-q8_0", "log": str(out / "engine.log"),
           "lib_dirs": ["/usr/local/cuda/bin", "/usr/local/cuda/lib64"], "port": PORT, "gpu": 0, "gpus_asked": True,
           "vision": {"exe": str(SRC / f"engine/strata-vision{sfx}"), "mmproj": str(MMPROJ),
                      "model": str(Q8 / "Qwen3.8-Flash-Next-Q8_0-00001-of-00006.gguf"), "gpu": a.cu13, "threads": 16, "max_tokens": 1024}}
    (out / "strata-config.json").write_text(json.dumps(cfg, indent=1))
    res = {"config": cfg, "mem_avail_before_gib": meminfo_gib()}
    slog = open(out / "server.log", "w")
    srv = subprocess.Popen([sys.executable, str(SRC / "serve/server.py"), "--engine", "strata", "--config",
                            str(out / "strata-config.json"), "--port", str(PORT)], cwd=SRC, stdout=slog, stderr=subprocess.STDOUT)
    t0 = time.time()
    try:
        while "ready: http" not in (out / "server.log").read_text():
            if srv.poll() is not None:
                raise RuntimeError(f"サーバーが起動中に終了した（{srv.returncode}）。server.log と engine.log を見る")
            if time.time() - t0 > 3600:
                raise RuntimeError("1 時間以内に起動しなかった")
            time.sleep(5)
        res["load_s"] = time.time() - t0
        res["mem_avail_loaded_gib"] = meminfo_gib()
        print(json.dumps({k: res[k] for k in ("load_s", "mem_avail_before_gib", "mem_avail_loaded_gib")}), flush=True)

        # (1) 論文の出力との一致（短い指示文 code_en と、長い指示文 long5k。long5k はプロンプトをまとめて読む経路を通る）
        res["text_check"] = {}
        for name in ("code_en", "long5k"):
            paper = json.loads((Path(__file__).parent / f"paper_{name}.json").read_text())
            msgs = paper.get("messages") or [{"role": "user", "content": "Write a Python function that parses an ISO 8601 date string without using datetime, with tests."}]
            body = {"model": "x", "max_tokens": paper.get("max_tokens", 256), "stream": False, "temperature": 0,
                    "reasoning_effort": "off", "messages": msgs}
            d, sec = post(body)
            text = d["choices"][0]["message"]["content"]
            res["text_check"][name] = {"same_as_paper": text == paper["text"], "sec": sec, "usage": d.get("usage"),
                                       "n_chars": len(text), "first_diff_at": next((i for i, (x, y) in enumerate(zip(text, paper["text"])) if x != y), None)}
            (out / f"{name}.txt").write_text(text)
            print(name, json.dumps(res["text_check"][name]), flush=True)

        # (2) 0013 の画像
        spec = importlib.util.spec_from_file_location("e13", ROOT / "experiments/0013_20261209_bayer_label_survey_local/experiment.py")
        e13 = importlib.util.module_from_spec(spec); spec.loader.exec_module(e13)
        import pandas as pd
        import yaml
        c13 = yaml.safe_load((ROOT / "experiments/0013_20261209_bayer_label_survey_local/config.yml").read_text())
        opts = c13["options"]
        prompt = e13.prompt_for(opts, c13["image_ref"])
        import hashlib
        assert hashlib.sha256(prompt.encode()).hexdigest()[:16] == c13["expected_prompt_sha"]
        items = pd.read_csv(ROOT / c13["data_dir"] / "items.csv")
        recs = []
        for it in items.head(a.n_images).itertuples(index=False):
            src = ROOT / c13["data_dir"] / "img" / f"{it.rid}.jpg"
            url = "data:image/jpeg;base64," + base64.b64encode(src.read_bytes()).decode()
            body = {"model": "x", "max_tokens": c13["max_new_tokens"], "stream": False, "temperature": 0,
                    "chat_template_kwargs": {"enable_thinking": False},
                    "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}},
                                                              {"type": "text", "text": prompt}]}]}
            d, sec = post(body)
            text = d["choices"][0]["message"]["content"]
            j = e13.parse(text, opts)
            rec = {"rid": it.rid, "label": it.label, "sec": sec, "usage": d.get("usage"),
                   "finish_reason": d["choices"][0].get("finish_reason"), "raw": text, "parsed": j}
            recs.append(rec)
            print(json.dumps(rec, ensure_ascii=False), flush=True)
        res["images"] = recs
        res["mem_avail_end_gib"] = meminfo_gib()
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=120)
        except subprocess.TimeoutExpired:
            srv.kill()
        (out / "results.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
