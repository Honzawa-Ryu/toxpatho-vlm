"""論文（arXiv 2612.15161）の版の Strata で Qwen3.8-Flash-Next Q8_0 を grace01 に載せるサーバーの起動と要求。
smoke.py（動作確認）と 0013 の experiment_strata.py が使う。
設定は論文の本番（uma-moe の results/f_ours_t60_mtp: GPU 側に専門家 1,024 個、DRAM に 66.8 GiB、残りを NVMe、MTP あり）に、
setup.py が画像ありのときに足す引数（--vision --vram-reserve-mib 700）と画像の部品（GPU、画像トークン 1024 まで）を足したもの。
エンジンと画像の部品は CUDA 13・sm_121 の版（build13.sh）。CUDA 12.8・sm_120 の版は長いプロンプトで落ちた（29815・29816）。"""
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

SRC = Path("/workspace/filesrv02/honzawa/00-utils/strata-uma/strata-p1d")
D = Path("/scratch/honzawa/strata-uma")   # grace01 のローカル NVMe（prepare.sh が作る）
HF = Path("/workspace/filesrv02/honzawa/data/models/hf_hub")
Q8 = HF / "models--unsloth--Qwen3.8-Flash-Next-GGUF/snapshots/f5d175de2cf7f720d45d6064019a81fcf056e986/Q8_0"
MMPROJ = HF / "models--ISTA-DASLab--Qwen3.8-Flash-Next-GSQ-RCO-GGUF/snapshots/ed59f92082b1e93c0e96d60a8b11aab089b52f09/mmproj-Qwen3.8-Flash-Next-BF16.gguf"
PORT = 8095
ENGINE_DESC = "Strata v0.1.27 + uma-moe 6ab1216 p1d (CUDA 13.0.2, sm_121), Q8_0, tier 66.8 GiB, MTP"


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


def make_config(out: Path, tier_gib="66.8") -> dict:
    merged = str(D / "models/Qwen3.8-Flash-Next-Q8_0.gguf")
    args = ["--pack", str(D / "packs/q8_0"), "--native", merged, "--ple-gguf", merged,
            "--expert-profile", str(SRC / "data/expert-profile.bin"), "--expert-cache", "1024", "--prefill", "auto",
            "--spec", "4", "--spec-min-p", "0.5", "--mtp", str(D / "mtp/rt"), "--max-context", "32768", "--kv", "int8",
            "--expert-tier", "pack", "--expert-tier-gib", str(tier_gib),
            "--vision", "--vram-reserve-mib", "700"]
    return {"exe": str(SRC / "engine/strata-p1d-cu13"), "args": args, "cwd": str(SRC), "tokenizer": str(D / "packs/q8_0/tokenizer"),
            "model_name": "qwen3.8-flash-next-q8_0", "log": str(out / "engine.log"),
            "lib_dirs": [str(SRC.parent / "cuda13-lib")], "port": PORT, "gpu": 0, "gpus_asked": True,
            "vision": {"exe": str(SRC / "engine/strata-vision-cu13"), "mmproj": str(MMPROJ),
                       "model": str(Q8 / "Qwen3.8-Flash-Next-Q8_0-00001-of-00006.gguf"), "gpu": True, "max_tokens": 1024}}


class StrataServer:
    """with StrataServer(out) as info: ... 起動を待ち、抜けるときに止める。起動に失敗したら例外。"""

    def __init__(self, out: Path, tier_gib="66.8"):
        self.out = Path(out).resolve()
        self.out.mkdir(parents=True, exist_ok=True)
        self.cfg = make_config(self.out, tier_gib)

    def __enter__(self):
        # 画像の部品もサーバーの環境を引き継ぐので、CUDA 13 の実行ライブラリをここで先頭に足す
        os.environ["LD_LIBRARY_PATH"] = self.cfg["lib_dirs"][0] + os.pathsep + os.environ.get("LD_LIBRARY_PATH", "")
        (self.out / "strata-config.json").write_text(json.dumps(self.cfg, indent=1))
        self.info = {"config": self.cfg, "engine": ENGINE_DESC, "mem_avail_before_gib": meminfo_gib()}
        self.log = open(self.out / "server.log", "w")
        self.proc = subprocess.Popen([sys.executable, str(SRC / "serve/server.py"), "--engine", "strata", "--config",
                                      str(self.out / "strata-config.json"), "--port", str(PORT)],
                                     cwd=SRC, stdout=self.log, stderr=subprocess.STDOUT)
        t0 = time.time()
        while "ready: http" not in (self.out / "server.log").read_text():
            if self.proc.poll() is not None:
                self.__exit__()
                raise RuntimeError(f"サーバーが起動中に終了した（{self.proc.returncode}）。server.log と engine.log を見る")
            if time.time() - t0 > 3600:
                self.__exit__()
                raise RuntimeError("1 時間以内に起動しなかった")
            time.sleep(5)
        self.info.update({"load_s": time.time() - t0, "mem_avail_loaded_gib": meminfo_gib()})
        return self.info

    def __exit__(self, *exc):
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=120)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self.log.close()
        return False


def paper_check(out: Path) -> dict:
    """論文の 2 つの指示文（code_en 256 トークン、long5k 5,412 トークン）を論文と同じ送り方で送り、論文の出力と比べる。"""
    res = {}
    for name in ("code_en", "long5k"):
        paper = json.loads((Path(__file__).parent / f"paper_{name}.json").read_text())
        msgs = paper.get("messages") or [{"role": "user", "content": "Write a Python function that parses an ISO 8601 date string without using datetime, with tests."}]
        d, sec = post({"model": "x", "max_tokens": paper.get("max_tokens", 256), "stream": False, "temperature": 0,
                       "reasoning_effort": "off", "messages": msgs})
        text = d["choices"][0]["message"]["content"]
        res[name] = {"same_as_paper": text == paper["text"], "sec": sec, "usage": d.get("usage"), "n_chars": len(text),
                     "first_diff_at": next((i for i, (x, y) in enumerate(zip(text, paper["text"])) if x != y), None)}
        (Path(out) / f"{name}.txt").write_text(text)
        print(name, json.dumps(res[name]), flush=True)
    return res
