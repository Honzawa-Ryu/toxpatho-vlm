"""0006 画像トークンのヘッド（プローブ (b)）。1 ジョブ = 1 層。docs/preregistration.md の 3〜4 節に従う。

内側 CV: 外側の学習側 4 fold で 1 fold ずつ検証にし、(学習率, 温度, ステップ) を内側 AUROC（同じ WSI の中、学習時の負例の集合）の平均で選ぶ。
同点（差 tie_eps 未満）は小さい学習率・早いステップを選ぶ。選んだ設定で学習側 4 fold 全体で学習し直し、test のパッチとトークンのスコアを出す。
"""
import argparse
import gc
import json
import logging
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import roc_auc_score


def label_col(label: str) -> str:
    return "".join(c if c.isalnum() else "_" for c in label).strip("_").lower()


def main() -> None:
    project_root = Path(os.environ["PROJECT_ROOT"])
    sys.path.insert(0, str(project_root))
    from lib.output_utils import complete_run, get_run_dir, write_run_metadata
    from lib.probe import eval_sets, inner_folds
    from lib.token_head import cv_token_head
    from lib.within_wsi_eval import compound_capped_weights, within_wsi_auroc

    ap = argparse.ArgumentParser()
    ap.add_argument("--layer", type=int, required=True)
    ap.add_argument("--folds", default="", help="外側 fold をカンマ区切りで（空なら config の outer_folds_to_run）")
    ap.add_argument("--model", default="", help="config の alt_models の名前（空なら主の Qwen2.5-VL-7B）")
    ap.add_argument("--size", type=int, default=0, help="画像の大きさ（0 なら config の size）")
    ap.add_argument("--device-map", default="cuda", help="cuda（既定、GPU 1 枚）か auto（27B を Andre の A6000 2 枚に分ける。2026-12-10）")
    args = ap.parse_args()
    config = yaml.safe_load(open(Path(__file__).parent / "config.yml"))
    if os.environ.get("INPUT_DIR"):  # Andre: 計算ノードから filesrv02 が見えないので、同じ入力を写した置き場から読む（ファイル名は同じ。2026-12-10）
        d = Path(os.environ["INPUT_DIR"])
        config["patches"], config["patch_table"] = str(d / Path(config["patches"]).name), str(d / Path(config["patch_table"]).name)
        config["folds"] = {k: str(d / Path(v).name) for k, v in config["folds"].items()}
    if args.folds:
        config["outer_folds_to_run"] = [int(f) for f in args.folds.split(",")]
    prefix = ""
    if args.model:
        config.update(config["alt_models"][args.model])
        prefix += f"{args.model}__"
    if args.size and args.size != config["size"]:
        config["size"] = args.size
        prefix += f"size{args.size}__"
    variant_key = f"{prefix}layer{args.layer}__folds{''.join(map(str, config['outer_folds_to_run']))}"
    run_dir = Path(get_run_dir(project_root, __file__, variant_key, output_root=os.environ.get("OUTPUT_ROOT")))
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(run_dir / "experiment.log")])
    log = logging.getLogger()
    write_run_metadata(run_dir, exp_name=os.environ["EXP_NAME"], variant_key=variant_key)

    import torch
    import torch.nn.functional as F
    from huggingface_hub import snapshot_download
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor

    torch.manual_seed(config["seed"])
    K = pd.read_parquet(config["patches"])
    K["slide_id"] = K["slide_id"].astype(str)
    imgs = np.load(project_root / config["images_256"], mmap_mode="r")
    N = len(K)

    # --- 画像トークンの抽出（この層だけ）---
    t0 = time.time()
    model_dir = Path(snapshot_download(config["model_id"], revision=config["revision"]))
    if args.device_map == "cuda":
        model = AutoModelForImageTextToText.from_pretrained(
            model_dir, dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda").eval()
    else:
        model = AutoModelForImageTextToText.from_pretrained(
            model_dir, dtype=torch.bfloat16, attn_implementation="sdpa", device_map=args.device_map).eval()
        assert all(str(v) not in ("cpu", "disk") for v in model.hf_device_map.values()), model.hf_device_map  # CPU に逃がさない
        log.info(f"device_map {sorted(set(map(str, model.hf_device_map.values())))}")
    n_layers = model.config.text_config.num_hidden_layers if hasattr(model.config, "text_config") else model.config.num_hidden_layers
    if not 0 <= args.layer <= n_layers:
        raise ValueError(f"--layer {args.layer} はこのモデルの範囲外（0〜{n_layers}。0 は埋め込みの出力）")
    processor = AutoProcessor.from_pretrained(model_dir)
    gemma = model.config.model_type.startswith("gemma")
    # Gemma の model.config.image_token_id／processor.image_token_id は画像の開始記号を指すことがあるので、
    # Gemma はトークナイザの画像トークンを使う（0014 で確認。0004 と同じ扱い）
    image_token_id = processor.tokenizer.image_token_id if gemma else model.config.image_token_id
    for k_, v_ in config.get("image_processor", {}).items():   # Gemma 4 系の max_soft_tokens など
        assert hasattr(processor.image_processor, k_), f"image_processor に {k_} が無い"
        setattr(processor.image_processor, k_, v_)
    text = processor.apply_chat_template([{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": config["neutral_prompt"]}]}],
                                         tokenize=False, add_generation_prompt=True, **config.get("chat_kwargs", {}))
    T = None
    # MoE は 1 回の forward に 1 パッチだけ流す（事前登録 1 節。系列の形で深い層の画像トークンが変わるため）
    bs = 1 if config.get("moe") else config["batch_size"]
    log.info(f"model {model_dir.name}, gemma={gemma}, moe={config.get('moe', False)}, batch_size={bs}, "
             f"image_processor={config.get('image_processor', {})}, layer={args.layer}")
    for b0 in range(0, N, bs):
        idx = np.arange(b0, min(b0 + bs, N))
        batch = [Image.fromarray(imgs[i]).resize((config["size"], config["size"]), Image.BICUBIC) for i in idx]
        # Gemma の処理器は画像を 1 枚ずつ入れ子にして受け取る（0004 と同じ扱い）
        inp = processor(text=[text] * len(idx), images=[[b] for b in batch] if gemma else batch,
                        return_tensors="pt").to(model.device)
        assert bool(inp["attention_mask"].all()), "バッチにパディングが入った"
        with torch.inference_mode():
            out = model(**inp, output_hidden_states=True)
        pos = (inp["input_ids"][0] == image_token_id).nonzero()[:, 0]
        assert len(pos), "画像トークンが 1 つも見つからない"
        assert all(torch.equal((inp["input_ids"][j] == image_token_id).nonzero()[:, 0], pos) for j in range(len(idx)))
        hs = out.hidden_states[args.layer]  # GPU 2 枚に分けたときは層によって置き場が違う
        # 先に L2 正規化してから float16 にするので、0004 のような float16 のあふれは起きない
        h = F.normalize(hs[:, pos.to(hs.device)].float(), dim=-1).half()
        if T is None:  # 抽出中は CPU に置き、モデルを消してから GPU に移す（9B を A6000 に載せるため。値は同じ）
            T = torch.empty((N, len(pos), h.shape[-1]), dtype=torch.float16)
        T[idx[0]:idx[-1] + 1] = h.cpu()
        del out
        if b0 // bs % 200 == 0:
            log.info(f"extract {b0 + len(idx)}/{N} {time.time() - t0:.0f}s")
    del model
    gc.collect()  # Grace の統合メモリで 27B（55 GB）を確実に解放してから T を GPU に移す
    torch.cuda.empty_cache()
    log.info("抽出のピーク使用量 " + ", ".join(f"cuda:{i} {torch.cuda.max_memory_allocated(i) / 1024 ** 3:.1f} GB"
                                             for i in range(torch.cuda.device_count())))
    for i in range(torch.cuda.device_count()):   # ここから先（T と学習）のピークを別に測る（2026-12-16、Astra のレビュー）
        torch.cuda.reset_peak_memory_stats(i)
    # T は CPU に置いたままにし、学習側・検証側の行だけを GPU へ切り出す（lib/token_head.gather_rows）。
    # 丸ごと GPU に載せて T[tr] を複製すると、MedGemma 27B では学習の段で 80 GB 近く要り、
    # A6000 の 48 GB に載らなかった（2026-12-16 に grace01 で実測）。切り出す行も順番も同じなので値は変わらない。
    fast_cv = os.environ.get("TOKEN_HEAD_FAST_CV") == "1"
    if fast_cv:
        free, _ = torch.cuda.mem_get_info()
        if free > 2 * T.nbytes + 8 * 1024**3:
            T = T.cuda()
        log.info(f"fast_cv=True T={T.device}")
    n_tok = T.shape[1]
    log.info(f"tokens {tuple(T.shape)} in {time.time() - t0:.0f}s")
    log.info(f"inputs {config['patches']} {config['patch_table']} {config['folds']}")

    tcols = sorted({f"touch__{label_col(l)}" for ls in config["targets"].values() for l in ls})
    PT = pd.read_parquet(config["patch_table"], columns=["slide_id", "patch_idx"] + tcols)
    PT["slide_id"] = PT["slide_id"].astype(str)
    KT = K[["slide_id", "patch_idx"]].merge(PT, on=["slide_id", "patch_idx"], how="left", validate="one_to_one")

    hc = config["head"]
    run_folds = config["outer_folds_to_run"]
    mp, mn = config["min_pos_per_wsi"], config["min_neg_per_wsi"]
    comp_all, sid_all = K["compound"].to_numpy(), K["slide_id"].to_numpy()

    def wsi_auc(rows, y, s):
        pw = within_wsi_auroc(pd.DataFrame({"compound": comp_all[rows], "slide_id": sid_all[rows], "y": y[rows], "s": s}), "s", "y", mp, mn)
        return float(pw.groupby("compound")["auroc"].mean().mean()) if len(pw) else float("nan")

    results, per_wsi_rows, inner_rows, pred_frames = {}, [], [], []
    for task, labels in config["targets"].items():
        fm = pd.read_csv(config["folds"]["single_cell_necrosis" if task == "single_cell_necrosis" else "default"]).set_index("compound")["fold"]
        # 分割の検査（2026-12-16、Astra のレビュー）。黙って欠損を受け入れないよう、学習の前に止める。
        assert fm.index.is_unique, f"{task}: 化合物が fold の表に重複している"
        assert set(fm.unique()) <= set(range(config["n_folds"])), f"{task}: fold が範囲外 {sorted(fm.unique())}"
        miss = sorted(set(K["compound"]) - set(fm.index))
        assert not miss, f"{task}: fold の表に無い化合物 {miss}"
        fold = K["compound"].map(fm).to_numpy()
        assert pd.notna(fold).all(), f"{task}: fold が欠損した行がある"
        sid_fold = pd.DataFrame({"slide_id": sid_all, "fold": fold}).groupby("slide_id")["fold"].nunique()
        assert (sid_fold == 1).all(), f"{task}: WSI が複数の fold にまたがる {sid_fold[sid_fold > 1].to_dict()}"
        f_ = pd.DataFrame({"fold": fold, "compound": comp_all})
        log.info(f"{task}: fold ごとのパッチ数 {f_.groupby('fold').size().to_dict()}, "
                 f"化合物 {f_.groupby('fold')['compound'].nunique().to_dict()}")
        co = KT[[f"touch__{label_col(l)}" for l in labels]].fillna(False).any(axis=1).to_numpy()
        S = eval_sets(K, task, config["other_tasks"], co)
        y = S["pos"].astype(int)
        for negmode in config["neg_modes"]:
            train_neg = S["N1"] if negmode == "plain" else S["N2"]
            usable = S["pos"] | train_neg
            chosen, patch_scores, tok_scores, rows_ = cv_token_head(
                T, y, usable, fold, run_folds, config["n_folds"], comp_all, hc, config["compound_cap"], config["tie_eps"],
                wsi_auc, inner_folds, compound_capped_weights, log, dev="cuda", reuse_inner=fast_cv)
            inner_rows += [{"task": task, "neg_mode": negmode, **r} for r in rows_]
            np.save(run_dir / f"token_scores_{task}_{negmode}.npy", tok_scores)
            results.setdefault(task, {}).setdefault("chosen", {})[negmode] = chosen
            P = pd.DataFrame({"row": np.arange(N), "task": task, "neg_mode": negmode, "fold": fold, "y": y, "compound": comp_all,
                              "slide_id": sid_all, "score": patch_scores, "is_N1": S["N1"], "is_N2": S["N2"], "is_N3": S["N3"]})
            P = P[np.isin(P["fold"], run_folds) & (S["pos"] | S["N2"])]
            pred_frames.append(P)
            for neg in ("N1", "N2", "N3"):
                Q = P[(P.y == 1) | P[f"is_{neg}"]]
                fv, pv = [], []
                for k in run_folds:
                    Qk = Q[Q.fold == k]
                    pw = within_wsi_auroc(Qk, "score", "y", mp, mn)
                    if len(pw):
                        fv.append(pw.groupby("compound")["auroc"].mean().mean())
                        per_wsi_rows += [{"task": task, "neg_mode": negmode, "neg": neg, "fold": k, **r} for r in pw.to_dict("records")]
                    if Qk["y"].nunique() == 2:
                        pv.append(roc_auc_score(Qk["y"], Qk["score"]))
                results[task].setdefault("summary", {}).setdefault(negmode, {})[neg] = {
                    "within_wsi": float(np.mean(fv)) if fv else float("nan"), "pooled": float(np.mean(pv)) if pv else float("nan")}
            log.info(f"{task} {negmode} {results[task]['summary'][negmode]}")

    pd.DataFrame(per_wsi_rows).to_csv(run_dir / "per_wsi.csv", index=False)
    pd.DataFrame(inner_rows).to_csv(run_dir / "inner_cv.csv", index=False)
    pd.concat(pred_frames).to_parquet(run_dir / "predictions.parquet", index=False)
    results.update({"layer": args.layer, "n_layers": int(n_layers), "n_image_tokens": int(n_tok),
                    "model_id": config["model_id"], "revision": config["revision"],
                    "moe": bool(config.get("moe", False)), "image_processor": config.get("image_processor", {}),
                    "elapsed_s": time.time() - t0})
    import transformers
    results["env"] = {"transformers": transformers.__version__, "venv_flavor": os.environ.get("VENV_FLAVOR", "")}
    (run_dir / "results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False, default=float))
    log.info("学習のピーク使用量（T を載せてから） " + ", ".join(f"cuda:{i} {torch.cuda.max_memory_allocated(i) / 1024 ** 3:.1f} GB"
                                              for i in range(torch.cuda.device_count())))
    complete_run(run_dir)


if __name__ == "__main__":
    main()
