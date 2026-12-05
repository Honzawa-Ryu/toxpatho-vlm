"""0006 画像トークンのヘッド（プローブ (b)）。1 ジョブ = 1 層。docs/preregistration.md の 3〜4 節に従う。

内側 CV: 外側の学習側 4 fold で 1 fold ずつ検証にし、(学習率, 温度, ステップ) を内側 AUROC（同じ WSI の中、学習時の負例の集合）の平均で選ぶ。
同点（差 tie_eps 未満）は小さい学習率・早いステップを選ぶ。選んだ設定で学習側 4 fold 全体で学習し直し、test のパッチとトークンのスコアを出す。
"""
import argparse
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
    from lib.token_head import pooled_logits, train_head
    from lib.within_wsi_eval import compound_capped_weights, within_wsi_auroc

    ap = argparse.ArgumentParser()
    ap.add_argument("--layer", type=int, required=True)
    ap.add_argument("--folds", default="", help="外側 fold をカンマ区切りで（空なら config の outer_folds_to_run）")
    args = ap.parse_args()
    config = yaml.safe_load(open(Path(__file__).parent / "config.yml"))
    if args.folds:
        config["outer_folds_to_run"] = [int(f) for f in args.folds.split(",")]
    variant_key = f"layer{args.layer}__folds{''.join(map(str, config['outer_folds_to_run']))}"
    run_dir = Path(get_run_dir(project_root, __file__, variant_key, output_root=os.environ.get("OUTPUT_ROOT")))
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(run_dir / "experiment.log")])
    log = logging.getLogger()
    write_run_metadata(run_dir, exp_name=os.environ["EXP_NAME"], variant_key=variant_key)

    import torch
    import torch.nn.functional as F
    from huggingface_hub import snapshot_download
    from PIL import Image
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    torch.manual_seed(config["seed"])
    K = pd.read_parquet(config["patches"])
    K["slide_id"] = K["slide_id"].astype(str)
    imgs = np.load(project_root / config["images_256"], mmap_mode="r")
    N = len(K)

    # --- 画像トークンの抽出（この層だけ）---
    t0 = time.time()
    model_dir = Path(snapshot_download(config["model_id"], revision=config["revision"]))
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_dir, torch_dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda").eval()
    processor = AutoProcessor.from_pretrained(model_dir)
    text = processor.apply_chat_template([{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": config["neutral_prompt"]}]}],
                                         tokenize=False, add_generation_prompt=True)
    T = None
    bs = config["batch_size"]
    for b0 in range(0, N, bs):
        idx = np.arange(b0, min(b0 + bs, N))
        batch = [Image.fromarray(imgs[i]).resize((config["size"], config["size"]), Image.BICUBIC) for i in idx]
        inp = processor(text=[text] * len(idx), images=batch, return_tensors="pt").to("cuda")
        with torch.inference_mode():
            out = model(**inp, output_hidden_states=True)
        pos = (inp["input_ids"][0] == model.config.image_token_id).nonzero()[:, 0]
        h = F.normalize(out.hidden_states[args.layer][:, pos].float(), dim=-1).half()
        if T is None:
            T = torch.empty((N, len(pos), h.shape[-1]), dtype=torch.float16, device="cuda")
        T[idx[0]:idx[-1] + 1] = h
        del out
        if b0 // bs % 200 == 0:
            log.info(f"extract {b0 + len(idx)}/{N} {time.time() - t0:.0f}s")
    del model
    torch.cuda.empty_cache()
    n_tok = T.shape[1]
    log.info(f"tokens {tuple(T.shape)} in {time.time() - t0:.0f}s")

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
        fold = K["compound"].map(fm).to_numpy()
        co = KT[[f"touch__{label_col(l)}" for l in labels]].fillna(False).any(axis=1).to_numpy()
        S = eval_sets(K, task, config["other_tasks"], co)
        y = S["pos"].astype(int)
        for negmode in config["neg_modes"]:
            train_neg = S["N1"] if negmode == "plain" else S["N2"]
            usable = S["pos"] | train_neg
            tok_scores = np.full((N, n_tok), np.nan, dtype=np.float16)
            patch_scores = np.full(N, np.nan)
            chosen = {}
            for k in run_folds:
                tr_folds = [f for f in range(config["n_folds"]) if f != k]
                grid = {}
                for itr_f, v in inner_folds(tr_folds):
                    itr = np.where(usable & np.isin(fold, itr_f))[0]
                    iv = np.where(usable & (fold == v))[0]
                    w = compound_capped_weights(comp_all[itr], y[itr], config["compound_cap"])
                    for lr in hc["lr_grid"]:
                        for tau in hc["temperature_grid"]:
                            h = train_head(T, itr, y, w, lr, tau, hc["steps"], hc["eval_every"], iv, lambda s: wsi_auc(iv, y, s))
                            for e in h["hist"]:
                                grid.setdefault((lr, tau, e["step"]), []).append(e["val"])
                means = {key: float(np.nanmean(v)) for key, v in grid.items()}
                inner_rows += [{"task": task, "neg_mode": negmode, "fold": k, "lr": a, "tau": b_, "step": c, "inner_auroc": m}
                               for (a, b_, c), m in means.items()]
                top = max(means.values())
                lr, tau, step = sorted(key for key, m in means.items() if m >= top - config["tie_eps"])[0]
                chosen[k] = {"lr": lr, "tau": tau, "step": step, "inner_auroc": top,
                             "at_edge_lr": lr in (hc["lr_grid"][0], hc["lr_grid"][-1])}
                tr = np.where(usable & (fold != k))[0]
                te = np.where(fold == k)[0]
                w = compound_capped_weights(comp_all[tr], y[tr], config["compound_cap"])
                h = train_head(T, tr, y, w, lr, tau, step, step)
                e = h["hist"][-1]
                with torch.no_grad():
                    s, tl = pooled_logits(T[torch.from_numpy(te).cuda()], e["wt"], e["b"], tau, return_tokens=True)
                patch_scores[te] = s.cpu().numpy()
                tok_scores[te] = tl.cpu().numpy().astype(np.float16)
                log.info(f"{task} {negmode} fold {k} chosen {chosen[k]} ({time.time() - t0:.0f}s)")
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
    results.update({"layer": args.layer, "n_image_tokens": int(n_tok), "elapsed_s": time.time() - t0})
    (run_dir / "results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False, default=float))
    complete_run(run_dir)


if __name__ == "__main__":
    main()
