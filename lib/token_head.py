"""画像トークンのヘッド（docs/preregistration.md 3〜4 節）。toxpatho-uni 0021 の fit_head と同じ形。

トークンを L2 正規化 → 線形（D → 1）でトークンごとのスコア s_t → (logsumexp(τ·s_t) − log N) / τ + b でまとめる。
0 から学習、全データ 1 バッチ、Adam、交差エントロピー（標本の重みつき）。eval_every ステップごとに検証の値を記録する。

**置き場（2026-12-16）**: T は CPU に置いたままでよく、学習側・検証側の行だけを GPU に切り出して使う。
以前は T を丸ごと GPU に載せたうえで `Ttr = T[tr]` と複製していたため、MedGemma 27B（T が 26.7 GB）では
学習の段で 80 GB 近く使い、A6000 の 48 GB に載らなかった。切り出す行は同じで順番も同じなので、値は変わらない。
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F


def gather_rows(T: torch.Tensor, rows: np.ndarray, dev, chunk: int = 1024) -> torch.Tensor:
    """T の rows 行を dev の上に切り出す。chunk 行ずつ写すので、途中に丸ごとの複製を作らない。

    T は CPU でも GPU でもよい。戻り値は T[rows] と同じ値・同じ並び。
    """
    r = torch.as_tensor(np.asarray(rows), dtype=torch.long)
    if T.is_cuda and torch.device(dev).type == "cuda":
        return T.index_select(0, r.to(T.device)).to(dev)
    out = torch.empty((len(r), T.shape[1], T.shape[2]), dtype=T.dtype, device=dev)
    for i in range(0, len(r), chunk):
        out[i:i + chunk] = T[r[i:i + chunk]].to(dev)
    return out


def pooled_logits(T: torch.Tensor, wt: torch.Tensor, b: torch.Tensor, tau: float, chunk: int = 1024,
                  return_tokens: bool = False):
    """T: (n, N, D) fp16（正規化済み、GPU）。戻り値: パッチのスコア (n,)、return_tokens なら (n, N) のトークンのスコアも。

    chunk 行ずつ計算する（一度に (n, N) を作らない。27B を Andre の 48 GB に載せるため、2026-12-10）。
    """
    outs, toks = [], []
    for i in range(0, T.shape[0], chunk):
        tl = (T[i:i + chunk] @ wt.half()).float()
        outs.append((torch.logsumexp(tl * tau, dim=1) - math.log(tl.shape[1])) / tau + b)
        if return_tokens:
            toks.append(tl)
    s = torch.cat(outs)
    return (s, torch.cat(toks)) if return_tokens else s


def train_head(Ttr: torch.Tensor, ytr: np.ndarray, w: np.ndarray, lr: float, tau: float, steps: int,
               eval_every: int, Tev: torch.Tensor | None = None, eval_fn=None) -> dict:
    """Ttr（学習側の行を GPU に切り出したもの）で学習。eval_every ごとに eval_fn(Tev の行のスコア) を記録し、各時点の係数も返す。

    ytr・w は Ttr と同じ並び。Ttr と Tev は呼ぶ側が切り出して渡す（内側 CV の格子では使い回せるため）。
    """
    dev = Ttr.device
    yt = torch.from_numpy(np.asarray(ytr)).float().to(dev)
    wtr = torch.from_numpy(w).float().to(dev)
    D = Ttr.shape[2]
    wt = torch.zeros(D, device=dev, requires_grad=True)
    b = torch.zeros(1, device=dev, requires_grad=True)
    opt = torch.optim.Adam([wt, b], lr=lr)
    hist = []
    for step in range(1, steps + 1):
        tl = (Ttr @ wt.half()).float()
        logit = (torch.logsumexp(tl * tau, dim=1) - math.log(tl.shape[1])) / tau + b
        loss = F.binary_cross_entropy_with_logits(logit, yt, weight=wtr)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % eval_every == 0:
            entry = {"step": step, "wt": wt.detach().clone(), "b": b.detach().clone()}
            if eval_fn is not None:
                with torch.no_grad():
                    s = pooled_logits(Tev, wt.detach(), b.detach(), tau).cpu().numpy()
                entry["val"] = eval_fn(s) if np.isfinite(s).all() else float("nan")
            hist.append(entry)
    return {"hist": hist}


def cv_token_head(T: torch.Tensor, y: np.ndarray, usable: np.ndarray, fold: np.ndarray, run_folds: list[int], n_folds: int,
                  comp: np.ndarray, hc: dict, cap: float, tie_eps: float, wsi_auc, inner_folds, compound_capped_weights,
                  log=None, dev=None, reuse_inner=False):
    """外側 fold ごとに内側 CV で (学習率, 温度, ステップ) を選び、学習側全体で学習し直して test のスコアを出す。

    T は CPU でも GPU でもよい。学習側・検証側の行だけを dev（既定は T の置き場）に切り出して使う。
    wsi_auc(rows, y, scores) は検証行の WSI 内 AUROC を返す関数。同点は小さい学習率・小さい温度・早いステップ。
    戻り値: chosen（fold → 設定）、patch_scores (N,)、tok_scores (N, n_tok) fp16、inner_rows（表）。
    """
    dev = T.device if dev is None else torch.device(dev)
    N, n_tok = T.shape[0], T.shape[1]
    tok_scores = np.full((N, n_tok), np.nan, dtype=np.float16)
    patch_scores = np.full(N, np.nan)
    chosen, inner_rows = {}, []
    # 同じ3 foldでの学習は2回現れる。検証値は共有せず、係数だけをこの呼び出し内で再利用。
    cache = {}
    for k in run_folds:
        tr_folds = [f for f in range(n_folds) if f != k]
        grid = {}
        for itr_f, v in inner_folds(tr_folds):
            itr = np.where(usable & np.isin(fold, itr_f))[0]
            iv = np.where(usable & (fold == v))[0]
            w = compound_capped_weights(comp[itr], y[itr], cap)
            # 格子の 16 通りで同じ行を使うので、切り出しは 1 回だけにする
            if not reuse_inner:
                Titr, Tiv = gather_rows(T, itr, dev), gather_rows(T, iv, dev)
                for lr in hc["lr_grid"]:
                    for tau in hc["temperature_grid"]:
                        h = train_head(Titr, y[itr], w, lr, tau, hc["steps"], hc["eval_every"], Tiv,
                                       lambda s, iv=iv: wsi_auc(iv, y, s))
                        for e in h["hist"]:
                            grid.setdefault((lr, tau, e["step"]), []).append(e["val"])
                del Titr, Tiv
                torch.cuda.empty_cache()
                continue
            key = itr.tobytes()
            saved = cache.pop(key, None)
            Titr = gather_rows(T, itr, dev) if saved is None else None
            Tiv = gather_rows(T, iv, dev)
            histories = {}
            for lr in hc["lr_grid"]:
                for tau in hc["temperature_grid"]:
                    if saved is None:
                        hist = train_head(Titr, y[itr], w, lr, tau, hc["steps"], hc["eval_every"])["hist"]
                        histories[lr, tau] = hist
                    else:
                        hist = saved[lr, tau]
                    with torch.no_grad():
                        scores = torch.stack([pooled_logits(Tiv, e["wt"], e["b"], tau)
                                              for e in hist]).cpu().numpy()
                    for e, s in zip(hist, scores):
                        val = wsi_auc(iv, y, s) if np.isfinite(s).all() else float("nan")
                        grid.setdefault((lr, tau, e["step"]), []).append(val)
            if saved is None and v in run_folds:
                cache[key] = histories
            del Titr, Tiv
            torch.cuda.empty_cache()
        means = {key: float(np.nanmean(v)) for key, v in grid.items()}
        inner_rows += [{"fold": k, "lr": a, "tau": b_, "step": c, "inner_auroc": m} for (a, b_, c), m in means.items()]
        top = max(means.values())
        lr, tau, step = sorted(key for key, m in means.items() if m >= top - tie_eps)[0]
        chosen[k] = {"lr": lr, "tau": tau, "step": step, "inner_auroc": top, "at_edge_lr": lr in (hc["lr_grid"][0], hc["lr_grid"][-1]), "at_edge_step": step == hc["steps"]}
        tr = np.where(usable & (fold != k))[0]
        te = np.where(fold == k)[0]
        w = compound_capped_weights(comp[tr], y[tr], cap)
        Ttr = gather_rows(T, tr, dev)
        e = train_head(Ttr, y[tr], w, lr, tau, step, step)["hist"][-1]
        del Ttr
        torch.cuda.empty_cache()
        Tte = gather_rows(T, te, dev)
        with torch.no_grad():
            s, tl = pooled_logits(Tte, e["wt"], e["b"], tau, return_tokens=True)
        patch_scores[te] = s.cpu().numpy()
        tok_scores[te] = tl.cpu().numpy().astype(np.float16)
        del Tte
        torch.cuda.empty_cache()
        if log:
            log.info(f"fold {k} chosen {chosen[k]}")
    return chosen, patch_scores, tok_scores, inner_rows
