"""画像トークンのヘッド（docs/preregistration.md 3〜4 節）。toxpatho-uni 0021 の fit_head と同じ形。

トークンを L2 正規化 → 線形（D → 1）でトークンごとのスコア s_t → (logsumexp(τ·s_t) − log N) / τ + b でまとめる。
0 から学習、全データ 1 バッチ、Adam、交差エントロピー（標本の重みつき）。eval_every ステップごとに検証の値を記録する。
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F


def pooled_logits(T: torch.Tensor, wt: torch.Tensor, b: torch.Tensor, tau: float, chunk: int = 1024, return_tokens: bool = False,
                  rows: torch.Tensor | None = None):
    """T: (n, N, D) fp16（正規化済み）。戻り値: パッチのスコア (n,)、return_tokens なら (n, N) のトークンのスコアも。
    rows を渡すと T[rows] を chunk 行ずつ切り出して計算する（T[rows] を一度に作らない。27B を Andre の 48 GB に載せるため、
    2026-12-10。各 chunk に入る行と順番は T[rows] を chunk ごとに切ったときと同じなので、値は変わらない）。"""
    outs, toks = [], []
    n = T.shape[0] if rows is None else len(rows)
    for i in range(0, n, chunk):
        Tc = T[i:i + chunk] if rows is None else T[rows[i:i + chunk]]
        tl = (Tc @ wt.half()).float()
        outs.append((torch.logsumexp(tl * tau, dim=1) - math.log(tl.shape[1])) / tau + b)
        if return_tokens:
            toks.append(tl)
    s = torch.cat(outs)
    return (s, torch.cat(toks)) if return_tokens else s


def train_head(T: torch.Tensor, tr: np.ndarray, y: np.ndarray, w: np.ndarray, lr: float, tau: float, steps: int,
               eval_every: int, eval_rows: np.ndarray | None = None, eval_fn=None) -> dict:
    """tr の行で学習。eval_every ごとに eval_fn(eval_rows のスコア) を記録し、各時点の係数も返す。"""
    dev = T.device
    Ttr = T[torch.from_numpy(tr).to(dev)]
    ytr = torch.from_numpy(y[tr]).float().to(dev)
    wtr = torch.from_numpy(w).float().to(dev)
    D = T.shape[2]
    wt = torch.zeros(D, device=dev, requires_grad=True)
    b = torch.zeros(1, device=dev, requires_grad=True)
    opt = torch.optim.Adam([wt, b], lr=lr)
    hist = []
    for step in range(1, steps + 1):
        tl = (Ttr @ wt.half()).float()
        logit = (torch.logsumexp(tl * tau, dim=1) - math.log(tl.shape[1])) / tau + b
        loss = F.binary_cross_entropy_with_logits(logit, ytr, weight=wtr)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % eval_every == 0:
            entry = {"step": step, "wt": wt.detach().clone(), "b": b.detach().clone()}
            if eval_fn is not None:
                with torch.no_grad():
                    s = pooled_logits(T, wt.detach(), b.detach(), tau, rows=torch.from_numpy(eval_rows).to(dev)).cpu().numpy()
                entry["val"] = eval_fn(s) if np.isfinite(s).all() else float("nan")
            hist.append(entry)
    del Ttr
    return {"hist": hist}


def cv_token_head(T: torch.Tensor, y: np.ndarray, usable: np.ndarray, fold: np.ndarray, run_folds: list[int], n_folds: int,
                  comp: np.ndarray, hc: dict, cap: float, tie_eps: float, wsi_auc, inner_folds, compound_capped_weights, log=None):
    """外側 fold ごとに内側 CV で (学習率, 温度, ステップ) を選び、学習側全体で学習し直して test のスコアを出す。

    wsi_auc(rows, y, scores) は検証行の WSI 内 AUROC を返す関数。同点は小さい学習率・小さい温度・早いステップ。
    戻り値: chosen（fold → 設定）、patch_scores (N,)、tok_scores (N, n_tok) fp16、inner_rows（表）。
    """
    N, n_tok = T.shape[0], T.shape[1]
    tok_scores = np.full((N, n_tok), np.nan, dtype=np.float16)
    patch_scores = np.full(N, np.nan)
    chosen, inner_rows = {}, []
    for k in run_folds:
        tr_folds = [f for f in range(n_folds) if f != k]
        grid = {}
        for itr_f, v in inner_folds(tr_folds):
            itr = np.where(usable & np.isin(fold, itr_f))[0]
            iv = np.where(usable & (fold == v))[0]
            w = compound_capped_weights(comp[itr], y[itr], cap)
            for lr in hc["lr_grid"]:
                for tau in hc["temperature_grid"]:
                    h = train_head(T, itr, y, w, lr, tau, hc["steps"], hc["eval_every"], iv, lambda s, iv=iv: wsi_auc(iv, y, s))
                    for e in h["hist"]:
                        grid.setdefault((lr, tau, e["step"]), []).append(e["val"])
        means = {key: float(np.nanmean(v)) for key, v in grid.items()}
        inner_rows += [{"fold": k, "lr": a, "tau": b_, "step": c, "inner_auroc": m} for (a, b_, c), m in means.items()]
        top = max(means.values())
        lr, tau, step = sorted(key for key, m in means.items() if m >= top - tie_eps)[0]
        chosen[k] = {"lr": lr, "tau": tau, "step": step, "inner_auroc": top, "at_edge_lr": lr in (hc["lr_grid"][0], hc["lr_grid"][-1]), "at_edge_step": step == hc["steps"]}
        tr = np.where(usable & (fold != k))[0]
        te = np.where(fold == k)[0]
        w = compound_capped_weights(comp[tr], y[tr], cap)
        e = train_head(T, tr, y, w, lr, tau, step, step)["hist"][-1]
        with torch.no_grad():
            s, tl = pooled_logits(T, e["wt"], e["b"], tau, return_tokens=True, rows=torch.from_numpy(te).to(T.device))
        patch_scores[te] = s.cpu().numpy()
        tok_scores[te] = tl.cpu().numpy().astype(np.float16)
        if log:
            log.info(f"fold {k} chosen {chosen[k]}")
    return chosen, patch_scores, tok_scores, inner_rows
