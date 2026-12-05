"""画像トークンのヘッド（docs/preregistration.md 3〜4 節）。toxpatho-uni 0021 の fit_head と同じ形。

トークンを L2 正規化 → 線形（D → 1）でトークンごとのスコア s_t → (logsumexp(τ·s_t) − log N) / τ + b でまとめる。
0 から学習、全データ 1 バッチ、Adam、交差エントロピー（標本の重みつき）。eval_every ステップごとに検証の値を記録する。
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F


def pooled_logits(T: torch.Tensor, wt: torch.Tensor, b: torch.Tensor, tau: float, chunk: int = 1024, return_tokens: bool = False):
    """T: (n, N, D) fp16（正規化済み）。戻り値: パッチのスコア (n,)、return_tokens なら (n, N) のトークンのスコアも。"""
    outs, toks = [], []
    for i in range(0, T.shape[0], chunk):
        tl = (T[i:i + chunk] @ wt.half()).float()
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
                    s = pooled_logits(T[torch.from_numpy(eval_rows).to(dev)], wt.detach(), b.detach(), tau).cpu().numpy()
                entry["val"] = eval_fn(s) if np.isfinite(s).all() else float("nan")
            hist.append(entry)
    del Ttr
    return {"hist": hist}
