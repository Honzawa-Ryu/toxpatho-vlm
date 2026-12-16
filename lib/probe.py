"""線形プローブと評価の部品（docs/preregistration.md 4 節）。

- fit_logreg / predict_logreg: GPU の L2 ロジスティック回帰（LBFGS）。sklearn の C と同じ意味になるように、
  目的関数を「重み付き平均の交差エントロピー + ||w||² / (2·C·Σw)」にする。特徴は学習側の平均・標準偏差で標準化する。
- eval_sets: 課題ごとの評価の負例（N1・N2・N3）と、共陽性の除外。
- inner_folds: 外側の学習側の fold を内側の検証に使う分け方。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch


def fit_logreg(X: torch.Tensor, y: torch.Tensor, w: torch.Tensor, C: float, max_iter: int = 200) -> dict:
    """X: (n, d) float32 on device, y: (n,) {0,1}, w: (n,) 標本の重み。戻り値は標準化の統計量と係数。"""
    mu = (X * w[:, None]).sum(0) / w.sum()
    sd = (((X - mu) ** 2) * w[:, None]).sum(0).div(w.sum()).sqrt().clamp_min(1e-6)
    Z = (X - mu) / sd
    d = Z.shape[1]
    coef = torch.zeros(d, device=X.device, requires_grad=True)
    b = torch.zeros(1, device=X.device, requires_grad=True)
    opt = torch.optim.LBFGS([coef, b], lr=1, max_iter=max_iter, line_search_fn="strong_wolfe")
    wn = w / w.sum()
    lam = 1.0 / (2.0 * C * float(w.sum()))

    def closure():
        opt.zero_grad()
        z = Z @ coef + b
        loss = (wn * torch.nn.functional.binary_cross_entropy_with_logits(z, y, reduction="none")).sum() + lam * (coef ** 2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return {"mu": mu, "sd": sd, "coef": coef.detach(), "b": b.detach()}


def fit_logreg_multi(X: torch.Tensor, y: torch.Tensor, w: torch.Tensor, Cs: list[float], max_iter: int = 300) -> dict:
    """複数の C を同時に学習する（列ごとに独立な目的関数の和を LBFGS で最小化）。coef: (d, len(Cs))、b: (len(Cs),)。"""
    mu = (X * w[:, None]).sum(0) / w.sum()
    sd = (((X - mu) ** 2) * w[:, None]).sum(0).div(w.sum()).sqrt().clamp_min(1e-6)
    Z = (X - mu) / sd
    k = len(Cs)
    coef = torch.zeros(Z.shape[1], k, device=X.device, requires_grad=True)
    b = torch.zeros(k, device=X.device, requires_grad=True)
    opt = torch.optim.LBFGS([coef, b], lr=1, max_iter=max_iter, line_search_fn="strong_wolfe",
                            tolerance_grad=1e-6, tolerance_change=1e-9, history_size=20)
    wn = (w / w.sum())[:, None]
    lam = torch.tensor([1.0 / (2.0 * C * float(w.sum())) for C in Cs], device=X.device)
    yy = y[:, None].expand(-1, k)

    def closure():
        opt.zero_grad()
        z = Z @ coef + b
        loss = (wn * torch.nn.functional.binary_cross_entropy_with_logits(z, yy, reduction="none")).sum() + (lam * (coef ** 2).sum(0)).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return {"mu": mu, "sd": sd, "coef": coef.detach(), "b": b.detach()}


def predict_logreg(m: dict, X: torch.Tensor) -> torch.Tensor:
    """(n,) か、fit_logreg_multi のときは (n, len(Cs))。"""
    return ((X - m["mu"]) / m["sd"]) @ m["coef"] + m["b"]


def eval_sets(index: pd.DataFrame, task: str, other_tasks: list[str], co_positive: np.ndarray) -> dict[str, np.ndarray]:
    """課題 task の評価に使う行（正例＋負例）のマスクと、学習時の負例。値は (mask, y) ではなく、各集合の負例マスク。

    正例: task__{task}。負例から、正例と共陽性（目的の所見のポリゴンに触れる）を除く。
    """
    pos = index[f"task__{task}"].to_numpy()
    par = index["task__parenchyma"].to_numpy() & ~pos & ~co_positive
    oth = index[[f"task__{o}" for o in other_tasks if o != task]].any(axis=1).to_numpy() & ~pos & ~co_positive
    return {"pos": pos, "N1": par, "N2": par | oth, "N3": oth & ~par}


def inner_folds(outer_train_folds: list[int]) -> list[tuple[list[int], int]]:
    """外側の学習側 4 fold から、(内側の学習 fold, 内側の検証 fold) の組を 4 つ作る。"""
    return [([f for f in outer_train_folds if f != v], v) for v in outer_train_folds]


def to_device(a: np.ndarray, device: str = "cuda") -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32)).to(device)


def evaluate_sets(P: pd.DataFrame, score: str, run_folds: list[int], within_wsi_auroc, mp: int, mn: int) -> tuple[dict, list[dict]]:
    """P の列: fold, y, compound, slide_id, is_N1/is_N2/is_N3, score。N1/N2/N3 ごとに、外側 fold の WSI 内 AUROC（化合物平均）の平均と、
    WSI をまたいだ AUROC の平均を返す。2 つ目の戻り値は WSI ごとの行（ブートストラップ用）。"""
    from sklearn.metrics import roc_auc_score

    summ, rows = {}, []
    for neg in ("N1", "N2", "N3"):
        Q = P[(P["y"] == 1) | P[f"is_{neg}"]]
        fv, pv = [], []
        for k in run_folds:
            Qk = Q[Q["fold"] == k]
            pw = within_wsi_auroc(Qk, score, "y", mp, mn)
            if len(pw):
                fv.append(pw.groupby("compound")["auroc"].mean().mean())
                rows += [{"neg": neg, "fold": k, **r} for r in pw.to_dict("records")]
            if Qk["y"].nunique() == 2:
                pv.append(roc_auc_score(Qk["y"], Qk[score]))
        summ[neg] = {"within_wsi": float(np.mean(fv)) if fv else float("nan"), "pooled": float(np.mean(pv)) if pv else float("nan")}
    return summ, rows


def fit_softmax(X: torch.Tensor, y: torch.Tensor, C: float, max_iter: int = 300) -> dict:
    """多クラスの L2 ソフトマックス回帰（2026-12-16、0015 の A 用）。

    fit_logreg と同じ約束: 特徴は学習側の平均・標準偏差で標準化し、目的は
    「平均の交差エントロピー + ||W||^2 / (2*C*n)」。標本の重みは使わない
    （クラスの偏りは balanced accuracy の側で扱う）。

    1 問題ずつ解く。複数の C や複数のラベル付けを 1 回の LBFGS にまとめる作り
    （fit_logreg_multi と同じ形）も試したが、線形探索の歩幅が共有されて
    弱い正則化側が収束しきらなかった（C = 100 で目的関数が 13 倍、C = 10 で 1.8 倍。
    2026-12-16 に実測、Neon の指摘）。速さより一致を取る。
    """
    n, d = X.shape
    # 学習側に出てくるクラスだけを 0..k-1 に詰め直す（2026-12-17、Astra の指摘 2）。
    # y.max()+1 のままだと、途中に欠番のあるラベル付けで、学習側に 1 例も無いクラスの
    # 列が重み 0・切片 0 のまま残り、予測で選ばれうる。classes で元の番号に戻す。
    classes, yk = torch.unique(y, return_inverse=True)
    k = int(classes.numel())
    mu, sd = X.mean(0), X.std(0).clamp_min(1e-6)
    Z = (X - mu) / sd
    W = torch.zeros(d, k, device=X.device, requires_grad=True)
    b = torch.zeros(k, device=X.device, requires_grad=True)
    opt = torch.optim.LBFGS([W, b], lr=1, max_iter=max_iter, line_search_fn="strong_wolfe",
                            tolerance_grad=1e-6, tolerance_change=1e-9, history_size=20)
    lam = 1.0 / (2.0 * C * n)

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(Z @ W + b, yk) + lam * (W ** 2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    # 収束の記録（2026-12-17、Astra の指摘 1）。LBFGS が state に残す prev_flat_grad・prev_loss は
    # 最後の更新より前の値なので、最終の点でもう一度だけ評価して勾配と目的関数を測る
    # （1 回の順伝播・逆伝播で、300 反復に対しては無視できる）。
    st = opt.state[opt._params[0]]
    final = closure()
    gn = torch.cat([W.grad.reshape(-1), b.grad.reshape(-1)]).norm()
    opt.zero_grad(set_to_none=True)
    return {"mu": mu, "sd": sd, "W": W.detach(), "b": b.detach(), "classes": classes,
            "n_iter": int(st.get("n_iter", -1)),
            "hit_max_iter": bool(st.get("n_iter", -1) >= max_iter),
            "grad_norm": float(gn), "loss": float(final.detach())}


def predict_softmax(m: dict, X: torch.Tensor) -> torch.Tensor:
    """(n,) の予測クラス（元のラベル番号で返す）。"""
    j = (((X - m["mu"]) / m["sd"]) @ m["W"] + m["b"]).argmax(-1)
    return m["classes"][j]
