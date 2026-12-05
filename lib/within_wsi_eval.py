"""同じ WSI の中の正例・負例で AUROC を出し、WSI → 化合物の順に平均する（化合物を等重みにする）。

WSI の間の染色・投与の違いではなく、同じ WSI の中で病変のあるパッチを見分けられるかを測る。
"""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


def within_wsi_auroc(df: pd.DataFrame, score: str, label: str = "y", min_pos: int = 1, min_neg: int = 10) -> pd.DataFrame:
    """WSI ごとの AUROC・AUPRC。df の列: slide_id, compound, label(0/1), score。両クラスが足りない WSI は除く。"""
    rows = []
    for (cpd, sid), d in df.groupby(["compound", "slide_id"], sort=True):
        y = d[label].to_numpy()
        n_pos, n_neg = int(y.sum()), int((1 - y).sum())
        if n_pos < min_pos or n_neg < min_neg:
            continue
        s = d[score].to_numpy()
        rows.append({"compound": cpd, "slide_id": sid, "n_pos": n_pos, "n_neg": n_neg, "pos_rate": n_pos / len(y),
                     "auroc": roc_auc_score(y, s), "auprc": average_precision_score(y, s)})
    return pd.DataFrame(rows)


def summarize(per_wsi: pd.DataFrame) -> dict:
    """WSI → 化合物 → 全体の順に平均。pooled ではない。"""
    if len(per_wsi) == 0:
        return {"n_wsi": 0, "n_compounds": 0, "auroc": float("nan"), "auprc": float("nan"), "pos_rate": float("nan")}
    c = per_wsi.groupby("compound")[["auroc", "auprc", "pos_rate"]].mean()
    return {"n_wsi": int(len(per_wsi)), "n_compounds": int(len(c)), "auroc": float(c["auroc"].mean()),
            "auprc": float(c["auprc"].mean()), "pos_rate": float(c["pos_rate"].mean())}


def compound_capped_weights(compound: np.ndarray, y: np.ndarray, cap: int) -> np.ndarray:
    """学習時のパッチの重み。クラスごとに、1 化合物の重みの合計が cap を超えないようにし、そのうえで両クラスの合計を揃える。"""
    w = np.ones(len(y), dtype=float)
    key = pd.Series(list(zip(compound, y)))
    n = key.map(key.value_counts()).to_numpy()
    w = np.minimum(1.0, cap / n)
    for cls in (0, 1):
        m = y == cls
        if m.any():
            w[m] *= 0.5 * len(y) / w[m].sum()
    return w
