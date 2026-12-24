"""GH200向けに旧経路と係数再利用の結果・時間を比較する。実験出力は書かない。"""
import time

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from lib.probe import inner_folds
from lib.token_head import cv_token_head, train_head
from lib.within_wsi_eval import compound_capped_weights


def check(dim):
    torch.manual_seed(42)
    n = 160
    x = torch.randn(n, 256, dim, device="cuda", dtype=torch.float16)
    x = torch.nn.functional.normalize(x, dim=-1).cpu()
    y = np.arange(n) % 2
    folds = np.arange(n) % 5
    hc = dict(lr_grid=[0.003, 0.03], temperature_grid=[5., 20.], steps=20, eval_every=5)
    train_head(x[:32].cuda(), y[:32], np.ones(32), .003, 5., 3, 3)
    torch.cuda.synchronize()
    results = []
    for fast in (False, True):
        start = time.monotonic()
        results.append(cv_token_head(
            x.cuda() if fast else x, y, np.arange(n) % 7 != 0, folds, list(range(5)), 5,
            np.arange(n) // 8, hc, 150, .001,
            lambda rows, labels, scores: roc_auc_score(labels[rows], scores),
            inner_folds, compound_capped_weights, dev="cuda", reuse_inner=fast))
        torch.cuda.synchronize()
        print(dim, fast, time.monotonic() - start, flush=True)
    a, b = results
    assert a[0] == b[0] and a[3] == b[3]
    for i in (1, 2):
        np.testing.assert_array_equal(a[i], b[i])
    print(dim, "PASS", flush=True)


for dim in (2816, 5376):
    check(dim)
