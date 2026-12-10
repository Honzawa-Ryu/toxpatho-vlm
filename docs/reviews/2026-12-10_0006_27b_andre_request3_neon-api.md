# 再確認の依頼: 0006（Qwen3.5-27B）を Andre で回す途中で OOM。ライブラリの修正と、残りを全部 Andre に回す変更

前回の承認: docs/reviews/2026-12-10_0006_27b_andre_neon-api_2.md（一致確認の前に Andre で層 0・16・48 を回す。Grace の同じ 9 本は保留のまま残す。一致の閾値は 5 層すべてでコサイン類似度の最小 ≥ 0.99・平均 ≥ 0.999）。

## 起きたこと
- Andre の 29613（層 0、fold 0,1）: 抽出 46 分、核分裂像のヘッドは完了（N1 の WSI 内 AUROC 0.962）。単細胞壊死の内側 CV の評価で GPU 0（48 GB）が OOM して落ちた（例外で止まり、結果は出ていない）。T（9710×256×5120 fp16、25.4 GB）に加えて、評価の行を T[rows] で一度に複製した 7 GB が載らなかった。前回の試運転（29606）は抽出だけで、ヘッドの学習のメモリは見ていなかった。
- Grace の 29511（層 32、fold 0,1）: 11 時間半たっても単細胞壊死の fold 1 が終わらず、12 時間の上限で切れる見込み（延長は権限が無く不可）。Grace はヘッドの学習が 1 fold 約 1.2〜2.5 時間（Andre は約 36 分）で、fold 0,1 の 1 本が 12 時間に収まらない。
- 対応として、Andre の待ちの 7 本（29615〜29621）を保留にし、OOM が確定していた 29614 を取り消した。

## 修正（コミット 80b0ceb、lib/token_head.py）
pooled_logits に rows 引数を足し、T[rows] を chunk（1024 行）ごとに切り出して計算する。train_head の評価と cv_token_head の test の 2 か所をこの呼び方に変えた。各 chunk に入る行と順番は前と同じ。
```diff
diff --git a/lib/token_head.py b/lib/token_head.py
index 04678ef..1c55352 100644
--- a/lib/token_head.py
+++ b/lib/token_head.py
@@ -12,11 +12,16 @@ import torch
 import torch.nn.functional as F
 
 
-def pooled_logits(T: torch.Tensor, wt: torch.Tensor, b: torch.Tensor, tau: float, chunk: int = 1024, return_tokens: bool = False):
-    """T: (n, N, D) fp16（正規化済み）。戻り値: パッチのスコア (n,)、return_tokens なら (n, N) のトークンのスコアも。"""
+def pooled_logits(T: torch.Tensor, wt: torch.Tensor, b: torch.Tensor, tau: float, chunk: int = 1024, return_tokens: bool = False,
+                  rows: torch.Tensor | None = None):
+    """T: (n, N, D) fp16（正規化済み）。戻り値: パッチのスコア (n,)、return_tokens なら (n, N) のトークンのスコアも。
+    rows を渡すと T[rows] を chunk 行ずつ切り出して計算する（T[rows] を一度に作らない。27B を Andre の 48 GB に載せるため、
+    2026-12-10。各 chunk に入る行と順番は T[rows] を chunk ごとに切ったときと同じなので、値は変わらない）。"""
     outs, toks = [], []
-    for i in range(0, T.shape[0], chunk):
-        tl = (T[i:i + chunk] @ wt.half()).float()
+    n = T.shape[0] if rows is None else len(rows)
+    for i in range(0, n, chunk):
+        Tc = T[i:i + chunk] if rows is None else T[rows[i:i + chunk]]
+        tl = (Tc @ wt.half()).float()
         outs.append((torch.logsumexp(tl * tau, dim=1) - math.log(tl.shape[1])) / tau + b)
         if return_tokens:
             toks.append(tl)
@@ -47,7 +52,7 @@ def train_head(T: torch.Tensor, tr: np.ndarray, y: np.ndarray, w: np.ndarray, lr
             entry = {"step": step, "wt": wt.detach().clone(), "b": b.detach().clone()}
             if eval_fn is not None:
                 with torch.no_grad():
-                    s = pooled_logits(T[torch.from_numpy(eval_rows).to(dev)], wt.detach(), b.detach(), tau).cpu().numpy()
+                    s = pooled_logits(T, wt.detach(), b.detach(), tau, rows=torch.from_numpy(eval_rows).to(dev)).cpu().numpy()
                 entry["val"] = eval_fn(s) if np.isfinite(s).all() else float("nan")
             hist.append(entry)
     del Ttr
@@ -87,7 +92,7 @@ def cv_token_head(T: torch.Tensor, y: np.ndarray, usable: np.ndarray, fold: np.n
         w = compound_capped_weights(comp[tr], y[tr], cap)
         e = train_head(T, tr, y, w, lr, tau, step, step)["hist"][-1]
         with torch.no_grad():
-            s, tl = pooled_logits(T[torch.from_numpy(te).to(T.device)], e["wt"], e["b"], tau, return_tokens=True)
+            s, tl = pooled_logits(T, e["wt"], e["b"], tau, return_tokens=True, rows=torch.from_numpy(te).to(T.device))
         patch_scores[te] = s.cpu().numpy()
         tok_scores[te] = tl.cpu().numpy().astype(np.float16)
         if log:
```
確認（判定に使わない、ジョブ 29640、A6000）: 乱数の T（5000×256×640）で、旧（T[rows] を作ってから渡す）と新（rows を渡す）を比べた。行数 1・1023・1024・1025・3001、温度 5・20 の全部で、パッチのスコアとトークンのスコアが torch.equal で一致。rows を渡さない場合も一致。既に終わった Qwen2.5・Patho-R1・9B の結果は変わらない（同じ値が出る）。
投入時に PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True を付ける（メモリの断片化を減らすだけで、値は変わらない）。

## 割り当ての変更（計画から変えた点）
- 層・fold・入力・探索範囲・評価は変更無し。
- 残りの 27B の 0006 は全部 Andre で回す（15 本: 層 0・16・32・48・64 × fold 0,1 / 2,3 / 4）。層 0 の 0,1 と 2,3 は投入し直し、層 32 と 64 の 6 本を新たに投入、保留中の 7 本は修正を写してから保留を解く。
- Grace の残り 5 本（29512・29513・29523〜29525）は、一致確認が通るまで保留のまま残し、通ったら取り消す（前回の条件 1 と同じ扱い）。Grace の 29511 の出力は使わない（上限で切れるので出力が出ない）。
- 一致確認（Grace の 29608、grace01）は 29511 が切れた後に走る。27B の 0004・0005 は Grace で回したので、一致確認は引き続き必要。閾値は前回固定したまま。
- Andre の出力は一致確認が通るまで filesrv02 に写さない（前回の条件 2 のまま）。

## 返答の形
判定（承認・条件付き承認・差し戻し）と、重要な順に最大 3 点の指摘を各 2 行まで。
