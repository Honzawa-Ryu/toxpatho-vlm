# 0015 置換の分割の再承認（Gemini 4 Neon、low）

対象コミット: `6fe0a23`（ブランチ `mllm`）
実施日: 2026-12-17

---

**判定: 承認**

計算結果・乱数系列ともに変更前（`e429789`）と完全に一致します。`rng_p`（[experiment.py]()）もブートストラップの乱数（[experiment.py]()）も `for pos in perm_positions:` の内側で毎回同じ種から初期化されており、位置の分割や実行順に依存しません。また `variant_key` に位置を足しているため、2 本のジョブを並列投入しても出力ディレクトリや `perm.csv` が衝突せず、`PERM_POSITION` 未指定時の後方互換も保たれています（[run_slurm.sh]()）。

**懸念・注意点（1 点）**
1. **`perm_power_ok` が単一位置だけの判定になる**（[experiment.py]()）
   位置を分けると各 `results.json` の `perm_power_ok` はその 1 条件だけで真偽が付くため、最終判定は必ず両ディレクトリの `perm_power` を合算して確認してください。

[exited with code 0]
