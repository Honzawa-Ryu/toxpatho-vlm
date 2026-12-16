# Gemini 4 Neon のレビュー（段階 3、第 1 回）

- 日付: 2026-12-16
- モデル: `gemini-4-neon-low`（`agy --mode plan`）
- 対象コミット: `eeb7dab`（ブランチ `mllm`）
- 依頼: `docs/reviews/2026-12-16_report_gemma_results_request.md`

---

**判定: 条件付き承認**

以下の 5 点を修正すれば承認できます（重要な順）。

1. **図 4 の凡例と本文の食い違い**（[report_figures.py](file:///home/benze/workspace/toxpatho-vlm/tools/report_figures.py#L170) vs [report.md](file:///home/benze/workspace/toxpatho-vlm/docs/report.md#L132)）
   図 4 の凡例は「対照: 組織の重心」だが、本文 4 節の表は「対照（組織内の一様）」となっている。`tissue_hit` の実際の定義に合わせてどちらかに統一すること。
2. **図 6 の凡例での「保留」の誤用**（[report_figures.py](file:///home/benze/workspace/toxpatho-vlm/tools/report_figures.py#L241)）
   凡例の「判定は保留（0006・0009 が未了）」は、図 2 の事前登録の判定区分「保留」と語が衝突し誤解を招く。「判定未算出」または「判定なし（事後群・0009 未了）」に改めること。
3. **Gemma 系の「判定」の扱いの揺れ**（[report.md](file:///home/benze/workspace/toxpatho-vlm/docs/report.md#L232), [report.md](file:///home/benze/workspace/toxpatho-vlm/docs/report.md#L323)）
   7 節冒頭で「事前登録の判定の対象外」としつつ、直後と 10 節では「0006・0009 が済むまで判定は出せません」と読める表現になっている。0009 完了後も事前登録の判定ではなく「同じ規則を参考として当てた集計」にとどめる旨を明記すること。
4. **図 2 が判定区分を色だけに依存している**（[report_figures.py](file:///home/benze/workspace/toxpatho-vlm/tools/report_figures.py#L90-L96)）
   図 2 の 3 区分（支持・保留・基準に届かない）がすべて同じ丸マーカー・実線で、色覚多様性やモノクロ出力で区別できない。図 3・5 と同様にマーカー形状（例: `o` / `s` / `^`）でも区別すること。
5. **図 3 の y 軸範囲が自動設定（切り取り）**（[report_figures.py](file:///home/benze/workspace/toxpatho-vlm/tools/report_figures.py#L144-L156)）
   `ylim` 未指定のため高 AUROC 帯が拡大され、深い層での低下幅が実際より大きく見える恐れがある。0.5〜1.0 などに固定するか、キャプションで y 軸の切り取りを明記すること。

（事後の観察と事前仮説の分離、組 A・B が 0013 と逆になる点の記述、7.4 節の非有限次元除外の開示はいずれも妥当でした。）

