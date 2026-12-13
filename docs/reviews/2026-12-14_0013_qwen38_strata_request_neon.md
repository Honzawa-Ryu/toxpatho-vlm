# Neon への依頼: 0013 に Qwen3.8-Flash-Next Q8_0（論文 2612.15161 の方式）を足す本番の投入前レビュー

リポジトリ: /home/benze/workspace/toxpatho-vlm（ブランチ mllm、コミット 4b6dea2）

## 背景
0013 は、Bayer の専門家ラベル 272 枚を、ローカルの MLLM に選択肢から答えさせる探索的な比較です（判定規則なし。閉じたモデルの 0045 と同じ表に並べる）。
本人の依頼で Qwen3.8-Flash-Next（125B の MoE、画像対応）を足します。bf16 は 354 GB で載らないので、arXiv 2612.15161 の方式で動かします。
- エンジン: Strata v0.1.27 + dsc-chiba-u/uma-moe 6ab1216 の p1d パッチ（論文の Q8_0 の全結果の版）、MIT。CUDA 13.0.2・sm_121 でビルド。
- 重み: unsloth/Qwen3.8-Flash-Next-GGUF@f5d175de の Q8_0（188 GB）。専門家の一部（GPU 1,024 個、DRAM 66.8 GiB）以外は grace01 のローカル NVMe から読む。
- 画像の部品: ISTA-DASLab の mmproj BF16（Strata の既定）、GPU、画像トークン 1024 まで。

## 計画から変えた点
- このモデルだけ量子化（Q8_0）で、エンジンも transformers ではなく Strata（OpenAI 互換のサーバー経由）。ほかのモデルは transformers・bf16。報告にこの違いを書く。
- それ以外（272 枚、指示文、選択肢、parse、temperature 0 の 1 回、max_new_tokens 2048、思考なし）はほかのモデルと同じ。サンプル数の削減なし。

## 動作確認（判断に使わない）
- CUDA 12.8・sm_120 の版は、長いプロンプトで prefill が `illegal memory access` で落ちた（29815・29816）。CUDA 13・sm_121 で作り直した（論文と同じ）。
- 29830（CUDA 13 版）: 論文の指示文 2 つ（code_en 34 トークン→256、long5k 5,412 トークン→200）で、論文の requests.jsonl の出力と文字単位で完全に一致。0013 の画像 3 枚は 3 枚とも JSON を読めた（23〜25 秒、319〜403 トークン、上限に届かず）。
- 29831: experiment_strata.py を --limit=3 で（結果は依頼の末尾に追記）。

## 要所の抜粋
experiments/0013_20261209_bayer_label_survey_local/experiment_strata.py:
```python
assert prompt_sha == config["expected_prompt_sha"]          # 0045 と同じ指示文
assert len(items) == 272
with StrataServer(run_dir / "strata") as srv:
    res["paper_check"] = paper_check(run_dir / "strata")
    assert all(v["same_as_paper"] for v in res["paper_check"].values()), "論文の出力と一致しない。止める"
    ...
    d, sec = post({"max_tokens": config["max_new_tokens"], "stream": False, "temperature": 0,
                   "chat_template_kwargs": {"enable_thinking": False},
                   "messages": [{"role": "user", "content": [{"type": "image_url", ...}, {"type": "text", "text": prompt}]}]})
    j = parse(text, opts)        # experiment.py の parse（0045 と同じ）。読めなければ失敗として数える（analyze.py で「当たらなかった」）
    rec = {... "hit_max_new_tokens": finish_reason == "length", "n_image_tokens": None, ...}   # 列は experiment.py と同じ
```
post が失敗（HTTP エラー、エンジンの停止）したら例外で止まる（握りつぶさない）。
tools/strata_uma/strata_server.py の make_config: 論文の f_ours_t60_mtp の引数そのまま（--expert-cache 1024 --expert-tier pack --expert-tier-gib 66.8 --spec 4 --mtp ... --kv int8 --max-context 32768）に、setup.py が画像ありで足す `--vision --vram-reserve-mib 700`。
run_slurm_strata.sh: large-grace、grace01 固定、GPU 1、20 CPU、115 GB、4 時間。

## ファイル
- experiments/0013_20261209_bayer_label_survey_local/experiment_strata.py、run_slurm_strata.sh、config.yml（末尾の qwen38_flash_next_q8_strata）
- tools/strata_uma/strata_server.py、build13.sh、prepare.sh、paper_code_en.json、paper_long5k.json
- docs/STATUS.md の 2026-12-12 の項

## 見てほしい点
計画にない簡略化、隠れた代替処理（失敗の握りつぶし、ダミー値）、データ漏洩（学習はしない。評価のみ）、評価の付け替え、ハードコードした数値、計画・設定・コードの食い違い。特に、量子化・別エンジンのモデルを同じ表に並べる扱いが妥当か。

判定（承認・条件付き承認・差し戻し）と、重要な順に最大 5 点の指摘（各 2 行まで）で答えてください。

## 追記: 29831（experiment_strata.py --limit=3）
COMPLETED、2 分 10 秒。論文の確認は 2 つとも一致。3 枚とも読めた（32.2 秒 526 トークン、10.2 秒 50 トークン、9.9 秒 49 トークン）。起動 40 秒、読み込み後の空き 35.2 GiB。
272 枚で約 1〜2 時間の見込み（4 時間の枠）。
