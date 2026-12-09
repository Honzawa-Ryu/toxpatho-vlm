# 0013 Bayer の専門家ラベル当てを、ローカルの MLLM で解く

2026-12-09 作成。本人の希望（「いろんなモデルで試してほしい」）による。探索的な比較で、判定規則は置かない。

## 問い

patch-prototype-making の 0045 では、閉じたモデル（CLI 経由の 12 設定）に Bayer の局所ラベル当てを解かせた。結果は Gemini 4 Neon 0.77、Claude Opus 0.67、GPT-6.2-sol 0.66 などだった。同じ問題を、手元のクラスタで動くオープンなモデルに解かせると、どこに並ぶか。あわせて、医療・病理で追加学習したモデル（Patho-R1・Lingshu・MedGemma）は、元のモデルより当たるか。

本リポの本流（RQ1・RQ2）とは別の問いで、本流の判定には使わない。計画書 10 章（閉じたモデルを本リポのパッチで回す）とも別。10 章は本リポの 256 px の視野で比べ、こちらは 0045 の与え方（周辺 1024 px つき）にそろえる。数字は混ぜない。

## 0045 からそろえるもの

- 画像: 0045 の 272 枚（10 ラベル、Bayer 開発用 WSI から 0044 で切り出し）。合成画像は、上がパッチ 256 px を 2 倍、下が周辺 1024 px を 512 px に縮めたもの（512 × 1032 px）。patch-prototype-making の `data/mllm_bayer`（Git 管理外）から 272 枚だけ `data/bayer_label_survey/` に写した。
- 指示文と選択肢: 0045 の `run_survey.py` の `prompt_for` と `config.yml` の `options` をそのまま写した。ハッシュ（`d56e1a431951012d`）が 0045 の全 2,897 回答と一致することを、実行の初めに assert で確かめる。
- 回答の読み取り: 0045 の `parse` と同じ（出力中の最後の有効な JSON、`present` を選択肢の名前に絞る）。
- 主指標: 抽出元ラベルが `present` に含まれた割合をラベル別に出し、10 ラベルで等重みに平均する（マクロ再現率）。読めなかった回答は当たらなかったとして数える。抽出元以外の回答は誤りとしない。
- 区間: 化合物単位のクラスターブートストラップ（2,000 回、seed 45）。
- `analyze.py` で 0045 の回答から計算し直すと、0045 の summary.csv とマクロ再現率・主要一致率が全モデルで一致した。区間の差は 0.005 以内で、差は乱数の順と次の点による。
  - 0045 の回答の記録に無い画像（失敗分を runs_failed/ に移したもの）は、0045 と同じく失敗として数える。
  - 化合物が空の WSI 2380（4 枚）は、その WSI を 1 つのクラスターとして引き直す（0045 では区間の計算から落ちていた）。

## ローカルのモデルでの与え方（0045 と違うところ）

- 1 画像・1 会話で、画像を指示文の前に置く。処理器（AutoProcessor）の既定の画像の扱いで入れる（画像の縮め方・分割はモデルごとに違う。0045 の CLI もそれぞれの既定だった）。
- 生成は貪欲法（`do_sample=False`）で 1 回だけ。0045 は失敗時に 1 回だけ再試行したが、貪欲法では同じ出力になるので再試行しない。
- 思考（推論）を切れるモデルは切る（Qwen3.5・Qwen4・Gemma 4 は `enable_thinking: false`）。Patho-R1 は切れないので、そのまま推論させる。0045 の閉じたモデルは各 CLI の既定の推論の強さだったので、この点は閉じたモデルに有利な違いとして報告に書く。
- 生成の上限は 2,048 トークン。上限に届いた件数を記録する。
- 精度は bf16。Qwen4-35B-A3B は bf16 で 114 GB あり Grace に載らないので、公式の FP8 版を使う。
- 外部の実行コード: transformers 5 系は既定で HF Hub のカーネル（kernels-community）を取って使う。全モデルで切る（run_slurm.sh の `USE_HUB_KERNELS=NO`）。
  - 例外は Qwen4 の FP8 版だけ。FP8 の行列計算に `kernels-community/finegrained-fp8` が要り、切ると読み込めない（ジョブ 29428）。本人の許可（2026-12-09）を得て、このモデルだけ使う（config の `hub_kernels: true`）。
  - Qwen3.5-9B では、カーネルの有無で隠れ状態（33 層）と最後の logits が Grace・Creator とも完全に一致した（一時的な確認、2026-12-09）。
- Qwen4 の処理器は配布元の独自コード（`trust_remote_code`）。本人の依頼で、独自コードの処理器と組み込みの部品（Qwen3VLProcessor・Qwen2VLImageProcessor と配布元の tokenizer-compat/）を比べた。
  - 272 枚すべてで入力（トークン列 1,097・画素値の差 0.0・格子・項目）が一致した（`--compare-processors`、ジョブ 29430）。
  - 12 枚で答えさせても、生成された文が 12/12 で一致した（29437 と 29438）。本番は組み込みの部品を使う。

## モデル（18、config.yml）

| 種類 | モデル | 置き場 |
|---|---|---|
| 本リポで使っているもの | Qwen2.5-VL-7B、Patho-R1-7B（病理）、Qwen3.5-9B、Qwen3.5-27B | Creator・Grace |
| 一般（新しく取る） | Qwen3-VL-8B・32B、Qwen2.5-VL-32B、Qwen3.5-35B-A3B、Qwen4-35B-A3B（FP8）、Gemma 4 31B・26B-A4B、InternVL3.5-8B・38B、Mistral-Small-3.2-24B | 8B 級は Creator、ほかは Grace |
| 医療 | Lingshu-7B・32B（Qwen2.5-VL が元）、MedGemma 27B、MedGemma 2 26B-A4B（Gemma 4 が元） | Creator・Grace |

- MedGemma の 2 つは HF で利用条件への同意が要る。本人が同意したら回す。同意が無ければ回さず、その旨を報告に書く。
- Mistral-Small-3.2-24B は外した。公式の配布に HF の処理器の設定が無く読み込めなかった（動作確認 29378）。第三者の再配布は出どころが変わるので使わない。
- 読み込めない・動かないモデルが出たら、別のモデルや設定に黙って替えない。原因と一緒に「回せなかった」と報告に書く。

## 報告するもの（探索的、判定規則なし）

1. 全モデル（閉じた 12 設定＋ローカル）のマクロ再現率と区間、主要一致率、ラベル別の再現率、失敗率、上限に届いた割合、1 枚あたりの時間。
2. 追加学習したモデルと元のモデルの差（同じ画像で対応させた差と区間）: Patho-R1-7B・Lingshu-7B − Qwen2.5-VL-7B、Lingshu-32B − Qwen2.5-VL-32B、MedGemma 2 − Gemma 4 26B-A4B。
3. ローカルの最良と、Gemini 4 Neon・Claude Opus・GPT-6.2-sol の差。ローカルの最良は結果を見てから選ぶので、この差は選んだ後の値で、楽観側に偏る。そう書く。

## 計算と片付け

- 1 モデル 1 ジョブ。8B 級は Creator（`large-creator`、`--mem 64g`）、それより大きいものは Grace（`x-large-grace`、`--mem 110g`）。初回の取得は `HF_HUB_OFFLINE=0`。
- 失敗の判定は Slurm の状態ではなく、ジョブごとの `logs/<実験>/<job>/run_metadata.yaml` の status で見る（子の失敗でも Slurm は COMPLETED になる）。
- 先に、読み込みが難しそうな 5 モデル（Qwen3-VL-8B、InternVL3.5-8B、Gemma 4 26B-A4B、Qwen4 FP8、Mistral）で 12 枚の動作確認をした（結果は判断に使わない）。Qwen3-VL-8B 1.7 秒/枚・18 GB、InternVL3.5-8B 1.4 秒・18 GB、Gemma 4 26B-A4B 4.3 秒・52 GB、Qwen4 FP8 4.7 秒・60 GB。12 枚すべてで答えが読めた。Mistral は読み込めず外した。
- 重みは共通の HF キャッシュ（`/workspace/filesrv02/honzawa/data/models/hf_hub`）に入る。新しく取るモデルは合計約 700 GB になるので、回し終えて結果を確かめたモデルから消す。本流で使うモデル（Qwen2.5-VL-7B、Patho-R1-7B、Qwen3.5-9B・27B）は残す。

## 出力

- クラスタ: `outputs/0013_20261209_bayer_label_survey_local/<model>/runs.jsonl`（0045 の runs と同じ列に、入力・生成トークン数と上限到達を足した）と `results.json`。
- 手元: `runs.jsonl` を rsync し、`analyze.py` で `outputs/0013_.../analysis/`（summary.csv、paired.csv、confusion_main.csv）を作る。
