# レビュー依頼（0006 の Gemma 系 3 モデルを Miyabi-G で回す、段階 2）

- 日付: 2026-12-19
- 段階: 2（本番のジョブを投入する前）。実行場所と投入スクリプトが変わるための取り直し
- 対象コミット: `20b32dd`（toxpatho-vlm、`mllm` ブランチ）
- 前の承認: `docs/reviews/2026-12-16_0006_gemma_impl_4_{neon,astra}.md`（コミット `da7f36e`、Andre と grace01 で回す計画）
- 経緯と現状: `docs/STATUS.md` 冒頭の「引き継ぎ: 0006 の Gemma 系 3 モデルを Miyabi-G へ移す」

## 計画から変えた点

- **実行場所**: MedGemma 27B・Gemma 4 26B-A4B・MedGemma 2（280）の 15 本（1 ジョブ = 1 モデル × 1 層 × 5 fold）を、
  Andre から Miyabi-G（GH200、H100 96 GB × 1、aarch64）に移す（本人の決定、2026-12-18）。Andre で待ちだった同じ 15 本は開始前に取り消した。
  Gemma 3 27B の 5 本は Andre で最後まで回す（層 0・15 は完了、31・46 は実行中、62 は待ち）。**1 つのモデルの 5 層は同じ機械でそろう。**
- **デバイスの割り当て**: Andre は A6000 2 枚に `--device-map auto`、Miyabi は H100 1 枚に `--device-map cuda`。
- **投入の仕組み**: Slurm の `run_slurm.sh` → `scripts/slurm_entry.sh` に代えて、PBS の単体スクリプト
  `experiments/0006_20261205_token_head_qwen25vl7b/run_pbs_miyabi.sh`。experiment.py・config.yml・lib は変えていない。
- サンプル数・層・fold・探索の格子・指標・判定基準・シード: **無し**（変更なし）。

## 要所の抜粋（`run_pbs_miyabi.sh`）

```bash
#PBS -q regular-g
#PBS -l select=1
#PBS -l walltime=24:00:00
: "${FOLDS:?FOLDS を -v で渡す（5 fold なら 0:1:2:3:4）}"
FOLDS="${FOLDS//:/,}"   # qsub -v はコンマで変数を区切るので : 区切りで受けて直す
[[ "${FOLDS}" =~ ^[0-4](,[0-4])*$ ]] || exit 1
export INPUT_DIR="${INPUT_DIR:-${PROJECT_ROOT}/data/inputs_0006}"   # Andre と同じ入力の写し
export HF_HUB_OFFLINE=1  VENV_FLAVOR=tf5
SIF="${PROJECT_ROOT}/env/env-$(uname -m).sif"                          # grace01 と同じ aarch64 の SIF
PY="${PROJECT_ROOT}/.venv-${VENV_FLAVOR}-$(uname -m)/bin/python"      # grace01 と同じ venv（transformers 5.27.0）を写したもの
apptainer exec --nv --bind ... "${SIF}" bash -c "cd ${PROJECT_ROOT} && exec ${PY} experiments/${EXP_NAME}/experiment.py \
  --layer ${LAYER} --folds=${FOLDS} --model=${MODEL} --size=${SIZE:-0} --device-map=${DEVICE_MAP:-cuda}"
```

- experiment.py に渡す引数は `run_slurm.sh` の `RUN_COMMAND` と同じ（`--layer --folds --model --size --device-map`）。
- 出力名は `<MODEL>__layer<L>__folds01234`（Andre と同じ）。`completion.json` があれば experiment.py が自分で止まる。
- `run_slurm.sh` との違い: ノードの /scratch が無いので出力を clone の `outputs/` に直接書く。ジョブ ID は
  `lib/output_utils.py` が `PBS_JOBID` から記録する。
- 投入（予定）: `qsub -W group_list=<課題グループ> -v MODEL=<m>,LAYER=<L>,FOLDS=0:1:2:3:4,HF_HUB_CACHE=<...> run_pbs_miyabi.sh` を 15 本。
  層は MedGemma 27B が 0・15・31・46・62、Gemma 4 系 2 モデルが 0・7・15・22・30（前の承認と同じ）。

## 動作確認（debug-g、`tools/miyabi/smoke_0006_parity.sh`、`check_device_parity.py --n 8`、判断には使わない）

| ジョブ | モデル | 層 | 取れた形 | GPU の最大使用量 |
|---|---|---|---|---|
| 4559277 | MedGemma 27B | 0・15・31・46・62 | (8, 256, 5376) | 59.0 GB |
| 4559278 | Gemma 4 26B-A4B | 0・7・15・22・30 | (8, 256, 2816) | 52.2 GB |

最大使用量は grace01 の同じ確認（30015）と同じ値。重み 3 モデルは config の revision で取得済み。

## まだ測っていないこと・制約

- **転送の照合**: 入力の表・画像の配列・SIF・venv を Miyabi に写した。転送スクリプトは md5 と大きさを照合して不一致なら止まるが、
  その出力（「一致」）は本人の端末にしか出ておらず、記録で確かめられていない。投入前に Miyabi 側の md5 を原本と突き合わせる。

- **学習時のピークと全体の時間**: 動作確認は 8 枚だけ。参考に Andre の Gemma 3 27B は 1 本約 14.5 時間
  （A6000 2 枚、20 回の fold 学習）。H100 1 枚なら短くなる見込みだが未測定。MoE の 2 モデルは 1 パッチずつ流す。
- **メモリ**: Miyabi-G のノードは 100 GiB まで（grace01 は 110 GB を指定。GB10 は CPU と GPU でメモリを共有するため）。
  1 層ぶんの T は Gemma 3 系で約 26.7 GB、Gemma 4 系で約 14.0 GB で、GPU に載せる。
- **計画停止**: Miyabi は 12/23（水）9:00 に止まる。上限 24 時間なら 12/22 9:00 までに始まれば収まる
  （上限を延ばすと開始できる期限が早まる）。途中から再開する仕組みは無い。
- **デバイス差**: Gemma 系の 0004・0005 は grace01（GB10）、0006 は MedGemma 27B・Gemma 4 系が Miyabi（H100）、
  Gemma 3 27B が Andre（A6000）。12/18 の実測（Qwen3.5-27B、層 64、fold 0・1、grace01 対 Andre）では
  最終の AUROC の差は 12 条件で最大 0.0042（ヘッドの学習のばらつきを含む上限）。報告には留保を書く。

## 見てほしい点

1. 投入スクリプトが承認済みの実行（`run_slurm.sh` 経由）と同じ引数・入力・環境で experiment.py を呼んでいるか。
2. 上限 24 時間とメモリ 100 GiB で足りる見込みか。足りないときの扱い（fold を分ける、など）を先に決めておくべきか。
3. 実行場所の変更（モデル単位で Miyabi にそろえる）が、モデル間の比較や事前登録に対して問題になるか。
4. ほかに本番投入を止める点があるか。

判定（承認・条件付き承認・差し戻し）と、重要な順に最大 5 点の指摘（各 2 行まで）でお願いします。
原本は上のパスとコミットで、疑わしい箇所だけ開いてください。
