# STATUS（mllm ブランチ）

最終更新: 2026-12-05

## 現在の状態

- 計画は `docs/plan.md` の v0.4。関連研究は `docs/related_work_mllm_internal.md`。
- 週 1 を開始（2026-12-05）。クラスタの置き場は `/workspace/filesrv02/honzawa/01-toxpatho/toxpatho-vlm`（WSL から rsync。手元が正）。
  - 0001 環境の確認（Qwen2.5-VL-7B、回答スコアの候補トークン・格子・指示文の影響・速度）: Grace ジョブ 28303、Creator ジョブ 28299（Creator は通常枠が他プロジェクトで埋まり待ち）
  - 0002 パッチ集合の監査（座標の照合・分割・fold・難陰性の共陽性・代表点の分布、256 px 画像の保存）: Grace ジョブ 28304
  - 0003 トークンの格子とポリゴンの重ね合わせ、格子ごとの偶然の水準: Grace ジョブ 28305
- 環境: SIF は `env/env-$(uname -m).sif`（x86_64 は 00-utils/sif/env.sif へのハードリンク、aarch64 は env.def から Grace でビルド済み、ジョブ 28298）。venv は `.venv-$(uname -m)`（uv.lock 共通、torch 2.11 cu130、transformers 4.57.6）。
- 実験の作り方: 手元で `CLUSTER_PROJECT_ROOT=/workspace/filesrv02/honzawa/01-toxpatho/toxpatho-vlm bash tools/create_exp.sh <name>` → rsync（outputs・logs・.venv*・env/*.sif は除く）→ `ssh parent_h` で sbatch。Grace で走らせるときは `sbatch -p small-grace`。
- 本人の決定（2026-12-05、plan.md 9 章）: 所見は核分裂像・単細胞壊死、モデルは Qwen2.5-VL-7B → Patho-R1-7B、このリポジトリで進める、holdout は使用歴ありの最終確認に使う。閉じたモデルは一部のパッチで出力を取り、オープンモデルとの差を見る（10 章）。病理医はだいぶ先なので、当面は病理医なしでできる範囲に絞る（11 章）。
- クラスタ上の置き場の案: `/workspace/filesrv02/honzawa/01-toxpatho/toxpatho-vlm`（まだ置いていない）。toxpatho-uni は `/workspace/filesrv02/honzawa/toxpatho-uni`、patch-prototype-making は `02-playground/` の下。aarch64 用の SIF は `00-utils/sif/` に無い（env.sif だけ）。

## 経緯と判断

- 2026-12-05 v0.2: 本人の着想を Codex がレビューし、反証できる問いにした（patch-prototype-making 側で作成）。
- 2026-12-05 v0.3: 既存の資産を調べ直した。
  - toxpatho-uni 0010 のパッチ集合と化合物単位 5 分割を評価に使う。UNI2-h の結果（0021・0025・0028）が同じパッチにあるため。
  - holdout は toxpatho-uni では未使用だが、patch-prototype-making の 0019・0020・0089 と Necrosis v0 で使用済み。
  - 難陰性を意図して抜き出した前例は無い（patch-prototype-making の 0089・0096 は無作為）。toxpatho-uni 0028 の「ほかの所見を負例にする」型を使う。
  - Qwen 系の重みやクラスタでの実行記録は無い。
- 2026-12-05 v0.4: Codex のレビューは条件付き承認。週 1 は dev の監査と小さな動作確認に限って開始してよい。指摘は 7 点で、全部を反映した。
  1. holdout を使用歴のある最終確認セットとして扱い、週 1 に監査する
  2. 回答スコアの式（Yes・No 候補の logsumexp の差）と判定規則（区間と +0.05）を固定する
  3. 入れ子 CV と UNI2-h の学習し直しを 1 つの手順にする
  4. RQ2 で中心の偏りを測り、位置の事前分布などを対照にする
  5. 難陰性の共陽性と重複を監査する。画像に依存しているかの対照を入れる
  6. 保存量の積み上げ（生のトークンは 1 条件約 113 GB）。Grace は実測で採否を決める
  7. 週 1・週 2 の完了条件を監査・計測と 1 fold での通しにする
  - 自分の見落としも直した: x86_64 用の `env.sif` は Grace（aarch64）では動かない。aarch64 用の SIF が要る。

## 次の作業

1. クラスタに置き場を作る（WSL から rsync）。
2. 週 1: 0001 環境（依存を絞る、Qwen2.5-VL-7B を Creator で動かす、Grace の SIF を調べる）から始める。
3. 週 1 の終わりに `docs/preregistration.md` を書いて固定する。
