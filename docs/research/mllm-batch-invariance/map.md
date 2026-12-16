# map: MLLM の表現はバッチ・施設・試験の差に強いか

問い: 「MLLM の表現は施設・試験・バッチの差の影響を受けにくい」という報告は実在するか。
その理由として「言語表現が制約として効いている」という説に原文の根拠はあるか。病理の基盤モデル（UNI など）と比べてどうか。
TG-GATEs のデータで確かめるとしたらどういう形になるか。

最初の検索語: multimodal LLM batch effect robustness / vision-language model domain shift pathology / language supervision invariance

## 要る主張
- [x] この分野の知見はどこに集まっているか（場）— 下の「場」。NeurIPS・Nature Communications・Nature BME・arXiv（cs.CV, eess.IV）
- [x] 「VLM / MLLM のほうが施設・バッチの差に強い」と測って示した原文があるか。どれくらいの差か
      — `sources/mosaic-2026-mllm-vs-pfm.txt`（Abstract 6〜22 行、表 1 は 289〜313 行）
- [x] 「言語（テキスト）の監督が制約になって不変性が出る」という説の原典・理論的な根拠はあるか
      — **否定側が強い**。`sources/fang-2022-data-determines-robustness.txt`、
        `sources/devillers-2021-does-language-help.txt`、`sources/santurkar-2022-caption-supervision.txt`
- [x] 病理の基盤モデルで施設・スキャナの差がどれだけ効くか。どこで失敗するか
      — `sources/komen-2024-fm-batch-effects.txt`（Abstract 38〜50 行）、
        `sources/dejong-2025-medical-center.txt`（Abstract 10〜32 行）、`sources/thiringer-2026-scanner-shift.txt`
- [ ] TG-GATEs（毒性病理の反復投与試験）で試験・施設の差を扱った報告はあるか。何が足りないか
      — **探した範囲では無い**（検索役2本とも SEARCHED-NOTHING）。TG-GATEs を使う研究（GEESE・TRACE・Tangle）は
        試験をまたぐ学習をしているが、試験差そのものを測った報告は見つからなかった

## 用語
- effective robustness（分布内の精度から期待される以上の分布外の精度）— https://arxiv.org/abs/2103.00020
- site-specific digital histology signature（施設ごとの署名）— Howard 2021
- medical center signature / Robustness Index（生物の特徴が交絡をどれだけ上回るか）— https://arxiv.org/abs/2501.18055
- source site prediction（特徴から提出施設を当てる線形プローブ）— https://arxiv.org/abs/2411.05489
- scanner-induced domain shift — https://arxiv.org/abs/2601.04163
- shortcut learning / acquisition-context shortcut（撮影の条件に付いた近道）— MOSAIC
- relative similarity / triplet judgment（3 枚のうちどちらが似ているか）— MOSAIC

## 人
- Yishu Zhang, Yun Li, Daiwei Zhang（University of North Carolina at Chapel Hill）— MOSAIC（NeurIPS 2026）
- Edwin D. de Jong, Eric Marcus, Jonas Teuwen（NKI / Antoni van Leeuwenhoek）— Robustness Index
- Jonah Kömen, Hannah Marienwald, Jonas Dippel, Julius Hense（TU Berlin ML Group / BIFOLD）— batch effects
- Alex Fang, Gabriel Ilharco, Mitchell Wortsman, Ludwig Schmidt（University of Washington）— データが頑健性を決める
- Devillers, Choksi, Bielawski, VanRullen — 言語は汎化を助けるか
- Howard FM ら（University of Chicago、Kather を含む）— 施設の署名（Nat Commun 2021）
- Erik Thiringer, Fredrik K. Gustafsson, Mattias Rantalainen — スキャナ差（14 モデル）

## 場
- NeurIPS（2024: Kömen、2026: MOSAIC・robustness analysis）— https://neurips.cc/virtual/2026/poster/152201
- Nature Communications（Howard 2021）— https://www.nature.com/articles/s41467-021-24698-1
- Nature Medicine（UNI）/ Nature Biomedical Engineering（Dawood 2026、交絡）
- arXiv cs.CV・eess.IV
- ICML 2022（Fang）— https://proceedings.mlr.press/v162/fang22a
- CoNLL 2021（Devillers）— https://aclanthology.org/2021.conll-1.13

## 原文（sources/）
| 論文・資料 | ファイル | 元の URL | どこから来たか（周・動き） |
|---|---|---|---|
| 〔論文〕測定あり MOSAIC: Multimodal LLMs Outperform Pathology Foundation Models in Cross-Domain Histological Similarity（Zhang ら 2026、NeurIPS 2026） | mosaic-2026-mllm-vs-pfm.pdf / .txt | https://arxiv.org/pdf/2609.32876 | 0周目・検索役2 |
| 〔論文〕測定あり Current Pathology Foundation Models are unrobust to Medical Center Differences（de Jong ら 2025） | dejong-2025-medical-center.pdf / .txt | https://arxiv.org/pdf/2501.18055 | 0周目・検索役1と2 |
| 〔論文〕測定あり Do Histopathological Foundation Models Eliminate Batch Effects?（Kömen ら 2024、NeurIPS 2024） | komen-2024-fm-batch-effects.pdf / .txt | https://arxiv.org/pdf/2411.05489 | 0周目・検索役1と2 |
| 〔論文〕測定あり Data Determines Distributional Robustness in CLIP（Fang ら 2022、ICML） | fang-2022-data-determines-robustness.pdf / .txt | https://arxiv.org/pdf/2205.01397 | 0周目・検索役1 |
| 〔論文〕測定あり Does language help generalization in vision models?（Devillers ら 2021、CoNLL） | devillers-2021-does-language-help.pdf / .txt | https://arxiv.org/pdf/2104.08313 | 0周目・検索役1 |
| 〔論文〕測定あり Caption supervision enables robust learners（2022） | santurkar-2022-caption-supervision.pdf / .txt | https://arxiv.org/pdf/2210.07396 | 0周目・検索役1 |
| 〔論文〕測定あり スキャナ差（14 の病理基盤モデル、乳腺 384 枚、5 スキャナ、Thiringer ら 2026） | thiringer-2026-scanner-shift.pdf / .txt | https://arxiv.org/pdf/2601.04163 | 0周目・検索役1と2 |
| 〔論文〕測定あり Mitigating Batch Effects in Histopathology via Language-Mediated Robust Embedding Generation（GLMP、CVPR 2026） | glmp-2026-language-mediated.pdf / .txt | https://arxiv.org/pdf/2606.28697 | 0周目・検索役1 |
| 〔論文〕測定あり MedFM-Robust（LLaVA-Med・MedGemma・GPT-4o-mini の染色摂動、2026） | medfm-robust-2026.pdf（.txt は文字コードで失敗） | https://arxiv.org/pdf/2605.19027 | 0周目・検索役2 |

## 次の手がかり
- Howard ら 2021（Nat Commun、PMC8292530）の原文 — 施設の署名の定番。まだ落としていない
- MOSAIC の表 1 以降（クラス別の内訳、17 モデルの一覧）と、三つ組の作り方（195〜209 行）
- 2507.07860（23 モデル、視覚のみと VLM を 16 データセットで比較）— 直接の対決に一番近い
- 2506.18668（CONCH・MUSK・KEEP・PLIP 対 視覚のみ、多施設の皮膚がん）
- GEESE / TRACE / Tangle — TG-GATEs を試験をまたいで使っている。試験差の扱いを見る
