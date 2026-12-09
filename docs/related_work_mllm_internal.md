# 関連研究: MLLM の内部表現と判断要素の形式化（病理画像認識）

調査日: 2026-12-05（Web 検索。arXiv・会議ページ・公式 GitHub / Hugging Face で題名と URL を確認した）
対象: ラット肝 H&E パッチ（TG-GATEs）の所見（壊死、炎症細胞浸潤、核分裂、単細胞壊死、肥大、空胞化、胆管増生）を MLLM で判定する計画。
- (A) 判定中の MLLM の内部表現を使う（層ごとの線形プローブ、logit lens、attention / relevancy による局在、activation steering、UNI2-h との比較）
- (B) 判定に使う要素を形式化する（属性チェックリスト・concept bottleneck、理由の忠実性テスト、属性への介入、INHAND 基準との対応）

表記:
- 「確認済み」は arXiv の abs ページ、会議ページ、公式リポジトリのいずれかで題名と URL を確かめたもの。
- 「未確認」は、存在は確かめたが中身（ライセンス、エンコーダ、数値など）の一部を一次資料で確かめていないもの。該当箇所に明記した。
- 2026 年の arXiv プレプリントは査読前のものが多い。数値は各論文の自己申告。

---

## 1. 48 GB GPU 1 枚で動く公開重みの MLLM

### 1.1 病理特化モデル

- **Quilt-LLaVA** — Seyfioglu et al., "Quilt-LLaVA: Visual Instruction Tuning by Extracting Localized Narratives from Open-Source Histopathology Videos", CVPR 2024 / arXiv:2312.04746. https://arxiv.org/abs/2312.04746 , 重み: https://huggingface.co/wisdomik/Quilt-Llava-v1.5-7b
  YouTube の病理講義動画から作った指示データ Quilt-Instruct（約 10.7 万 QA）で LLaVA を学習。論文の最良構成は QuiltNet ViT-B/32 + 7B（Vicuna 系）。ライセンスは CC-BY-NC-3.0 と Llama 2 ライセンス。7B なので内部表現の取り出しは容易。
- **PathGen-LLaVA** — Sun et al., "PathGen-1.6M: 1.6 Million Pathology Image-text Pairs Generation through Multi-agent Collaboration", ICLR 2025 (oral) / arXiv:2407.00203. https://arxiv.org/abs/2407.00203 , 重み: https://huggingface.co/jamessyx/PathGen-LLaVA
  PathGen-CLIP-L + Vicuna 13B（LLaVA 方式）。PathMMU で 58.4%（GPT-4V 49.8%）と報告。HF の表示は CC-BY-4.0 だが README に非商用・非臨床の研究用途との記載がある（併読が必要）。
- **PA-LLaVA** — Dai et al., "PA-LLaVA: A Large Language-Vision Assistant for Human Pathology Image Understanding", IEEE BIBM 2024 / arXiv:2408.09530. https://arxiv.org/abs/2408.09530 , コード: https://github.com/ddw2AIGROUP2CQUPT/PA-LLaVA
  病理用 PLIP を視覚エンコーダにし、スケール不変のコネクタを入れた。重みの公開状況と LLM のサイズは未確認（HF の OpenFace-CQUPT/Pathology-LLaVA が該当するとみられる）。
- **Patho-R1** — Zhang et al., "Patho-R1: A Multimodal Reinforcement Learning-Based Pathology Expert Reasoner", AAAI 2026 / arXiv:2505.11404. https://arxiv.org/abs/2505.11404 , コード: https://github.com/Wenchuan-Zhang/Patho-R1 , 重み: https://huggingface.co/WenchuanZhang/Patho-R1-7B （3B もある）
  Qwen2.5-VL 系（HF のタグとコードから判断。README に明記は無い）に、継続事前学習 → SFT → GRPO/DAPO の強化学習を施した推論型。重みは CC-BY-NC-ND-4.0。ただし PathBind（4 章）では、Qwen2.5-VL-7B より画像を使った分の上乗せが小さく、attention の IoU も低いと報告されている。
- **CPath-Omni** — Sun et al., "CPath-Omni: A Unified Multimodal Foundation Model for Patch and Whole Slide Image Analysis in Computational Pathology", CVPR 2025 / arXiv:2412.12077. https://arxiv.org/abs/2412.12077 , コード: https://github.com/PathFoundation/CPath-Omni
  CPath-CLIP（Virchow2 から初期化）+ Qwen2.5-14B、計 15B。**2026-12 時点で GitHub は "will be released soon" で、重みは未公開**。CPath-CLIP は Virchow2 の利用申請が要る。
- **SlideChat** — Chen et al., "SlideChat: A Large Vision-Language Assistant for Whole-Slide Pathology Image Understanding", CVPR 2025 / arXiv:2410.11761. https://arxiv.org/abs/2410.11761 , コード: https://github.com/uni-medical/SlideChat （Apache-2.0）
  CONCH のパッチ特徴 → スライド単位のエンコーダ → LLM という WSI 用の構成。今回はパッチ単位の判定なので主対象にはしない。README から公開重みへのリンクは確認できなかった（未確認）。
- **PathChat**（参考。公開重みなし） — Lu et al., "A multimodal generative AI copilot for human pathology", Nature 634:466–473 (2024). https://www.nature.com/articles/s41586-024-07618-3
  UNI 系の視覚エンコーダ + Llama 2 13B。性能の基準としてよく引用されるが、重みは公開されていない（論文の Code availability は未確認）。

### 1.2 医療汎用・一般 MLLM

- **MedGemma** — Sellergren et al., "MedGemma Technical Report", arXiv:2507.05201. https://arxiv.org/abs/2507.05201 , 重み: https://huggingface.co/google/medgemma-4b-it
  4B（画像とテキスト）と 27B（テキストのみ版と画像付き版）。視覚エンコーダ MedSigLIP（約 400M）は病理スライドも含む医用画像で事前学習されている。896×896 の画像を 256 トークンに符号化する。社内の PathMCQA では 69.8%（Gemma 3 4B は 37.1%）。ライセンスは Health AI Developer Foundations の利用規約で、HF で同意すれば入手できる。
- **LLaVA-Med** — Li et al., "LLaVA-Med: Training a Large Language-and-Vision Assistant for Biomedicine in One Day", NeurIPS 2023 Datasets & Benchmarks / arXiv:2306.00890. https://arxiv.org/abs/2306.00890 , https://github.com/microsoft/LLaVA-Med , 重み: https://huggingface.co/microsoft/llava-med-v1.5-mistral-7b
  v1.5 は Mistral-7B ベース。研究用途に限られる。病理での性能は低めで、比較の基準として使う。
- **Lingshu** — "Lingshu: A Generalist Foundation Model for Unified Multimodal Medical Understanding and Reasoning", arXiv:2506.07044. https://arxiv.org/abs/2506.07044
  Alibaba DAMO の医療 MLLM（7B / 32B、Qwen2.5-VL ベースとみられる）。病理を含む医療 VQA で強いと報告。MedEvalKit も同時に公開。ライセンスは未確認。
- **Qwen2.5-VL** — Qwen Team, "Qwen2.5-VL Technical Report", arXiv:2502.13923. https://arxiv.org/abs/2502.13923
  3B / 7B / 32B / 72B。Patho-R1 と Lingshu のベースなので、「病理への適応で内部表現がどう変わるか」を同じ構造で比べる対照になる。7B は Apache-2.0（3B と 72B は別ライセンスとされるが未確認）。
- **Qwen3-VL** — Qwen Team, "Qwen3-VL Technical Report", arXiv:2511.21631. https://arxiv.org/abs/2511.21631 , 重み: https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct
  dense 2B / 4B / 8B / 32B と MoE 30B-A3B / 235B-A22B。8B は Apache-2.0（HF の表示では 9B パラメータ）。DeepStack で ViT の複数層の特徴を LLM に入れる構造なので、どの層の視覚情報が効くかを調べるときは注意が要る。
- **Qwen3.5**（2026-12-09 追記）— Qwen Team、2026-02 公開。ブログ: https://qwen.ai/blog?id=qwen3.5 , 重み: https://huggingface.co/Qwen/Qwen3.5-9B , https://huggingface.co/Qwen/Qwen3.5-27B
  画像・動画をはじめから扱う系列。dense 0.8B / 2B / 4B / 9B / 27B と MoE 35B-A3B / 122B-A10B / 397B-A17B。Apache-2.0。言語モデルは full attention と linear attention の層が混ざる構造（config の layer_types）。視覚エンコーダは 9B と 27B で同じ構成（depth 27、hidden 1152、パッチ 16 px、2×2 をまとめるので 1 トークン 32 px）。語彙は 248,320。チャットテンプレートは既定で思考モード。transformers は 5.2 以降が要る。後継に Qwen3.6（2026-04、27B・35B-A3B）と Qwen4-35B-A3B（2026-12-03、transformers 5.26 の開発版が要る）がある。
- **InternVL3** — Zhu et al., "InternVL3: Exploring Advanced Training and Test-Time Recipes for Open-Source Multimodal Models", arXiv:2504.10479. https://arxiv.org/abs/2504.10479 , 重み: https://huggingface.co/OpenGVLab/InternVL3-8B
  8B は InternViT-300M-448px-V2.5 + Qwen2.5-7B。MIT（Qwen2.5 部分は Apache-2.0）。

### 1.3 候補モデルの一覧

48 GB での目安: 7〜9B は bf16（約 16〜20 GB）で、全層の hidden states と attention を取り出しても収まる。13〜15B は bf16 で約 26〜30 GB で、取り出す層を絞れば収まる。27〜32B は 4〜8bit 量子化が要り、量子化すると内部表現の解析には向かない。

| モデル | サイズ | 視覚エンコーダ | LLM | ライセンス | 重み | 48GB で内部解析 |
|---|---|---|---|---|---|---|
| Quilt-LLaVA v1.5 | 7B | QuiltNet ViT-B/32（論文の最良構成） | Vicuna 7B 系 | CC-BY-NC-3.0 + Llama 2 | https://huggingface.co/wisdomik/Quilt-Llava-v1.5-7b | 可 |
| PathGen-LLaVA | 13B | PathGen-CLIP-L | Vicuna 13B | HF 表示 CC-BY-4.0（README は研究用途に限定） | https://huggingface.co/jamessyx/PathGen-LLaVA | 可（bf16） |
| PA-LLaVA | 未確認 | PLIP | 未確認 | 未確認 | https://github.com/ddw2AIGROUP2CQUPT/PA-LLaVA | 未確認 |
| Patho-R1-7B / 3B | 7B / 3B | Qwen2.5-VL の ViT（継続学習あり） | Qwen2.5 | CC-BY-NC-ND-4.0 | https://huggingface.co/WenchuanZhang/Patho-R1-7B | 可 |
| CPath-Omni | 15B | CPath-CLIP（Virchow2 由来） | Qwen2.5-14B | 未記載 | **未公開** | — |
| SlideChat | 7B 級 | CONCH（パッチ）+ スライドエンコーダ | 未確認 | Apache-2.0（コード） | 未確認 | WSI 向け |
| MedGemma 4B | 4B | MedSigLIP（約 400M、病理を含む） | Gemma 3 | HAI-DEF 規約（同意制） | https://huggingface.co/google/medgemma-4b-it | 可 |
| MedGemma 27B（画像付き） | 27B | MedSigLIP | Gemma 3 | HAI-DEF 規約 | HF（google/medgemma-27b-*） | 量子化が要る |
| LLaVA-Med v1.5 | 7B | CLIP 系（未確認） | Mistral-7B | 研究用途のみ | https://huggingface.co/microsoft/llava-med-v1.5-mistral-7b | 可 |
| Lingshu | 7B / 32B | Qwen2.5-VL 系（未確認） | Qwen2.5 系 | 未確認 | HF lingshu-medical-mllm | 7B は可 |
| Qwen2.5-VL-7B | 7B | Qwen ViT（native resolution） | Qwen2.5-7B | Apache-2.0 | HF Qwen/Qwen2.5-VL-7B-Instruct | 可 |
| Qwen3.5-9B / 27B | 9.7B / 27.8B | Qwen3.5 ViT（depth 27） | Qwen3.5（hybrid attention） | Apache-2.0 | https://huggingface.co/Qwen/Qwen3.5-27B | 9B は可、27B は Grace |
| Qwen3-VL-8B | 約 9B | Qwen3 ViT + DeepStack | Qwen3-8B | Apache-2.0 | https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct | 可 |
| InternVL3-8B | 8B | InternViT-300M | Qwen2.5-7B | MIT（Qwen 部分 Apache-2.0） | https://huggingface.co/OpenGVLab/InternVL3-8B | 可 |

注意: 公開されている病理 MLLM はどれもヒト（主に腫瘍）の画像で学習されている。ラットの毒性病理画像は学習分布の外にある（4 章の VIPER と TOX-FM を参照）。

---

## 2. VLM / MLLM の内部表現を調べた研究

### 2.1 「出力よりも内部の方が知っている」

- **Zhang et al., "Why are Visually-Grounded Language Models Bad at Image Classification?"**, NeurIPS 2024 / arXiv:2405.18415. https://arxiv.org/abs/2405.18415
  CLIP を視覚エンコーダに使う VLM が、分類では CLIP より大きく劣る。分類に要る情報は潜在空間に残っているが、デコードの仕方を学ぶデータが足りないことが主因だと結論づけた。分類データで学習すれば専用分類器と並ぶ。(A) の前提「生成させるより内部表現を読む方が良い」の根拠になる。
- **Fu, Bonnen, Guillory, Darrell, "Hidden in plain sight: VLMs overlook their visual representations"**, arXiv:2506.08008. https://arxiv.org/abs/2506.08008
  視覚だけで解けるタスクで、VLM は自分の視覚エンコーダを直接読んだ場合より大きく劣る。視覚情報はプロジェクタと LLM の層を通っても劣化せずプローブで読めるので、ボトルネックは LLM が視覚情報を使い切れないことと言語の事前知識にある。
- **Kawasaki, Tanaka, Nishida, "Responses Fall Short of Understanding: Revealing the Gap between Internal Representations and Responses in Visual Document Understanding"**, CVPR 2026 Workshop / arXiv:2604.04411. https://arxiv.org/abs/2604.04411
  層ごとの線形プローブで、タスクの情報は最終層より中間層の方が線形に読みやすいことを示した。中間層だけを微調整すると、プローブの精度と応答の精度の差が縮む。
- **Nourbakhsh, Yang, Rios, "MedProb: Probing Internal Representations of Vision-Language Models for Medical Question Answering"**, Findings of EMNLP 2026 / arXiv:2609.04336. https://arxiv.org/abs/2609.04336
  **PathVQA**・SLAKE・VQA-RAD で、凍結した VLM の表現に線形プローブを当てると、プロンプトで答えさせるより正答の信号が多く取れる。医療向けに適応した VLM と元の汎用 VLM の 14 組で比べると、適応しても線形で読める度合いは安定して上がらない。生成では選択肢の位置によるバイアスが最大 10 ポイントある。病理を含む医療 VQA で (A) に最も近い先行研究。
- **Kale, Bajwa, "Aggregate Accuracy Hides Diagnosis-Specific Failure in Medical Vision-Language Models"**, arXiv:2611.14975. https://arxiv.org/abs/2611.14975
  胸部 X 線で、2 つの医療 VLM が気胸を一度も検出せず、陽性例すべてに「なし」と答えながら流暢な説明を付けた。それでも hidden states の線形プローブでは気胸を読み出せた。所見ごとの recall / specificity を報告すべきとする。稀な所見（単細胞壊死、核分裂）でも同じことが起こり得るので、所見ごとに評価する根拠になる。
- **Zhu et al., "Lost in the Hype: Revealing and Dissecting the Performance Degradation of Medical Multimodal Large Language Models in Image Classification"**, arXiv:2604.08333. https://arxiv.org/abs/2604.08333
  公開の医療 MLLM 14 個が画像分類で従来の DL モデルに劣る原因を、モジュール・層ごとのプローブで追った。原因は 4 つに分けられた: 視覚表現の質、コネクタでの劣化、LLM の理解不足、意味の対応づけのずれ。病理データを含むかは未確認。
- **Li et al., "Lost in Embeddings: Information Loss in Vision–Language Models"**, Findings of EMNLP 2025 / arXiv:2509.11986. https://arxiv.org/abs/2509.11986
  コネクタでの射影の前後で最近傍関係が 40〜60% 入れ替わる。パッチ単位の再構成誤差で情報損失を局在化できる。UNI2-h の特徴と MLLM の画像トークンを比べるときの指標（近傍の保存率など）として使える。

### 2.2 logit lens、情報の流れ、局在

- **Neo et al., "Towards Interpreting Visual Information Processing in Vision-Language Models"**, ICLR 2025 / arXiv:2410.07149. https://arxiv.org/abs/2410.07149 , コード: https://github.com/clemneo/llava-interp
  LLaVA-1.5 の画像トークンを層ごとに logit lens で読むと、物体を表す語彙に近づいていく。物体の情報は一部のトークンに局在し、中〜後半の層で最終トークンへ移る。
- **Jiang, Kachinthaya, Petryk, Gandelsman, "Interpreting and Editing Vision-Language Representations to Mitigate Hallucinations"**, ICLR 2025 / arXiv:2410.02762. https://arxiv.org/abs/2410.02762
  画像トークンを logit lens で語彙に射影すると、実在する物体の方が幻覚の物体より確信度が高い。その空間分布はゼロショットのセグメンテーションに使える。幻覚の方向へ直交化して消す編集も示した。所見語（necrosis など）の logit を画像トークンごとに読めば、局在マップになる可能性がある。
- **Zhang, Yadav, Han, Shutova, "Cross-modal Information Flow in Multimodal Large Language Models"**, CVPR 2025 / arXiv:2411.18620. https://arxiv.org/abs/2411.18620
  attention knockout で、画像の情報が下位層で質問トークンへ、上位〜中位層で最終位置へ流れることを示した（LLaVA 系）。プローブをどの層に当てるかの目安になる。
- **Zhang, Khayatkhoei, Chhikara, Ilievski, "MLLMs Know Where to Look: Training-free Perception of Small Visual Details with Multimodal LLMs"**, ICLR 2025 / arXiv:2502.17422. https://arxiv.org/abs/2502.17422 , コード: https://github.com/saccharomycetes/mllms_know
  答えを間違えるときでも、attention は正しい場所を見ている。attention や勾配のマップで切り抜いて再入力すると（ViCrop）精度が上がる。単細胞壊死や核分裂のように小さい所見に直接関係する。
- **Chefer, Gur, Wolf, "Generic Attention-model Explainability for Interpreting Bi-Modal and Encoder-Decoder Transformers"**, ICCV 2021 / arXiv:2103.15679. https://arxiv.org/abs/2103.15679 , コード: https://github.com/hila-chefer/Transformer-MM-Explainability
  多モーダル Transformer の relevancy map の標準手法。
- **Stan et al., "LVLM-Interpret: An Interpretability Tool for Large Vision-Language Models"**, CVPR 2024 Workshop (XAI4CV) / arXiv:2404.03118. https://arxiv.org/abs/2404.03118
  LLaVA で raw attention、relevancy map、因果グラフを対話的に見るツール。
- **病理 MLLM での内部解析**: 病理の MLLM 内部を hidden state のプローブで調べた研究は、今回の検索では見つからなかった。最も近いのは 4 章の PathBind（attention IoU と局在）と MedProb（PathVQA でのプローブ）。**病理 MLLM の層ごとのプローブと UNI2-h との比較は、まだ手薄な領域とみられる**（検索した範囲での判断）。

---

## 3. concept bottleneck・属性チェックリスト・理由の忠実性

### 3.1 concept bottleneck と LLM で作る概念

- **Koh et al., "Concept Bottleneck Models"**, ICML 2020 / arXiv:2007.04612. https://arxiv.org/abs/2007.04612
  入力 → 概念 → ラベルの 2 段にし、テスト時に概念を書き換えて出力を変えられる（介入）。概念の誤りを人が直すと精度が大きく上がる。(B) の「属性へ介入する」実験の原型。
- **Yang et al., "Language in a Bottle: Language Model Guided Concept Bottlenecks for Interpretable Image Classification" (LaBo)**, CVPR 2023 / arXiv:2211.11158. https://arxiv.org/abs/2211.11158 , コード: https://github.com/YueYANG1996/LaBo
  GPT-3 に概念文を出させ、劣モジュラ関数で識別的かつ多様な概念を選び、CLIP で画像と対応づけてボトルネックを作る。
- **Oikarinen et al., "Label-Free Concept Bottleneck Models"**, ICLR 2023 / arXiv:2304.06129. https://arxiv.org/abs/2304.06129
  概念ラベル無しで任意のネットワークを CBM に変える。UNI2-h の特徴の上に概念層を置くときの手順として使える。
- **VLG-CBM: Training Concept Bottleneck Models with Vision-Language Guidance**, NeurIPS 2024 / arXiv:2408.01432. https://arxiv.org/abs/2408.01432
  LLM が出した概念を物体検出器で画像に接地させ、概念予測の忠実性を上げる。著者名は未確認。
- **Zhao et al., "Aligning Knowledge Concepts to Whole Slide Images for Precise Histopathology Image Analysis" (ConcepPath)**, npj Digital Medicine 2024 / arXiv:2411.18101. https://arxiv.org/abs/2411.18101
  GPT-4 で教科書や論文から専門家の概念を誘導し、学習可能な概念と組み合わせて、病理 VLM の類似度で MIL を重みづける。病理で LLM 由来の概念を使った代表例。
- **Lazard et al., "Sparse concept attribution for histomorphological hypothesis generation from whole-slide classifiers" (SCOPE)**, arXiv:2609.02985. https://arxiv.org/abs/2609.02985
  Quilt-1M のキャプションから形態の概念を掘り出し、LLM で H&E 上で見えるものに絞った概念バンクを作る。疎な概念帰属でスライド分類器を説明し、病理医の参照記述と照合する MorphoRecoveryBench を公開した。dense な帰属はランダムと変わらず、疎な帰属は既知の形態を多く回収した。INHAND の記述を参照記述にすれば同じ評価ができる。
- **Hong et al., "Adaptive Diagnostic Reasoning Framework for Pathology with Multimodal Large Language Models" (RECAP-PATH)**, arXiv:2511.12008（Communications Medicine 2026 にも掲載とみられる: https://www.nature.com/articles/s43856-026-01491-z ）. https://arxiv.org/abs/2511.12008
  市販の MLLM に少数のラベル付き例から診断基準（浸潤、構築、核所見、間質、核分裂など）を自分で導かせ、「記述してから判定する」流れで使う。重みの更新も内部へのアクセスも要らない。Claude を判定者に使っている現状に最も近い。

### 3.2 理由（rationale）の忠実性テスト

- **Turpin, Michael, Perez, Bowman, "Language Models Don't Always Say What They Think: Unfaithful Explanations in Chain-of-Thought Prompting"**, NeurIPS 2023 / arXiv:2305.04388. https://arxiv.org/abs/2305.04388
  入力にバイアスを入れる（正解を常に (A) に置くなど）と予測は動くが、CoT の説明はそのバイアスに触れずに答えを正当化する。few-shot 例の並びや注釈の手がかりで同じことが起きないかを調べる設計に使える。
- **Chen et al., "Reasoning Models Don't Always Say What They Think"**, arXiv:2505.05410 (Anthropic, 2025). https://arxiv.org/abs/2505.05410
  Claude 3.7 Sonnet などの推論モデルでも、使ったヒントを説明で述べる割合は多くの設定で 20% 未満。Claude Opus を判定者にしている点で直接関係する。
- **Atanasova et al., "Faithfulness Tests for Natural Language Explanations"**, ACL 2023 (short) / arXiv:2305.18029. https://arxiv.org/abs/2305.18029
  反事実の入力編集（予測を反転させる挿入語を説明が挙げるか）と、説明から入力を作り直す再構成テストの 2 つ。
- **Ding, Vasa, Ramadwar, "Explanation-Driven Counterfactual Testing for Faithfulness in Vision-Language Model Explanations" (EDCT)**, NeurIPS 2025 (workshop とみられるが未確認) / arXiv:2510.00047. https://arxiv.org/abs/2510.00047
  説明が「決め手」として挙げた概念を画像編集で最小限変え、出力が予測どおり変わるかを採点する。病理では、挙げられた属性（例: 好酸性の胞体と核濃縮）を含むパッチと含まないパッチを UNI2-h の近傍で探して差し替えると、画像編集の代わりになる。
- **Moll et al., "Evaluating Reasoning Faithfulness in Medical Vision-Language Models using Multimodal Perturbations"**, ML4H 2025 / arXiv:2510.11196. https://arxiv.org/abs/2510.11196
  胸部 X 線 VQA で、テキストと画像に手がかりを入れて CoT の忠実性を臨床的な正しさ、因果的な帰属、確信度の 3 軸で評価した。手がかりに言及したモデルが実際にそれを使ったとは限らず、説明はテキストの手がかりに視覚の手がかりより強く引っ張られた。
- **"Counterfactual Tests for Measuring Chain-of-Thought Faithfulness in Visual Language Models"**, arXiv:2609.06704. https://arxiv.org/abs/2609.06704
  CT / CCT を VLM へ拡張し、オープンな VLM 8 個で、先に予測してから説明する方が CoT より編集対象に言及する、と報告。著者は未確認。

---

## 4. 病理 MLLM のベンチマークと失敗の型、毒性病理での研究

### 4.1 ベンチマークと失敗の型

- **Sun et al., "PathMMU: A Massive Multimodal Expert-Level Benchmark for Understanding and Reasoning in Pathology"**, ECCV 2024 (oral) / arXiv:2401.16355. https://arxiv.org/abs/2401.16355
  約 3.3 万問の多肢選択。テキストだけで解ける問題を除いてあり、病理医が検証した。GPT-4V でも 49.8%。
- **Zhang et al., "Do Pathology Vision-Language Models Truly See Pathology?" (PathBind)**, arXiv:2607.21065. https://arxiv.org/abs/2607.21065
  Gemini-3-Pro は画像なしでも 5 つの病理 VQA ベンチで平均 53.5%。Patho-R1-7B は Qwen2.5-VL-7B より画像による上乗せが 5.8 ポイント小さく、attention IoU も 3.7 ポイント低い。attention マップは問う対象を変えてもほぼ同じで、問いに特異的でない。18 モデルを評価。**病理 MLLM の attention を局在に使うときの注意として必ず引く**。
- **PathVQA の近道（shortcut）**: arXiv:2603.03437（https://arxiv.org/abs/2603.03437 、題名と著者は未確認）は、医療 VQA の強化学習で、テキストだけで学習したモデルが画像とテキストで学習したモデルに並ぶか上回り、PathVQA では正しい画像より無関係な画像の方が成績が良かったと報告した、と検索結果から読める。本文は未確認。
- **Chen, Meng, Su, "PathGLS: Evaluating Pathology Vision-Language Models without Ground Truth through Multi-Dimensional Consistency"**, arXiv:2603.16113. https://arxiv.org/abs/2603.16113
  正解なしで病理 VLM の幻覚を測る枠組み。画像とテキストの整合、NLI による論理の一貫性、摂動への安定性の 3 軸。
- **Ferber et al., "In-context learning enables multimodal large language models to classify cancer pathology images"**, arXiv:2403.07407. https://arxiv.org/abs/2403.07407 （Nature Communications 2024 に掲載とされるが、掲載情報は未確認）
  GPT-4V に数例の few-shot を与えるだけで、大腸組織の分類、ポリープ亜型、リンパ節転移で専用の CNN に並ぶか上回る。Claude を few-shot の判定者に使っている現状の先行例。
- **"Evaluating Cell Type Inference in Vision Language Models Under Varying Visual Context"**, arXiv:2506.12683. https://arxiv.org/abs/2506.12683
  GPT-4.1 や Gemini 2.5 Pro の病理画像での細胞型推定。one-shot でゼロショットより大きく改善し、それでも専用 CNN には劣る。著者と詳細は未確認。

### 4.2 毒性病理・ラット・非臨床

- **Weishaupt et al., "VIPER: An Expert-Curated Benchmark for Vision-Language Models in Veterinary Pathology"**, arXiv:2608.26382. https://arxiv.org/abs/2608.26382
  ラットの毒性病理の H&E 画像 419 枚、7 臓器系、1,251 問（多肢選択、KPrim、自由記述）。獣医病理専門医がキュレーションした。16 モデル（獣医病理向け新規 2、ヒト病理特化 7、汎用フロンティア 7）を評価し、ヒト病理との間に大きなドメインギャップがあること、フロンティアモデルが正常組織を過剰診断しがちなことを報告した。検索結果の抜粋では画像の候補が TG-GATEs 由来とされていたが、abs ページでは確認できなかった（未確認）。**この研究に最も近い先行研究なので、評価セットの重なり（TG-GATEs の画像が入っているか）を本文で確かめる必要がある**。
- **Loo et al., "Scaling Vision Foundation Models for Toxicologic Pathology" (TOX-FM)**, arXiv:2610.26586. https://arxiv.org/abs/2610.26586
  非臨床の WSI 100 万枚以上（60 臓器以上、6 動物種、1.4 万試験以上）で学習した基盤モデルと、18 タスクの非臨床ベンチマーク。既存研究の多くが TG-GATEs（ラット肝・腎のみ）に頼っていると指摘している。重みの公開は abs ページに記載なし（未確認）。UNI2-h のドメインギャップを議論するときの比較対象になる。
- **"Visual Language Model for Preclinical Toxicologic Liver Histopathology Assessment"**（ACM, DOI 10.1145/3689096.3689463）. https://dl.acm.org/doi/10.1145/3689096.3689463
  ラット 157 試験・46,734 切片から作った 1,500 万パッチで学習した ViT（VQ-TOJO）とされる。ACM のページは取得できず（403）、著者・会議名・中身は未確認。
- **INHAND 肝胆道系**: Thoolen et al., "Proliferative and nonproliferative lesions of the rat and mouse hepatobiliary system", Toxicologic Pathology 38(7 Suppl):5S–81S (2010). PMC 版の候補: https://pmc.ncbi.nlm.nih.gov/articles/PMC3096448 （この PMC 番号が該当論文かは未確認）
  (B) で属性チェックリストを作るときの用語と診断基準の出典。

---

## 5. VLM への activation steering と sparse autoencoder

- **Liu, Ye, Zou, "Reducing Hallucinations in Large Vision-Language Models via Latent Space Steering" (VTI)**, ICLR 2025 / arXiv:2410.15778. https://arxiv.org/abs/2410.15778 , コード: https://github.com/shengliu66/VTI
  視覚側とテキスト側の両方に、約 50 例から求めた固定の方向を推論時に足す。所見ありとなしの平均差の方向を作って足し引きする実験（steering で判定が動くか）の手本になる。
- **Pach, Karthik, Bouniot, Belongie, Akata, "Sparse Autoencoders Learn Monosemantic Features in Vision-Language Models"**, NeurIPS 2025 / arXiv:2504.02821. https://arxiv.org/abs/2504.02821
  CLIP の視覚エンコーダに SAE を学習させると単義的なニューロンが得られ、その 1 ニューロンに介入するだけで、LLM を変えずに LLaVA の出力を操作できる。
- **Zhang, Shen, Li, Liu, "Large Multi-modal Models Can Interpret Features in Large Multi-modal Models"**, arXiv:2411.14982. https://arxiv.org/abs/2411.14982
  LLaVA-NeXT-8B の内部に SAE を当て、得た特徴を別の大きな LMM（LLaVA-OV-72B）が自動でラベル付けする。特徴で挙動を操作し、誤りの分析にも使った。SAE の特徴を Claude に命名させる手順の参考になる。
- **"Line of Sight: On Linear Representations in VLLMs"**, arXiv:2506.04706. https://arxiv.org/abs/2506.04706
  LLaVA-Next の残差ストリームに ImageNet クラスの線形表現があることを示し、多モーダル SAE も学習した。著者は未確認。
- **Le et al., "Learning biologically relevant features in a pathology foundation model using sparse autoencoders"**, NeurIPS 2024 Workshop / arXiv:2407.10785. https://arxiv.org/abs/2407.10785
  病理基盤モデル（PLUTO の ViT-S）の埋め込みに SAE を当てると、形質細胞やリンパ球の数と相関する次元が得られた。浅い層は色、深い層は細胞型を表す。UNI2-h に SAE を当てて MLLM の特徴と対応づけるときの病理側の先行例。
- **Qwen-Scope**（2026-12-09 追記）— Qwen Team、arXiv:2605.11887。重み: https://huggingface.co/Qwen/SAE-Res-Qwen3.5-27B-W80K-L0_100 など
  Qwen3 と Qwen3.5 の残差ストリームの全層に学習した TopK SAE を公開した。Qwen3.5-27B は幅 80K（対話用の版）、9B は幅 64K（Base の版）で、K は 50 と 100。各層の重みは `layer{n}.sae.pt`（W_enc・W_dec・b_enc・b_dec）。ライセンスは Qwen の独自のもの（other）。テキストで学習した SAE なので、画像トークンで意味のある特徴が出るかは確かめていない。RQ3（内部の要素）・RQ4（方向の因果）で、自前で SAE を学習せずに使える候補。27B の全層の重みは大きい（1 層 約 3 GB 程度の見込み）ので、使う層だけを取る。
- **Huang et al., "Multimodal Task Vectors Enable Many-Shot Multimodal In-Context Learning"**, arXiv:2406.15334. https://arxiv.org/abs/2406.15334
  多数の in-context 例を attention ヘッドの活性に圧縮して注入する。few-shot の例をコンテキストに並べる代わりに使える。
- **"Vision-Language Models Create Cross-Modal Task Representations"**（旧題 "Task Vectors are Cross-Modal"）, arXiv:2410.22330. https://arxiv.org/abs/2410.22330
  テキストで与えたタスクのベクトルが画像の問いにも効き、元の LLM から VLM へも移る。所見の定義文（INHAND の記述）から作ったベクトルを画像の判定に使う、という発想につながる。著者名は未確認。

---

## この研究に効く示唆

1. **「生成させるより内部を読む」は医療 VQA でも裏付けがある。** MedProb（PathVQA を含む）、Hidden in plain sight、VLM の分類の弱さ（Zhang 2024）がそろって、答えの信号は内部にあり出力で失われると示している。ラット肝の所見ごとに、「生成の答え」「各層の線形プローブ」「UNI2-h の線形プローブ」の 3 つを同じ分割で比べる設計に、先行研究の裏付けがある。
2. **病理 MLLM の層ごとのプローブと UNI2-h との比較は手薄。** 医療一般（MedProb、Lost in the Hype）と文書（2604.04411）にはあるが、病理パッチや毒性病理で、MLLM の層ごとの表現をパッチ基盤モデルと比べた研究は今回見つからなかった。比較には Lost in Embeddings の近傍保存率と CKA などを使える。
3. **プローブの層は中間層を中心に取る。** 中間層の方が線形に読みやすいという報告（2604.04411）と、画像の情報が中〜上位層で最終トークンへ移るという報告（Cross-modal Information Flow、Neo et al.）がある。画像トークンの平均と答えのトークン位置の両方で全層を取る。
4. **attention で局在を示す主張には反証の対照を付ける。** PathBind は、病理 VLM の attention が問いに特異的でない（問う対象を変えてもほぼ同じマップ）と報告している。所見ごとにマップが変わるかを確かめる（例: necrosis と mitosis で問うたときのマップの相関）、UNI2-h のパッチ類似度マップと比べる、の 2 つを最低限入れる。logit lens の所見語マップ（Jiang et al.）は attention とは別の局在の候補になる。
5. **稀な所見は所見ごとに評価する。** 平均精度では、特定の所見を全く出さない失敗が隠れる（2611.14975）。単細胞壊死や核分裂は所見ごとの recall / specificity と、「出力では否定するがプローブでは読める」率を報告する。
6. **(B) は「記述 → 属性 → 判定」の 2 段にして、属性に介入する。** CBM の介入（Koh）と RECAP-PATH の「記述してから判定」を合わせ、INHAND の診断基準から属性チェックリストを作る。Claude またはオープン MLLM に属性を埋めさせ、判定は属性だけから出させる。属性を書き換えたら判定が変わるかで、その属性が判定に効いているかを測る。
7. **理由の忠実性は「画像の反事実」で測る。** 説明が挙げた属性について、UNI2-h の近傍検索でその属性だけ違うパッチ（同じ試験の対照群など）を探し、差し替えて判定が予測どおり変わるかを見る（EDCT の考え方を画像編集なしで実現する）。Turpin や Chen 2025 のとおり、Claude の説明が使った手がかり（few-shot の並び、用量の情報など）を述べない可能性を、バイアスを入れた実験で確かめる。
8. **モデルは 3 系統で比べる。** 汎用（Qwen2.5-VL-7B）、その病理版（Patho-R1-7B）、医療汎用（MedGemma 4B。視覚エンコーダが病理を含む）の 3 つにし、追加で Quilt-LLaVA か PathGen-LLaVA を入れる。Qwen2.5-VL と Patho-R1 は同じ構造なので、病理への適応で内部表現がどう変わるかを直接比べられる。いずれも 48 GB で bf16 のまま全層を取り出せる。CPath-Omni は重みが未公開なので候補から外す。
9. **ラット毒性病理はドメイン外で、VIPER が最も近い先行研究。** ヒト病理の MLLM がラットで弱いこと、正常組織を過剰診断しやすいことが報告されている。対照群のパッチでの偽陽性率を必ず報告する。VIPER の画像に TG-GATEs が含まれるなら、評価データの重なりを確認する。
10. **steering は「判定の方向」が因果的に効くかの検証に使う。** プローブで得た所見の方向を VTI 式に足し引きして、判定と説明が動くかを見る。SAE（Pach et al.、2411.14982）は MLLM の特徴を UNI2-h の SAE 特徴（Le et al.）と対応づける次の段階の候補。いずれも解析用で、性能改善の主張には使わない方が安全。
