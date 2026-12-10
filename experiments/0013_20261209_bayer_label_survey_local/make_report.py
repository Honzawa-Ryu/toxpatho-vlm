import sys  # 使い方: outputs/0013_.../analysis で python make_report.py <出力の html>
import pandas as pd, html
S=pd.read_csv("summary.csv"); P=pd.read_csv("paired.csv")
names={"qwen25vl_7b":"Qwen2.5-VL-7B","patho_r1_7b":"Patho-R1-7B","qwen35_9b":"Qwen3.5-9B","qwen35_27b":"Qwen3.5-27B","qwen3vl_8b":"Qwen3-VL-8B","qwen3vl_32b":"Qwen3-VL-32B","qwen25vl_32b":"Qwen2.5-VL-32B","qwen35_35b_a3b":"Qwen3.5-35B-A3B","qwen4_35b_a3b_fp8":"Qwen4-35B-A3B (FP8)","gemma4_31b":"Gemma 4 31B","gemma4_26b_a4b":"Gemma 4 26B-A4B","internvl35_8b":"InternVL3.5-8B","internvl35_38b":"InternVL3.5-38B","lingshu_7b":"Lingshu-7B","lingshu_32b":"Lingshu-32B","medgemma_27b":"MedGemma 27B","medgemma2_26b_a4b":"MedGemma 2 26B-A4B"}
grp={"patho_r1_7b":"pathology","lingshu_7b":"medical","lingshu_32b":"medical","medgemma_27b":"medical","medgemma2_26b_a4b":"medical"}
def lab(m):
    s,k=m.split(":",1)
    if s=="local": return names.get(k,k)
    return {"agy":"","claude":"Claude ","codex":""}[s]+k.replace("-medium","").replace("gemini","Gemini").replace("gpt","GPT").replace("opus","Opus").replace("sonnet","Sonnet").replace("haiku","Haiku")
def kind(m):
    s,k=m.split(":",1)
    if s!="local": return "closed"
    return grp.get(k,"general")
S=S.sort_values("macro_recall",ascending=False)
rows=[]
for _,r in S.iterrows():
    k=kind(r.model); w=r.macro_recall*100; lo=r.ci_low*100; hi=r.ci_high*100
    note=[]
    if r.fail>0.005: note.append(f"失敗 {r.fail*100:.0f}%")
    rows.append(f'<tr class="{k}"><td class="name">{html.escape(lab(r.model))}</td><td class="kind">{ {"closed":"閉じた","general":"ローカル（汎用）","medical":"ローカル（医療）","pathology":"ローカル（病理）"}[k]}</td>'
      f'<td class="bar"><div class="track"><div class="fill" style="width:{w:.1f}%"></div><div class="ci" style="left:{lo:.1f}%;width:{max(hi-lo,0.3):.1f}%"></div></div></td>'
      f'<td class="num">{r.macro_recall:.3f}</td><td class="num dim">{r.ci_low:.2f}–{r.ci_high:.2f}</td><td class="dim">{" ".join(note)}</td></tr>')
prow=[]
for _,r in P.iterrows():
    sig = "" if r.ci_low<0<r.ci_high else ("up" if r["diff"]>0 else "down")
    prow.append(f'<tr><td>{html.escape(lab(r.a))} − {html.escape(lab(r.b))}</td><td class="num {sig}">{r["diff"]:+.3f}</td><td class="num dim">{r.ci_low:+.3f} 〜 {r.ci_high:+.3f}</td></tr>')
labels=["necrosis_area","inflammatory_infiltrate","mitosis","single_cell_necrosis","hemorrhage","extramedullary_hematopoiesis","dark_hepatocytes","portal_tract","central_vein","parenchyma"]
jl=["壊死（面）","炎症細胞浸潤","核分裂像","単細胞壊死","出血","髄外造血","暗調肝細胞","門脈域","中心静脈","実質"]
pick=["agy:gemini-4-neon-medium","claude:opus","codex:gpt-6.2-sol","local:medgemma2_26b_a4b","local:qwen35_9b","local:gemma4_26b_a4b","local:qwen35_27b"]
hm=['<tr><th></th>'+"".join(f"<th>{l}</th>" for l in jl)+"</tr>"]
for m in pick:
    r=S[S.model==m].iloc[0]
    cells="".join(f'<td style="background:rgba(37,99,235,{r["recall__"+l]*0.85:.2f});color:{"#fff" if r["recall__"+l]>0.55 else "inherit"}">{r["recall__"+l]:.2f}</td>' for l in labels)
    hm.append(f'<tr><th class="rowh">{html.escape(lab(m))}</th>{cells}</tr>')
doc=f'''<!DOCTYPE html><html lang="ja"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>0013 ローカル MLLM と閉じたモデルの比較</title>
<style>
:root{{--fg:#1f2328;--dim:#6b7280;--line:#e5e7eb;--bg:#fff;--closed:#9ca3af;--general:#2563eb;--medical:#059669;--pathology:#d97706}}
@media (prefers-color-scheme:dark){{:root{{--fg:#e5e7eb;--dim:#9ca3af;--line:#374151;--bg:#111827}}}}
body{{font-family:system-ui,"Hiragino Sans","Noto Sans JP",sans-serif;color:var(--fg);background:var(--bg);max-width:980px;margin:2rem auto;padding:0 1rem;line-height:1.7}}
h1{{font-size:1.5rem;margin-bottom:.2rem}} h2{{font-size:1.15rem;margin-top:2.2rem;border-bottom:1px solid var(--line);padding-bottom:.3rem}}
.sub{{color:var(--dim);font-size:.9rem}} table{{border-collapse:collapse;width:100%;font-size:.9rem}} td,th{{padding:.3rem .4rem;border-bottom:1px solid var(--line);text-align:left}}
.num{{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}} .dim{{color:var(--dim)}} .kind{{color:var(--dim);font-size:.8rem;white-space:nowrap}}
.bar{{width:42%}} .track{{position:relative;height:14px;background:rgba(127,127,127,.12);border-radius:3px}}
.fill{{position:absolute;left:0;top:0;bottom:0;border-radius:3px}} .ci{{position:absolute;top:5px;height:4px;background:var(--fg);opacity:.55}}
tr.closed .fill{{background:var(--closed)}} tr.general .fill{{background:var(--general)}} tr.medical .fill{{background:var(--medical)}} tr.pathology .fill{{background:var(--pathology)}}
tr.closed td.name{{color:var(--dim)}} .up{{color:var(--medical);font-weight:600}} .down{{color:#dc2626;font-weight:600}}
.key{{display:flex;gap:1rem;flex-wrap:wrap;font-size:.85rem;color:var(--dim)}} .key span::before{{content:"";display:inline-block;width:.8rem;height:.8rem;border-radius:2px;margin-right:.3rem;vertical-align:-1px;background:var(--c)}}
.hm td{{text-align:center;font-variant-numeric:tabular-nums;font-size:.8rem}} .hm th{{font-size:.75rem;font-weight:500;color:var(--dim);text-align:center}} .hm th.rowh{{text-align:left;color:var(--fg);white-space:nowrap}}
.lead{{font-size:1.02rem}} ul{{padding-left:1.2rem}} code{{font-size:.85em}}
</style></head><body>
<h1>Bayer の専門家ラベル当て：ローカル MLLM 17 個と閉じたモデルの比較</h1>
<p class="sub">toxpatho-vlm 実験 0013 ・ 2026-12-10 ・ ブランチ mllm</p>
<p class="lead"><b>閉じたモデルの最良（Gemini 4 Neon、0.766）には届かなかった。</b>ローカルの最良は MedGemma 2 26B-A4B の 0.609 で、Claude Opus（0.667）・GPT-6.2-sol（0.657）とは 0.05〜0.06 差、Claude Sonnet・Haiku（0.58 前後）は上回った。医療向けの追加学習は、MedGemma 2 と Lingshu-32B で元のモデルより +0.16 前後効いた。</p>
<h2>何をしたか</h2>
<ul>
<li>patch-prototype-making の 0045 で閉じたモデルに解かせたのと<b>同じ 272 枚・同じ指示文・同じ 11 選択肢</b>を、ローカルの MLLM 17 個に答えさせた（推論のみ、学習なし）。指示文はハッシュで一致を確認。</li>
<li>指標は 10 ラベルの <b>macro recall</b>（その画像に専門家が付けたラベルを、答えの <code>present</code> に含めた割合の平均）。答えを解析できなかった画像は不正解として数える。区間は化合物単位のブートストラップ 2,000 回の 95% 区間。</li>
<li>ローカルは全モデル共通で貪欲法・bf16・最大 2,048 トークン。思考を切れるモデル（Qwen3.5・Qwen4・Gemma 4・MedGemma 2）は切った。閉じたモデルは各 CLI の既定（思考あり）なので、条件はローカルに不利。</li>
</ul>
<h2>全モデルの macro recall</h2>
<div class="key"><span style="--c:var(--closed)">閉じたモデル（0045）</span><span style="--c:var(--general)">ローカル（汎用）</span><span style="--c:var(--medical)">ローカル（医療で追加学習）</span><span style="--c:var(--pathology)">ローカル（病理で追加学習）</span><span>黒い線 = 95% 区間</span></div>
<table>{"".join(rows)}</table>
<h2>対応のある差（同じ 272 枚で比べた差）</h2>
<table><tr><th>比較</th><th class="num">差</th><th class="num">95% 区間</th></tr>{"".join(prow)}</table>
<p class="sub">緑・赤は区間が 0 をまたがないもの。「ローカルの最良」は結果を見てから選んだモデルなので、閉じたモデルとの差は<b>ローカルに楽観的</b>に出ている。</p>
<h2>ラベル別の recall（上位の一部）</h2>
<table class="hm">{"".join(hm)}</table>
<p class="sub">Neon も暗調肝細胞（0.16）と壊死（面）（0.43）は苦手。ローカルは全体に「実質」と答えやすく、ラベルの取りこぼしが多い。</p>
<h2>注意点</h2>
<ul>
<li><b>Patho-R1-7B は 0.000</b>。272 枚中 268 枚で <code>present</code> をリストでなく文字列で返し、0045 と同じ解析規則では全部失敗になった。中身は理由つきの診断文で、内容が壊れているわけではない。規則は変えずにこのまま報告する（緩めた参考値を出すなら、結果を見た後の変更なのでレビューを通す）。</li>
<li><b>InternVL3.5-38B</b> は Grace（GB10）でメモリに載らず、Andre の RTX A6000 2 枚に分けて回した（このモデルだけ）。28 枚（10%）は JSON の閉じ引用符が抜けて解析に失敗し、不正解として数えた。</li>
<li>Mistral-Small-3.2-24B は公式の配布に処理器の設定が無く、回せなかったので外した。</li>
<li>Qwen4-35B-A3B は bf16 では載らないので FP8 版。処理器は配布元の独自コードでなく組み込みの部品を使い、独自コードと入力が 272 枚とも一致することを確認した。</li>
<li>閉じたモデルの回答は 0045 の記録をそのまま使った（記録の無い画像は失敗扱い）。</li>
</ul>
<h2>記録</h2>
<ul class="sub">
<li>コード: <code>experiments/0013_20261209_bayer_label_survey_local/</code>（experiment.py・analyze.py・config.yml）。集計: <code>outputs/0013_.../analysis/</code></li>
<li>ジョブ: 29440〜29456（Creator・Grace）、29510（Lingshu-32B の出し直し）、29564（InternVL3.5-38B、Andre）</li>
<li>レビュー: Neon（Agy、medium）が計画とコードを承認（docs/reviews/2026-12-09_0013_neon_2.md）。Andre で回す変更は API の Neon（low）が承認（2026-12-10_0013_neon-api.md）</li>
</ul>
</body></html>'''
open(sys.argv[1],"w").write(doc)
print("ok")
