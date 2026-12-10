"""0009 の集計（モデルごと）を並べて比べる図のページを作る（WSL、~/workspace/.venv-analysis）。
使い方: python compare_models.py <outputs/0009_20261206_aggregate_5fold> <出力の html>
入力はクラスタの outputs/0009_20261206_aggregate_5fold/<default|patho_r1_7b|qwen35_9b>/{summary,rq1}.csv を rsync したもの。"""
import sys, html
from pathlib import Path
import pandas as pd

root, out = Path(sys.argv[1]), sys.argv[2]
M = [("default", "Qwen2.5-VL-7B", "#257de0", 28), ("patho_r1_7b", "Patho-R1-7B", "#f47230", 28), ("qwen35_9b", "Qwen3.5-9B", "#00b894", 32)]
TASK = {"mitosis": "核分裂像", "single_cell_necrosis": "単細胞壊死"}
S = {k: pd.read_csv(root / k / "summary.csv") for k, *_ in M}
R = {k: pd.read_csv(root / k / "rq1.csv") for k, *_ in M}
esc = html.escape

def x_of(v, lo, hi, x0, w): return x0 + (v - lo) / (hi - lo) * w

# 図 1: 方式ごとの WSI 内 AUROC（N1）
METH = [("answer", "回答スコア（Yes/No）"), ("probe_a", "プローブ (a)：最後の入力トークン"), ("probe_imgmean", "参考：画像トークンの平均のプローブ"),
        ("qwen_tok_plain", "プローブ (b)：トークンのヘッド（層は内側 CV）"), ("control_shuffle", "対照：WSI 内でラベルを入れ替え"), ("uni_tok_plain", "参考：UNI2-h のトークンのヘッド")]
def fig1(task):
    lo, hi, x0, w, rh, top = 0.5, 1.0, 300, 420, 30, 30
    H = top + rh * len(METH) + 30
    g = [f'<svg viewBox="0 0 760 {H}" role="img" aria-label="{TASK[task]}の方式別 AUROC">']
    for t in [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]:
        x = x_of(t, lo, hi, x0, w)
        g.append(f'<line x1="{x}" y1="{top-10}" x2="{x}" y2="{H-25}" class="grid"/><text x="{x}" y="{H-8}" class="tick" text-anchor="middle">{t:.1f}</text>')
    for i, (m, lab) in enumerate(METH):
        y = top + rh * i + rh / 2
        g.append(f'<text x="{x0-12}" y="{y+4}" class="lab" text-anchor="end">{esc(lab)}</text><line x1="{x0}" y1="{y}" x2="{x0+w}" y2="{y}" class="row"/>')
        for j, (k, name, c, _) in enumerate(M):
            s = S[k]; v = s[(s.task == task) & (s.neg == "N1") & (s.method == m)].within_wsi
            if v.empty: continue
            v = float(v.iloc[0]); x = x_of(v, lo, hi, x0, w)
            if m == "uni_tok_plain":  # UNI2-h はモデルによらず同じ値。1 つだけ灰色で描く
                if j: continue
                g.append(f'<circle cx="{x}" cy="{y}" r="5" fill="#9c9c9c" stroke="var(--bg)" stroke-width="2"><title>UNI2-h: {v:.3f}</title></circle><text x="{x+9}" y="{y+4}" class="val">{v:.3f}</text>')
                continue
            g.append(f'<circle cx="{x}" cy="{y+(j-1)*5}" r="5" fill="{c}" stroke="var(--bg)" stroke-width="2"><title>{name}・{TASK[task]}・{esc(lab)}: {v:.3f}</title></circle>')
    g.append("</svg>")
    return "".join(g)

# 図 2: RQ1 の差（プローブ (a) − 回答スコア）と 95% 区間
def fig2():
    rows = []
    for task in TASK:
        for neg in ["N1", "N2", "N3"]:
            rows.append((task, neg))
    lo, hi, x0, w, rh, top = -0.15, 0.35, 230, 420, 46, 30
    H = top + rh * len(rows) + 30
    g = [f'<svg viewBox="0 0 760 {H}" role="img" aria-label="RQ1 の差">']
    for t in [-0.1, 0, 0.1, 0.2, 0.3]:
        x = x_of(t, lo, hi, x0, w)
        g.append(f'<line x1="{x}" y1="{top-10}" x2="{x}" y2="{H-25}" class="{"zero" if t == 0 else "grid"}"/><text x="{x}" y="{H-8}" class="tick" text-anchor="middle">{t:+.1f}</text>')
    xm = x_of(0.05, lo, hi, x0, w)
    g.append(f'<line x1="{xm}" y1="{top-10}" x2="{xm}" y2="{H-25}" class="margin"/><text x="{xm+4}" y="{top-14}" class="tick">差 0.05（判定の幅）</text>')
    for i, (task, neg) in enumerate(rows):
        y0 = top + rh * i + 8
        g.append(f'<text x="{x0-12}" y="{y0+16}" class="lab" text-anchor="end">{TASK[task]} {neg}{"（主）" if (task, neg) == ("single_cell_necrosis", "N1") else ""}</text>')
        for j, (k, name, c, _) in enumerate(M):
            r = R[k]; r = r[(r.task == task) & (r.neg == neg) & (r.a == "probe_a") & (r.b == "answer")]
            if r.empty: continue
            r = r.iloc[0]; y = y0 + j * 12
            a, b, d = (x_of(v, lo, hi, x0, w) for v in (r.ci_lo, r.ci_hi, r["diff"]))
            g.append(f'<line x1="{a}" y1="{y}" x2="{b}" y2="{y}" stroke="{c}" stroke-width="2"/><circle cx="{d}" cy="{y}" r="4.5" fill="{c}" stroke="var(--bg)" stroke-width="1.5"><title>{name}・{TASK[task]} {neg}: 差 {r["diff"]:+.3f}（{r.ci_lo:+.3f}〜{r.ci_hi:+.3f}）、{r.verdict}</title></circle>'
                     f'<text x="{x0+w+8}" y="{y+4}" class="val">{esc(str(r.verdict))}</text>')
    g.append("</svg>")
    return "".join(g)

# 図 3: トークンのヘッドの層ごとの AUROC（plain、N1）。横軸は相対的な深さ
def fig3(task):
    lo, hi, x0, w, y0, hgt = 0.74, 1.0, 60, 300, 20, 200
    g = [f'<svg viewBox="0 0 400 260" role="img" aria-label="{TASK[task]}の層ごとの AUROC">']
    for t in [0.75, 0.8, 0.85, 0.9, 0.95, 1.0]:
        y = y0 + hgt - (t - lo) / (hi - lo) * hgt
        g.append(f'<line x1="{x0}" y1="{y}" x2="{x0+w}" y2="{y}" class="grid"/><text x="{x0-6}" y="{y+4}" class="tick" text-anchor="end">{t:.2f}</text>')
    for f, lab in [(0, "0"), (0.25, "1/4"), (0.5, "1/2"), (0.75, "3/4"), (1, "最後")]:
        g.append(f'<text x="{x0+f*w}" y="{y0+hgt+18}" class="tick" text-anchor="middle">{lab}</text>')
    for k, name, c, nl in M:
        s = S[k]; pts = []
        for m in s[(s.task == task) & (s.neg == "N1") & s.method.str.match(r"qwen_tok_plain_L\d+$")].itertuples():
            L = int(m.method.rsplit("L", 1)[1]); pts.append((L / nl, m.within_wsi, L))
        pts.sort()
        xy = [(x0 + f * w, y0 + hgt - (v - lo) / (hi - lo) * hgt, v, L) for f, v, L in pts]
        g.append(f'<polyline points="{" ".join(f"{a:.1f},{b:.1f}" for a, b, *_ in xy)}" fill="none" stroke="{c}" stroke-width="2"/>')
        for a, b, v, L in xy:
            g.append(f'<circle cx="{a}" cy="{b}" r="4" fill="{c}" stroke="var(--bg)" stroke-width="2"><title>{name} 層 {L}: {v:.3f}</title></circle>')
    g.append("</svg>")
    return "".join(g)

key = "".join(f'<span><i style="background:{c}"></i>{n}</span>' for _, n, c, _ in M)
def table():
    rows = []
    for task in TASK:
        for m, lab in METH:
            vals = []
            for k, *_ in M:
                s = S[k]; v = s[(s.task == task) & (s.neg == "N1") & (s.method == m)].within_wsi
                vals.append(f"{float(v.iloc[0]):.3f}" if len(v) else "—")
            rows.append(f"<tr><td>{TASK[task]}</td><td>{esc(lab)}</td>" + "".join(f'<td class="num">{v}</td>' for v in vals) + "</tr>")
    return "<table><tr><th>所見</th><th>方式</th>" + "".join(f'<th class="num">{n}</th>' for _, n, *_ in M) + "</tr>" + "".join(rows) + "</table>"

doc = f'''<!DOCTYPE html><html lang="ja"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>RQ1 のモデル比較（Qwen2.5-VL-7B・Patho-R1-7B・Qwen3.5-9B）</title>
<style>
:root{{--fg:#1f2328;--dim:#6b6b6b;--line:#e8e8e8;--bg:#fff}}
@media (prefers-color-scheme:dark){{:root{{--fg:#efefef;--dim:#9c9c9c;--line:#333;--bg:#191919}}}}
body{{font-family:system-ui,"Hiragino Sans","Noto Sans JP",sans-serif;color:var(--fg);background:var(--bg);max-width:820px;margin:2rem auto;padding:0 1rem;line-height:1.7}}
h1{{font-size:1.45rem;margin-bottom:.2rem}} h2{{font-size:1.1rem;margin-top:2.2rem;border-bottom:1px solid var(--line);padding-bottom:.3rem}} h3{{font-size:.95rem;margin:1rem 0 .2rem}}
.sub{{color:var(--dim);font-size:.88rem}} svg{{width:100%;height:auto;font-family:inherit}}
.grid{{stroke:var(--line);stroke-width:1}} .row{{stroke:var(--line);stroke-width:1;stroke-dasharray:2 3}} .zero{{stroke:var(--dim);stroke-width:1}} .margin{{stroke:var(--dim);stroke-width:1;stroke-dasharray:4 3}}
.tick{{fill:var(--dim);font-size:11px}} .lab{{fill:var(--fg);font-size:12px}} .val{{fill:var(--dim);font-size:11px}}
.key{{display:flex;gap:1.2rem;flex-wrap:wrap;font-size:.88rem;margin:.4rem 0}} .key i{{display:inline-block;width:.75rem;height:.75rem;border-radius:50%;margin-right:.35rem;vertical-align:-1px}}
.two{{display:grid;grid-template-columns:1fr 1fr;gap:1rem}} @media (max-width:640px){{.two{{grid-template-columns:1fr}}}}
table{{border-collapse:collapse;width:100%;font-size:.85rem}} td,th{{padding:.25rem .4rem;border-bottom:1px solid var(--line);text-align:left}} .num{{text-align:right;font-variant-numeric:tabular-nums}}
details{{margin-top:.6rem}} ul{{padding-left:1.2rem}}
</style></head><body>
<h1>RQ1 のモデル比較：内部表現は回答より所見を知っているか</h1>
<p class="sub">toxpatho-vlm 0009 の集計を 3 モデルで並べた（2026-12-10）。指標は同じ WSI の中の AUROC（WSI → 化合物の順に平均、外側 5 fold）。負例は N1（実質）、学習の負例は plain。Qwen3.5-27B は 0006 が grace01 で進行中で、まだ入っていない。</p>
<div class="key">{key}<span><i style="background:#9c9c9c"></i>UNI2-h（病理の基盤モデル、参考）</span></div>

<h2>1. 方式ごとの AUROC（N1）</h2>
<p>3 モデルとも、<b>回答スコア &lt; 最後の入力トークンのプローブ &lt; 画像トークンのヘッド &lt; UNI2-h</b> の順。画像トークンのヘッドは Qwen3.5-9B が 3 モデルでいちばん高い（核分裂像 0.960、単細胞壊死 0.918。UNI2-h は 0.987・0.930）。回答スコアは Patho-R1-7B がいちばん高い。WSI 内でラベルを入れ替えた対照も 0.69〜0.78 あり、プローブ (a) の値の一部は WSI の平均的な特徴で説明される（0010 の診断）。</p>
<h3>核分裂像</h3>{fig1("mitosis")}
<h3>単細胞壊死</h3>{fig1("single_cell_necrosis")}
<details><summary>表で見る</summary>{table()}</details>

<h2>2. RQ1 の判定：プローブ (a) − 回答スコア</h2>
<p>点が差、横線が化合物単位のブートストラップの 95% 区間。判定は事前登録どおり（差が 0.05 を超える片側検定、副の検定は Holm で調整）。<b>単細胞壊死 N1（主）は 3 モデルとも「支持」</b>。Qwen3.5-9B は核分裂像の N1〜N3 も全部「支持」で、Qwen2.5-VL-7B（N1・N2）より広い。単細胞壊死の N3（ほかの所見を負例にする）は、どのモデルでもプローブが回答に勝たない。</p>
{fig2()}

<h2>3. 画像トークンのヘッド：層の深さと AUROC（plain、N1）</h2>
<p>横軸は相対的な深さ（Qwen2.5 系は 28 層、Qwen3.5-9B は 32 層）。核分裂像は 3 モデルとも浅い層（0〜1/4）がいちばん高く、深くなるとおおむね下がる。単細胞壊死は Qwen2.5-VL-7B と Qwen3.5-9B が層 0、Patho-R1-7B が中ほど（層 14）でいちばん高い。視覚側の出力（層 0）の時点で情報はほぼ出そろっていて、LLM の層を通っても増えない。</p>
<div class="two"><div><h3>核分裂像</h3>{fig3("mitosis")}</div><div><h3>単細胞壊死</h3>{fig3("single_cell_necrosis")}</div></div>

<h2>読み方の注意</h2>
<ul>
<li>Patho-R1-7B は Qwen2.5-VL-7B を病理で追加学習したモデル。回答スコアは大きく上がる（核分裂像 0.54 → 0.76）が、トークンのヘッドはほぼ同じ。追加学習は「答え方」を変え、画像の表現はあまり変えていない、という読みと合う。</li>
<li>Qwen3.5-9B は 3 モデルでいちばん新しく大きい。違いがモデルの世代か大きさかは、この 3 つでは分けられない。27B の結果で一部確かめられる。</li>
<li>UNI2-h の値はモデルによらず同じ（同じパッチ・同じ手順で学習し直した参考値）。</li>
</ul>
<p class="sub">入力: クラスタの outputs/0009_20261206_aggregate_5fold/{{default,patho_r1_7b,qwen35_9b}}/（ジョブ 29318・29319・29598）。図はこのページを作るスクリプト experiments/0009_20261206_aggregate_5fold/compare_models.py で作った。</p>
</body></html>'''
Path(out).write_text(doc)
print("ok")
