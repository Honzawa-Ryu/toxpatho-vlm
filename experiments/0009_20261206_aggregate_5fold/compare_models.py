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

# 縦の棒グラフ（群ごとに 3 モデルを並べる）。groups: [(群の名前, [(色, 値, 説明) or None, ...])]
def bars(groups, lo, hi, ticks, fmt="{:.2f}", zero=None, ci=None, H=300, labw=None):
    n = max(len(b) for _, b in groups)
    gw = 640 / len(groups); bw = min(30, (gw - 24) / n); x0, top, bot = 60, 24, H - 56
    def y_of(v): return bot - (v - lo) / (hi - lo) * (bot - top)
    g = [f'<svg viewBox="0 0 720 {H}" role="img">']
    for t in ticks:
        y = y_of(t)
        g.append(f'<line x1="{x0}" y1="{y:.1f}" x2="{x0+640}" y2="{y:.1f}" class="{"zero" if t == (zero if zero is not None else lo) else "grid"}"/><text x="{x0-6}" y="{y+4:.1f}" class="tick" text-anchor="end">{fmt.format(t)}</text>')
    base = y_of(zero if zero is not None else lo)
    for gi, (name, bs) in enumerate(groups):
        cx = x0 + gw * gi + gw / 2; left = cx - bw * len(bs) / 2
        lines = name.split("\n")
        for li, ln in enumerate(lines):
            g.append(f'<text x="{cx:.1f}" y="{bot+16+li*13}" class="lab" text-anchor="middle">{esc(ln)}</text>')
        for bi, b in enumerate(bs):
            if b is None: continue
            c, v, tip = b[:3]; x = left + bi * bw + 1; yv = y_of(v)
            y1, y2 = min(yv, base), max(yv, base)
            g.append(f'<rect x="{x:.1f}" y="{y1:.1f}" width="{bw-2:.1f}" height="{max(y2-y1,0.5):.1f}" rx="3" fill="{c}"><title>{esc(tip)}</title></rect>')
            if len(b) > 3:  # 区間
                a, z = y_of(b[3]), y_of(b[4]); m = x + (bw - 2) / 2
                g.append(f'<line x1="{m:.1f}" y1="{a:.1f}" x2="{m:.1f}" y2="{z:.1f}" class="ci"/><line x1="{m-4:.1f}" y1="{a:.1f}" x2="{m+4:.1f}" y2="{a:.1f}" class="ci"/><line x1="{m-4:.1f}" y1="{z:.1f}" x2="{m+4:.1f}" y2="{z:.1f}" class="ci"/>')
                ty = min(z, a) - 4
            else:
                ty = min(yv, base) - 4
            if bw >= 18:
                g.append(f'<text x="{x+(bw-2)/2:.1f}" y="{ty:.1f}" class="val" text-anchor="middle">{fmt.format(v)}</text>')
    g.append("</svg>")
    return "".join(g)

def val(k, task, m, neg="N1"):
    s = S[k]; v = s[(s.task == task) & (s.neg == neg) & (s.method == m)].within_wsi
    return float(v.iloc[0]) if len(v) else None

# 図 1: 方式ごとの WSI 内 AUROC（N1）
METH = [("answer", "回答スコア\n（Yes/No）"), ("probe_a", "プローブ (a)\n最後の入力トークン"), ("qwen_tok_plain", "プローブ (b)\n画像トークンのヘッド"), ("control_shuffle", "対照\nラベル入れ替え")]
def fig1(task):
    groups = []
    for m, lab in METH:
        groups.append((lab, [(c, val(k, task, m), f"{n}・{lab.replace(chr(10), ' ')}: {val(k, task, m):.3f}") for k, n, c, _ in M]))
    u = val("default", task, "uni_tok_plain")
    groups.append(("参考：UNI2-h\nトークンのヘッド", [None, ("#9c9c9c", u, f"UNI2-h: {u:.3f}"), None]))
    return bars(groups, 0.5, 1.0, [0.5, 0.6, 0.7, 0.8, 0.9, 1.0])

# 図 2: RQ1 の差（プローブ (a) − 回答スコア）と 95% 区間
def fig2(task):
    groups = []
    for neg in ["N1", "N2", "N3"]:
        bs = []
        for k, n, c, _ in M:
            r = R[k]; r = r[(r.task == task) & (r.neg == neg) & (r.a == "probe_a") & (r.b == "answer")].iloc[0]
            bs.append((c, r["diff"], f"{n}・{neg}: 差 {r['diff']:+.3f}（{r.ci_lo:+.3f}〜{r.ci_hi:+.3f}）、{r.verdict}", r.ci_lo, r.ci_hi))
        lab = {"N1": "N1 実質", "N2": "N2 実質＋ほか", "N3": "N3 ほかの所見"}[neg]
        if (task, neg) == ("single_cell_necrosis", "N1"): lab += "（主）"
        verd = " / ".join(str(R[k][(R[k].task == task) & (R[k].neg == neg) & (R[k].a == "probe_a") & (R[k].b == "answer")].verdict.iloc[0]) for k, *_ in M)
        groups.append((lab + "\n" + verd, bs))
    return bars(groups, -0.15, 0.30, [-0.1, 0, 0.1, 0.2, 0.3], fmt="{:+.2f}", zero=0, H=320)

# 図 3: 画像トークンのヘッドの層ごとの AUROC（plain、N1）。群は相対的な深さ
def fig3(task):
    pos = [(0, "層 0\n（視覚側の出力）"), (0.25, "1/4"), (0.5, "1/2"), (0.75, "3/4"), (1, "最後の層")]
    groups = []
    for f, lab in pos:
        bs = []
        for k, n, c, nl in M:
            L = round(f * nl); v = val(k, task, f"qwen_tok_plain_L{L}")
            bs.append((c, v, f"{n} 層 {L}: {v:.3f}"))
        groups.append((lab, bs))
    return bars(groups, 0.7, 1.0, [0.7, 0.8, 0.9, 1.0])

key = "".join(f'<span><i style="background:{c}"></i>{n}</span>' for _, n, c, _ in M)
def table():
    rows = []
    for task in TASK:
        for m, lab in METH:
            vals = []
            for k, *_ in M:
                s = S[k]; v = s[(s.task == task) & (s.neg == "N1") & (s.method == m)].within_wsi
                vals.append(f"{float(v.iloc[0]):.3f}" if len(v) else "—")
            rows.append(f"<tr><td>{TASK[task]}</td><td>{esc(lab.replace(chr(10), ' '))}</td>" + "".join(f'<td class="num">{v}</td>' for v in vals) + "</tr>")
    return "<table><tr><th>所見</th><th>方式</th>" + "".join(f'<th class="num">{n}</th>' for _, n, *_ in M) + "</tr>" + "".join(rows) + "</table>"

doc = f'''<!DOCTYPE html><html lang="ja"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>RQ1 のモデル比較（Qwen2.5-VL-7B・Patho-R1-7B・Qwen3.5-9B）</title>
<style>
:root{{--fg:#1f2328;--dim:#6b6b6b;--line:#e8e8e8;--bg:#fff}}
@media (prefers-color-scheme:dark){{:root{{--fg:#efefef;--dim:#9c9c9c;--line:#333;--bg:#191919}}}}
body{{font-family:system-ui,"Hiragino Sans","Noto Sans JP",sans-serif;color:var(--fg);background:var(--bg);max-width:820px;margin:2rem auto;padding:0 1rem;line-height:1.7}}
h1{{font-size:1.45rem;margin-bottom:.2rem}} h2{{font-size:1.1rem;margin-top:2.2rem;border-bottom:1px solid var(--line);padding-bottom:.3rem}} h3{{font-size:.95rem;margin:1rem 0 .2rem}}
.sub{{color:var(--dim);font-size:.88rem}} svg{{width:100%;height:auto;font-family:inherit}}
.grid{{stroke:var(--line);stroke-width:1}} .row{{stroke:var(--line);stroke-width:1;stroke-dasharray:2 3}} .zero{{stroke:var(--dim);stroke-width:1}} .margin{{stroke:var(--dim);stroke-width:1;stroke-dasharray:4 3}}
.tick{{fill:var(--dim);font-size:11px}} .ci{{stroke:var(--fg);stroke-width:1.5;opacity:.7}} .lab{{fill:var(--fg);font-size:12px}} .val{{fill:var(--dim);font-size:11px}}
.key{{display:flex;gap:1.2rem;flex-wrap:wrap;font-size:.88rem;margin:.4rem 0}} .key i{{display:inline-block;width:.75rem;height:.75rem;border-radius:2px;margin-right:.35rem;vertical-align:-1px}}
.two{{display:grid;grid-template-columns:1fr 1fr;gap:1rem}} @media (max-width:640px){{.two{{grid-template-columns:1fr}}}}
table{{border-collapse:collapse;width:100%;font-size:.85rem}} td,th{{padding:.25rem .4rem;border-bottom:1px solid var(--line);text-align:left}} .num{{text-align:right;font-variant-numeric:tabular-nums}}
details{{margin-top:.6rem}} ul{{padding-left:1.2rem}}
</style></head><body>
<h1>RQ1 のモデル比較：内部表現は回答より所見を知っているか</h1>
<p class="sub">toxpatho-vlm 0009 の集計を 3 モデルで並べた（2026-12-10）。指標は同じ WSI の中の AUROC（WSI → 化合物の順に平均、外側 5 fold）。負例は N1（実質）、学習の負例は plain。Qwen3.5-27B は 0006 が grace01 で進行中で、まだ入っていない。</p>
<div class="key">{key}<span><i style="background:#9c9c9c"></i>UNI2-h（病理の基盤モデル、参考）</span></div>

<h2>1. 方式ごとの AUROC（N1）</h2>
<p>縦軸は 0.5（偶然）から。3 モデルとも、<b>回答スコア &lt; 最後の入力トークンのプローブ &lt; 画像トークンのヘッド &lt; UNI2-h</b> の順。画像トークンのヘッドは Qwen3.5-9B が 3 モデルでいちばん高い（核分裂像 0.960、単細胞壊死 0.918。UNI2-h は 0.987・0.930）。回答スコアは Patho-R1-7B がいちばん高い。WSI 内でラベルを入れ替えた対照も 0.69〜0.78 あり、プローブ (a) の値の一部は WSI の平均的な特徴で説明される（0010 の診断）。</p>
<h3>核分裂像</h3>{fig1("mitosis")}
<h3>単細胞壊死</h3>{fig1("single_cell_necrosis")}
<details><summary>表で見る</summary>{table()}</details>

<h2>2. RQ1 の判定：プローブ (a) − 回答スコア</h2>
<p>棒が差、黒い線が化合物単位のブートストラップの 95% 区間。棒の下に 3 モデルの判定を左から順に書いた。判定は事前登録どおり（差が 0.05 を超える片側検定、副の検定は Holm で調整）。<b>単細胞壊死 N1（主）は 3 モデルとも「支持」</b>。Qwen3.5-9B は核分裂像の N1〜N3 も全部「支持」で、Qwen2.5-VL-7B（N1・N2）より広い。単細胞壊死の N3（ほかの所見を負例にする）は、どのモデルでもプローブが回答に勝たない。</p>
<h3>核分裂像</h3>{fig2("mitosis")}<h3>単細胞壊死</h3>{fig2("single_cell_necrosis")}

<h2>3. 画像トークンのヘッド：層の深さと AUROC（plain、N1）</h2>
<p>群は相対的な深さ（Qwen2.5 系は層 0・7・14・21・28、Qwen3.5-9B は 0・8・16・24・32）。縦軸は 0.7 から。核分裂像は 3 モデルとも浅い層（0〜1/4）がいちばん高く、深くなるとおおむね下がる。単細胞壊死は Qwen2.5-VL-7B と Qwen3.5-9B が層 0、Patho-R1-7B が中ほど（層 14）でいちばん高い。視覚側の出力（層 0）の時点で情報はほぼ出そろっていて、LLM の層を通っても増えない。</p>
<h3>核分裂像</h3>{fig3("mitosis")}<h3>単細胞壊死</h3>{fig3("single_cell_necrosis")}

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
