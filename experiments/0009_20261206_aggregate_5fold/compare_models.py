"""0009 の集計（モデルごと）を並べて比べる図のページを作る（WSL、~/workspace/.venv-analysis）。
使い方: python compare_models.py <リポジトリの outputs> <出力の html>
入力はクラスタの outputs から rsync したもの:
  0009_20261206_aggregate_5fold/<default|patho_r1_7b|qwen35_9b>/{summary,rq1}.csv
  0005_20261205_probe_pooled_vs_answer/qwen35_27b__size504__folds01234/results.json（27B は 0006 が途中なので 0005 の分だけ。あれば使う）
  0008_20261205_rq2_token_map_vs_polygon/5fold*/results.json、0013_20261209_bayer_label_survey_local/analysis/summary.csv"""
import json
import sys, html
from pathlib import Path
import pandas as pd

outs, out = Path(sys.argv[1]), sys.argv[2]
root = outs / "0009_20261206_aggregate_5fold"
M = [("default", "Qwen2.5-VL-7B", "#257de0", 28), ("patho_r1_7b", "Patho-R1-7B", "#f47230", 28), ("qwen35_9b", "Qwen3.5-9B", "#00b894", 32), ("qwen35_27b", "Qwen3.5-27B", "#f2a600", 64)]
TASK = {"mitosis": "核分裂像", "single_cell_necrosis": "単細胞壊死"}
S = {k: pd.read_csv(root / k / "summary.csv") for k, *_ in M[:3]}
R = {k: pd.read_csv(root / k / "rq1.csv") for k, *_ in M[:3]}
# 27B: 0005 の集計（回答スコア・プローブ (a)・対照）。区間は 0005 のブートストラップで、Holm の調整と判定は 0009 で出るまで無い
f27 = outs / "0005_20261205_probe_pooled_vs_answer" / "qwen35_27b__size504__folds01234" / "results.json"
HAS27 = f27.exists()
if HAS27:
    j = json.loads(f27.read_text())
    S["qwen35_27b"] = pd.DataFrame([{"task": t, "neg": n, "method": m, "within_wsi": v["within_wsi"]} for t in ("mitosis", "single_cell_necrosis") for n, d in j[t]["summary"].items() for m, v in d.items()])
    b = pd.DataFrame(j["bootstrap_vs_answer"]); b = b[b.method == "probe_a"]
    R["qwen35_27b"] = pd.DataFrame({"task": b.task, "neg": b.neg, "a": "probe_a", "b": "answer", "diff": b.diff_vs_answer, "ci_lo": b.ci_lo, "ci_hi": b.ci_hi, "verdict": "—"})
else:
    M = M[:3]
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
        groups.append((lab, [(c, val(k, task, m), f"{n}・{lab.replace(chr(10), ' ')}: {val(k, task, m):.3f}") if val(k, task, m) is not None else None for k, n, c, _ in M]))
    u = val("default", task, "uni_tok_plain")
    groups.append(("参考：UNI2-h\nトークンのヘッド", [None, ("#9c9c9c", u, f"UNI2-h: {u:.3f}")] + [None] * (len(M) - 2)))
    return bars(groups, 0.5, 1.0, [0.5, 0.6, 0.7, 0.8, 0.9, 1.0])

# 図 2: RQ1 の差（プローブ (a) − 回答スコア）と 95% 区間
def fig2(task):
    groups = []
    for neg in ["N1", "N2", "N3"]:
        bs = []
        for k, n, c, _ in M:
            r = R[k]; r = r[(r.task == task) & (r.neg == neg) & (r.a == "probe_a") & (r.b == "answer")]
            if r.empty: bs.append(None); continue
            r = r.iloc[0]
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
            bs.append((c, v, f"{n} 層 {L}: {v:.3f}") if v is not None else None)
        groups.append((lab, bs))
    return bars(groups, 0.7, 1.0, [0.7, 0.8, 0.9, 1.0])


# RQ2（0008）: スコア最大のトークンがポリゴンに当たった割合（plain）
R2 = {}
for k, d in [("default", "5fold"), ("patho_r1_7b", "5fold__patho_r1_7b"), ("qwen35_9b", "5fold__qwen35_9b"), ("qwen35_27b", "5fold__qwen35_27b")]:
    f = outs / "0008_20261205_rq2_token_map_vs_polygon" / d / "results.json"
    if f.exists():
        R2[k] = json.loads(f.read_text())
def rq2(k, task, src=None):
    if k not in R2: return None
    v = R2[k][task]
    src = src or next(x for x in v if x.endswith("_sel"))
    return v[src]["plain"]
def fig4(task):
    bs = []
    for k, n, c, _ in M:
        r = rq2(k, task)
        bs.append((c, r["hit"], f"{n}: {r['hit']:.3f}（{r['n_patches']} 枚）") if r else None)
    u = rq2("default", task, "uni2h"); t = rq2("default", task)["tissue_hit"]
    return bars([("画像トークンのヘッド", bs), ("参考：UNI2-h", [None, ("#9c9c9c", u["hit"], f"UNI2-h: {u['hit']:.3f}")] + [None] * (len(M) - 2)),
                 ("偶然の水準\\n（組織の上を無作為）", [None, ("#cfcfcf", t, f"偶然: {t:.3f}")] + [None] * (len(M) - 2))], 0, 1.0, [0, 0.2, 0.4, 0.6, 0.8, 1.0], H=290)

def note27():
    """27B と 9B の比較の文を、値から作る（手で数字を書かない）"""
    if not HAS27: return ""
    z = pd.read_csv(outs / "0013_20261209_bayer_label_survey_local" / "analysis" / "summary.csv").set_index("model").macro_recall
    parts = []
    for t in TASK:
        for m, lab in [("answer", "回答スコア"), ("probe_a", "プローブ (a)")]:
            a, b = val("qwen35_27b", t, m), val("qwen35_9b", t, m)
            parts.append(f"{TASK[t]}の{lab} {a:.3f}（9B は {b:.3f}）")
    up = sum(val("qwen35_27b", t, m) > val("qwen35_9b", t, m) for t in TASK for m in ("answer", "probe_a"))
    head = {4: "回答スコアもプローブ (a) も、核分裂像・単細胞壊死の両方で 27B が 9B より高い", 0: "回答スコアもプローブ (a) も、27B は 9B より低い"}.get(up, f"27B が 9B より高いのは 4 つのうち {up} つ")
    zz = "高い" if z["local:qwen35_27b"] > z["local:qwen35_9b"] else "低い"
    return (f"<li><b>Qwen3.5-27B（いま出ている分）</b>: {head}（{'、'.join(parts)}）。一方、0013 のラベル当ては 27B {z['local:qwen35_27b']:.3f}、9B {z['local:qwen35_9b']:.3f} で、27B のほうが{zz}。"
            "なお 27B は単細胞壊死の問いで Yes・No の確率の合計が 0.9 を下回るパッチが半分あり（0012、残りは主に “Based”）、回答スコアの扱いは事前登録 1 節に従う。画像トークンのヘッドと RQ2 は 0006 の完了待ち。</li>")

# 概観の表（いま出ている分）
def overview():
    z = pd.read_csv(outs / "0013_20261209_bayer_label_survey_local" / "analysis" / "summary.csv")
    zk = {"default": "local:qwen25vl_7b", "patho_r1_7b": "local:patho_r1_7b", "qwen35_9b": "local:qwen35_9b", "qwen35_27b": "local:qwen35_27b"}
    cols = [("回答スコア", lambda k, t: val(k, t, "answer")), ("プローブ (a)", lambda k, t: val(k, t, "probe_a")),
            ("トークンのヘッド", lambda k, t: val(k, t, "qwen_tok_plain")), ("RQ2 当たり", lambda k, t: (rq2(k, t) or {}).get("hit"))]
    h = ["<table><tr><th rowspan=2>モデル</th>" + "".join(f'<th colspan=4 class="c">{TASK[t]}（WSI 内 AUROC・RQ2）</th>' for t in TASK) + '<th rowspan=2 class="num">Bayer ラベル当て<br>macro recall（0013）</th></tr><tr>' + "".join(f'<th class="num">{c}</th>' for _ in TASK for c, _ in cols) + "</tr>"]
    for k, n, c, _ in M:
        cells = []
        for t in TASK:
            for _, fn in cols:
                v = fn(k, t); cells.append(f'<td class="num">{v:.3f}</td>' if v is not None else '<td class="num dim">未</td>')
        zz = z[z.model == zk[k]].macro_recall
        cells.append(f'<td class="num">{float(zz.iloc[0]):.3f}</td>' if len(zz) else '<td class="num dim">—</td>')
        h.append(f'<tr><td><i class="sw" style="background:{c}"></i>{n}</td>' + "".join(cells) + "</tr>")
    u = [val("default", t, "uni_tok_plain") for t in TASK]; ur = [rq2("default", t, "uni2h")["hit"] for t in TASK]
    h.append(f'<tr class="dim"><td>参考：UNI2-h</td><td></td><td></td><td class="num">{u[0]:.3f}</td><td class="num">{ur[0]:.3f}</td><td></td><td></td><td class="num">{u[1]:.3f}</td><td class="num">{ur[1]:.3f}</td><td></td></tr></table>')
    return "".join(h)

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
.key{{display:flex;gap:1.2rem;flex-wrap:wrap;font-size:.88rem;margin:.4rem 0}} .sw{{display:inline-block;width:.7rem;height:.7rem;border-radius:2px;margin-right:.4rem;vertical-align:-1px}} th.c{{text-align:center}} .key i{{display:inline-block;width:.75rem;height:.75rem;border-radius:2px;margin-right:.35rem;vertical-align:-1px}}
.two{{display:grid;grid-template-columns:1fr 1fr;gap:1rem}} @media (max-width:640px){{.two{{grid-template-columns:1fr}}}}
table{{border-collapse:collapse;width:100%;font-size:.85rem}} td,th{{padding:.25rem .4rem;border-bottom:1px solid var(--line);text-align:left}} .num{{text-align:right;font-variant-numeric:tabular-nums}}
details{{margin-top:.6rem}} ul{{padding-left:1.2rem}}
</style></head><body>
<h1>モデル比較：内部表現は回答より所見を知っているか</h1>
<p class="sub">toxpatho-vlm の 0005・0008・0009・0013 を、いま出ている分だけモデルで並べた（2026-12-10）。AUROC は同じ WSI の中の値（WSI → 化合物の順に平均、外側 5 fold）、負例は N1（実質）、学習の負例は plain。<b>Qwen3.5-27B は画像トークンの処理（0006）が grace01 で進行中</b>で、回答スコアとプローブ (a)（0005）と 0013 だけ入っている。</p>
<div class="key">{key}<span><i style="background:#9c9c9c"></i>UNI2-h（病理の基盤モデル、参考）</span></div>

<h2>0. 概観</h2>
{overview()}
<p class="sub">「RQ2 当たり」は、トークンのヘッドのスコアが最大のトークンが専門家のポリゴンに当たった割合（0008、plain）。「未」はまだ計算していないもの。</p>
<ul>
{note27()}
<li>Qwen3.5-9B は、画像トークンのヘッドと RQ2 の当たりで 3 モデルの中でいちばん高い。核分裂像では UNI2-h に近いが、単細胞壊死の RQ2 では UNI2-h との差が大きい。</li>
<li>Patho-R1-7B は回答スコアは上がるが、画像トークンのヘッドと RQ2 は元の Qwen2.5-VL-7B とほぼ同じ。0013 では答えの形式を守れず 0.000。</li>
</ul>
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

<h2>4. RQ2：スコア最大のトークンは所見の場所に当たるか（plain）</h2>
<p>正例のパッチで、画像トークンのヘッドのスコアがいちばん高いトークンが、専門家のポリゴンの上に来た割合。偶然の水準は、組織の上のトークンを無作為に選んだときの当たりの割合。3 モデルとも偶然を大きく上回る。Qwen3.5-9B が高く、単細胞壊死では差が開く。</p>
<h3>核分裂像</h3>{fig4("mitosis")}<h3>単細胞壊死</h3>{fig4("single_cell_necrosis")}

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
