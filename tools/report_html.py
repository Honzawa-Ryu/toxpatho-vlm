"""docs/report.md を、図を埋め込んだ 1 枚の HTML にする。

    ~/workspace/.venv-analysis/bin/python tools/report_html.py

画像は base64 で埋め込むので、できた docs/report.html はこれ 1 つで開けます。
本文は report.md の写しです。中身はここでは変えません。
"""

import base64
import re
from pathlib import Path

import markdown

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "docs" / "report.md"
DST = ROOT / "docs" / "report.html"

CSS = """
:root { color-scheme: light dark; }
body { max-width: 50rem; margin: 2rem auto; padding: 0 1.2rem; line-height: 1.8;
       font-family: "Hiragino Sans", "Noto Sans JP", "Yu Gothic", sans-serif; }
h1 { font-size: 1.6rem; border-bottom: 2px solid currentColor; padding-bottom: .4rem; }
h2 { font-size: 1.25rem; margin-top: 2.4rem; border-bottom: 1px solid #bbb; padding-bottom: .3rem; }
h3 { font-size: 1.05rem; margin-top: 1.8rem; }
img { max-width: 100%; height: auto; display: block; margin: 1.2rem auto; }
table { border-collapse: collapse; margin: 1rem 0; font-size: .9rem; display: block;
        overflow-x: auto; }
th, td { border: 1px solid #bbb; padding: .3rem .6rem; text-align: left; white-space: nowrap; }
th { background: rgba(127,127,127,.15); }
code { background: rgba(127,127,127,.15); padding: .1rem .3rem; border-radius: 3px;
       font-size: .88em; }
em { color: #555; }
@media (prefers-color-scheme: dark) { em { color: #aaa; } body { background: #111; color: #eee; } }
"""


def embed(html: str) -> str:
    """<img src="figures/x.png"> を data URI に置き換える。"""
    def sub(m):
        rel = m.group(1)
        f = SRC.parent / rel
        if not f.exists():
            raise FileNotFoundError(f)
        b64 = base64.b64encode(f.read_bytes()).decode()
        return f'src="data:image/png;base64,{b64}"'
    return re.sub(r'src="([^"]+\.png)"', sub, html)


def main():
    body = markdown.markdown(SRC.read_text(),
                             extensions=["tables", "fenced_code", "sane_lists"])
    title = SRC.read_text().splitlines()[0].lstrip("# ").strip()
    html = (f'<!DOCTYPE html>\n<html lang="ja">\n<head>\n<meta charset="utf-8">\n'
            f'<meta name="viewport" content="width=device-width, initial-scale=1">\n'
            f"<title>{title}</title>\n<style>{CSS}</style>\n</head>\n<body>\n"
            f"{embed(body)}\n</body>\n</html>\n")
    DST.write_text(html)
    print(f"書き出し: {DST.relative_to(ROOT)}（{len(html) / 1e6:.1f} MB）")


if __name__ == "__main__":
    main()
