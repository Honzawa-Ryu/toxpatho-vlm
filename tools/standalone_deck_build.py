"""単独で読める確認スライドの原稿（deck.html）を PDF にする。

    ~/workspace/.venv-analysis/bin/python tools/standalone_deck_build.py

図を作り直すときは先に tools/standalone_deck_figures.py を回す。
1 ページ = 1280 x 720 px（16:9、deck.html の @page で指定）。

描画に使うブラウザ:
  1. Windows の Chrome（/mnt/c/...）。WSL ではこちらが動く。日本語は Yu Gothic になる。
  2. 無ければ Playwright の Chromium。ただし 2026-12-19 時点の WSL では共有ライブラリが
     足りず起動しない（libnspr4 など）。`sudo apt install libnspr4 libnss3 libasound2t64`
     を入れれば動き、図と同じ IPAexGothic で描画される。
"""

import html
import re
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DIR = ROOT / "docs" / "progress_deck" / "standalone" / "report"
SRC = DIR / "deck.html"
PDF = DIR / "report.pdf"

WIN_CHROME = Path("/mnt/c/Program Files/Google/Chrome/Application/chrome.exe")


def check_images(src: Path) -> int:
    """img の src がすべて実在するか確かめる（PDF に空枠が残るのを防ぐ）。"""
    text = src.read_text(encoding="utf-8")
    srcs = [html.unescape(m) for m in re.findall(r'<img[^>]+src="([^"]+)"', text)]
    missing = [s for s in srcs if not s.startswith(("http:", "https:", "data:"))
               and not (src.parent / s).resolve().exists()]
    if missing:
        raise SystemExit("図が見つからない（先に図を作る）:\n  " + "\n  ".join(missing))
    return len(srcs)


def win_path(p: Path) -> str:
    return subprocess.run(["wslpath", "-w", str(p)], check=True,
                          capture_output=True, text=True).stdout.strip()


def render_windows_chrome() -> None:
    subprocess.run([str(WIN_CHROME), "--headless", "--disable-gpu",
                    "--no-pdf-header-footer",
                    f"--print-to-pdf={win_path(PDF)}", win_path(SRC)],
                   check=True, capture_output=True, text=True)


def render_playwright() -> None:
    from playwright.sync_api import sync_playwright
    with sync_playwright() as p:
        b = p.chromium.launch()
        page = b.new_page(viewport={"width": 1280, "height": 720})
        page.goto(SRC.as_uri())
        page.wait_for_load_state("networkidle")
        page.pdf(path=str(PDF), prefer_css_page_size=True, print_background=True,
                 margin={"top": "0", "bottom": "0", "left": "0", "right": "0"})
        b.close()


def main() -> None:
    assert SRC.exists(), f"{SRC} が無い"
    n_img = check_images(SRC)
    n_slides = SRC.read_text(encoding="utf-8").count('class="slide')

    if WIN_CHROME.exists() and shutil.which("wslpath"):
        render_windows_chrome()
        how = "Windows の Chrome"
    else:
        render_playwright()
        how = "Playwright の Chromium"

    pages = None
    try:   # 入っていれば、出来た PDF のページ数を確かめる
        import pymupdf
        with pymupdf.open(PDF) as doc:
            pages = doc.page_count
    except ImportError:
        pass
    if pages is not None and pages != n_slides:
        raise SystemExit(f"ページ数が合わない: 原稿 {n_slides} 枚に対し PDF {pages} ページ")

    print(f"書き出し: {PDF.relative_to(ROOT)}（{n_slides} 枚、図 {n_img} 点、{how} で描画）")


if __name__ == "__main__":
    main()
