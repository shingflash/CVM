# -*- coding: utf-8 -*-
"""Build preprint PDFs from the Markdown versions using markdown-it + headless Edge.

Requires:
  - markdown-it-py (available as `markdown_it` in the original Python env)
  - Microsoft Edge installed (Windows)
Outputs (unless --html-only):
  - submission/CVM_preprint_v1_en.pdf
  - submission/CVM_preprint_v1_zh.pdf
  - submission/_build/*.html

Run from repository root:
    python paper/make_pdfs.py
"""
from pathlib import Path
import argparse
import subprocess
import sys

from markdown_it import MarkdownIt

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper"
BUILD = ROOT / "submission" / "_build"
EDGE_CANDIDATES = [
    Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
    Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
]

CSS = r"""
@page { size: A4; margin: 18mm 17mm 20mm 17mm; }
html { color: #111; }
body {
  font-family: "Times New Roman", "SimSun", "Songti SC", serif;
  font-size: 10.8pt;
  line-height: 1.50;
  max-width: 900px;
  margin: 0 auto;
  padding: 0;
  word-wrap: break-word;
}
h1 { font-size: 19pt; line-height: 1.25; text-align: center; margin: 0 0 10pt; }
h2 {
  font-size: 14.5pt; margin: 22pt 0 8pt; padding-bottom: 3pt;
  border-bottom: 1px solid #b8b8b8; page-break-after: avoid;
}
h3 { font-size: 12pt; margin: 15pt 0 6pt; page-break-after: avoid; }
p { margin: 0 0 7pt; text-align: justify; }
ul, ol { margin: 0 0 8pt 1.25em; padding-left: 1em; }
li { margin-bottom: 2pt; }
blockquote {
  margin: 8pt 0; padding: 7pt 11pt; border-left: 3px solid #8a8a8a;
  background: #f7f7f7; color: #222;
}
blockquote p { margin: 0 0 3pt; }
table {
  border-collapse: collapse; width: 100%; margin: 8pt 0 12pt;
  font-size: 8.8pt; line-height: 1.30; page-break-inside: auto;
}
thead { display: table-header-group; }
tr { page-break-inside: avoid; }
th, td { border: 1px solid #8d8d8d; padding: 3.5pt 5pt; vertical-align: top; }
th { background: #ececec; font-weight: bold; }
td { text-align: left; }
img { max-width: 100%; height: auto; display: block; margin: 10pt auto 4pt; page-break-inside: avoid; }
p > em:only-child { display: block; text-align: center; font-size: 9pt; margin: 0 0 10pt; color: #333; }
a { color: #1f4e9c; text-decoration: none; }
code, pre { font-family: Consolas, "Courier New", monospace; font-size: 8.8pt; }
pre { white-space: pre-wrap; border: 1px solid #d0d0d0; padding: 7pt; background: #fafafa; }
hr { border: 0; border-top: 1px solid #bbb; margin: 16pt 0; }
/* Avoid huge blank areas around figure captions and section breaks. */
h2 + p { margin-top: 0; }
"""

HTML_TEMPLATE = """<!doctype html>
<html lang="{lang}">
<head>
<meta charset="utf-8">
<title>{title}</title>
<base href="{base}">
<style>{css}</style>
</head>
<body>
{body}
</body>
</html>
"""


def make_html(md_path: Path, out_html: Path, lang: str, title: str) -> None:
    md = MarkdownIt("commonmark").enable(["table", "strikethrough"])
    text = md_path.read_text(encoding="utf-8")
    body = md.render(text)
    html = HTML_TEMPLATE.format(
        lang=lang, title=title, base=PAPER.as_uri() + "/", css=CSS, body=body
    )
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(html, encoding="utf-8")


def find_edge() -> Path:
    for p in EDGE_CANDIDATES:
        if p.exists():
            return p
    raise FileNotFoundError("Microsoft Edge not found")


def make_pdf(html_path: Path, pdf_path: Path) -> None:
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    edge = find_edge()
    user_data = BUILD / "edge_profile"
    user_data.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(edge),
        "--headless=new",
        "--disable-gpu",
        "--disable-extensions",
        "--no-first-run",
        "--no-default-browser-check",
        f"--user-data-dir={user_data}",
        "--no-pdf-header-footer",
        f"--print-to-pdf={pdf_path}",
        html_path.as_uri(),
    ]
    print("running:", " ".join(cmd))
    proc = subprocess.run(
        cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=180
    )
    if proc.returncode != 0:
        print("edge stderr:", proc.stderr[-2000:])
        raise RuntimeError(f"Edge print failed with exit {proc.returncode}")
    if not pdf_path.exists() or pdf_path.stat().st_size < 1024:
        raise RuntimeError(f"PDF not created: {pdf_path}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--html-only", action="store_true")
    args = ap.parse_args()
    targets = [
        ("en", PAPER / "CVM_preprint_v1_en.md", "CVM Preprint v1 (English)"),
        ("zh", PAPER / "CVM_preprint_v1_zh.md", "CVM Preprint v1 (Chinese)"),
    ]
    BUILD.mkdir(parents=True, exist_ok=True)
    for lang, md_path, title in targets:
        out_html = BUILD / f"CVM_preprint_v1_{lang}.html"
        make_html(md_path, out_html, lang, title)
        print("wrote", out_html)
        if not args.html_only:
            out_pdf = ROOT / "submission" / f"CVM_preprint_v1_{lang}.pdf"
            make_pdf(out_html, out_pdf)
            print("wrote", out_pdf, f"({out_pdf.stat().st_size/1024:.0f} KB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
