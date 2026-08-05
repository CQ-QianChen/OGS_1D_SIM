"""
report.py - Assemble a single self-contained report.html for a trained surrogate.

The reader produces a folder full of PNGs, a GIF, a metrics file and a manifest
that nobody opens. This module collects all of that into ONE portable HTML file
(images base64-embedded, so it works when emailed or moved) with a headline
metric, a metrics table, every plot inline, the animation, and the provenance.

Public API:
    collect_images(folder)            -> [(caption, Path), ...] in display order
    build_html(context, images, out)  -> writes `out`, returns Path

`context` is a dict:
    title          : str
    subtitle       : str
    meta           : [(label, value), ...]
    headline       : [(label, value, good_or_None), ...]   good: True/False/None
    metrics_table  : {"caption": str, "header": [...], "rows": [[...], ...]} | None
    provenance     : dict | None   (the manifest)
"""
from __future__ import annotations

import base64
import re
from datetime import datetime
from html import escape
from pathlib import Path


# Filename-prefix -> (display order, human caption). Lower order shows first.
_PLOT_TITLES = [
    ("scatter",                "Surrogate vs OGS — scatter"),
    ("timeseries_grid",        "Concentration time series — all depths"),
    ("timeseries",             "Stratigraphy + concentration time series"),
    ("sobol_ST",               "Sobol total-order indices (Sₜ)"),
    ("sobol_S1",               "Sobol first-order indices (S₁)"),
    ("sobol",                  "Sobol sensitivity indices"),
    ("distribution",           "Concentration distributions"),
    ("depth_profile_anim",     "Plume evolution (animated)"),
    ("depth_profile",          "Depth profile"),
    ("surrogate_uncertainty",  "Single-sample surrogate uncertainty"),
]


def _caption(name: str) -> str:
    """Human caption for a plot file, with the z/t detail appended if present."""
    stem = Path(name).stem
    title = stem
    for prefix, nice in _PLOT_TITLES:
        if stem.startswith(prefix):
            title = nice
            break
    # Strip the trailing run tokens (..._{N}TP and optional _q..d..) so they don't
    # leak into the time/depth detail extracted below.
    core = re.sub(r"_q[\d]+d[\d-]+$", "", stem)
    core = re.sub(r"_\d+TP$", "", core)
    detail = []
    mz = re.search(r"z(-?\d+(?:\.\d+)?)", core)
    if mz:
        detail.append(f"z = {mz.group(1)} m")
    mt = re.search(r"_t(\d+(?:_\d+)*)", core)
    if mt:
        detail.append(f"t = {mt.group(1).replace('_', ', ')} yr")
    return title + (f"  ({'; '.join(detail)})" if detail else "")


def _plot_order(name: str) -> int:
    stem = Path(name).stem
    for i, (prefix, _) in enumerate(_PLOT_TITLES):
        if stem.startswith(prefix):
            return i
    return len(_PLOT_TITLES)


def collect_images(folder) -> list[tuple[str, Path]]:
    """Find every PNG/GIF in `folder`, ordered for display, with captions."""
    folder = Path(folder)
    files = [p for p in folder.iterdir()
             if p.suffix.lower() in (".png", ".gif") and p.name != "report.html"]
    files.sort(key=lambda p: (_plot_order(p.name), p.name))
    return [(_caption(p.name), p) for p in files]


def _data_uri(path: Path) -> str:
    mime = "image/gif" if path.suffix.lower() == ".gif" else "image/png"
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


_CSS = """
:root { --bg:#f6f8fa; --card:#ffffff; --ink:#1f2328; --muted:#656d76;
        --line:#d0d7de; --accent:#1f6feb; --good:#1a7f37; --warn:#9a6700; }
* { box-sizing:border-box; }
body { margin:0; background:var(--bg); color:var(--ink);
       font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Helvetica,Arial,sans-serif;
       line-height:1.5; }
.wrap { max-width:1040px; margin:0 auto; padding:32px 20px 64px; }
header h1 { margin:0 0 4px; font-size:26px; }
header .sub { color:var(--muted); font-family:ui-monospace,SFMono-Regular,Menlo,monospace;
              font-size:13px; word-break:break-all; }
.cards { display:flex; flex-wrap:wrap; gap:14px; margin:24px 0; }
.card { background:var(--card); border:1px solid var(--line); border-radius:12px;
        padding:16px 20px; min-width:160px; flex:1; box-shadow:0 1px 2px rgba(0,0,0,.04); }
.card .label { color:var(--muted); font-size:12px; text-transform:uppercase;
               letter-spacing:.04em; }
.card .value { font-size:28px; font-weight:700; margin-top:4px; }
.card.good .value { color:var(--good); } .card.warn .value { color:var(--warn); }
.card.good { border-color:#aadfb6; } .card.warn { border-color:#e8d59a; }
section { background:var(--card); border:1px solid var(--line); border-radius:12px;
          padding:20px 24px; margin:22px 0; box-shadow:0 1px 2px rgba(0,0,0,.04); }
section h2 { margin:0 0 14px; font-size:17px; }
table { border-collapse:collapse; width:100%; font-size:13px; }
table.meta td:first-child { color:var(--muted); width:170px; }
table.metrics th, table.metrics td { padding:7px 10px; text-align:right;
        border-bottom:1px solid var(--line); font-variant-numeric:tabular-nums; }
table.metrics th:first-child, table.metrics td:first-child { text-align:left; }
table.metrics thead th { border-bottom:2px solid var(--line); color:var(--muted); }
table.meta td { padding:5px 8px; vertical-align:top; }
figure { margin:0 0 26px; }
figure img { width:100%; height:auto; border:1px solid var(--line); border-radius:10px;
             background:#fff; }
figcaption { color:var(--muted); font-size:13px; margin-top:8px; font-weight:600; }
footer { color:var(--muted); font-size:12px; margin-top:30px; text-align:center; }
dl.prov { display:grid; grid-template-columns:170px 1fr; gap:6px 14px;
          font-size:13px; margin:0; }
dl.prov dt { color:var(--muted); } dl.prov dd { margin:0; word-break:break-all;
          font-family:ui-monospace,SFMono-Regular,Menlo,monospace; }
"""


def _headline_html(headline):
    if not headline:
        return ""
    cards = []
    for item in headline:
        label, value = item[0], item[1]
        good = item[2] if len(item) > 2 else None
        cls = "card" + (" good" if good is True else " warn" if good is False else "")
        cards.append(
            f'<div class="{cls}"><div class="label">{escape(str(label))}</div>'
            f'<div class="value">{escape(str(value))}</div></div>'
        )
    return '<div class="cards">' + "".join(cards) + "</div>"


def _meta_html(meta):
    rows = "".join(
        f"<tr><td>{escape(str(k))}</td><td>{escape(str(v))}</td></tr>" for k, v in meta
    )
    return f'<section><h2>Run</h2><table class="meta">{rows}</table></section>'


def _metrics_html(mt):
    if not mt:
        return ""
    head = "".join(f"<th>{escape(str(h))}</th>" for h in mt["header"])
    body = ""
    for row in mt["rows"]:
        body += "<tr>" + "".join(f"<td>{escape(str(c))}</td>" for c in row) + "</tr>"
    return (f'<section><h2>{escape(mt["caption"])}</h2>'
            f'<table class="metrics"><thead><tr>{head}</tr></thead>'
            f'<tbody>{body}</tbody></table></section>')


def _provenance_html(prov):
    if not prov:
        return ""
    items = ""
    for k, v in prov.items():
        if isinstance(v, (dict, list)):
            v = str(v)
        items += f"<dt>{escape(str(k))}</dt><dd>{escape(str(v))}</dd>"
    return f'<section><h2>Provenance</h2><dl class="prov">{items}</dl></section>'


def _figures_html(images):
    if not images:
        return '<section><h2>Figures</h2><p>No plots found in this folder.</p></section>'
    figs = ""
    for caption, path in images:
        figs += (f'<figure><img alt="{escape(caption)}" src="{_data_uri(Path(path))}">'
                 f'<figcaption>{escape(caption)}</figcaption></figure>')
    return f'<section><h2>Figures</h2>{figs}</section>'


def build_html(context, images, out_path) -> Path:
    """Render the report and write it to out_path (single self-contained file)."""
    out_path = Path(out_path)
    generated = datetime.now().strftime("%Y-%m-%d %H:%M")
    html = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{escape(context.get('title', 'Surrogate report'))}</title>
<style>{_CSS}</style></head>
<body><div class="wrap">
<header>
  <h1>{escape(context.get('title', 'Surrogate report'))}</h1>
  <div class="sub">{escape(context.get('subtitle', ''))}</div>
</header>
{_headline_html(context.get('headline'))}
{_meta_html(context.get('meta', []))}
{_metrics_html(context.get('metrics_table'))}
{_figures_html(images)}
{_provenance_html(context.get('provenance'))}
<footer>Generated {generated} · OGS radionuclide-transport surrogate workflow</footer>
</div></body></html>
"""
    out_path.write_text(html, encoding="utf-8")
    return out_path
