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
    ("uncertainty_calibration", "Uncertainty calibration - are the error bars trustworthy?"),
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
/* ---------------------------------------------------------------------------
   Visual language: a laboratory record, not a dashboard.

   Deliberately avoids the card/tile/shadow idiom - no rounded boxes, no big
   coloured number tiles, no drop shadows. Structure is carried by hairline
   rules, numbered sections and whitespace, the way a printed technical report
   is. Type does the work: a serif for prose and headings because this is a
   document meant to be read, monospace for every number and identifier so
   figures line up and can be checked at a glance.

   The single accent is an iron-oxide red - a mineral tone, chosen to sit with
   the subject (rock, oxidation, radionuclide transport) rather than the usual
   interface blue. It is used sparingly: section numbers, rules, and nothing
   else.
   --------------------------------------------------------------------------- */
:root {
  --paper:#FBFAF8;      /* warm paper white */
  --ink:#171512;        /* near-black, slightly warm */
  --ink-2:#3D3833;      /* secondary prose */
  --muted:#6E675E;      /* labels, captions */
  --rule:#DDD8D0;       /* hairlines */
  --rule-2:#B9B2A8;     /* stronger rules */
  --accent:#8C4A2F;     /* iron oxide */
  --good:#3F6B4A;       /* muted moss */
  --warn:#8A6A25;       /* ochre */
  --serif: "Iowan Old Style","Palatino Linotype",Palatino,"Book Antiqua",Georgia,serif;
  --mono: ui-monospace,SFMono-Regular,"SF Mono",Menlo,Consolas,monospace;
}
* { box-sizing:border-box; }
body { margin:0; background:var(--paper); color:var(--ink);
       font-family:var(--serif); font-size:16px; line-height:1.62;
       -webkit-font-smoothing:antialiased; }
.wrap { max-width:860px; margin:0 auto; padding:60px 28px 90px; }

/* masthead ---------------------------------------------------------------- */
header { border-bottom:2px solid var(--ink); padding-bottom:18px; margin-bottom:6px; }
header h1 { margin:0 0 8px; font-size:30px; font-weight:600; letter-spacing:-.01em;
            line-height:1.15; }
header .sub { color:var(--muted); font-family:var(--mono); font-size:12px;
              word-break:break-all; letter-spacing:.01em; }

/* sections: numbered, ruled, flat ---------------------------------------- */
section { border:0; background:none; padding:0; margin:44px 0 0;
          counter-increment:sec; }
section h2 { margin:0 0 4px; font-size:19px; font-weight:600; letter-spacing:-.005em;
             padding-bottom:8px; border-bottom:1px solid var(--rule-2);
             display:flex; align-items:baseline; gap:12px; }
section h2::before { content:"§" counter(sec); font-family:var(--mono);
                     font-size:12px; font-weight:400; color:var(--accent);
                     letter-spacing:.06em; }
p.blurb { color:var(--ink-2); font-size:15px; margin:12px 0 22px; max-width:68ch; }
p.empty { color:var(--muted); font-size:14.5px; font-style:italic;
          margin:0; padding:14px 0 0; border-top:1px dotted var(--rule-2); }

/* headline figures: a ruled row, not tiles -------------------------------- */
.cards { display:flex; flex-wrap:wrap; gap:0; margin:26px 0 4px;
         border-top:1px solid var(--rule-2); border-bottom:1px solid var(--rule-2); }
.card { background:none; border:0; border-right:1px solid var(--rule);
        border-radius:0; box-shadow:none; padding:14px 22px 13px; min-width:130px;
        flex:1; }
.card:last-child { border-right:0; }
.card .label { color:var(--muted); font-size:10.5px; text-transform:uppercase;
               letter-spacing:.11em; font-family:var(--mono); }
.card .value { font-size:23px; font-weight:600; margin-top:5px;
               font-family:var(--mono); font-variant-numeric:tabular-nums;
               letter-spacing:-.02em; }
.card.good .value { color:var(--good); } .card.warn .value { color:var(--warn); }

/* tables: ruled data, no zebra, tabular figures --------------------------- */
table { border-collapse:collapse; width:100%; font-size:13px;
        font-family:var(--mono); }
table.meta td { padding:6px 10px 6px 0; vertical-align:top;
                border-bottom:1px solid var(--rule); }
table.meta td:first-child { color:var(--muted); width:190px;
                            text-transform:uppercase; font-size:10.5px;
                            letter-spacing:.09em; padding-top:8px; }
table.metrics { margin-top:6px; }
table.metrics th, table.metrics td { padding:7px 12px; text-align:right;
        border-bottom:1px solid var(--rule); font-variant-numeric:tabular-nums; }
table.metrics th:first-child, table.metrics td:first-child { text-align:left;
        padding-left:0; }
table.metrics thead th { border-bottom:1px solid var(--ink); color:var(--muted);
        font-weight:400; font-size:10.5px; text-transform:uppercase;
        letter-spacing:.09em; }

/* figures: plate numbering, generous margins ------------------------------ */
.wrap { counter-reset:sec fig; }
figure { margin:30px 0 0; counter-increment:fig; }
figure img { width:100%; height:auto; border:1px solid var(--rule);
             border-radius:0; background:#fff; }
figcaption { color:var(--ink-2); font-size:13px; margin-top:9px; font-weight:400;
             font-family:var(--serif); padding-left:0; }
figcaption::before { content:"Fig. " counter(fig) " \2014 "; font-family:var(--mono);
             font-size:11px; color:var(--accent); letter-spacing:.04em; }

/* provenance -------------------------------------------------------------- */
dl.prov { display:grid; grid-template-columns:180px 1fr; gap:0;
          font-size:12.5px; margin:6px 0 0; font-family:var(--mono); }
dl.prov dt { color:var(--muted); text-transform:uppercase; font-size:10.5px;
             letter-spacing:.09em; padding:7px 0; border-bottom:1px solid var(--rule); }
dl.prov dd { margin:0; word-break:break-all; padding:7px 0;
             border-bottom:1px solid var(--rule); }

footer { color:var(--muted); font-size:11.5px; margin-top:56px; padding-top:14px;
         border-top:1px solid var(--rule-2); text-align:left;
         font-family:var(--mono); letter-spacing:.02em; }

/* Print / "Save as PDF": the browser dialog is the most reliable way to get a
   PDF from a self-contained page. The screen design is already flat and
   paper-like, so printing mostly means fixing page breaks. */
@media print {
  @page { margin:18mm 16mm; }
  body { background:#fff; font-size:10.5pt; }
  .wrap { max-width:none; padding:0; }
  header { border-bottom:1.5pt solid #000; }
  section { break-inside:auto; page-break-inside:auto; margin-top:22pt; }
  section h2 { break-after:avoid; page-break-after:avoid; }
  figure { break-inside:avoid; page-break-inside:avoid; margin-top:16pt; }
  figure img { border:0.5pt solid #999; }
  table.meta, table.metrics, .cards { break-inside:avoid; page-break-inside:avoid; }
  footer { border-top:0.5pt solid #999; }
}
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


# Which analysis each figure belongs to. Requested in review: the report should
# separate "how good is the surrogate" from "what does it tell us", because a
# reader judges those two things differently - the first is a quality gate, the
# second is the actual result.
_SECTIONS = [
    ("validation", "Surrogate validation",
     "How closely the surrogate reproduces the OGS model. These need a "
     "validation set: a second model run the surrogate never trained on.",
     ("scatter", "distribution", "uncertainty_calibration")),
    ("uq", "Forward uncertainty quantification",
     "What the surrogate predicts once its inputs are sampled - the spread of "
     "outcomes and which parameters drive them.",
     ("timeseries_grid", "timeseries", "sobol_ST", "sobol_S1", "sobol",
      "depth_profile_anim", "depth_profile", "surrogate_uncertainty")),
]


def _section_of(name: str) -> str:
    """Which report section a figure belongs to, from its filename prefix."""
    stem = Path(name).stem
    for key, _title, _blurb, prefixes in _SECTIONS:
        if any(stem.startswith(p) for p in prefixes):
            return key
    return "uq"          # unknown plots land with the results, not the checks


def _figures_html(images):
    if not images:
        return ('<section><h2>Figures</h2>'
                '<p>No plots found in this folder.</p></section>')

    grouped = {key: [] for key, *_ in _SECTIONS}
    for caption, path in images:
        grouped[_section_of(Path(path).name)].append((caption, path))

    html = ""
    for key, title, blurb, _prefixes in _SECTIONS:
        entries = grouped.get(key) or []
        html += f'<section><h2>{escape(title)}</h2>'
        html += f'<p class="blurb">{escape(blurb)}</p>'
        if entries:
            # .figs carries the figure counter, so plates are numbered
            # continuously (Fig. 1, Fig. 2, ...) across the whole report.
            html += '<div class="figs">'
            for caption, path in entries:
                html += (f'<figure><img alt="{escape(caption)}" '
                         f'src="{_data_uri(Path(path))}">'
                         f'<figcaption>{escape(caption)}</figcaption></figure>')
            html += '</div>'
        else:
            # Say why a section is empty. Silence reads as "nothing to report",
            # which is misleading when the real reason is missing input data.
            reason = ("No validation figures: this experiment has no validation "
                      "set, so the surrogate has not been checked against OGS."
                      if key == "validation" else
                      "No figures in this section.")
            html += f'<p class="empty">{escape(reason)}</p>'
        html += '</section>'
    return html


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
