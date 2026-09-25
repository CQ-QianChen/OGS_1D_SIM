"""
plot_map_comparison.py - Map of Germany with one result panel per site.

Draws the 16 Bundeslaender, marks the state each surrogate engine represents at
its polygon centroid, and connects every marker by a leader line to a result
panel stacked down the right-hand side.

Each panel is produced by running the site's engine through the ordinary plot
routines in plots.py, which write their usual standalone PNG. Those PNGs are
then composited into the map figure. Nothing in plots.py has to change, and
every panel stays available on its own as well.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon as MplPolygon

DATA_DIR = Path(__file__).resolve().parent / "data"
GEOJSON = DATA_DIR / "germany_states.geojson"

# ---- look ------------------------------------------------------------------ #
# Deliberately flat: no shadows, no gradients, no rounded corners. The map is a
# locator, so it stays quiet and lets the panels carry the result.
LAND_FILL = "#eceae6"     # states that hold no site
LAND_EDGE = "#ffffff"     # hairline borders between states
OUTLINE = "#9a958d"       # national outline
LEADER = "#8a857d"        # leader lines
TEXT = "#2b2b2b"
PANEL_FRAME = "#b8b3ab"   # box drawn around each panel

# Serif for the panel captions: STIXGeneral is the Times-like face journals
# typeset in, and it keeps the labels from looking like a default plot.
LABEL_FONT = ["STIXGeneral", "DejaVu Serif", "serif"]

# One muted tint per site, colour-blind safe (Okabe-Ito, desaturated).
SITE_TINTS = ["#bcd4e6", "#e8cfb4", "#c6ddc9", "#dcc9dd", "#cfd2b8", "#b9d8d6"]
SITE_MARKS = ["#3d6a8f", "#a9691f", "#4a7a52", "#7a4a7d", "#6e7340", "#3f716e"]


# ---- projection ------------------------------------------------------------ #
def _lcc(lon, lat, lon0=10.45, lat0=51.16, sp1=48.67, sp2=54.0):
    """Lambert conformal conic, the standard choice for a mid-latitude country.

    Plain lon/lat stretches Germany noticeably east-west; this keeps the shape
    and the relative areas honest. Returns x, y in arbitrary planar units -
    only their ratio matters, since the axes are set equal-aspect.
    """
    lon = np.radians(np.asarray(lon, dtype=float))
    lat = np.radians(np.asarray(lat, dtype=float))
    lon0, lat0 = math.radians(lon0), math.radians(lat0)
    sp1, sp2 = math.radians(sp1), math.radians(sp2)

    if abs(sp1 - sp2) < 1e-9:
        n = math.sin(sp1)
    else:
        n = (math.log(math.cos(sp1) / math.cos(sp2))
             / math.log(math.tan(math.pi / 4 + sp2 / 2)
                        / math.tan(math.pi / 4 + sp1 / 2)))
    f = (math.cos(sp1) * math.tan(math.pi / 4 + sp1 / 2) ** n) / n
    rho = f / np.tan(np.pi / 4 + lat / 2) ** n
    rho0 = f / math.tan(math.pi / 4 + lat0 / 2) ** n
    theta = n * (lon - lon0)
    return rho * np.sin(theta), rho0 - rho * np.cos(theta)


# ---- geometry -------------------------------------------------------------- #
def _rings(geometry):
    """Every outer ring of a Polygon/MultiPolygon, as lon/lat arrays."""
    t, c = geometry["type"], geometry["coordinates"]
    polys = [c] if t == "Polygon" else c
    return [np.asarray(p[0], dtype=float) for p in polys if p and len(p[0]) >= 3]


def _ring_centroid(rings):
    """Area-weighted centroid over a state's rings (shoelace).

    Weighting by area keeps the marker inside the mainland when a state also
    owns small offshore islands.
    """
    cx = cy = tot = 0.0
    for r in rings:
        x, y = r[:, 0], r[:, 1]
        cross = x * np.roll(y, -1) - np.roll(x, -1) * y
        a = cross.sum() / 2.0
        if abs(a) < 1e-12:
            continue
        cx += ((x + np.roll(x, -1)) * cross).sum() / (6.0 * a) * abs(a)
        cy += ((y + np.roll(y, -1)) * cross).sum() / (6.0 * a) * abs(a)
        tot += abs(a)
    if tot == 0:
        allpts = np.vstack(rings)
        return float(allpts[:, 0].mean()), float(allpts[:, 1].mean())
    return cx / tot, cy / tot


def load_states():
    """{state name: {'rings': [...], 'centroid': (lon, lat)}} for all 16."""
    if not GEOJSON.exists():
        raise FileNotFoundError(
            f"Missing state geometry: {GEOJSON}\n"
            f"It ships with the repository - restore it from git."
        )
    with open(GEOJSON, "r", encoding="utf-8") as fh:
        fc = json.load(fh)

    states = {}
    for feat in fc["features"]:
        rings = _rings(feat["geometry"])
        if not rings:
            continue
        states[feat["properties"]["name"]] = {
            "rings": rings,
            "centroid": _ring_centroid(rings),
        }
    return states


# ---- state name handling --------------------------------------------------- #
# Accept the English names people naturally write in a config.
ALIASES = {
    "lower saxony": "Niedersachsen",
    "baden-wuerttemberg": "Baden-Württemberg",
    "baden-wurttemberg": "Baden-Württemberg",
    "baden-württemberg": "Baden-Württemberg",
    "saxony-anhalt": "Sachsen-Anhalt",
    "saxony": "Sachsen",
    "bavaria": "Bayern",
    "thuringia": "Thüringen",
    "hesse": "Hessen",
    "north rhine-westphalia": "Nordrhein-Westfalen",
    "rhineland-palatinate": "Rheinland-Pfalz",
    "mecklenburg-western pomerania": "Mecklenburg-Vorpommern",
    "brandenburg": "Brandenburg",
    "schleswig-holstein": "Schleswig-Holstein",
    "saarland": "Saarland",
    "berlin": "Berlin",
    "bremen": "Bremen",
    "hamburg": "Hamburg",
}


# What gets printed on the map. The geometry file stores German names, but the
# figure is for an English-language paper, so labels are drawn in English.
# Six states are spelled the same either way and are listed for completeness.
ENGLISH_NAME = {
    "Baden-Württemberg": "Baden-Württemberg",
    "Bayern": "Bavaria",
    "Berlin": "Berlin",
    "Brandenburg": "Brandenburg",
    "Bremen": "Bremen",
    "Hamburg": "Hamburg",
    "Hessen": "Hesse",
    "Mecklenburg-Vorpommern": "Mecklenburg-Western Pomerania",
    "Niedersachsen": "Lower Saxony",
    "Nordrhein-Westfalen": "North Rhine-Westphalia",
    "Rheinland-Pfalz": "Rhineland-Palatinate",
    "Saarland": "Saarland",
    "Sachsen": "Saxony",
    "Sachsen-Anhalt": "Saxony-Anhalt",
    "Schleswig-Holstein": "Schleswig-Holstein",
    "Thüringen": "Thuringia",
}


def display_name(state, english=True):
    """The label drawn under a marker. Falls back to the German name."""
    if not english:
        return state
    return ENGLISH_NAME.get(state, state)


def resolve_state(name, states):
    """Map a configured state name onto a geometry key, or fail loudly."""
    if name in states:
        return name
    key = str(name).strip().lower()
    if key in ALIASES and ALIASES[key] in states:
        return ALIASES[key]
    for real in states:
        if real.lower() == key:
            return real
    raise ValueError(
        f"Unknown German state: '{name}'.\n"
        f"Use one of: {', '.join(sorted(states))}\n"
        f"(English names such as 'Lower Saxony' are also accepted.)"
    )


# ---- panel placement ------------------------------------------------------- #
def _panel_boxes(n, top=0.95, bottom=0.035, left=0.40, right=0.995, gap=0.055):
    """n stacked panel rectangles in figure coords, top to bottom."""
    h = (top - bottom - gap * (n - 1)) / n
    return [(left, top - (h + gap) * i - h, right - left, h) for i in range(n)]


def _crop_white(img, tol=247):
    """Trim the uniform white margin matplotlib leaves around a saved panel.

    Without this, each composited panel carries its own whitespace and the
    stack reads as loosely spaced. Keeps a small breathing margin.
    """
    if img.ndim == 3 and img.shape[2] == 4:
        rgb = img[:, :, :3]
    else:
        rgb = img
    ink = (rgb * 255 < tol).any(axis=2) if rgb.ndim == 3 else (rgb * 255 < tol)
    rows, cols = np.where(ink.any(axis=1))[0], np.where(ink.any(axis=0))[0]
    if rows.size == 0 or cols.size == 0:
        return img
    pad = 4
    r0 = max(rows[0] - pad, 0)
    r1 = min(rows[-1] + pad + 1, img.shape[0])
    c0 = max(cols[0] - pad, 0)
    c1 = min(cols[-1] + pad + 1, img.shape[1])
    return img[r0:r1, c0:c1]


# ---- the figure ------------------------------------------------------------ #
def plot_map_comparison(sites, output_dir, title=None, caption=None,
                        figsize=(15.5, 9.0), dpi=300, filename=None,
                        label_states=True, english_labels=True):
    """Compose the map figure.

    title is accepted for backward compatibility and ignored: the figure
    carries no heading of its own.

    sites: list of dicts, in the order given, each with
        state      resolved German state name
        label      short site name, e.g. "Claystone"
        panel      path to the already-rendered panel PNG (or None)
        lon, lat   optional, overriding the state centroid
        state_label optional, overrides the printed state name
    Returns the saved paths.
    """
    from . import plots as _plots  # house style lives there

    _plots._reset_rcparams()
    states = load_states()
    n = len(sites)

    # Accept English or German names here too, not only via the driver, so
    # calling this function directly behaves the same as a config run.
    sites = [dict(s) for s in sites]
    for s in sites:
        if s.get("state") is not None:
            s["state"] = resolve_state(s["state"], states)

    # north-to-south, so panel order matches how the map reads
    def _lat_of(s):
        if s.get("lat") is not None:
            return float(s["lat"])
        return states[s["state"]]["centroid"][1]

    sites = sorted(sites, key=_lat_of, reverse=True)
    letters = [chr(ord("a") + i) for i in range(n)]

    fig = plt.figure(figsize=figsize)
    fig.patch.set_facecolor("white")

    ax_map = fig.add_axes([0.0, 0.02, 0.385, 0.96])
    ax_map.set_aspect("equal")
    ax_map.axis("off")

    site_states = {s["state"]: i for i, s in enumerate(sites)}

    # every state, quiet fill; the ones holding a site get a muted tint
    for name, geom in states.items():
        idx = site_states.get(name)
        fill = SITE_TINTS[idx % len(SITE_TINTS)] if idx is not None else LAND_FILL
        for ring in geom["rings"]:
            x, y = _lcc(ring[:, 0], ring[:, 1])
            ax_map.add_patch(MplPolygon(
                np.column_stack([x, y]), closed=True,
                facecolor=fill, edgecolor=LAND_EDGE,
                linewidth=0.6, zorder=2,
            ))

    # national outline: same rings, heavier stroke, drawn under the fills
    for geom in states.values():
        for ring in geom["rings"]:
            x, y = _lcc(ring[:, 0], ring[:, 1])
            ax_map.plot(x, y, color=OUTLINE, lw=0.9, zorder=1,
                        solid_joinstyle="round")

    if label_states:
        for i, s in enumerate(sites):
            clon, clat = states[s["state"]]["centroid"]
            x, y = _lcc(clon, clat)
            shown = s.get("state_label") or display_name(
                s["state"], english=english_labels)
            ax_map.annotate(
                shown, xy=(float(x), float(y)), xytext=(0, -13),
                textcoords="offset points", ha="center", va="top",
                fontsize=9.5, color=TEXT, zorder=6, fontfamily=LABEL_FONT,
            )

    ax_map.autoscale_view()
    ax_map.margins(0.04)

    boxes = _panel_boxes(n)

    # panels first, so their axes exist before the leader lines are drawn
    fig_w, fig_h = fig.get_size_inches()
    panel_axes = []
    fitted_boxes = []
    for i, (s, box) in enumerate(zip(sites, boxes)):
        panel = s.get("panel")
        img = None
        if panel and Path(panel).exists():
            img = _crop_white(plt.imread(str(panel)))
            # fit the box to the image aspect, keeping it left-aligned and
            # vertically centred, so the box edge is the panel edge
            ih, iw = img.shape[0], img.shape[1]
            bx, by, bw, bh = box
            box_ar = (bw * fig_w) / (bh * fig_h)
            img_ar = iw / ih
            if img_ar < box_ar:                 # image narrower than the slot
                new_bw = bw * (img_ar / box_ar)
                box = (bx, by, new_bw, bh)
            else:                               # image flatter than the slot
                new_bh = bh * (box_ar / img_ar)
                box = (bx, by + (bh - new_bh) / 2.0, bw, new_bh)
        fitted_boxes.append(box)

        ax = fig.add_axes(box)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_color(PANEL_FRAME)
            sp.set_linewidth(0.8)

        if img is not None:
            ax.imshow(img, interpolation="antialiased", aspect="auto", zorder=1)
            ax.set_axisbelow(False)
            for sp in ax.spines.values():
                sp.set_zorder(5)
        else:
            ax.text(0.5, 0.5, f"no panel for {s['label']}", ha="center",
                    va="center", fontsize=9, color="#999999",
                    transform=ax.transAxes)
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            for sp in ax.spines.values():
                sp.set_visible(True)
                sp.set_color("#dddddd")
                sp.set_linewidth(0.8)

        accent = SITE_MARKS[i % len(SITE_MARKS)]
        label = f"{letters[i]} : {s['label']}"
        ax.annotate(
            label,
            xy=(0.0, 1.0), xytext=(1, 6), textcoords="offset points",
            xycoords="axes fraction", ha="left", va="bottom",
            fontsize=12.5, color=TEXT, fontfamily=LABEL_FONT,
        )
        panel_axes.append(ax)

    # The map keeps an equal aspect, so its data transform is not final until
    # the figure has been laid out once. Draw first, otherwise every leader
    # line ends up a few points off its marker.
    fig.canvas.draw()

    # markers + leader lines, in figure coordinates so they cross axes freely
    for i, (s, ax_p, box) in enumerate(zip(sites, panel_axes, fitted_boxes)):
        if s.get("lon") is not None and s.get("lat") is not None:
            lon, lat = float(s["lon"]), float(s["lat"])
        else:
            lon, lat = states[s["state"]]["centroid"]
        mx, my = _lcc(lon, lat)
        mx, my = float(mx), float(my)

        fx, fy = fig.transFigure.inverted().transform(
            ax_map.transData.transform((mx, my)))
        # anchor on the panel's left edge, vertically centred
        px, py = box[0], box[1] + box[3] / 2.0
        accent = SITE_MARKS[i % len(SITE_MARKS)]

        # begin just outside the marker so the line touches the dot cleanly
        dx, dy = px - fx, py - fy
        dist = math.hypot(dx, dy)
        if dist > 0:
            r = (5.0 / 72.0) / fig.get_size_inches()[0]   # marker radius, fig coords
            sx, sy = fx + dx / dist * r, fy + dy / dist * r
        else:
            sx, sy = fx, fy

        fig.add_artist(Line2D(
            [sx, px], [sy, py], transform=fig.transFigure,
            color=LEADER, lw=0.6, zorder=3, solid_capstyle="round",
        ))
        # white halo keeps the dot legible over any state tint
        ax_map.plot(mx, my, "o", ms=8.5, color="white", zorder=7,
                    markeredgecolor="white", markeredgewidth=0)
        ax_map.plot(mx, my, "o", ms=6.0, color=accent, zorder=8)
        ax_map.annotate(
            letters[i], xy=(mx, my), xytext=(0, 9),
            textcoords="offset points", ha="center", va="bottom",
            fontsize=11.5, fontweight="bold", color=accent, zorder=9,
            fontfamily=LABEL_FONT,
        )

    # No figure title: in a paper the caption carries it, and a big heading
    # inside the artwork only competes with the panel labels.
    if caption:
        fig.text(0.008, 0.008, caption, ha="left", va="bottom",
                 fontsize=9, color="#6f6a63", fontfamily=LABEL_FONT)

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = filename or "map_comparison"
    saved = []

    # No bbox_inches="tight" here: the panel boxes and leader lines are
    # positioned in figure coordinates, and re-cropping the canvas would
    # slide the leader lines off the panels they point at.
    png = out_dir / f"{stem}.png"
    fig.savefig(png, dpi=dpi, facecolor="white")
    saved.append(png)

    plt.close(fig)
    return saved
