"""
plot_map_comparison.py - Map of Germany with one result panel per site.

Each site gets a marker (state centroid or given lon/lat) and a leader line to
its panel on the right. map_panel is drawn directly into the figure; other plot
types are embedded as their saved image.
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
LAND_FILL = "#eceae6"     # states that hold no site
LAND_EDGE = "#ffffff"     # hairline borders between states
OUTLINE = "#9a958d"       # national outline
LEADER = "#8a857d"        # leader lines
TEXT = "#2b2b2b"
PANEL_FRAME = "#b8b3ab"   # box drawn around each panel

# serif for panel captions and map labels
LABEL_FONT = ["STIXGeneral", "DejaVu Serif", "serif"]

# one tint per site (Okabe-Ito based)
SITE_TINTS = ["#bcd4e6", "#e8cfb4", "#c6ddc9", "#dcc9dd", "#cfd2b8", "#b9d8d6"]
SITE_MARKS = ["#3d6a8f", "#a9691f", "#4a7a52", "#7a4a7d", "#6e7340", "#3f716e"]


# ---- projection ------------------------------------------------------------ #
def _lcc(lon, lat, lon0=10.45, lat0=51.16, sp1=48.67, sp2=54.0):
    """Lambert conformal conic projection. Returns x, y in arbitrary units."""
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
    """Area-weighted centroid over all rings, so small islands barely move it."""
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
# English names accepted in the config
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


# names printed on the map (the geojson stores German names)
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
    """Label under a marker; falls back to the German name."""
    if not english:
        return state
    return ENGLISH_NAME.get(state, state)


def resolve_state(name, states):
    """Config state name -> geojson key. Raises on unknown names."""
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
    """Trim the white margin around a saved panel image."""
    if img.ndim == 3 and img.shape[2] == 4:
        rgb = img[:, :, :3]
    else:
        rgb = img
    ink = (rgb * 255 < tol).any(axis=2) if rgb.ndim == 3 else (rgb * 255 < tol)
    rows, cols = np.where(ink.any(axis=1))[0], np.where(ink.any(axis=0))[0]
    if rows.size == 0 or cols.size == 0:
        return img
    pad = max(int(0.035 * max(img.shape[0], img.shape[1])), 28)
    cropped = img[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]
    ph, pw = cropped.shape[0] + 2 * pad, cropped.shape[1] + 2 * pad
    if cropped.ndim == 3:
        padded = np.ones((ph, pw, cropped.shape[2]), dtype=cropped.dtype)
        if cropped.shape[2] == 4 and cropped.dtype.kind == 'u':
            padded[:, :, 3] = 255
        padded[pad:pad + cropped.shape[0], pad:pad + cropped.shape[1]] = cropped
    else:
        padded = np.ones((ph, pw), dtype=cropped.dtype)
        padded[pad:pad + cropped.shape[0], pad:pad + cropped.shape[1]] = cropped
    return padded


def _auto_fit_subfigures(subfigures, fig, pad_pts=8.0, max_iters=2):
    """Dynamically adjust subfigure margins so all axes, tick labels,
    axis labels, and titles fit strictly inside each subfigure frame with pad_pts padding.
    Unifies margins across all panels for clean vertical alignment.
    """
    from matplotlib.transforms import Bbox

    if not subfigures:
        return

    for _ in range(max_iters):
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()

        needed_lefts = []
        needed_bottoms = []
        needed_rights = []
        needed_tops = []

        sub_metrics = []
        for sub in subfigures:
            axes = [ax for ax in sub.get_axes() if ax.get_visible()]
            if not axes:
                continue

            bboxes = []
            for ax in axes:
                try:
                    bb = ax.get_tightbbox(renderer)
                    if bb is not None and bb.width > 0 and bb.height > 0:
                        bboxes.append(bb.transformed(sub.transSubfigure.inverted()))
                except Exception:
                    pass
            if not bboxes:
                continue

            union = Bbox.union(bboxes)
            extent = sub.get_window_extent(renderer)
            sub_w = extent.width or 1.0
            sub_h = extent.height or 1.0
            pad_x = pad_pts / sub_w
            pad_y = pad_pts / sub_h

            pars = sub.subplotpars
            cur_l = pars.left if pars.left is not None else 0.08
            cur_r = pars.right if pars.right is not None else 0.98
            cur_b = pars.bottom if pars.bottom is not None else 0.18
            cur_t = pars.top if pars.top is not None else 0.88

            shift_l = pad_x - union.x0
            shift_b = pad_y - union.y0
            shift_r = union.x1 - (1.0 - pad_x)
            shift_t = union.y1 - (1.0 - pad_y)

            req_l = max(0.04, min(0.35, cur_l + max(0.0, shift_l)))
            req_b = max(0.04, min(0.35, cur_b + max(0.0, shift_b)))
            req_r = min(0.99, max(req_l + 0.15, cur_r - max(0.0, shift_r)))
            req_t = min(0.99, max(req_b + 0.15, cur_t - max(0.0, shift_t)))

            needed_lefts.append(req_l)
            needed_bottoms.append(req_b)
            needed_rights.append(req_r)
            needed_tops.append(req_t)
            sub_metrics.append((sub, cur_l, cur_b, cur_r, cur_t, req_b, req_t))

        if not needed_lefts:
            break

        common_left = max(needed_lefts)
        common_right = min(needed_rights)
        common_bottom = max(needed_bottoms)
        common_top = min(needed_tops)

        changed = False
        for sub, cur_l, cur_b, cur_r, cur_t, req_b, req_t in sub_metrics:
            target_l = common_left
            target_r = common_right
            target_b = common_bottom
            target_t = common_top

            if (abs(target_l - cur_l) > 0.003 or abs(target_r - cur_r) > 0.003 or
                abs(target_b - cur_b) > 0.003 or abs(target_t - cur_t) > 0.003):
                sub.subplots_adjust(left=target_l, right=target_r, bottom=target_b, top=target_t)
                changed = True

        if not changed:
            break


# ---- the figure ------------------------------------------------------------ #
def plot_map_comparison(sites, output_dir, title=None, caption=None,
                        figsize=(15.5, 9.0), dpi=300, filename=None,
                        label_states=True, english_labels=True,
                        formats=("png",)):
    """Draw the map figure and return the saved paths.

    sites: list of dicts with
        state        German or English state name
        label        panel caption, e.g. "Claystone"
        draw         callable drawing the panel into a SubFigure, or None
        panel        saved panel image, used when draw is None
        lon, lat     optional, override the state centroid
        state_label  optional, overrides the printed state name
    title is ignored (kept so old calls don't break).
    """
    from . import plots as _plots  # house style lives there

    _plots._reset_rcparams()
    states = load_states()
    n = len(sites)

    sites = [dict(s) for s in sites]
    for s in sites:
        if s.get("state") is not None:
            s["state"] = resolve_state(s["state"], states)

    # north to south, so panel order follows the map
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

    # site states get a tint, the rest a neutral fill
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

    # panels before leader lines
    fig_w, fig_h = fig.get_size_inches()
    panel_axes = []
    vector_subfigures = []
    fitted_boxes = []
    for i, (s, box) in enumerate(zip(sites, boxes)):
        accent = SITE_MARKS[i % len(SITE_MARKS)]
        label = f"{letters[i]} : {s['label']}"

        # Draw directly into a subfigure so the panel stays vector.
        # Subfigures are placed by gridspec ratios, hence the 3x3 grid.
        if s.get("draw") is not None:
            bx, by, bw, bh = box
            eps = 1e-6
            gs_slot = fig.add_gridspec(
                3, 3,
                width_ratios=[max(bx, eps), bw, max(1 - bx - bw, eps)],
                height_ratios=[max(1 - by - bh, eps), bh, max(by, eps)])
            sub = fig.add_subfigure(gs_slot[1, 1], facecolor="none",
                                    edgecolor=PANEL_FRAME, linewidth=0.8)
            sub.subplots_adjust(left=0.08, right=0.98, top=0.88,
                                bottom=0.18)
            s["draw"](sub)
            vector_subfigures.append(sub)
            fitted_boxes.append(box)
            fig.text(bx + 0.001, by + bh + 6 / (72 * fig_h), label,
                     ha="left", va="bottom", fontsize=12.5, color=TEXT,
                     fontfamily=LABEL_FONT)
            panel_axes.append(sub)
            continue

        # other plot types: embed the saved image (raster)
        panel = s.get("panel")
        img = None
        if panel:
            panel_p = Path(panel)
            if panel_p.suffix.lower() == ".svg" and panel_p.with_suffix(".png").exists():
                panel_p = panel_p.with_suffix(".png")
            if panel_p.exists():
                img = _crop_white(plt.imread(str(panel_p)))
            # match the box to the image aspect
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

        ax.annotate(
            label,
            xy=(0.0, 1.0), xytext=(1, 6), textcoords="offset points",
            xycoords="axes fraction", ha="left", va="bottom",
            fontsize=12.5, color=TEXT, fontfamily=LABEL_FONT,
        )
        panel_axes.append(ax)

    if vector_subfigures:
        _auto_fit_subfigures(vector_subfigures, fig, pad_pts=8.0)

    # equal-aspect map: transData is only final after a draw
    fig.canvas.draw()

    # markers and leader lines (figure coordinates)
    for i, (s, ax_p, box) in enumerate(zip(sites, panel_axes, fitted_boxes)):
        if s.get("lon") is not None and s.get("lat") is not None:
            lon, lat = float(s["lon"]), float(s["lat"])
        else:
            lon, lat = states[s["state"]]["centroid"]
        mx, my = _lcc(lon, lat)
        mx, my = float(mx), float(my)

        fx, fy = fig.transFigure.inverted().transform(
            ax_map.transData.transform((mx, my)))
        px, py = box[0], box[1] + box[3] / 2.0
        accent = SITE_MARKS[i % len(SITE_MARKS)]

        # start at the marker edge, not its centre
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
        ax_map.plot(mx, my, "o", ms=8.5, color="white", zorder=7,
                    markeredgecolor="white", markeredgewidth=0)
        ax_map.plot(mx, my, "o", ms=6.0, color=accent, zorder=8)
        ax_map.annotate(
            letters[i], xy=(mx, my), xytext=(0, 9),
            textcoords="offset points", ha="center", va="bottom",
            fontsize=11.5, fontweight="bold", color=accent, zorder=9,
            fontfamily=LABEL_FONT,
        )

    if caption:
        fig.text(0.008, 0.008, caption, ha="left", va="bottom",
                 fontsize=9, color="#6f6a63", fontfamily=LABEL_FONT)

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = filename or "map_comparison"

    # Like plots._save_figure but without bbox_inches="tight", which would
    # shift the leader lines off the panels.
    if isinstance(formats, str):
        formats = [formats]
    formats = [str(f).lower().lstrip(".") for f in (formats or ["png"])]

    saved = []
    for fmt in formats:
        path = out_dir / f"{stem}.{fmt}"
        fig.savefig(path, dpi=dpi, facecolor="white")
        saved.append(path)

    plt.close(fig)
    return saved
