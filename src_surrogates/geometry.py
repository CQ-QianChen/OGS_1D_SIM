"""
geometry.py - Read the stratigraphy for a case from its geometry folder.

Plots used to carry a hard-coded list of layer names, depths and colours. That
worked while there was one setup; it breaks now that every case has its own rock
vocabulary (Case1 has Aptian/Valanginian_Wealden, Case3_Crystalline has
Zechstein/basement, ...). Nothing here is hard-coded: the layers, their depths
and their order all come from the case's own geometry/rock_interface.yaml.

The file lists interfaces, not layers:

    Quaternary_top:    value: -0.004
    Quaternary_bottom: value: -50.0
    Albian_bottom:     value: -100.0
    ...

so a layer runs from its own *_top (or the previous layer's *_bottom) down to
its *_bottom. read_layers() turns that into ordered (name, top, bottom) tuples.

When the geometry itself is uncertain (Case2 samples the interfaces), the
nominal `value` is used for drawing; pass the sampled depths in explicitly if a
plot needs to show the spread.
"""

from pathlib import Path

import yaml

INTERFACE_FILE = "rock_interface.yaml"

# A qualitative sequence for stratigraphic columns: earthy at the top grading to
# cool at depth, so a column reads naturally regardless of the rock names. Colours
# are assigned BY ORDER, never by name, which is what makes this case-agnostic.
LAYER_PALETTE = (
    "#C9B896",  # sand
    "#B8A882",  # tan
    "#A89A76",  # khaki
    "#9AA38C",  # sage
    "#8B9A8B",  # green-grey
    "#7E9099",  # blue-grey
    "#6E8391",  # slate
    "#5F7585",  # deep slate
    "#556A7A",  # dark slate
    "#4A5D6B",  # charcoal blue
    "#414F5C",  # charcoal
    "#38434E",  # near-black
)

# The layer that carries the repository. Stable across every case, unlike the
# geological names around it, so plots can highlight it without hard-coding.
HOST_ROCK = "Host_rock"


def _entry_value(entry):
    """Nominal depth of an interface entry (a list of one dict, or a dict)."""
    if isinstance(entry, list):
        if not entry:
            raise ValueError("Empty interface entry.")
        entry = entry[0]
    return float(entry["value"])


def read_interfaces(case_dir):
    """Return {interface_name: depth} from the case's rock_interface.yaml."""
    path = Path(case_dir) / "geometry" / INTERFACE_FILE
    if not path.exists():
        raise FileNotFoundError(
            f"Geometry file not found: {path}\n"
            f"Expected {INTERFACE_FILE} under {Path(case_dir) / 'geometry'}."
        )
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    return {name: _entry_value(entry) for name, entry in raw.items()}


def read_layers(case_dir, interfaces=None):
    """Ordered layers for a case, shallowest first.

    Returns:
        list[dict]: {name, top, bottom, color}, ordered from the surface down.
    """
    interfaces = interfaces or read_interfaces(case_dir)

    # Collect every layer that has a _bottom; its top is the previous bottom
    # (or its own _top when one is given, as for the surface layer).
    bottoms = {n[: -len("_bottom")]: z
               for n, z in interfaces.items() if n.endswith("_bottom")}
    tops = {n[: -len("_top")]: z
            for n, z in interfaces.items() if n.endswith("_top")}

    # Depth increases downward as z becomes more negative, so sorting by
    # descending z gives surface-to-deep order without assuming any naming scheme.
    ordered = sorted(bottoms.items(), key=lambda kv: kv[1], reverse=True)

    layers = []
    previous_bottom = max(tops.values()) if tops else (
        max(bottoms.values()) if bottoms else 0.0
    )
    for i, (name, bottom) in enumerate(ordered):
        top = tops.get(name, previous_bottom)
        layers.append({
            "name": name,
            "top": top,
            "bottom": bottom,
            "color": LAYER_PALETTE[i % len(LAYER_PALETTE)],
        })
        previous_bottom = bottom

    return layers


def layer_colors(case_dir, layers=None):
    """{layer_name: colour} for this case - the replacement for LAYERS_COLORS."""
    layers = layers or read_layers(case_dir)
    return {layer["name"]: layer["color"] for layer in layers}


def resolve_depth(name, case_dir=None, interfaces=None, layers=None):
    """Resolve an interface name such as 'Host_rock_bottom' to a depth.

    Accepts a number (returned unchanged) or an interface name, so plot options
    can be written either way.

    A layer's *_top is usually not stored - the file mostly lists *_bottom
    interfaces, and a layer starts where the one above it ends. So 'Host_rock_top'
    is resolved from the layer table rather than rejected, because asking for the
    top of a layer is the natural way to name its upper boundary.
    """
    try:
        return float(name)
    except (TypeError, ValueError):
        pass

    interfaces = interfaces if interfaces is not None else read_interfaces(case_dir)
    if name in interfaces:
        return interfaces[name]

    if str(name).endswith("_top"):
        layer_name = str(name)[: -len("_top")]
        layers = layers if layers is not None else read_layers(case_dir, interfaces)
        for layer in layers:
            if layer["name"] == layer_name:
                return layer["top"]

    raise KeyError(
        f"Unknown depth '{name}'. Available interfaces: {sorted(interfaces)}\n"
        f"A layer's top can also be named '<Layer>_top' even when only "
        f"'<Layer>_bottom' is stored."
    )


def host_rock_layer(case_dir, layers=None):
    """The host-rock layer, or None if this case doesn't name one."""
    layers = layers or read_layers(case_dir)
    for layer in layers:
        if layer["name"] == HOST_ROCK:
            return layer
    return None


def describe(case_dir):
    """Print the stratigraphy - useful when checking a new case."""
    layers = read_layers(case_dir)
    print(f"Stratigraphy for {case_dir}  ({len(layers)} layers)")
    for layer in layers:
        marker = "  <-- host rock" if layer["name"] == HOST_ROCK else ""
        print(f"  {layer['name']:<28} {layer['top']:>10.2f} .. "
              f"{layer['bottom']:>10.2f} m  {layer['color']}{marker}")
