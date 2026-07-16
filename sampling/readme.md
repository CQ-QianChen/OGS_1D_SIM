# sampling

Draws (or applies fixed) sample values for material properties and geometry,
without running any OGS simulations - use this to inspect/reuse a set of
draws before spending time on actual runs. For running an ensemble through
OGS, see `../model/readme.md` (`../model/run_ensemble.py`).

## Usage

```
cd sampling
python sample.py
```

Runs from any directory, but is meant to be run from `sampling/` itself.
Reads `input/sampling_config.yaml` and writes the sampled values to
whatever `samples_output_path` says (relative to `input/`).

The database this draws from is set in `../model/input/config/config.yaml`,
not in `sampling_config.yaml` itself - and since that file's own paths are
relative to `model/` (see `../model/readme.md`), `sample.py` switches into
`model/` for the duration of loading/sampling so they still resolve
correctly no matter where `sample.py` itself was run from. To sample from
a different database, point `sample.py`'s `CONFIG_PATH` at a different
config file.

## input/sampling_config.yaml

- `samples_output_path`: where to write the sampled output, relative to
  this file's own directory.
- `sample_size`: number of samples to draw.
- `sample_type`: `random` is the only method this script currently
  implements - `units` are drawn uniformly at random within the given
  `[low, high]` range, and every other property is drawn from whatever
  distribution is defined for it in the database (or uses fixed values you
  supply directly). Anything other than `random` is currently a no-op -
- `seed`: fixes the draws so the same seed always reproduces the same
  output. Different properties/rocks still get independent draws from each
  other, even when using the same seed.
- `units`: `{layer_name: [low, high]}` - the range each layer's bottom
  depth is drawn from.
- `medium_properties`: `{rock: [prop_name_or_{prop: [values]}, ...]}` - a
  bare property name draws it from the database's distribution; a
  `{prop: [values]}` entry uses exactly those fixed values instead (must
  list `sample_size` of them).
- `nuclide_properties`: `{rock: {nuclide: [same shape as medium_properties'
  list]}}`.

## output/

Whatever `sampling_config.yaml`'s `samples_output_path` names (e.g.
`samples.yaml`, `samples_random_10.YAML`). Two sections:

- `material_properties`: `{rock: {property_name: [values]}}` - a
  nuclide-specific property is named `"{nuclide}_{property}"`.
- `geometry`: `{layer_name: [values]}`.

## Feeding samples back in

A file under `output/` can be reused as fixed input to a later simulation run, instead of drawing fresh values.
