# Case Data: I-129 Nuclide Transport UQ

## Case overview
| Case                                                          | Host rock   | Region            | Uncertain parameters                                                                                             | Idea: Plot for paper                                                                                                                 |
|---------------------------------------------------------------|-------------|-------------------|------------------------------------------------------------------------------------------------------------------|--------------------------------------------------------------------------------------------------------------------------------------|
| [Case1_Claystone_Lower-Saxony](#case1_claystone_lower-saxony) | Claystone   | Lower Saxony      | `porosity`, `density`, `nuclide_water_diffusivity` for the host rock unit and its overlying and underlying units | Concentration time evolution at the upper and lower host rock interfaces Or the concentration spatial distribution at a certain time |
| [Case2_Claystone_uq_geometry](#case2_claystone_uq_geometry)   | Claystone   | Lower Saxony      | Depths of the upper and lower host rock interfaces                                                               | Nuclide flux time evolution at the upper and lower interfaces                                                                        |
| [Case3_Claystone](#case3_claystone)                           | Claystone   | Lower Saxony      | `porosity`, `density`, `nuclide_water_diffusivity` for the host rock unit and its overlying and underlying units | Nuclide flux time evolution at the upper and lower interfaces                                                                        |
| [Case3_Crystalline](#case3_crystalline)                       | Crystalline | Baden-Württemberg | `porosity`, `density`, `nuclide_water_diffusivity` for the host rock unit and its overlying and underlying units | Nuclide flux time evolution at the upper and lower interfaces                                                                        |
| [Case3_Rocksalt](#case3_rocksalt)                             | Rock salt   | Saxony-Anhalt     | `porosity`, `density`, `nuclide_water_diffusivity` for the host rock unit and its overlying and underlying units | Nuclide flux time evolution at the upper and lower interfaces                                                                        |

- Note: Flux values span 1e-14–1e-20 (mol/L)·(m/s); treat 1e-20 as the minimum
valid value (see [Notes](#notes)).

## Workflow

Every case follows the same two steps; only the case-specific shell script
changes.

### 1. Sampling

Run the case's sampling script in [`sampling/input/`](./sampling/input/):

```bash
./sampling/input/<Case>.sh
```

- Adjust `sample_size` and `sampling_method` in the script as needed.
- Samples are written to an HDF5 file. A [helper function](./sampling/readme.md#read-saved-sampled-data-back-to-python-dictionary-use-load_sampled_data-function-from-sampling_funcpy-eg) reads the HDF5 file
  back into a Python dictionary.
- Full details: [`sampling/readme.md`](./sampling/readme.md).

### 2. Modelling

Run the matching model script in [`model/input/`](./model/input/):

```bash
./model/input/<Case>.sh
```

- Point `sampled_data_file_path` in the model script in [`model/input/`](./model/input/) to the HDF5 file produced in step 1.
- To save only the z component of a field, set
  `get_field_component_index' to '[2]` in the model script in [`model/input/`](./model/input/). Please refer to [more details](./model/readme.md#get_field_component_index-examples)
- Results are written to an HDF5 file. A [helper function](./model/readme.md#read-saved-simulation-data-back-to-python-dictionary-use-load_results_from_hdf5-function-from-yaml2nuctransread_resultsread_ogs_model_results-eg) reads the results
  back into a Python dictionary.
- Full details: [`model/readme.md`](./model/readme.md).

## Case details

### Case1_Claystone_Lower-Saxony

- **Input scripts:** [`sampling`](./sampling/input/Case1_Claystone_Lower-Saxony.sh) and [`model`](./model/input/Case1_Claystone_Lower-Saxony.sh)
- **Host rock:** Claystone in Lower Saxony
- **Uncertain parameters:** `porosity`, `density`, and `nuclide_water_diffusivity` of the host rock unit and its overlying and underlying units.
- **Suggested figure:** I-129 concentration time series at the upper and lower host-rock interfaces
- **Alternative figure:** I-129 concentration spatial distribution at a selected time in whole domain.

### Case2_Claystone_uq_geometry

- **Input scripts:** [`sampling`](./sampling/input/Case2_Claystone_uq_geometry.sh) and [`model`](./model/input/Case2_Claystone_uq_geometry.sh)
- **Host rock:** Claystone in Lower Saxony
- **Uncertain parameters:** `depths` of the upper and lower host-rock interfaces
- **Suggested figure:** I-129 flux time series at the upper and lower host-rock interfaces

### Case3_Claystone

- **Input scripts:** [`sampling`](./sampling/input/Case3_Claystone.sh) and [`model`](./model/input/Case3_Claystone.sh)
- **Host rock:** Claystone in Lower Saxony
- **Uncertain parameters:** `porosity`, `density`, and `nuclide_water_diffusivity` of the host rock unit and its overlying and underlying units.
- **Suggested figure:** I-129 flux time series at the upper and lower host-rock interfaces

### Case3_Crystalline

- **Input scripts:** [`sampling`](./sampling/input/Case3_Crystalline.sh) and [`model`](./model/input/Case3_Crystalline.sh)
- **Host rock:** Crystalline rock in Baden-Württemberg
- **Uncertain parameters:** `porosity`, `density`, and `nuclide_water_diffusivity` of the host rock unit and its overlying and underlying units.
- **Suggested figure:** I-129 flux time series at the upper and lower host-rock interfaces

### Case3_Rocksalt

- **Input scripts:** [`sampling`](./sampling/input/Case3_Rocksalt.sh) and [`model`](./model/input/Case3_Rocksalt.sh)
- **Host rock:** Rock salt in Saxony-Anhalt
- **Uncertain parameters:** `porosity`, `density`, and `nuclide_water_diffusivity` of the host rock unit and its overlying and underlying units.
- **Suggested figure:** I-129 flux time series at the upper and lower host-rock interfaces

## Notes

- For all flux plots, values range from 1e-14 to 1e-20 (mol/L)·(m/s).
  Consider 1e-20 as the minimum valid value during post-processing.

  
