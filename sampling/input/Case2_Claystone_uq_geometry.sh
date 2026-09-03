#!/bin/bash
python -m sampling_func \
--config ./input/sampling_config_Case2_Claystone_uq_geometry.yaml \
--sample_size 1000 \
--sampling_method sobol \
--seed 21 \
--path_to_geometry_data ../output/Case2_Claystone_uq_geometry/geometry \
--path_to_rock_data ../output/Case2_Claystone_uq_geometry/rock_data \
--path_to_sorption_data ../output/Case2_Claystone_uq_geometry/nuclide_sorption_data \
--path_to_diffusivity_data ../output/Case2_Claystone_uq_geometry/nuclide_water_diffusivity_data \
--path_to_save_sampled_data ../output/Case2_Claystone_uq_geometry/sampled_data \
--save_file_type HDF5 \