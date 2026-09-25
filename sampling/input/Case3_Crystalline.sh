#!/bin/bash
python -m sampling_func \
--config ./input/sampling_config_Case3_Crystalline.yaml \
--sample_size 500 \
--sampling_method random \
--seed 21 \
--path_to_geometry_data ../output/Case3_Crystalline/geometry \
--path_to_rock_data ../output/Case3_Crystalline/rock_data \
--path_to_sorption_data ../output/Case3_Crystalline/nuclide_sorption_data \
--path_to_diffusivity_data ../output/Case3_Crystalline/nuclide_water_diffusivity_data \
--path_to_save_sampled_data ../output/Case3_Crystalline/sampled_data \
--save_file_type HDF5 \