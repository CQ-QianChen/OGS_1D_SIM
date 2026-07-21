#!/bin/bash
python -m nuctransportdb.export_data \
--config ./communication_ntd/input/config_nuclide.yaml \
--path_to_site_yaml_file output/DE_Crystalline_Germany/site_data/DE_Crystalline.yaml \
--path_to_save_sorption_data output/DE_Crystalline_Germany/sorption_data \
--path_to_save_nuclide_species_data output/DE_Crystalline_Germany/nuclide_data \
--path_to_save_nuclide_emitted_energy_data output/DE_Crystalline_Germany/emitted_energy_data \