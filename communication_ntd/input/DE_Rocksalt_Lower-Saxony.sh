#!/bin/bash
python -m nuctransportdb.export_data \
--config ./communication_ntd/input/config_nuclide_chain.yaml \
--path_to_site_yaml_file output/DE_Rocksalt_Lower-Saxony/site_data/DE_Rocksalt.yaml \
--path_to_save_sorption_data output/DE_Rocksalt_Lower-Saxony/sorption_data \
--path_to_save_nuclide_species_data output/DE_Rocksalt_Lower-Saxony/nuclide_data \
--path_to_save_nuclide_emitted_energy_data output/DE_Rocksalt_Lower-Saxony/emitted_energy_data \