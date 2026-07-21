#!/bin/bash
python -m nuctransportdb.export_data \
--config ./communication_ntd/input/config_nuclide.yaml \
--path_to_site_yaml_file output/DE_South_Claystone_Baden-Wuerttemberg/site_data/DE_South_Claystone.yaml \
--path_to_save_sorption_data output/DE_South_Claystone_Baden-Wuerttemberg/sorption_data \
--path_to_save_nuclide_species_data output/DE_South_Claystone_Baden-Wuerttemberg/nuclide_data \
--path_to_save_nuclide_emitted_energy_data output/DE_South_Claystone_Baden-Wuerttemberg/emitted_energy_data \