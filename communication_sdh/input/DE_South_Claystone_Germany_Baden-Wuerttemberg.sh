#!/bin/bash
python -m smart_data_hub.export_data \
--config ./communication_sdh/input/config_DE_South_Claystone_Baden-Wuerttemberg.yaml \
--path_to_save_rock_yaml output/DE_South_Claystone_Baden-Wuerttemberg/rock_data \
--path_to_save_site_yaml output/DE_South_Claystone_Baden-Wuerttemberg/site_data \
--path_to_save_site_geometry output/DE_South_Claystone_Baden-Wuerttemberg/geometry