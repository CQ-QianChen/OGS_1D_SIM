#!/bin/bash
python -m smart_data_hub.export_data \
--config ./communication_sdh/input/config_DE_Crystalline_Germany.yaml \
--path_to_save_rock_yaml output/DE_Crystalline_Germany/rock_data \
--path_to_save_site_yaml output/DE_Crystalline_Germany/site_data \
--path_to_save_site_geometry output/DE_Crystalline_Germany/geometry