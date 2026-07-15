from pathlib import Path
import yaml
import os
import pandas as pd

from smart_data_hub.property2dataframe import combine_rock_site_property
from smart_data_hub.data_tagging import filter_tagged_data
from smart_data_hub.add_default import add_default_df
from smart_data_hub.merge_method import merge_property_value, generate_lognorm
from smart_data_hub.dataframe2yaml import export2yaml


def export_site_merged_rock_units_yaml(
    site_name,
    merge_unit_rock_prop,
    tag_dict,
    sampling_functions_by_property,
    path_to_save_rock_yaml,
):
    """
    Export merged rock-unit property data for a site to YAML files.

    Args:
        site_name (str): Name of the site.
        merge_unit_rock_prop (dict[str, list[str]]): Mapping of merged unit to the rock layers that should be combined.
        tag_dict (dict[str, list[str]]): Tag filters applied to the site data.
        sampling_functions_by_property (dict[str, callable]): Mapping of property
            names to desired sampling functions.
        path_to_save_yaml (str): The path to save the output YAML files.
    """

    # get all rock properties for all sites
    df1 = combine_rock_site_property()
    # filter the data for the specific site

    merge_unit_rock_prop
    df2 = df1.loc[df1['site'] == site_name]
    for merge_unit, rock_layers in merge_unit_rock_prop.items():
        # merge rock layers
        df3 = df2[df2["rock_layer"].isin(rock_layers)]
        # filter the data based on tags
        df4 = filter_tagged_data(df3, tag_dict)
        # add default data based on the litholgies for the merged rock unit
        lithologies = list(set(lith for liths_ls in df3['layer_simplified_lithology'] for lith in liths_ls))
        df5 = add_default_df(df4, lithologies)
        # merge the rock property data for the merged unit
        df6 = merge_property_value(df5, source_type="merged", sampling_functions_by_property = sampling_functions_by_property)
        if not os.path.exists(path_to_save_rock_yaml):
            os.makedirs(path_to_save_rock_yaml)
        export2yaml(df6, f"{path_to_save_rock_yaml}/{merge_unit}.yaml")


def export_site_merged_yaml(site_name, merge_unit_rock_prop, path_to_save_site_yaml):
    """
    Build and export a merged YAML file describing a geological site's layers.

    Args:
        site_name (str): Name of the site.
        merge_unit_rock_prop (dict[str, list[str]]): Mapping of merged unit to the rock layers that should be combined.
        path_to_save_site_yaml (str): Directory path where the resulting YAML file will be saved.
    """
    # get all rock properties for all sites
    df1 = combine_rock_site_property()

    sub = df1[df1['name'] == site_name]
    if sub.empty:
        sub = df1[df1['site'] == site_name]

    site_name = sub['name'].iloc[0] if not sub.empty else site_name
    site_description = sub['site_description'].iloc[0] if not sub.empty else ""

    yaml_dict = {"name": site_name, "description": site_description}

    for sub_key, layer_list in merge_unit_rock_prop.items():
        sources, lithologies = [], []
        for layer in layer_list:
            rows = sub[sub['rock_layer'] == layer]
            if rows.empty:
                continue
            src = rows['layer_source'].iloc[0]
            if pd.notna(src) and src not in sources:
                sources.append(src)
            for l in rows['layer_simplified_lithology'].iloc[0]:
                if l not in lithologies:
                    lithologies.append(l)

        yaml_dict[sub_key] = {
            "source": sources[0] if len(sources) == 1 else sources,
            "simplified_lithology": lithologies
        }
    if not os.path.exists(path_to_save_site_yaml):
            os.makedirs(path_to_save_site_yaml)

    with open(f'{path_to_save_site_yaml}/{site_name}.yaml', 'w') as f:
        yaml.dump(yaml_dict, f, sort_keys=False, default_flow_style=None)


def export_site_depth_yaml(merge_unit_depth, path_to_save_site_geometry):
    """
    Export a YAML file describing the depths of a geological site's layers.

    Args:
        merge_unit_depth (dict[str, float]): Mapping of merged unit to the depth.
        path_to_save_site_geometry (str): Directory path where the resulting YAML file will be saved.
    """

    if not os.path.exists(path_to_save_site_geometry):
        os.makedirs(path_to_save_site_geometry)
    with open(os.path.join(path_to_save_site_geometry, "units.yaml"), "w") as f:
        yaml.safe_dump(merge_unit_depth, f, sort_keys=False)


SDH_INPUT_DIR = os.path.join(Path(__file__).resolve().parent,"input")
SDH_OUTPUT_DIR = os.path.join(Path(__file__).resolve().parent, "output")

config_path = os.path.join(SDH_INPUT_DIR, "config_for_export_site.yaml")
with open(config_path, "r", encoding="utf-8") as f:
     yaml_config = yaml.safe_load(f)

site_scenario_name = yaml_config['site_scenario_name']
site_name = yaml_config['site_name']
tag_dict = yaml_config['tag_dict']
sampling_functions_by_property = {prop: eval(func) for prop, func in yaml_config['sampling_functions_by_property'].items()}

default_path_to_save_rock_yaml = os.path.join(SDH_OUTPUT_DIR,'rock_data', site_scenario_name)
default_path_to_save_site_yaml = os.path.join(SDH_OUTPUT_DIR, 'site_data', site_scenario_name)
default_path_to_save_site_geometry = os.path.join(SDH_OUTPUT_DIR, 'geometry', site_scenario_name)

path_default_merge_unit_depth = os.path.join(SDH_INPUT_DIR, 'default_merge_unit_depth.yaml')
path_default_merge_unit_rock_prop = os.path.join(SDH_INPUT_DIR, 'default_merge_unit_rock_prop.yaml')


with open(path_default_merge_unit_depth, 'r') as f:
    default_merge_unit_depth = yaml.safe_load(f)

with open(path_default_merge_unit_rock_prop , 'r') as f:
    default_merge_unit_rock_prop = yaml.safe_load(f)

merge_unit_rock_prop = yaml_config.get('merge_unit_rock_prop', default_merge_unit_rock_prop[site_name])
merge_unit_depth = yaml_config.get('merge_unit_depth', default_merge_unit_depth[site_name])

path_to_save_rock_yaml = yaml_config.get('path_to_save_rock_yaml', default_path_to_save_rock_yaml)
path_to_save_site_yaml = yaml_config.get('path_to_save_site_yaml', default_path_to_save_site_yaml)
path_to_save_site_geometry = yaml_config.get('path_to_save_site_geometry', default_path_to_save_site_geometry)


export_site_merged_rock_units_yaml(site_name,
    merge_unit_rock_prop,
    tag_dict,
    sampling_functions_by_property,
    path_to_save_rock_yaml)
export_site_merged_yaml(site_name, merge_unit_rock_prop, path_to_save_site_yaml)
export_site_depth_yaml(merge_unit_depth, path_to_save_site_geometry)