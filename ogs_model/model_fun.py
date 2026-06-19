"""
Functions needed to run the OGS model

Changes to Qian's version: 
- Added parallelization option, so there are 2 functions to run the model 
    - run_model(): initializes the loop and can call for parallelization 
    - _run_single_sample_worker(): actually runs a single sample in an isolated directory (where all the files of that sample are stored)
- I did no major changes to other functions, other than removing the sampling part for the run_model() 
function (which used to be called combine_runs in the .ipynb file)
- All other functions are exactly the same except for the update_material_properties_in_config function that 
references the yaml files relative to this script location

ToDo: Do we add these functions to the ogs src files? 
"""
import os
import copy
import yaml
import os
from joblib import Parallel, delayed  # Added for parallel execution of OGS models
from tqdm import tqdm  # ADDED: progress bar
from pathlib import Path

import sys, os
sys.path.append(os.path.abspath(".."))
# pyrefly: ignore [missing-import]
from src.create_mesh import generate_1d_meshes
# pyrefly: ignore [missing-import]
from src.ogs_solver import generate_ogsprj, read_vtu_concentration

def _run_single_sample_worker(n_sample, sampled_parameters, quantity_of_interests, final_config, uncertain_parameters, contributing_material_parameters, contains_material_properties, 
                              model_base_dir=None, output_base_dir=None, cleanup=False, verbose=False):
    """
    Worker function to run a single OGS simulation in an isolated directory.
    Added to allow safe process-based parallelization without file conflicts or race conditions.
    """
    import copy
    import os
    import pathlib
    from src.create_mesh import generate_1d_meshes
    from src.ogs_solver import generate_ogsprj, read_vtu_concentration

    # 1. Setup unique isolated folders for the sample to prevent overwrite conflicts
    project_root = pathlib.Path(__file__).resolve().parent.parent
    model_base = pathlib.Path(model_base_dir) if model_base_dir is not None else project_root / "model" / "material_geometry_sampling_batch_runs"
    output_base = pathlib.Path(output_base_dir) if output_base_dir is not None else project_root / "results" / "material_geometry_sampling_batch_runs"
    
    model_path = str(model_base / f"sample_{n_sample}")
    output_dir = str(output_base / f"sample_{n_sample}")
    
    os.makedirs(model_path, exist_ok=True)
    os.makedirs(output_dir, exist_ok=True)
 
    # Copy the python Dirichlet boundary script to the isolated run directory
    if "python_script" in final_config:
        import shutil
        script_name = final_config["python_script"]["filename"]
        src_script = str(model_base / script_name)
        if not os.path.exists(src_script):
            # Fallback to default path if not found in custom model_base
            src_script = str(project_root / "model" / "material_geometry_sampling_batch_runs" / script_name)
        dst_script = os.path.join(model_path, script_name)
        if os.path.exists(src_script):
            shutil.copy2(src_script, dst_script)

    config_for_update = copy.deepcopy(final_config)
    
    # 2. Update geometry units if present
    if sampled_parameters.get("units"):
        config_for_update = update_units_in_config(sampled_parameters, n_sample, config=config_for_update)
        
    # 3. Generate mesh inside the isolated sample directory
    generate_1d_meshes(units=config_for_update['units'], source=config_for_update['source'], output_msh_path=model_path)
        
    # 4. Update medium/nuclide/phase material properties if present
    if contains_material_properties:
        config_for_update = update_material_properties_in_config(contributing_material_parameters, sampled_parameters, n_sample, config=config_for_update)
    
    # 5. Assign output folders and unique project name
    project_name = f"material_geometry_sampling_batch_runs_sample_{n_sample}"
    config_for_update["output_dir"] = output_dir 
    config_for_update["project_file_dir"] = model_path
    config_for_update["project_name"] = project_name
    
    # 6. Generate prj and run OGS model
    process_model = generate_ogsprj(**config_for_update)
    process_model.run_model(write_logs=verbose)

    # 7. Extract point results from VTU/PVD output files
    field_results = read_vtu_concentration(
        vtu_file_path=output_dir,
        pvd_name=f"{project_name}.pvd",
        field_names=quantity_of_interests,
        get_field_component_index = [2],
        sort_data= True, # sort the data by depth in z direction
        sort_by_index=2
    )
    
    # 8. Cleanup if requested to save disk space
    if cleanup:
        import shutil
        if os.path.exists(model_path):
            shutil.rmtree(model_path)
        if os.path.exists(output_dir):
            shutil.rmtree(output_dir)
            
    return n_sample, field_results

def update_material_properties_in_config(contributing_material_parameters, sampled_uncertain_parameters, n_sample, config):
    """Function to update the material properties in the configuration

    Args:
        contributing_material_parameters (dict): a dictionary containing the contributing material parameters.
        sampled_uncertain_parameters (dict): a dictionary containing the sampled uncertain parameters.
        n_sample (int): the index of the sample to use.
        config (dict): the final configuration dictionary to update.

    Returns:
        dict: the updated final configuration dictionary.
   
    """

    if contributing_material_parameters.get("medium_properties"):
        updated_medium_properties = {}
        for unit, props_list in contributing_material_parameters["medium_properties"].items():
            updated_medium_properties[unit] = {}

            rock_data_dir = Path(__file__).resolve().parent.parent / "data" / "rock_data"
            rock_props = yaml.safe_load(open(rock_data_dir / f"{unit}.yaml", encoding="utf-8"))
            longitudinal_dispersivity = sampled_uncertain_parameters["medium_properties"][unit]['longitudinal_dispersivity'][n_sample] if sampled_uncertain_parameters.get("medium_properties", {}).get(unit, {}).get('longitudinal_dispersivity') is not None else 0.0
            transversal_dispersivity = sampled_uncertain_parameters["medium_properties"][unit]['transversal_dispersivity'][n_sample] if sampled_uncertain_parameters.get("medium_properties", {}).get(unit, {}).get('transversal_dispersivity') is not None else 0.0
            permeability = sampled_uncertain_parameters["medium_properties"][unit]['intrinsic_permeability'][n_sample] if sampled_uncertain_parameters.get("medium_properties", {}).get(unit, {}).get('intrinsic_permeability') is not None else rock_props["intrinsic_permeability"][0]["value"]
            porosity = sampled_uncertain_parameters["medium_properties"][unit]['porosity'][n_sample] if sampled_uncertain_parameters.get("medium_properties", {}).get(unit, {}).get('porosity') is not None else rock_props["porosity"][0]["value"]
            
            updated_medium_properties[unit].update({
            'longitudinal_dispersivity': {'type': 'Constant', 'value': float(longitudinal_dispersivity)},
            'transversal_dispersivity': {'type': 'Constant', 'value': float(transversal_dispersivity)},
            'permeability': {'type': 'Constant','value': float(permeability)},
            'porosity': {'type': 'Constant', 'value': float(porosity)}
            })

        config["medium_properties"].update(updated_medium_properties)
            
    if contributing_material_parameters.get("nuclide_properties"):
        # we have limited nuclide data for some specific layers only, we need to assume data for other layers based on the available data
        sequence_map = {
            'Quaternary': 'Quaternary',
            'Tertiary': 'Tertiary',
            'Jurassic_Upper': 'Jurassic_Upper',
            'Jurassic_Middle_sequence1': 'Jurassic_Middle',
            'Jurassic_Middle_sequence2': 'Jurassic_Middle_Zillhausen',
            'Opalinus_Clay': 'Jurassic_Middle_Teufelsloch',
            'Jurassic_Lower_sequence1': 'Jurassic_Lower_Posidonienschiefer',
            'Jurassic_Lower_sequence2': 'Jurassic_Lower',
            'Keuper_sequence3': 'Keuper',
            'Muschelkalk_Lower': 'Muschelkalk'
        }
        updated_nuclide_properties = {}
        for unit, nuclides_dict in contributing_material_parameters.get("nuclide_properties").items():
            updated_nuclide_properties[unit] = {}

            rock_data_dir = Path(__file__).resolve().parent.parent / "data" / "rock_data"
            nuclide_data_dir = Path(__file__).resolve().parent.parent / "data" / "nuclide_data"
            rock_props = yaml.safe_load(open(rock_data_dir / f"{unit}.yaml", encoding="utf-8"))
            nuclide_data = yaml.safe_load(open(nuclide_data_dir / f"{sequence_map[unit]}.yaml", encoding="utf-8"))
            for nuclide, props_list in nuclides_dict.items():
                
                effective_diffusion_coefficient = sampled_uncertain_parameters["nuclide_properties"][unit][nuclide]['effective_diffusion_coefficient'][n_sample] if (sampled_uncertain_parameters.get("nuclide_properties", {}).get(unit, {}).get(nuclide, {}).get('effective_diffusion_coefficient') is not None) else next(efd["value"] for efd in nuclide_data["effective_diffusion_coefficient"] if efd["nuclide"] == nuclide)
                accessible_porosity = sampled_uncertain_parameters["nuclide_properties"][unit][nuclide]['accessible_porosity'][n_sample] if (sampled_uncertain_parameters.get("nuclide_properties", {}).get(unit, {}).get(nuclide, {}).get('accessible_porosity') is not None) else next(ap["value"] for ap in nuclide_data["accessible_porosity"] if ap["nuclide"] == nuclide)
                sorption_coefficient = sampled_uncertain_parameters["nuclide_properties"][unit][nuclide]['sorption_coefficient'][n_sample] if (sampled_uncertain_parameters.get("nuclide_properties", {}).get(unit, {}).get(nuclide, {}).get('sorption_coefficient') is not None) else next(sc["value"] for sc in nuclide_data["sorption_coefficient"] if sc["nuclide"] == nuclide)
                
                rock_density = sampled_uncertain_parameters["medium_properties"][unit]["density"][n_sample] if sampled_uncertain_parameters.get("medium_properties", {}).get(unit, {}).get("density") is not None else rock_props["density"][0]["value"]
                rock_porosity = sampled_uncertain_parameters["medium_properties"][unit]["porosity"][n_sample] if sampled_uncertain_parameters.get("medium_properties", {}).get(unit, {}).get("porosity") is not None else rock_props["porosity"][0]["value"]

                updated_nuclide_properties[unit].update({nuclide: {'pore_diffusion': {'type': 'Constant', 'value': float(effective_diffusion_coefficient/accessible_porosity)}, 
                                                        'retardation_factor': {'type': 'Constant', 'value': float(1 + rock_density*sorption_coefficient/rock_porosity)}, 
                                                        'decay_rate': {'type': 'Constant', 'value': 0.0}
                                                        }
                                            })
        
        config["nuclide_properties"].update(updated_nuclide_properties)

    if contributing_material_parameters.get("phase_properties"):
        
        updated_phase_properties = {}
        for unit, phases_dict in contributing_material_parameters.get("phase_properties").items():
            updated_phase_properties[unit] = {}
            for phase, props_list in phases_dict.items():
                phase_density = sampled_uncertain_parameters["phase_properties"][unit][phase]["density"] if (sampled_uncertain_parameters.get("phase_properties", {}).get(unit, {}).get(phase, {}).get('density') is not None) else 1000
                phase_viscosity = sampled_uncertain_parameters["phase_properties"][unit][phase]["viscosity"] if (sampled_uncertain_parameters.get("phase_properties", {}).get(unit, {}).get(phase, {}).get('viscosity') is not None) else 0.001
                updated_phase_properties[unit].update({phase: {'density': {'type': 'Constant', 'value': float(phase_density)}, 'viscosity': {'type': 'Constant', 'value': float(phase_viscosity)}}})
        
        config["phase_properties"].update(updated_phase_properties)

    return copy.deepcopy(config)

def update_units_in_config(sampled_uncertain_parameters, n_sample, config):
    """Function to update the units in the configuration

    Args:
        sampled_uncertain_parameters (dict): a dictionary containing all sampled uncertain material parameters, including medium properties, and/or nuclide properties, and/or phase properties.
        n_sample (int): the index of the sample to use.
        config (dict): the final configuration dictionary to update.

    Returns:
        dict: the updated final configuration dictionary.
    """
    if sampled_uncertain_parameters.get("units"):
        updated_units = {}

        for layer, samples in sampled_uncertain_parameters["units"].items():
            updated_units[layer] = float(samples[n_sample])
            
        config["units"].update(updated_units)
    return copy.deepcopy(config)

def contributing_material_params_for_config(parameter_dependencies, derived_parameter, nuclides, phases, **kwargs):
    """Function to identify the parameters contributing to the configuration based on the uncertain parameters and their dependencies.

    Args:
        parameter_dependencies (dict): a dictionary that defines the dependencies between parameters. The keys are parameter types (e.g., "medium_properties", "nuclide_properties", "phase_properties"), and the values are dictionaries where the keys are base parameters and the values are lists of derived parameters that depend on them.
        derived_parameter (dict): a dictionary that defines the relationship between derived parameters and their corresponding base parameters.
        nuclides (list): a list of nuclides.
        phases (list): a list of phases.
        **kwargs: additional keyword arguments for uncertain parameters. The keys are parameter types (e.g., "medium_properties", "nuclide_properties", "phase_properties"), and the values are dictionaries that contain the names of rock units and their corresponding uncertain properties.

    Returns:
        dict: a dictionary containing the identified contributing parameters.
    """
    contributing_params_in_config = {"medium_properties": {}, "nuclide_properties": {}, "phase_properties": {}}
    material_uncertain_parameters = {material_prop_type: kwargs.get(material_prop_type) for material_prop_type in list(set(contributing_params_in_config.keys()) & set(kwargs.keys()))}
    
    if material_uncertain_parameters: 
        for material_prop_name, material_prop in material_uncertain_parameters.items():
            if material_prop_name == "medium_properties":
                for rock_unit, props_list in material_prop.items():
                    for prop in props_list:
                        if parameter_dependencies[material_prop_name].get(prop):
                            # look for parameter dependecies
                            for derived_prop in parameter_dependencies[material_prop_name][prop]:
                                #look for their corresponding base parameters
                                for base_param_type, base_params_list in derived_parameter[derived_prop].items():
                                    if base_param_type == "medium_properties":
                                        contributing_params_in_config[base_param_type].setdefault(rock_unit, []).extend(base_params_list)
                                    # if not medium properties, we need to load them for each nuclide or phase
                                    elif base_param_type == "nuclide_properties": 
                                        for nuclide in nuclides:
                                            contributing_params_in_config[base_param_type].setdefault(rock_unit, {}).setdefault(nuclide, []).extend(base_params_list)
                                    else:
                                        for phase in phases:
                                            contributing_params_in_config[base_param_type].setdefault(rock_unit, {}).setdefault(phase, []).extend(base_params_list)

                                        
            else: # for nuclide and phase properties
                for rock_unit, param_dict in material_prop.items():
                    for param, props_list in param_dict.items():
                        for prop in props_list:
                            if parameter_dependencies[material_prop_name].get(prop):
                                # look for parameter dependecies
                                for derived_prop in parameter_dependencies[material_prop_name][prop]:
                                    #look for their corresponding base parameters
                                    for base_param_type, base_params_list in derived_parameter[derived_prop].items():
                                        # if it is medium properties, we only need to load them for the corresponding rock unit
                                        if base_param_type == "medium_properties":
                                            contributing_params_in_config[base_param_type].setdefault(rock_unit, []).extend(base_params_list)
                                        else:
                                            contributing_params_in_config[base_param_type].setdefault(rock_unit, {}).setdefault(param, []).extend(base_params_list)

        # remove duplicates
        additional_contributing_params_in_config = {}
        for prop_type, prop_dict in contributing_params_in_config.items():
            if contributing_params_in_config[prop_type]:
                additional_contributing_params_in_config[prop_type] = {}
                for rock_unit, prop_list in prop_dict.items():
                    if isinstance(prop_list, dict):
                        additional_contributing_params_in_config[prop_type][rock_unit] = {key: list(set(value)) for key, value in prop_list.items()}
                    else:
                        additional_contributing_params_in_config[prop_type][rock_unit] = list(set(prop_list))

        
        return additional_contributing_params_in_config 
    else:
        raise ValueError("No uncertain material properties specified.")            

def run_model(sampled_parameters, quantity_of_interests, final_config, sample_size, uncertain_parameters, n_jobs=-1, parallel=True, model_base_dir=None, output_base_dir=None, cleanup=False, verbose=False):
    """Function to combine multiple runs of the model (parallel or sequential) and collect the results.

    Args:
        sampled_parameters (dict): dictionary containing the sampled uncertain parameters.
        quantity_of_interests (list): A list of quantities of interest.
        final_config (dict): The final configuration for the model.
        sample_size (int): Number of samples to run.
        uncertain_parameters (dict): A dictionary of the original defined uncertain parameters.
        n_jobs (int, optional): Number of CPU cores to use. Defaults to -1 (use all available cores).
        parallel (bool, optional): Whether to run OGS simulations in parallel (using joblib). Defaults to True.
        model_base_dir (str or Path, optional): Base directory to write the model setups and meshes.
        output_base_dir (str or Path, optional): Base directory to write the simulation output files.
        cleanup (bool, optional): Whether to delete isolated simulation directories after reading their results. Defaults to False.
        verbose (bool, optional): Whether to print OGS command execution logs. Defaults to False.

    Returns:
        dict: a dictionary containing all run results for each quantity of interests at different space(z location) and time points.
    
    Changes from original:
    - Added the 'parallel' argument to toggle between parallel execution and sequential loop execution.
    - Parallelized the loop using joblib.Parallel with loky backend to safely run simulations on multiple cores.
    - Each simulation run is isolated into its own sub-folder to prevent overwrite conflicts.
    - Gathers outputs and sorts by sample index to ensure perfect ordering matching input data.
    """

    if model_base_dir is None:
        model_base_dir = "../model/material_geometry_sampling_batch_runs/"
    if output_base_dir is None:
        output_base_dir = "../results/material_geometry_sampling_batch_runs/"

    # Ensure parent folders exist
    os.makedirs(model_base_dir, exist_ok=True)
    os.makedirs(output_base_dir, exist_ok=True)
    
    derived_parameter = {"retardation_factor": {"medium_properties": ["density", "porosity"], "nuclide_properties": ["sorption_coefficient"]}, 
                     "pore_diffusion": {"nuclide_properties": ["effective_diffusion_coefficient", "accessible_porosity"]}
                     }
    parameter_dependencies = {"medium_properties": {"density": ["retardation_factor"], "porosity": ["retardation_factor"]},
                          "nuclide_properties": {"sorption_coefficient": ["retardation_factor"], "effective_diffusion_coefficient": ["pore_diffusion"], "accessible_porosity":  ["pore_diffusion"]}}

    # Initialize dictionary to save results 
    all_run_results = {}
    for QoI in quantity_of_interests:
        all_run_results[QoI] = {}

    # Set contributing material properties based on parameter dependencies (from original OGS script)
    contains_material_properties = any(sampled_parameters.get(prop) for prop in ["medium_properties", "nuclide_properties", "phase_properties"])
    contributing_material_parameters = None
    if 'material_properties' in sampled_parameters.keys():
        contributing_material_parameters = contributing_material_params_for_config(parameter_dependencies, derived_parameter, nuclides=final_config["process_variables"]["concentration"], phases=["AqueousLiquid", "Solid"], **uncertain_parameters)
    
    if parallel:
        # Run simulations in parallel using joblib
        # Note: Process-based parallelization is required due to os.chdir calls in create_mesh
        # ADDED: return_as="generator" lets tqdm track completions rather than submissions
        results = list(tqdm(
            Parallel(n_jobs=n_jobs, return_as="generator")(
                delayed(_run_single_sample_worker)(
                    n_sample,
                    sampled_parameters,
                    quantity_of_interests,
                    final_config,
                    uncertain_parameters,
                    contributing_material_parameters,
                    contains_material_properties,
                    model_base_dir=model_base_dir,
                    output_base_dir=output_base_dir,
                    cleanup=cleanup,
                    verbose=verbose
                )
                for n_sample in range(sample_size)
            ),
            total=sample_size,
            desc="OGS samples",  # ADDED
            unit="sample",       # ADDED
        ))
    else:
        # Run simulations sequentially in the main process/thread
        results = []
        for n_sample in tqdm(range(sample_size), desc="OGS samples", unit="sample"):  # ADDED: tqdm for sequential
            res = _run_single_sample_worker(
                n_sample,
                sampled_parameters,
                quantity_of_interests,
                final_config,
                uncertain_parameters,
                contributing_material_parameters,
                contains_material_properties,
                model_base_dir=model_base_dir,
                output_base_dir=output_base_dir,
                cleanup=cleanup,
                verbose=verbose
            )
            results.append(res)

    # Gather and sort by sample index to ensure perfect ordering alignment
    sorted_results = sorted(results, key=lambda x: x[0])

    # Reassemble all_run_results in the correct sample order
    for n_sample, field_results in sorted_results:
        for QoI in quantity_of_interests:
            for space_time_val in field_results[QoI]:
                key = (space_time_val["z"], space_time_val["t"])
                all_run_results[QoI].setdefault(key, []).append(space_time_val["val"])

    return all_run_results
