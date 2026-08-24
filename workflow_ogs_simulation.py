# %% [markdown]
# # 02. OGS Model & Results Workflow
# This script runs OGS simulations for a given sample set and reads the output results HDF5 file.
# It can be executed as a command-line script or interactively cell-by-cell (`# %%`).

# %% 1. Setup & Imports
import sys
from pathlib import Path

# Add project root directory to Python path
sys.path.append(str(Path.cwd()))

from yaml2nuctrans.get_model.ogs_model import main as run_ogs_model
from yaml2nuctrans.read_results.read_ogs_model_results import load_results_from_hdf5


def print_results_summary(d, indent=0, max_items=5):
    """Recursively print dictionary hierarchy, array shapes, and value previews."""
    for i, (key, value) in enumerate(d.items()):
        prefix = "  " * indent
        if i >= max_items and indent > 1:
            print(f"{prefix}... ({len(d) - max_items} more keys)")
            break

        if isinstance(value, dict):
            print(f"{prefix}📁 {key} (dict with {len(value)} items):")
            print_results_summary(value, indent + 1, max_items=max_items)
        elif hasattr(value, "shape"):
            print(f"{prefix}📄 {key}: numpy array shape={value.shape}, dtype={value.dtype}")
        elif isinstance(value, list):
            print(f"{prefix}📄 {key}: list of length {len(value)}")
            if len(value) > 0 and not isinstance(value[0], (dict, list)):
                print(f"{prefix}   First 3 items: {value[:3]}")
        else:
            print(f"{prefix}📄 {key}: {type(value).__name__} = {value}")


# %% 2. Run OGS Simulation Model
def run_simulation(
    case_name: str = "Case2_Claystone_uq_geometry",
    sample_file_name: str = "sample_random_size20_seed21.h5",
    n_jobs: int = 20,
    parallel: bool = True,
):
    """Execute OGS simulation model for the specified sample file."""
    root_dir = Path.cwd()
    output_dir = root_dir / "output" / case_name
    sampled_data_path = output_dir / "sampled_data" / sample_file_name
    model_results_dir = output_dir / "model_results"

    if not sampled_data_path.exists():
        raise FileNotFoundError(f"Sample file not found: {sampled_data_path}")

    # Build command-line arguments list for ogs_model
    args_list = [
        "--output_directory", str(model_results_dir),
        "--rock_data_folder_path", str(output_dir / "rock_data"),
        "--site_folder_path", str(output_dir / "site_data"),
        "--geometry_folder_path", str(output_dir / "geometry"),
        "--emitted_energy_folder_path", str(output_dir / "nuclide_emitted_energy_data"),
        "--species_type_folder_path", str(output_dir / "nuclide_species_data"),
        "--sorption_data_folder_path", str(output_dir / "nuclide_sorption_data"),
        "--nuclide_water_diffusivity_folder_path", str(output_dir / "nuclide_water_diffusivity_data"),
        "--model_config_path", str(root_dir / "model" / "input" / f"config_{case_name}.yaml"),
        "--sampled_data_file_path", str(sampled_data_path),
        "--get_field_component_index", "[0, 1, 2]",
        "--sort_by_index", "2",
        "--run_mode", "ensemble",
        "--parallel", str(parallel),
        "--n_jobs", str(n_jobs),
        "--keep_vtu", "False",
        "--path_to_save_results_hdf5_file", "default",
        "--save_sampled_data", "True",
    ]

    print(f"🚀 Running OGS simulation for '{case_name}' with samples: {sample_file_name}...")
    
    # Backup sys.argv and set args_list for ogs_model.main()
    old_argv = sys.argv
    try:
        sys.argv = [sys.argv[0]] + args_list
        run_ogs_model()
    finally:
        sys.argv = old_argv

    expected_results_file = model_results_dir / f"ensemble_results_with_{sampled_data_path.stem}.h5"
    print(f"✅ Simulation complete! Results written to: {expected_results_file}")
    return expected_results_file


# Run simulation cell
case_name = "Case2_Claystone_uq_geometry"
sample_file_name = "sample_random_size20_seed21.h5"

results_file_path = run_simulation(
    case_name=case_name,
    sample_file_name=sample_file_name,
    n_jobs=20,
    parallel=True,
)

# %% 3. Read & Inspect Simulation Results
print("\n" + "=" * 75)
print(f"🔍 Reading simulation results file: {results_file_path}")
print("=" * 75)

results = load_results_from_hdf5(str(results_file_path))

print("\n--- High-Level Structure ---")
print(f"Top-level keys: {list(results.keys())}")

if "sampled_data" in results:
    print("\n--- 1. Sampled Input Parameters ---")
    print_results_summary(results["sampled_data"])

if "simulation_results" in results:
    sim_data = results["simulation_results"]
    print("\n--- 2. OGS Simulation Outputs ---")
    print(f"Available fields: {list(sim_data.keys())}")
    
    # Inspect I-129 Concentration Field
    if "I-129" in sim_data:
        conc_dict = sim_data["I-129"]
        print(f"\n📊 'I-129' Concentration field has {len(conc_dict)} (spatial_pt, time) entries.")
        sample_key = next(iter(conc_dict.keys()))
        print(f"   Example Key (x, y, z, t): {sample_key}")
        print(f"   Values for 5 samples at this node/time: {conc_dict[sample_key]}")
