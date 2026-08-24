# %% [markdown]
# # 01. Sampling Workflow
# This script generates parameter samples using `sampling_func` and reads the output HDF5 data.
# It can be executed as a command-line script or interactively cell-by-cell (`# %%`).

# %% 1. Setup & Imports
import sys
from pathlib import Path

# Add project root directory to Python path
sys.path.append(str(Path.cwd()))

from sampling.sampling_func import (
    build_sample_config,
    sample_parameters,
    save_sampled_data,
    load_sampled_data,
)


def print_dict_summary(d, indent=0):
    """Recursively print dictionary keys and numpy array shapes/previews."""
    for key, value in d.items():
        prefix = "  " * indent
        if isinstance(value, dict):
            print(f"{prefix}📁 {key}:")
            print_dict_summary(value, indent + 1)
        elif hasattr(value, "shape"):
            print(f"{prefix}📄 {key}: numpy array shape={value.shape}, dtype={value.dtype}")
            if value.ndim == 1:
                print(f"{prefix}   First 3 values: {value[:3]}")
        else:
            print(f"{prefix}📄 {key}: {type(value).__name__} = {value}")


# %% 2. Generate Parameter Samples
def generate_samples(
    case_name: str = "Case2_Claystone_uq_geometry",
    sample_size: int = 20,
    sampling_method: str = "random",  # Options: 'random', 'sobol', 'latin_hypercube'
    seed: int = 21,
    save_file_type: str = "hdf5",
):
    """Generate parameter samples for a given case configuration."""
    root_dir = Path.cwd()
    config_path = root_dir / "sampling" / "input" / f"sampling_config_{case_name}.yaml"
    output_dir = root_dir / "output" / case_name

    # Build sampling configuration
    sample_config = build_sample_config(
        config_path=str(config_path),
        sample_size=sample_size,
        sampling_method=sampling_method,
        seed=seed,
        path_to_geometry_data=str(output_dir / "geometry"),
        path_to_rock_data=str(output_dir / "rock_data"),
        path_to_sorption_data=str(output_dir / "nuclide_sorption_data"),
        path_to_diffusivity_data=str(output_dir / "nuclide_water_diffusivity_data"),
    )

    print(f"🎲 Generating {sample_size} samples for '{case_name}' using method '{sampling_method}'...")
    sampled_data = sample_parameters(sample_config)

    # Save sampled parameters
    save_dir = output_dir / "sampled_data"
    save_dir.mkdir(parents=True, exist_ok=True)
    save_path = save_dir / f"sample_{sampling_method}_size{sample_size}_seed{seed}"
    save_sampled_data(sampled_data, path_to_save=str(save_path), file_type=save_file_type)

    saved_file = save_dir / f"sample_{sampling_method}_size{sample_size}_seed{seed}.h5"
    print(f"✅ Samples saved to: {saved_file}")
    return saved_file, sampled_data


# Run sampling generator cell
case_name = "Case2_Claystone_uq_geometry"
sample_file_path, sampled_data = generate_samples(
    case_name=case_name,
    sample_size=20,
    sampling_method="random",  # Options: 'random', 'sobol', 'latin_hypercube'
    seed=21,
)

# %% 3. Read & Inspect Sampled Data
print("\n" + "=" * 70)
print(f"🔍 Reading sampled data file: {sample_file_path}")
print("=" * 70)

loaded_samples = load_sampled_data(sample_file_path)

print("\n--- Sampled Parameters Summary ---")
print_dict_summary(loaded_samples)

# Example: Accessing a specific parameter array directly
if "uncertain_parameters" in loaded_samples:
    rock_data = loaded_samples["uncertain_parameters"].get("rock_data", {})
    if "Host_rock" in rock_data and "porosity" in rock_data["Host_rock"]:
        host_porosity = rock_data["Host_rock"]["porosity"]
        print(f"\n📊 Host Rock Porosity ({len(host_porosity)} samples):")
        print(host_porosity)
