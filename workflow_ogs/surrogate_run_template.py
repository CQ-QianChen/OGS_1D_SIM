"""
surrogate_run_template.py -
This script calls the training function of the BVR package with custom inputs 
for the surrogate training.
"""
# %% 1. Setup Environment Paths and Imports
import sys
from pathlib import Path

# Resolve script and project directories
if '__file__' in globals():
    script_dir = Path(__file__).resolve().parent
else:
    script_dir = Path.cwd()

script_dir_str = str(script_dir)
project_root_str = str(script_dir.parent)
for path in [script_dir_str, project_root_str]:
    if path not in sys.path:
        sys.path.append(path)

from src_surrogates import train_surrogate
from src_surrogates.experiment import Experiment

# %% 2. Configure: choose the experiment (same yaml stage 1 used to make the data)
# Every path, size, seed, method, depth list and PCE option is read from this one
# file — nothing is re-typed here, so this stage cannot disagree with stage 1.
EXPERIMENT = "setup4_n2000.yaml"


exp = Experiment.load(EXPERIMENT)
print(exp.describe())

# Friendly stop if stage 1 hasn't produced the training data this experiment needs.
exp.require_training_data()

# %% 3-4. Metamodel + experimental-design options (built from the experiment)
# For sequential design (active learning) edit surrogate.* in the yaml or replace
# exp.build_exp_design_opts(...) with a custom ExpDesigns lambda.
meta_model_opts = exp.build_meta_model_opts()
exp_design_opts = exp.build_exp_design_opts(exp.training_path)

# %% 5. Train the Metamodel
# Resolve where the engine will go (does NOT write the registry yet).
engine_dir = exp.resolve_engine_dir(create=False)
print(f"Engine directory: {engine_dir.relative_to(exp.workflow_dir)}  ({exp.run_name})")

engine = train_surrogate(
    meta_model_opts=meta_model_opts,
    exp_design_opts=exp_design_opts,
    parameters_path=exp.parameters_path,
    config_path=exp.config_path,
    results_folder=exp.surrogate_setup_dir,
    training_path=exp.training_path,
    validation_path=exp.validation_path,   # None if the experiment has no val set
    output_qoi=exp.output_qoi,
    z_interest=exp.z_interest,
    t_interest=exp.t_interest,
    parallel=exp.surrogate.get("parallel", True),
    verbose=True,
    transform=exp.transform,
    engine_path=exp.engine_path,           # -> engine_v{N}/engine.pkl
)

# Register the engine in the registry now that engine.pkl exists on disk.
engine_dir = exp.resolve_engine_dir()   # re-resolve in case version was bumped
exp.register_engine_dir()

# %% 6. Drop a manifest receipt next to the engine (provenance + chain to stage 1).
# The manifest is now the single self-describing record of what's inside the
# engine — stage 3 reads specs from here, never from the filename.
from src_surrogates.experiment import read_manifest
_train_man = read_manifest(exp.training_path)
exp.write_manifest(exp.engine_path, stage="surrogate", extra={
    "kind": "engine",
    "version": int(engine_dir.name.split("v")[-1]),
    "engine_dir": engine_dir.name,
    "run_name": exp.run_name,
    "descriptive_name": exp.run_name,
    "transform": exp.transform,
    "output_qoi": exp.output_qoi,
    "type": exp.surrogate_type,
    "reg_method": exp.reg_method,
    "q_norm": exp.q_norm,
    "degree": exp.degree,
    "n_nodes": exp.n_nodes,
    "z_interest": exp.z_interest,
    "t_interest": exp.t_interest,
    "train": {"size": exp.train.size, "method": exp.train.method, "seed": exp.train.seed},
    "trained_on": {
        "file": str(exp.training_path),
        "config_hash": (_train_man or {}).get("config_hash"),
    },
})

# Refresh the human-readable per-setup index (engines.txt) now that this engine exists.
exp.write_engine_index()

print(f"\nSurrogate training complete -> {exp.engine_path}")


# %%
