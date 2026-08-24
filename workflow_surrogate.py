# %% [markdown]
# # 03. Surrogate Workflow
# Trains a surrogate on the model box's output, then evaluates it and writes a
# report. Runs as a script or cell-by-cell (`# %%`), like the sampling and OGS
# workflows.
#
# Run the boxes in order:
#
#     python workflow_sampling.py        ->  output/{Case}/sampled_data/*.h5
#     python workflow_ogs_simulation.py  ->  output/{Case}/model_results/*.h5
#     python workflow_surrogate.py       ->  output/{Case}/surrogate_results/engine_v{N}/
#
# For a validation set, run the first two again with a different size/method and
# name that run under `sampling.val` in the experiment yaml. Training and
# validation are two separate model runs.

# %% 1. Setup & Imports
import sys
from pathlib import Path

sys.path.append(str(Path.cwd()))

from surrogate.src.experiment import Experiment
from surrogate.src.runner import train_surrogate

# %% 2. Choose the experiment
# The ONLY line to edit. Everything else - case, paths, depths, PCE options,
# plot settings - is read from this one file in surrogate/experiments/, so the
# boxes cannot disagree about what is being run.
EXPERIMENT = "case1_train100_val20_random.yaml"

exp = Experiment.load(EXPERIMENT)
print(exp.describe())

# Stop early, with a clear message, if the model box has not produced this
# experiment's training file yet.
exp.require_training_data()


# %% 3. Train the surrogate
def train(exp):
    """Train and save the engine, then register it in the per-case index."""
    engine_dir = exp.resolve_engine_dir()
    print(f"\nEngine directory: {engine_dir.relative_to(exp.workflow_dir)}  "
          f"({exp.run_name})")

    engine = train_surrogate(
        meta_model_opts=exp.build_meta_model_opts(),
        exp_design_opts=exp.build_exp_design_opts(exp.training_path),
        parameters_path=exp.parameters_path,
        case_dir=exp.case_dir,
        config_path=exp.config_path,
        training_path=exp.training_path,
        validation_path=exp.validation_path,   # None if the experiment has no val set
        output_qoi=exp.output_qoi,
        z_interest=exp.z_interest,
        t_interest=exp.t_interest,
        parallel=exp.surrogate.get("parallel", False),
        transform=exp.surrogate.get("transform"),
        engine_path=exp.engine_path,
        verbose=True,
    )

    # Only now that engine.pkl exists do we record it: a crashed run must not
    # leave a ghost entry in engines.json.
    exp.register_engine_dir()
    exp.write_manifest(exp.engine_path, stage="surrogate", extra={
        "kind": "engine",
        "case": exp.case,
        "run_name": exp.run_name,
        "output_qoi": exp.output_qoi,
        "type": exp.surrogate_type,
        "reg_method": exp.reg_method,
        "q_norm": exp.q_norm,
        "degree": exp.degree,
        "n_nodes": exp.n_nodes,
        "z_interest": exp.z_interest,
        "t_interest": exp.t_interest,
        "train": {"size": exp.train.size,
                  "method": exp.train.method,
                  "seed": exp.train.seed},
        "trained_on": str(exp.training_path),
    })
    exp.write_engine_index()
    print(f"\nSurrogate saved -> {exp.engine_path}")
    return engine


engine = train(exp)

# %% 4. Read the engine back and produce plots + report
# Kept separate from training on purpose: re-rendering figures is cheap, so you
# can iterate on the `plots:` block of the yaml without retraining.
import matplotlib
matplotlib.use("Agg")          # no display on the compute nodes

from surrogate.src.reader import SurrogateReader

reader = SurrogateReader.from_experiment(exp)
out_dir = exp.surrogate_results_dir

report_path = reader.run_all(output_dir=out_dir)
print(f"\nReport: {report_path}")

# %% 5. (optional) Individual plots
# run_all() above already produces all of these. Use these lines when you want
# to re-render just one figure while tuning it.
#
# reader.plot_scatter(output_dir=out_dir)              # needs a validation set
# reader.plot_timeseries(output_dir=out_dir)
# reader.plot_timeseries_grid(output_dir=out_dir)
# reader.plot_sobol(output_dir=out_dir)
# reader.plot_distribution(output_dir=out_dir)         # needs a validation set
# reader.plot_depth_profile(output_dir=out_dir)
# reader.plot_depth_profile_gif(output_dir=out_dir)
# reader.plot_surrogate_uncertainty(output_dir=out_dir)
# reader.build_report(output_dir=out_dir)

# %%
