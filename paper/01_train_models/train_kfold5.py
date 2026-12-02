"""Train the models of a configuration on its rotations.

Run from the project root, e.g.
uv run python paper/01_train_models/train_kfold5.py freMTPL2_paper_kfold5_cap995.yml freMTPL2_kfold5_cap995
Each rotation fits the models, then builds the frequency x severity compositions and their recalibrations.
The resolved configuration of each rotation goes to results/<output>/<rotation>/. Completed runs are reused;
--refit fits models again, with the compositions and recalibrations built on them. --fold k runs one rotation.
"""

import argparse

import yaml

import riskcompare as rc

parser = argparse.ArgumentParser()
parser.add_argument("config")
parser.add_argument("output")
parser.add_argument("--fold", type=int, choices=range(5))
parser.add_argument("--refit", nargs="*", default=[])
args = parser.parse_args()

experiment = rc.Experiment(args.config, args.output)
training_sets = experiment.training_sets if args.fold is None else [experiment.training_sets[args.fold]]
for training_set in training_sets:
    config, catalog = experiment.config(training_set), experiment.catalog(training_set)
    resolved = experiment.results_dir / training_set / "resolved_config.yml"
    resolved.parent.mkdir(parents=True, exist_ok=True)
    resolved.write_text(yaml.safe_dump(dict(config.raw), sort_keys=False))
    rc.preprocess_profiles(config, catalog)
    models = experiment.models.filter(training_set=training_set)
    for model_name, coverage in rc.pending_runs(models, config, refit=args.refit):
        print(f"{training_set} {model_name} {coverage}", flush=True)
        rc.run_model(config, catalog, model_name, training_set, coverage)
    print(f"Finished {training_set}", flush=True)
