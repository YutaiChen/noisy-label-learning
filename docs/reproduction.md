# Reproduction guide

The original coursework used Python 3.12.16, with the core versions pinned in
`requirements.txt` for integration. The original Task 1 score generation used
a different Python and package environment (see [Task 1 notes](noise-estimation.md)).
Floating-point and optimization differences are expected across environments.

## Exact original-score classification

The five course input CSVs must be present in an authorized local directory.
The original training-noise score CSV, if available, must remain separate from
generated results. For example, if it is stored at `data/train_noise_scores.csv`:

```sh
python run_pipeline.py --data-dir data --noise data/train_noise_scores.csv --output-dir outputs/original-score-run
```

Task 1 is skipped in this mode; preprocessing, Task 2 final ensemble and
independent evaluation still run. The original integration reported a match
for all 2,320 test predictions using the original scores. The aggregate records
are in `results/reproduction_comparison.json`. A fresh run from Task 1 is not
guaranteed to produce byte-identical outputs.

## Regenerate label-noise scores

```sh
python task1.py --data-dir data --output-dir outputs/task1 --threads 4
python task2.py --final-only --data-dir data --noise outputs/task1/train_noise_scores.csv --output-dir outputs/task2_final
python evaluate.py --data-dir data --noise outputs/task1/train_noise_scores.csv --predictions outputs/task2_final/test_predictions.csv --dev outputs/task2_final/dev_predictions.csv --output-dir outputs/evaluation
```

Or use `run_pipeline.py` (recommended). The pipeline chooses output paths under
a new directory and refuses to reuse a nonempty directory. The individual
scripts may overwrite files in an explicitly selected output directory.
The archived Task 1 proxy metrics (see `results/task1_proxy_experiments.csv`)
were generated on the original data; the method is chosen dynamically by mean
proxy AP and Brier score, not forced by `configuration.json`.

## Optional experiments and EDA

```sh
python -m pip install -r requirements-experiments.txt
python task2.py --data-dir data --noise data/train_noise_scores.csv --output-dir outputs/sweep
```

This executes the larger baseline and robust-model comparison. The original
51-configuration sweep was **not independently replayed** during course integration
or this repository conversion. The core pipeline runs only the final three
model configurations. XGBoost is not required for this final path.

The notebook `01_data_check.ipynb` can be opened in VS Code or Jupyter with
the project environment; it uses the synthetic dataset by default. All saved
cell outputs were removed, and the notebook no longer rewrites dependency pins.
Run it from the repository root. Do not commit notebooks containing raw private
data outputs.

## Outputs and licensing

The contents of `results/` are archived aggregate results, not generated
artifacts from a demo. The original predictions, score files, data and report
are excluded. Check permissions before distributing any module or aggregate result.

## Repository-conversion verification

The repackaged core CLI was executed locally with Python 3.12.16 and all pinned
core packages. Six unit tests passed; the generated synthetic example completed
all four pipeline stages and passed the independent format audit.

Using the authorized local copy of the original data (not distributed in this
repository), Task 1 selected the same estimated-transition forward model and
matched the historical reproducibility comparison: identical sample ID order,
mean absolute score difference 0.0002585677 and Spearman correlation 0.9999948512
relative to the original score file. Using the original score file, Task 2
matched every one of the 2,320 test predictions in value and order and reproduced
the clean-development Macro-F1 of 0.8674283143. File bytes or line endings can differ.

The configured CI workflow is included but has not yet run on GitHub; no public
repository or release has been created.
