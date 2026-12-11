# Noisy Label Learning

**Group-aware label error detection and robust six-class classification**

![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.8-F7931E?logo=scikit-learn&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-2.3-013243?logo=numpy&logoColor=white)
![Task](https://img.shields.io/badge/Task-Noisy%20Labels-64748b)

[简体中文](docs/README.zh-CN.md) · [Methods](docs/noise-estimation.md) · [Data schema](data/README.md) · [Reproduction](docs/reproduction.md)

Training labels can be incorrect. This project estimates which labels are likely to
be wrong, then reduces their influence when training a classifier. It originated
as a team machine-learning coursework project, with a 160-feature, six-class
dataset containing approximately 35% noisy training labels and disjoint groups
across training, development and test splits.

## Highlights

- Group-disjoint, nested cross-validation for out-of-fold label-noise scores.
- Estimated class-conditional transition matrix and forward loss correction.
- Noise-aware filtering, sample weighting and an LDA / logistic regression ensemble.
- Independent evaluation, per-class and per-group metrics, and CSV format auditing.
- Synthetic demo data, a reproducible command-line pipeline and GitHub Actions CI.

## Approach

```mermaid
flowchart TD
    A["Noisy training data"] --> B["Group-aware preprocessing"]
    B --> C["Nested grouped OOF estimation"]
    C --> D["Label error probabilities"]
    B --> E["Train LDA and weighted LR"]
    D --> E
    E --> F["90% LDA + 10% LR probability fusion"]
    F --> G["Predictions and independent evaluation"]
    H["Clean development data"] --> G
    H -. "Model selection / proxy validation" .-> C
    I["Unlabeled test features"] --> F
```

Task 1 compares confidence baselines, forward correction and Gaussian EM using
simulated corruption on clean development labels. Task 2 filters training rows
based on the estimated error probability, fits LDA and weighted logistic
regression and fuses their class probabilities. The original final thresholds
are 0.30 (LDA) and 0.40 (LR); the fusion weights are 0.90 and 0.10.

## Results from the original coursework

| Metric | Recorded value |
| :--- | ---: |
| Macro-F1 (clean development) | **0.8674** |
| Accuracy (clean development) | **87.29%** |
| Macro precision | 0.8839 |
| Macro recall | 0.8664 |
| Worst development group Macro-F1 | 0.8156 |
| Mean proxy average precision (Task 1) | 0.9259 |

The original dataset contains 7,216 training, 763 clean development and 2,320 test
samples, in 21, 2 and 7 groups respectively. The Task 1 average precision is **proxy
AP under simulated corruption**, not the true training-noise detection score.
The test labels are unavailable, so no test accuracy or test Macro-F1 is claimed.
The development split was used for model selection and contains only two groups;
its metrics are not an unbiased estimate of generalization.

| Confusion matrix on clean development data | Estimated training-label error probabilities |
| :---: | :---: |
| ![Six-class confusion matrix](results/confusion_matrix.png) | ![Distribution of estimated noise scores](results/noise_distribution.png) |

The original full comparison recorded a baseline LDA Macro-F1 of 0.7798 and an optimized filtered LDA score of 0.867350. The final ensemble adds a small gain over filtered LDA.

See [results/](results/) for aggregate experimental records and
[reproduction notes](docs/reproduction.md) for the distinction between the original
submission, regenerated scores and synthetic demo.

## Quick start (no original data required)

Requires Python 3.12. In the repository root:

```bash
python -m venv .venv
```

Activate the virtual environment: on Windows PowerShell use
`.venv\Scripts\Activate.ps1`; on macOS/Linux use `source .venv/bin/activate`.

```bash
python -m pip install -r requirements.txt
python examples/generate_demo_data.py
python run_pipeline.py --data-dir data/demo --output-dir outputs/demo --threads 2
python -m unittest discover -s tests -v
```

The demo generates all five input files. It is designed to exercise the code,
**not** to reproduce the reported coursework performance. Synthetic features are
intentionally separable and synthetic metrics must not be compared with the
coursework scores. Use a new output directory for each pipeline run.

Results are written to:

```text
outputs/demo/
├── task1/
│   ├── train_noise_scores.csv
│   └── outputs/task1_experiments.csv
├── task2/
│   ├── test_predictions.csv
│   ├── dev_predictions.csv
│   ├── task2_experiments.csv
│   └── confusion_matrix.png
└── evaluation/
    ├── final_metrics.csv
    ├── class_metrics.csv
    ├── group_metrics.csv
    ├── confusion_matrix.png
    ├── noise_distribution.png
    └── submission_audit.json
```

## Reproduce with authorized data

Original course data and individual predictions are intentionally not distributed.
If you have permission to use the original CSVs, follow the [input schema](data/README.md).

```bash
python run_pipeline.py --data-dir data --output-dir outputs/course-run --threads 4
```

To reproduce the original final classification using its original Task 1 scores,
pass their local location explicitly using `--noise` (see [reproduction](docs/reproduction.md)).
For the full comparison sweep, install `requirements-experiments.txt` and run
`task2.py` without the `--final-only` option. This is optional and requires XGBoost.

## Repository structure

```text
noisy-label-learning/
├── 01_data_check.ipynb   # Exploratory analysis; outputs cleared
├── preprocess.py        # Feature processing and group checks
├── task1.py             # Label-error probability estimation
├── task2.py             # Noise-robust classification and baselines
├── evaluate.py          # Independent metric and CSV validation
├── run_pipeline.py      # End-to-end orchestration
├── configuration.json   # Recorded hyperparameters (documentation)
├── examples/            # Synthetic data generator
├── data/                # Schema only; actual data ignored
├── docs/                # Method and reproduction notes
├── results/             # Original aggregate reference results
├── tests/               # Unit tests
└── .github/             # CI workflow and issue/PR templates
```

## Credits and permissions

This is a **team project**. Original contributions were divided among noise
estimation, robust classification, and data exploration, preprocessing,
independent evaluation, auditing and integration (team leader). See
[CONTRIBUTING.md](CONTRIBUTING.md). No individual student IDs are included.

No open-source license has been selected yet. Before making the repository public,
confirm permission to distribute team code, coursework-derived aggregate findings
and documentation, and agree on attribution and licensing with all contributors.
Do not upload the original coursework archive, raw dataset, report, or submissions.
