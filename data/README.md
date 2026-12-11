# Data Card: Six-Class Classification with Noisy Labels

## Files

- `train_noisy.csv`: Training features, group identifiers, and potentially incorrect `noisy_label` values.
- `dev_clean.csv`: A development set with correct labels.
- `test.csv`: Test features without labels.
- `prediction_template.csv`: Submission template for test-set class predictions.
- `noise_score_template.csv`: Submission template for training-label error probabilities.

## Fields

- Each sample has 160 numeric input features named `x000` through `x159`. Individual feature meanings are not provided.
- Class labels are integers from 0 to 5.
- `group_id` identifies related samples. The training, development, and test sets contain disjoint groups.
- Approximately 35% of the training labels are incorrect. Correct labels for individual training rows are not provided.

## Submission Rules

Keep the `sample_id` values and their order exactly as shown in the corresponding submission templates. Do not use external labels or match samples to records in publicly available datasets to infer hidden answers.

## Local layout and demo

This repository does not distribute the original coursework dataset or its templates.
Place authorized copies of the five CSV files above directly in `data/`, or provide
a different path with `--data-dir`. Do not commit them to Git. For a local demonstration:

```sh
python examples/generate_demo_data.py
```

This creates a separate, completely synthetic dataset under `data/demo/`. The
generator uses 160 numeric features, six classes, non-overlapping groups and
approximately 35% uniformly corrupted training labels. It does not recreate or
use the original samples. Use at least five training groups (and ensure every training
fold contains all six classes); the inner grouped cross-validation needs sufficient
groups as well.
