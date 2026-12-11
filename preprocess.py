
"""
Unified Data Preprocessing
Learning with Noisy Labels Project
Member C
"""

from pathlib import Path
import argparse
import numpy as np
import pandas as pd

from sklearn.preprocessing import (
    StandardScaler,
    FunctionTransformer
)
from sklearn.model_selection import StratifiedGroupKFold


RANDOM_STATE = 42
N_CLASSES = 6
N_SPLITS = 5

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"

FEATURE_COLS = [f"x{i:03d}" for i in range(160)]


# 1. Load datasets
def load_data(data_dir=DATA_DIR):
    train = pd.read_csv(data_dir / "train_noisy.csv")
    dev = pd.read_csv(data_dir / "dev_clean.csv")
    test = pd.read_csv(data_dir / "test.csv")

    return train, dev, test


# 2. Extract features
def get_features(df):
    X = df[FEATURE_COLS].to_numpy(dtype=np.float64)

    if not np.isfinite(X).all():
        raise ValueError("Invalid feature values.")

    return X


# 3. Prepare unified data
def prepare_data(data_dir=DATA_DIR):
    train, dev, test = load_data(data_dir)

    return {
        "X_train": get_features(train),
        "y_train": train["noisy_label"].to_numpy(),
        "groups_train": train["group_id"].to_numpy(),
        "train_ids": train["sample_id"].to_numpy(),

        "X_dev": get_features(dev),
        "y_dev": dev["label"].to_numpy(),
        "groups_dev": dev["group_id"].to_numpy(),
        "dev_ids": dev["sample_id"].to_numpy(),

        "X_test": get_features(test),
        "groups_test": test["group_id"].to_numpy(),
        "test_ids": test["sample_id"].to_numpy()
    }


# 4. Optional standardization
def build_preprocessor(scale=True):
    if scale:
        return StandardScaler()

    return FunctionTransformer()


# 5. Group-aware cross-validation
def get_cv():
    return StratifiedGroupKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE
    )


# 6. Test the preprocessing module
if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Inspect and validate the input data")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    args = parser.parse_args()
    data = prepare_data(args.data_dir)

    print("===== Data Loading =====")

    for key, value in data.items():
        print(key, ":", value.shape)

    print("\n===== Standardization =====")

    scaler = build_preprocessor(scale=True)

    X_train_scaled = scaler.fit_transform(
        data["X_train"]
    )

    X_dev_scaled = scaler.transform(data["X_dev"])
    X_test_scaled = scaler.transform(data["X_test"])

    print("Train:", X_train_scaled.shape)
    print("Dev:", X_dev_scaled.shape)
    print("Test:", X_test_scaled.shape)

    print(
        "Scaled train mean:",
        np.abs(X_train_scaled.mean(axis=0)).max()
    )

    print(
        "Scaled train std:",
        X_train_scaled.std(axis=0).min(),
        X_train_scaled.std(axis=0).max()
    )

    print("\n===== Group Cross-validation =====")

    cv = get_cv()

    for fold, (tr_idx, val_idx) in enumerate(
        cv.split(
            data["X_train"],
            data["y_train"],
            data["groups_train"]
        ),
        start=1
    ):
        tr_groups = set(data["groups_train"][tr_idx])
        val_groups = set(data["groups_train"][val_idx])

        overlap = len(tr_groups & val_groups)

        assert overlap == 0

        print(
            f"Fold {fold}: "
            f"Train={len(tr_idx)}, "
            f"Validation={len(val_idx)}, "
            f"Group overlap={overlap}"
        )

    print("\nPreprocessing completed successfully!")

