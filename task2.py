
from pathlib import Path
import argparse

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from scipy.special import softmax, logsumexp

from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import StratifiedGroupKFold, LeaveOneGroupOut

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)



# 1. Configuration

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
parser = argparse.ArgumentParser(description="Task 2 classification")
parser.add_argument("--final-only", action="store_true", help="Reproduce final ensemble without running baselines")
parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
parser.add_argument("--noise", type=Path, default=ROOT / "outputs" / "task1" / "train_noise_scores.csv")
parser.add_argument("--output-dir", type=Path, default=None, help="Directory for generated results and predictions")
args = parser.parse_args()
DATA_DIR = args.data_dir
OUTPUT_DIR = args.output_dir or (ROOT / "outputs" / ("task2_final" if args.final_only else "task2_sweep"))

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
NUM_CLASSES = 6
CLASSES = np.arange(NUM_CLASSES)

EPS = 1e-6

# Run comparison experiments.
# Set to False to train only the final model.
RUN_EXPERIMENTS = not args.final_only

# Final model parameters
LDA_THRESHOLD = 0.3
LR_THRESHOLD = 0.4

LR_C = 0.01

LDA_WEIGHT = 0.9
LR_WEIGHT = 0.1

np.random.seed(SEED)

# 2. Load dataset and noise probabilities

train = pd.read_csv(DATA_DIR / "train_noisy.csv")
dev = pd.read_csv(DATA_DIR / "dev_clean.csv")
test = pd.read_csv(DATA_DIR / "test.csv")

noise = pd.read_csv(args.noise)

template = pd.read_csv(
    DATA_DIR / "prediction_template.csv"
)

assert train["sample_id"].is_unique
assert noise["sample_id"].is_unique

assert set(train["sample_id"]) == set(noise["sample_id"])

train = train.merge(
    noise[["sample_id", "noise_probability"]],
    on="sample_id",
    how="left",
    validate="one_to_one"
)

features = [f"x{i:03d}" for i in range(160)]

X_train = train[features].to_numpy(dtype=float)
y_train = train["noisy_label"].to_numpy(dtype=int)

X_dev = dev[features].to_numpy(dtype=float)
y_dev = dev["label"].to_numpy(dtype=int)

X_test = test[features].to_numpy(dtype=float)

noise_prob = train["noise_probability"].to_numpy(dtype=float)

train_groups = train["group_id"].to_numpy()
dev_groups = dev["group_id"].to_numpy()
test_groups = test["group_id"].to_numpy()

assert np.isfinite(X_train).all()
assert np.isfinite(X_dev).all()
assert np.isfinite(X_test).all()

assert np.isfinite(noise_prob).all()
assert ((noise_prob >= 0) & (noise_prob <= 1)).all()

assert set(np.unique(y_train)) == set(CLASSES)
assert np.isin(y_dev, CLASSES).all()

assert not set(train_groups) & set(dev_groups)
assert not set(train_groups) & set(test_groups)
assert not set(dev_groups) & set(test_groups)

print("========== Dataset Information ==========")

print("Training samples:", len(X_train))
print("Development samples:", len(X_dev))
print("Test samples:", len(X_test))
print("Number of features:", len(features))
print("Training groups:", len(np.unique(train_groups)))
print("Development groups:", len(np.unique(dev_groups)))
print("Test groups:", len(np.unique(test_groups)))
print("Mean noise probability:", noise_prob.mean())

# 3. Feature standardization

scaler = StandardScaler()

X_train_std = scaler.fit_transform(X_train)
X_dev_std = scaler.transform(X_dev)
X_test_std = scaler.transform(X_test)

Y_train = np.eye(NUM_CLASSES)[y_train]

# 4. Gaussian classifier
#
# Supports:
# - Standard LDA
# - Weighted LDA
# - Soft Label LDA
# - Regularized QDA

class GaussianClassifier:

    def __init__(
        self,
        shrinkage=0.0,
        covariance_type="shared",
        qda_mix=0.5
    ):

        self.shrinkage = shrinkage
        self.covariance_type = covariance_type
        self.qda_mix = qda_mix

        self.classes_ = CLASSES.copy()

    def regularize(self, covariance):

        d = covariance.shape[0]

        target = (
            np.trace(covariance) / d
        ) * np.eye(d)

        covariance = (
            (1 - self.shrinkage) * covariance
            + self.shrinkage * target
        )

        covariance += EPS * np.eye(d)

        return covariance

    def fit(self, X, Q, sample_weight=None):

        X = np.asarray(X, dtype=float)
        Q = np.asarray(Q)

        # Convert hard labels to one-hot labels
        if Q.ndim == 1:
            Q = np.eye(NUM_CLASSES)[Q.astype(int)]

        Q = Q.astype(float)

        if sample_weight is None:
            sample_weight = np.ones(len(X))

        sample_weight = np.asarray(
            sample_weight,
            dtype=float
        )

        Q = Q * sample_weight[:, None]

        masses = Q.sum(axis=0)

        if np.any(masses < EPS):
            raise ValueError("Empty class detected.")

        self.priors_ = masses / masses.sum()

        self.means_ = (
            Q.T @ X
        ) / masses[:, None]

        pooled_covariance = np.zeros(
            (X.shape[1], X.shape[1])
        )

        class_covariances = []

        for c in CLASSES:

            centered = X - self.means_[c]

            covariance_sum = (
                centered.T
                @ (centered * Q[:, c, None])
            )

            pooled_covariance += covariance_sum

            class_covariances.append(
                covariance_sum / masses[c]
            )

        pooled_covariance /= masses.sum()

        if self.covariance_type == "shared":

            covariance = self.regularize(
                pooled_covariance
            )

            self.precision_ = np.linalg.solve(
                covariance,
                np.eye(X.shape[1])
            )

            self.coef_ = (
                self.precision_ @ self.means_.T
            ).T

            self.intercept_ = (
                -0.5 * np.sum(
                    self.means_ * self.coef_,
                    axis=1
                )
                + np.log(self.priors_)
            )

            sign, self.logdet_ = np.linalg.slogdet(
                covariance
            )

            if sign <= 0:
                raise ValueError("Invalid covariance.")

        else:

            self.precisions_ = []
            self.logdets_ = []

            for c in CLASSES:

                covariance = (
                    self.qda_mix * class_covariances[c]
                    + (1 - self.qda_mix)
                    * pooled_covariance
                )

                covariance = self.regularize(
                    covariance
                )

                precision = np.linalg.solve(
                    covariance,
                    np.eye(X.shape[1])
                )

                sign, logdet = np.linalg.slogdet(
                    covariance
                )

                if sign <= 0:
                    raise ValueError("Invalid covariance.")

                self.precisions_.append(precision)
                self.logdets_.append(logdet)

        return self

    def log_joint(self, X):

        if self.covariance_type == "shared":

            common = (
                -0.5 * np.sum(
                    (X @ self.precision_) * X,
                    axis=1
                )
                -0.5 * self.logdet_
                -0.5 * X.shape[1] * np.log(2 * np.pi)
            )

            return (
                X @ self.coef_.T
                + self.intercept_
                + common[:, None]
            )

        scores = np.zeros(
            (len(X), NUM_CLASSES)
        )

        for c in CLASSES:

            centered = X - self.means_[c]

            mahalanobis = np.sum(
                (centered @ self.precisions_[c])
                * centered,
                axis=1
            )

            scores[:, c] = (
                np.log(self.priors_[c])
                -0.5 * mahalanobis
                -0.5 * self.logdets_[c]
                -0.5 * X.shape[1] * np.log(2 * np.pi)
            )

        return scores

    def predict_proba(self, X):

        if self.covariance_type == "shared":

            scores = (
                X @ self.coef_.T
                + self.intercept_
            )

        else:

            scores = self.log_joint(X)

        return softmax(scores, axis=1)

    def predict(self, X):

        return self.classes_[
            self.predict_proba(X).argmax(axis=1)
        ]

# 5. Evaluation functions

results = []
dev_predictions = {}
filter_statistics = []


def evaluate(name, probabilities):

    assert probabilities.shape == (
        len(y_dev),
        NUM_CLASSES
    )

    assert np.isfinite(probabilities).all()

    pred = CLASSES[probabilities.argmax(axis=1)]

    row = {
        "Model": name,

        "Accuracy": accuracy_score(
            y_dev, pred
        ),

        "Precision": precision_score(
            y_dev,
            pred,
            labels=CLASSES,
            average="macro",
            zero_division=0
        ),

        "Recall": recall_score(
            y_dev,
            pred,
            labels=CLASSES,
            average="macro",
            zero_division=0
        ),

        "Macro_F1": f1_score(
            y_dev,
            pred,
            labels=CLASSES,
            average="macro",
            zero_division=0
        )
    }

    group_scores = []

    for group in np.unique(dev_groups):

        mask = dev_groups == group

        score = f1_score(
            y_dev[mask],
            pred[mask],
            labels=CLASSES,
            average="macro",
            zero_division=0
        )

        row[f"F1_{group}"] = score

        group_scores.append(score)

    row["Mean_Group_F1"] = np.mean(group_scores)
    row["Worst_Group_F1"] = np.min(group_scores)
    row["Group_Gap"] = np.ptp(group_scores)

    results.append(row)
    dev_predictions[name] = probabilities

    print(
        f"{name:<48} "
        f"Accuracy={row['Accuracy']:.6f} | "
        f"Macro-F1={row['Macro_F1']:.6f}"
    )

    return row


def fit_evaluate(
    name,
    model,
    X,
    y,
    sample_weight=None,
    raw_features=False
):

    if sample_weight is None:

        model.fit(X, y)

    else:

        model.fit(
            X,
            y,
            sample_weight=sample_weight
        )

    assert np.array_equal(
        model.classes_,
        CLASSES
    )

    if raw_features:
        probabilities = model.predict_proba(X_dev)
    else:
        probabilities = model.predict_proba(X_dev_std)

    evaluate(name, probabilities)

    return model


def make_lr(C=1.0):

    return LogisticRegression(
        C=C,
        max_iter=3000,
        random_state=SEED
    )


def make_xgb():
    from xgboost import XGBClassifier

    return XGBClassifier(
        objective="multi:softprob",
        num_class=NUM_CLASSES,
        n_estimators=300,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        eval_metric="mlogloss",
        tree_method="hist",
        random_state=SEED,
        n_jobs=-1
    )


def noise_weights(p, gamma=1.0):

    return np.maximum(
        0.05,
        (1 - p) ** gamma
    )


def fit_filtered_lda(
    X,
    y,
    p,
    threshold=0.3,
    shrinkage=0.0
):

    mask = p < threshold

    if set(np.unique(y[mask])) != set(CLASSES):
        raise ValueError(
            "Missing class after noise filtering."
        )

    model = GaussianClassifier(
        shrinkage=shrinkage
    )

    model.fit(
        X[mask],
        y[mask]
    )

    return model

# 6. Baseline experiments

if RUN_EXPERIMENTS:

    print("\n========== Baseline Models ==========")

    fit_evaluate(
        "Random Forest",
        RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=2,
            random_state=SEED,
            n_jobs=-1
        ),
        X_train,
        y_train,
        raw_features=True
    )

    fit_evaluate(
        "XGBoost",
        make_xgb(),
        X_train,
        y_train,
        raw_features=True
    )

    fit_evaluate(
        "Logistic Regression",
        make_lr(),
        X_train_std,
        y_train
    )

    fit_evaluate(
        "LDA",
        LinearDiscriminantAnalysis(
            solver="lsqr",
            shrinkage="auto"
        ),
        X_train_std,
        y_train
    )

# 7. Noise-aware sample weighting

if RUN_EXPERIMENTS:

    print("\n========== Noise-aware Weighting ==========")

    for gamma in [0.5, 1.0, 2.0]:

        weights = noise_weights(
            noise_prob,
            gamma
        )

        fit_evaluate(
            f"Weighted XGBoost gamma={gamma}",
            make_xgb(),
            X_train,
            y_train,
            sample_weight=weights,
            raw_features=True
        )

        fit_evaluate(
            f"Weighted LR gamma={gamma}",
            make_lr(),
            X_train_std,
            y_train,
            sample_weight=weights
        )

        fit_evaluate(
            f"Weighted LDA gamma={gamma}",
            GaussianClassifier(
                shrinkage=0.1
            ),
            X_train_std,
            y_train,
            sample_weight=weights
        )

# 8. Noise-aware sample filtering

if RUN_EXPERIMENTS:

    print("\n========== Noise Filtering ==========")

    thresholds = [
        0.1,
        0.2,
        0.3,
        0.4,
        0.5,
        0.7
    ]

    for threshold in thresholds:

        mask = noise_prob < threshold

        if set(np.unique(y_train[mask])) != set(CLASSES):
            print("Skipped threshold:", threshold)
            continue

        row = {
            "Threshold": threshold,
            "Retained_Samples": int(mask.sum()),
            "Removed_Samples": int((~mask).sum()),
            "Retention_Ratio": mask.mean(),
            "Mean_Noise_Probability": noise_prob[mask].mean()
        }

        for c in CLASSES:

            row[f"Class_{c}_Samples"] = int(
                np.sum(mask & (y_train == c))
            )

        filter_statistics.append(row)

        fit_evaluate(
            f"Filtered LDA threshold={threshold}",
            LinearDiscriminantAnalysis(
                solver="lsqr",
                shrinkage="auto"
            ),
            X_train_std[mask],
            y_train[mask]
        )

        fit_evaluate(
            f"Filtered LR threshold={threshold}",
            make_lr(),
            X_train_std[mask],
            y_train[mask]
        )

        fit_evaluate(
            f"Filtered Gaussian LDA threshold={threshold}",
            GaussianClassifier(
                shrinkage=0.0
            ),
            X_train_std[mask],
            y_train[mask]
        )

# 9. Group-based out-of-fold label correction

if RUN_EXPERIMENTS:

    print("\n========== OOF Label Correction ==========")

    cv = StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=SEED
    )

    oof_probs = np.zeros(
        (len(X_train), NUM_CLASSES)
    )

    for fold, (tr_idx, val_idx) in enumerate(
        cv.split(
            X_train,
            y_train,
            train_groups
        )
    ):

        fold_scaler = StandardScaler()

        X_tr = fold_scaler.fit_transform(
            X_train[tr_idx]
        )

        X_val = fold_scaler.transform(
            X_train[val_idx]
        )

        fold_model = GaussianClassifier(
            shrinkage=0.1
        )

        fold_model.fit(
            X_tr,
            y_train[tr_idx],
            sample_weight=noise_weights(
                noise_prob[tr_idx]
            )
        )

        oof_probs[val_idx] = (
            fold_model.predict_proba(X_val)
        )

        print(
            f"OOF fold {fold + 1} completed."
        )

    assert np.allclose(
        oof_probs.sum(axis=1),
        1.0
    )

    oof_labels = oof_probs.argmax(axis=1)
    oof_confidence = oof_probs.max(axis=1)

    for noise_threshold in [0.5, 0.7]:

        for confidence_threshold in [0.8, 0.9]:

            correction_mask = (
                (noise_prob >= noise_threshold)
                & (oof_confidence >= confidence_threshold)
                & (oof_labels != y_train)
            )

            corrected_labels = y_train.copy()

            corrected_labels[correction_mask] = (
                oof_labels[correction_mask]
            )

            weights = noise_weights(noise_prob)

            weights[correction_mask] = (
                oof_confidence[correction_mask]
            )

            print(
                "Corrected samples:",
                correction_mask.sum()
            )

            fit_evaluate(
                f"Corrected LDA n={noise_threshold} "
                f"c={confidence_threshold}",
                GaussianClassifier(
                    shrinkage=0.1
                ),
                X_train_std,
                corrected_labels,
                sample_weight=weights
            )

            fit_evaluate(
                f"Corrected LR n={noise_threshold} "
                f"c={confidence_threshold}",
                make_lr(),
                X_train_std,
                corrected_labels,
                sample_weight=weights
            )

# 10. Leave-one-group-out soft label estimation

if RUN_EXPERIMENTS:

    print("\n========== Soft Label Estimation ==========")

    logo = LeaveOneGroupOut()

    soft_oof_probs = np.zeros(
        (len(X_train), NUM_CLASSES)
    )

    for fold, (tr_idx, val_idx) in enumerate(
        logo.split(
            X_train,
            y_train,
            train_groups
        )
    ):

        fold_scaler = StandardScaler()

        X_tr = fold_scaler.fit_transform(
            X_train[tr_idx]
        )

        X_val = fold_scaler.transform(
            X_train[val_idx]
        )

        model = fit_filtered_lda(
            X_tr,
            y_train[tr_idx],
            noise_prob[tr_idx],
            threshold=0.3
        )

        soft_oof_probs[val_idx] = (
            model.predict_proba(X_val)
        )

        print(
            f"Group fold {fold + 1} completed."
        )

    assert np.allclose(
        soft_oof_probs.sum(axis=1),
        1.0
    )

    initial_Q = (
        (1 - noise_prob[:, None]) * Y_train
        + noise_prob[:, None] * soft_oof_probs
    )

    soft_lda = GaussianClassifier(
        shrinkage=0.0
    )

    soft_lda.fit(
        X_train_std,
        initial_Q
    )

    evaluate(
        "Soft Label LDA",
        soft_lda.predict_proba(X_dev_std)
    )

# 11. Gaussian EM

def gaussian_em(
    X,
    initial_Q,
    shrinkage=0.0,
    max_iter=30,
    tol=1e-5
):

    Q = initial_Q.copy()

    model = GaussianClassifier(
        shrinkage=shrinkage
    )

    previous_ll = None

    for iteration in range(max_iter):

        # M-step
        model.fit(X, Q)

        # E-step
        scores = model.log_joint(X)

        log_likelihood = np.mean(
            logsumexp(scores, axis=1)
        )

        Q = softmax(
            scores,
            axis=1
        )

        if previous_ll is not None:

            if abs(
                log_likelihood - previous_ll
            ) < tol:

                break

        previous_ll = log_likelihood

    model.fit(X, Q)

    return model


if RUN_EXPERIMENTS:

    print("\n========== Gaussian EM ==========")

    em_model = gaussian_em(
        X_train_std,
        initial_Q,
        shrinkage=0.0
    )

    evaluate(
        "Gaussian EM",
        em_model.predict_proba(X_dev_std)
    )

# 12. Noise-guided soft label refinement

def noise_guided_refinement(
    X,
    Y,
    p,
    initial_Q,
    max_iter=30,
    damping=0.5,
    tol=1e-5
):

    Q = initial_Q.copy()

    model = GaussianClassifier(
        shrinkage=0.0
    )

    for iteration in range(max_iter):

        model.fit(X, Q)

        probabilities = model.predict_proba(X)

        target_Q = (
            (1 - p[:, None]) * Y
            + p[:, None] * probabilities
        )

        new_Q = (
            damping * Q
            + (1 - damping) * target_Q
        )

        change = np.mean(
            np.abs(new_Q - Q)
        )

        Q = new_Q

        if change < tol:
            break

    model.fit(X, Q)

    return model


if RUN_EXPERIMENTS:

    print("\n========== Noise-guided Refinement ==========")

    refined_model = noise_guided_refinement(
        X_train_std,
        Y_train,
        noise_prob,
        initial_Q
    )

    evaluate(
        "Noise-guided Soft LDA",
        refined_model.predict_proba(X_dev_std)
    )

# 13. Regularized QDA

if RUN_EXPERIMENTS:

    print("\n========== Regularized QDA ==========")

    for threshold in [0.2, 0.3]:

        mask = noise_prob < threshold

        for qda_mix in [0.25, 0.5, 1.0]:

            model = GaussianClassifier(
                shrinkage=0.01,
                covariance_type="classwise",
                qda_mix=qda_mix
            )

            fit_evaluate(
                f"Regularized QDA t={threshold} "
                f"mix={qda_mix}",
                model,
                X_train_std[mask],
                y_train[mask]
            )

# 14. Final model - Noise-aware Filtering and Weighted Ensemble

print("\n========== Final Model Training ==========")

lda_mask = noise_prob < LDA_THRESHOLD
lr_mask = noise_prob < LR_THRESHOLD

assert set(y_train[lda_mask]) == set(CLASSES)
assert set(y_train[lr_mask]) == set(CLASSES)

print("LDA filtering threshold:", LDA_THRESHOLD)
print("LDA retained samples:", lda_mask.sum())
print("LR filtering threshold:", LR_THRESHOLD)
print("LR retained samples:", lr_mask.sum())

# Filtered LDA
final_lda = GaussianClassifier(
    shrinkage=0.0
)

final_lda.fit(
    X_train_std[lda_mask],
    y_train[lda_mask]
)

lda_dev_probs = final_lda.predict_proba(
    X_dev_std
)

lda_test_probs = final_lda.predict_proba(
    X_test_std
)

evaluate(
    "Final Filtered LDA",
    lda_dev_probs
)

# Filtered and weighted logistic regression
final_lr = make_lr(C=LR_C)

final_lr.fit(
    X_train_std[lr_mask],
    y_train[lr_mask],
    sample_weight=noise_weights(
        noise_prob[lr_mask],
        gamma=1.0
    )
)

assert np.array_equal(
    final_lr.classes_,
    CLASSES
)

lr_dev_probs = final_lr.predict_proba(
    X_dev_std
)

lr_test_probs = final_lr.predict_proba(
    X_test_std
)

evaluate(
    "Final Filtered Weighted LR",
    lr_dev_probs
)

# Weighted probability fusion
final_dev_probs = (
    LDA_WEIGHT * lda_dev_probs
    + LR_WEIGHT * lr_dev_probs
)

final_test_probs = (
    LDA_WEIGHT * lda_test_probs
    + LR_WEIGHT * lr_test_probs
)

assert np.isfinite(final_dev_probs).all()
assert np.isfinite(final_test_probs).all()

assert np.allclose(
    final_dev_probs.sum(axis=1),
    1.0
)

assert np.allclose(
    final_test_probs.sum(axis=1),
    1.0
)

FINAL_MODEL_NAME = (
    "Noise-aware Filtering and Weighted Ensemble"
)

final_result = evaluate(
    FINAL_MODEL_NAME,
    final_dev_probs
)

final_dev_pred = CLASSES[
    final_dev_probs.argmax(axis=1)
]

final_test_pred = CLASSES[
    final_test_probs.argmax(axis=1)
]

# Save per-sample clean-development predictions for independent evaluation.
pd.DataFrame({
    "sample_id": dev["sample_id"],
    "group_id": dev["group_id"],
    "true_label": y_dev,
    "predicted_label": final_dev_pred
}).to_csv(OUTPUT_DIR / "dev_predictions.csv", index=False)

# 15. Save experimental results

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    "Macro_F1",
    ascending=False
).reset_index(drop=True)

results_df.to_csv(
    OUTPUT_DIR / "task2_experiments.csv",
    index=False
)

if filter_statistics:

    pd.DataFrame(filter_statistics).to_csv(
        OUTPUT_DIR / "filter_statistics.csv",
        index=False
    )

print("\n========== Experimental Results ==========")

print(
    results_df.to_string(index=False)
)

best_observed = results_df.iloc[0]

print(
    "\nHighest observed Macro-F1 model:",
    best_observed["Model"]
)

print(
    "Highest observed Macro-F1:",
    best_observed["Macro_F1"]
)

if best_observed["Macro_F1"] > final_result["Macro_F1"]:

    print(
        "Note: another comparison model achieved a "
        "higher development score. The fixed final "
        "model is retained for reproducibility."
    )

# 16. Group-wise evaluation

group_results = []

for group in np.unique(dev_groups):

    mask = dev_groups == group

    group_results.append({

        "Group": group,

        "Samples": int(mask.sum()),

        "Accuracy": accuracy_score(
            y_dev[mask],
            final_dev_pred[mask]
        ),

        "Macro_F1": f1_score(
            y_dev[mask],
            final_dev_pred[mask],
            labels=CLASSES,
            average="macro",
            zero_division=0
        )
    })

group_df = pd.DataFrame(group_results)

group_df.to_csv(
    OUTPUT_DIR / "group_results.csv",
    index=False
)

print("\n========== Group Evaluation ==========")

print(
    group_df.to_string(index=False)
)

# 17. Classification report

report = classification_report(
    y_dev,
    final_dev_pred,
    labels=CLASSES,
    output_dict=True,
    zero_division=0
)

report_df = pd.DataFrame(report).T

report_df.to_csv(
    OUTPUT_DIR / "classification_report.csv"
)

print("\n========== Classification Report ==========")

print(
    report_df.to_string()
)

# 18. Confusion matrix

cm = confusion_matrix(
    y_dev,
    final_dev_pred,
    labels=CLASSES
)

pd.DataFrame(
    cm,
    index=CLASSES,
    columns=CLASSES
).to_csv(
    OUTPUT_DIR / "confusion_matrix.csv"
)

plt.figure(figsize=(8, 6))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=CLASSES,
    yticklabels=CLASSES
)

plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.title("Confusion Matrix of Final Model")

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "confusion_matrix.png",
    dpi=300
)

plt.close()

# 19. Class-wise F1 visualization

class_f1 = f1_score(
    y_dev,
    final_dev_pred,
    labels=CLASSES,
    average=None,
    zero_division=0
)

plt.figure(figsize=(8, 5))

bars = plt.bar(
    CLASSES.astype(str),
    class_f1
)

plt.bar_label(
    bars,
    fmt="%.3f"
)

plt.ylim(0, 1.1)
plt.xlabel("Class")
plt.ylabel("F1 Score")
plt.title("Class-wise Classification Performance")

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "classwise_f1.png",
    dpi=300
)

plt.close()

# 20. Model comparison visualization

comparison_models = [
    "Random Forest",
    "XGBoost",
    "Logistic Regression",
    "Weighted XGBoost gamma=1.0",
    "LDA",
    "Weighted LDA gamma=2.0",
    "Filtered LDA threshold=0.3",
    "Corrected LDA n=0.5 c=0.8",
    "Gaussian EM",
    "Regularized QDA t=0.2 mix=0.25",
    "Soft Label LDA",
    "Noise-guided Soft LDA",
    "Final Filtered LDA",
    FINAL_MODEL_NAME
]

plot_df = results_df[
    results_df["Model"].isin(comparison_models)
].sort_values("Macro_F1")

plt.figure(figsize=(11, 8))

bars = plt.barh(
    plot_df["Model"],
    plot_df["Macro_F1"]
)

plt.bar_label(
    bars,
    fmt="%.4f",
    padding=3
)

plt.xlim(0, 1.1)
plt.xlabel("Macro-F1")
plt.title("Comparison of Classification Methods")

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "model_comparison.png",
    dpi=300
)

plt.close()

# 21. Generate final test predictions

assert test["sample_id"].is_unique
assert template["sample_id"].is_unique

assert set(test["sample_id"]) == set(
    template["sample_id"]
)

prediction_columns = [
    c for c in template.columns
    if c != "sample_id"
]

assert len(prediction_columns) == 1

prediction_column = prediction_columns[0]

prediction_map = pd.Series(
    final_test_pred,
    index=test["sample_id"]
)

submission = template.copy()

submission[prediction_column] = (
    submission["sample_id"]
    .map(prediction_map)
)

assert submission[prediction_column].notna().all()

submission[prediction_column] = (
    submission[prediction_column].astype(int)
)

assert len(submission) == len(test)

assert submission[prediction_column].isin(
    CLASSES
).all()

assert submission["sample_id"].equals(
    template["sample_id"]
)

assert submission.columns.equals(
    template.columns
)

submission_path = OUTPUT_DIR / "test_predictions.csv"

submission.to_csv(
    submission_path,
    index=False
)

# 22. Validate submission file

saved = pd.read_csv(submission_path)

assert len(saved) == len(template)

assert saved.columns.equals(
    template.columns
)

assert saved["sample_id"].equals(
    template["sample_id"]
)

assert saved["sample_id"].is_unique

assert not saved.isna().any().any()

assert saved[prediction_column].isin(
    CLASSES
).all()

print("\n========== Submission Validation ==========")

print("Number of predictions:", len(saved))

print(
    "Missing values:",
    saved.isna().sum().sum()
)

print(
    "Duplicate IDs:",
    saved["sample_id"].duplicated().sum()
)

print("\nPrediction distribution:")

print(
    saved[prediction_column]
    .value_counts()
    .sort_index()
)

# 23. Final summary

print("\n========== Final Summary ==========")
print("Final model:", FINAL_MODEL_NAME)
print("Accuracy:", final_result["Accuracy"])
print("Precision:", final_result["Precision"])
print("Recall:", final_result["Recall"])
print("Macro-F1:", final_result["Macro_F1"])
print( "Worst Group F1:",final_result["Worst_Group_F1"])
print("Group Gap:", final_result["Group_Gap"])
print("Total experiments:", len(results_df))
print("Results saved to:", OUTPUT_DIR)
print("Submission saved to:", submission_path)
print("All submission format checks passed.")
