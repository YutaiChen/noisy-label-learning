"""Task 1: estimate training-label error probabilities with grouped OOF predictions."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import solve
from scipy.optimize import minimize
from scipy.special import softmax
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits

from preprocess import (
    BASE_DIR,
    DATA_DIR,
    N_CLASSES,
    RANDOM_STATE,
    build_preprocessor,
    get_cv,
    get_features,
)


CLASSES = np.arange(N_CLASSES)
NOISE_RATE = 0.35
N_SIMULATIONS = 30
UNIFORM_CHANNEL = np.full((N_CLASSES, N_CLASSES), NOISE_RATE / (N_CLASSES - 1))
np.fill_diagonal(UNIFORM_CHANNEL, 1 - NOISE_RATE)
STRUCTURED_DESTINATIONS = np.array([1, 2, 1, 4, 3, 3])
METHODS = (
    "logistic_self_confidence",
    "logistic_margin",
    "lda_self_confidence",
    "extra_trees_self_confidence",
    "forward_uniform",
    "forward_structured",
    "gaussian_em_structured",
    "forward_em_ensemble",
)


def group_splits(splitter, x, labels, groups):
    """Check that every held-out row is scored once using disjoint groups."""
    seen = np.zeros(len(labels), dtype=int)
    for fit, held_out in splitter.split(x, labels, groups):
        if np.intersect1d(groups[fit], groups[held_out]).size:
            raise ValueError("The fit and held-out folds share groups.")
        if not np.array_equal(np.unique(labels[fit]), CLASSES):
            raise ValueError("A fit fold is missing a class.")
        seen[held_out] += 1
        yield fit, held_out
    if not np.all(seen == 1):
        raise ValueError("Each row must be held out exactly once.")


def logistic_model():
    return make_pipeline(build_preprocessor(), LogisticRegression(C=0.1, max_iter=500))


def estimate_channel(x, labels, groups):
    """Estimate P(observed=j | clean=k) inside an outer training fold."""
    inner = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=RANDOM_STATE)
    probabilities = np.empty((len(labels), N_CLASSES))
    for fit, held_out in group_splits(inner, x, labels, groups):
        probabilities[held_out] = logistic_model().fit(x[fit], labels[fit]).predict_proba(x[held_out])

    prediction = probabilities.argmax(axis=1)
    margin = probabilities.max(axis=1) - np.sort(probabilities, axis=1)[:, -2]
    counts = 16 * UNIFORM_CHANNEL.copy()
    for label in CLASSES:
        candidates = np.flatnonzero(prediction == label)
        size = max(40, int(np.ceil(0.22 * len(candidates))))
        anchors = candidates[np.argsort(-margin[candidates], kind="stable")[:size]]
        counts[label] += np.bincount(labels[anchors], minlength=N_CLASSES)
    return counts / counts.sum(axis=1, keepdims=True)


def fit_forward_model(x, labels, channel):
    design = np.column_stack([x, np.ones(len(x))])
    observed_channel = channel.T[labels]
    ridge = 0.005
    shape = (design.shape[1], N_CLASSES)

    def objective(flat_weights):
        weights = flat_weights.reshape(shape)
        clean = softmax(design @ weights, axis=1)
        joint = clean * observed_channel
        observed = joint.sum(axis=1, keepdims=True)
        loss = -np.log(observed).mean() + 0.5 * ridge * np.square(weights[:-1]).sum()
        gradient = design.T @ (clean - joint / observed) / len(x)
        gradient[:-1] += ridge * weights[:-1]
        return loss, gradient.ravel()

    result = minimize(
        objective, np.zeros(np.prod(shape)), jac=True, method="L-BFGS-B",
        options={"maxiter": 600, "ftol": 1e-8, "gtol": 2e-5},
    )
    if not result.success:
        raise RuntimeError(f"Forward model optimization failed: {result.message}")
    return result.x.reshape(shape)


def fit_gaussian_model(x, labels, channel):
    """Fit a tied-covariance Gaussian model with latent clean labels and fixed noise."""
    responsibility = np.eye(N_CLASSES)[labels]
    second_moment = x.T @ x
    identity = np.eye(x.shape[1])
    observed_channel = channel.T[labels]
    shrinkage = 0.05
    for _ in range(80):
        count = responsibility.sum(axis=0)
        means = (responsibility.T @ x) / count[:, None]
        covariance = (second_moment - means.T @ (means * count[:, None])) / len(x)
        covariance = (1 - shrinkage) * covariance + shrinkage * identity
        coefficients = solve(covariance, means.T, assume_a="pos")
        intercept = np.log(count / len(x)) - 0.5 * (means.T * coefficients).sum(axis=0)

        joint = softmax(x @ coefficients + intercept, axis=1) * observed_channel
        updated = joint / joint.sum(axis=1, keepdims=True)
        if np.max(np.abs(updated - responsibility)) < 1e-5:
            break
        responsibility = updated
    return coefficients, intercept


def posterior_errors(clean, channel):
    """Return one error probability per possible observed label in each row."""
    return np.clip(1 - clean * channel.diagonal() / (clean @ channel), 0, 1)


def fit_fold(x, labels, groups, evaluation_x, threads):
    scale = build_preprocessor().fit(x)
    scaled_x = scale.transform(x)
    scaled_eval = scale.transform(evaluation_x)
    channel = estimate_channel(x, labels, groups)

    logistic = LogisticRegression(C=0.1, max_iter=500)
    lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage=0.10)
    trees = ExtraTreesClassifier(
        n_estimators=160, min_samples_leaf=4, n_jobs=threads, random_state=RANDOM_STATE,
    )
    logistic_p = logistic.fit(scaled_x, labels).predict_proba(scaled_eval)
    lda_p = lda.fit(scaled_x, labels).predict_proba(scaled_eval)
    trees_p = trees.fit(x, labels).predict_proba(evaluation_x)
    scores = {
        "logistic_self_confidence": 1 - logistic_p,
        "lda_self_confidence": 1 - lda_p,
        "extra_trees_self_confidence": 1 - trees_p,
    }
    second_best = np.sort(logistic_p, axis=1)[:, [-2]]
    best = logistic_p.max(axis=1, keepdims=True)
    best_alternative = np.where(logistic_p == best, second_best, best)
    scores["logistic_margin"] = (1 + best_alternative - logistic_p) / 2
    class_probs = {
        "logistic_self_confidence": logistic_p,
        "logistic_margin": logistic_p,
        "lda_self_confidence": lda_p,
        "extra_trees_self_confidence": trees_p,
    }

    for name, matrix in (("forward_uniform", UNIFORM_CHANNEL), ("forward_structured", channel)):
        weights = fit_forward_model(scaled_x, labels, matrix)
        clean = softmax(scaled_eval @ weights[:-1] + weights[-1], axis=1)
        class_probs[name] = clean
        scores[name] = posterior_errors(clean, matrix)

    coefficients, intercept = fit_gaussian_model(scaled_x, labels, channel)
    clean = softmax(scaled_eval @ coefficients + intercept, axis=1)
    class_probs["gaussian_em_structured"] = clean
    scores["gaussian_em_structured"] = posterior_errors(clean, channel)
    class_probs["forward_em_ensemble"] = (class_probs["forward_structured"] + clean) / 2
    scores["forward_em_ensemble"] = (scores["forward_structured"] + scores["gaussian_em_structured"]) / 2
    return scores, class_probs, channel


def simulation_labels(clean_labels, scenario):
    """Create reproducible proxy label errors without changing the development features."""
    rng = np.random.default_rng(RANDOM_STATE)
    count = round(NOISE_RATE * len(clean_labels))
    for _ in range(N_SIMULATIONS):
        corrupt = rng.choice(len(clean_labels), count, replace=False)
        simulated = clean_labels.copy()
        original = clean_labels[corrupt]
        alternatives = (original + rng.integers(1, N_CLASSES, size=count)) % N_CLASSES
        if scenario == "structured":
            dominant = rng.random(count) < 0.80
            alternatives[dominant] = STRUCTURED_DESTINATIONS[original[dominant]]
        simulated[corrupt] = alternatives
        yield simulated, simulated != clean_labels


def evaluate_proxy(dev_scores, dev_class_probs, dev_labels):
    rows = np.arange(len(dev_labels))
    records = []
    for scenario in ("uniform", "structured"):
        simulations = list(simulation_labels(dev_labels, scenario))
        for name in METHODS:
            ap, precision, brier = [], [], []
            for observed, is_error in simulations:
                score = dev_scores[name][rows, observed]
                top = np.argsort(-score, kind="stable")[:is_error.sum()]
                ap.append(average_precision_score(is_error, score))
                precision.append(is_error[top].mean())
                brier.append(np.square(score - is_error).mean())
            records.append({
                "method": name,
                "scenario": scenario,
                "simulations": N_SIMULATIONS,
                "ap_mean": np.mean(ap),
                "ap_std": np.std(ap, ddof=1),
                "precision_at_35pct": np.mean(precision),
                "brier_mean": np.mean(brier),
                "dev_class_macro_f1": f1_score(
                    dev_labels, dev_class_probs[name].argmax(axis=1),
                    labels=CLASSES, average="macro", zero_division=0,
                ),
            })
    return pd.DataFrame.from_records(records)


def make_submission(train, template, scores):
    expected_columns = ["sample_id", "noise_probability"]
    if list(template.columns) != expected_columns:
        raise ValueError(f"Expected template columns {expected_columns}.")
    if not np.isfinite(scores).all() or not ((0 <= scores) & (scores <= 1)).all():
        raise ValueError("Noise probabilities must be finite and in [0, 1].")
    by_id = pd.Series(scores, index=train["sample_id"])
    template_ids = pd.Index(template["sample_id"])
    if (
        not by_id.index.is_unique or not template_ids.is_unique
        or by_id.index.hasnans or template_ids.hasnans
        or len(by_id) != len(template_ids) or not template_ids.isin(by_id.index).all()
    ):
        raise ValueError("Training and template sample IDs must be identical and unique.")
    return template.assign(noise_probability=by_id.reindex(template_ids).to_numpy())


def run(data_dir, output_dir, threads):
    train = pd.read_csv(data_dir / "train_noisy.csv", dtype={"sample_id": str})
    dev = pd.read_csv(data_dir / "dev_clean.csv")
    template = pd.read_csv(data_dir / "noise_score_template.csv", dtype={"sample_id": str})
    x, dev_x = get_features(train), get_features(dev)
    labels, dev_labels = train["noisy_label"].to_numpy(), dev["label"].to_numpy()
    groups = train["group_id"].to_numpy()
    if not np.isin(labels, CLASSES).all() or not np.isin(dev_labels, CLASSES).all():
        raise ValueError("Task 1 labels must be integers from 0 to 5.")
    labels, dev_labels = labels.astype(int), dev_labels.astype(int)
    if np.intersect1d(groups, dev["group_id"]).size:
        raise ValueError("Training and development groups must be disjoint.")

    oof = {name: np.full(len(train), np.nan) for name in METHODS}
    dev_scores = {name: [] for name in METHODS}
    dev_class_probs = {name: [] for name in METHODS}
    channels = []
    with threadpool_limits(limits=threads):
        for fold, (fit, held_out) in enumerate(group_splits(get_cv(), x, labels, groups), 1):
            print(f"Fold {fold}: fit={len(fit)}, held out={len(held_out)}, group overlap=0", flush=True)
            eval_x = np.concatenate((x[held_out], dev_x))
            scores, probabilities, channel = fit_fold(x[fit], labels[fit], groups[fit], eval_x, threads)
            channels.append(channel)
            boundary = len(held_out)
            for name in METHODS:
                oof[name][held_out] = scores[name][np.arange(boundary), labels[held_out]]
                dev_scores[name].append(scores[name][boundary:])
                dev_class_probs[name].append(probabilities[name][boundary:])

    dev_scores = {name: np.mean(values, axis=0) for name, values in dev_scores.items()}
    dev_class_probs = {name: np.mean(values, axis=0) for name, values in dev_class_probs.items()}
    metrics = evaluate_proxy(dev_scores, dev_class_probs, dev_labels)
    ranking = metrics.groupby("method")[["ap_mean", "brier_mean"]].mean()
    ranking = ranking.sort_values(["ap_mean", "brier_mean"], ascending=[False, True])
    selected = ranking.index[0]
    submission = make_submission(train, template, oof[selected])

    records_dir = output_dir / "outputs"
    records_dir.mkdir(parents=True, exist_ok=True)
    submission_path = output_dir / "train_noise_scores.csv"
    submission.to_csv(submission_path, index=False, float_format="%.8f")
    metrics.assign(selected=metrics["method"] == selected).to_csv(
        records_dir / "task1_experiments.csv", index=False, float_format="%.8f",
    )
    print("\nMean estimated transition matrix (rows: clean, columns: observed)")
    print(np.round(np.mean(channels, axis=0), 4))
    print("\nProxy validation (mean of uniform and structured scenarios)")
    print(ranking.to_string(float_format=lambda value: f"{value:.4f}"))
    print(f"\nSelected {selected}; score mean={oof[selected].mean():.4f}; wrote {len(submission)} rows to {submission_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=BASE_DIR / "outputs" / "task1")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    run(args.data_dir, args.output_dir, args.threads)
