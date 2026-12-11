"""Create a fully synthetic, grouped six-class dataset; no course rows are used."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FEATURES = [f"x{i:03d}" for i in range(160)]
FILENAMES = ("train_noisy.csv", "dev_clean.csv", "test.csv",
             "noise_score_template.csv", "prediction_template.csv")

def generate(out: Path, seed: int = 42):
    out = Path(out)
    if any((out / f).exists() for f in FILENAMES):
        raise FileExistsError(f"Refusing to overwrite an existing dataset in {out}")
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    means = rng.normal(0, 0.8, (6, 160))
    means[:, 36:] *= 0.15
    def split(prefix, groups, noisy=False, labeled=True):
        frames = []
        for g in range(groups):
            labels = np.tile(np.arange(6), 24)
            rng.shuffle(labels)
            x = means[labels] + rng.normal(0, 0.8, (len(labels), 160))
            x += rng.normal(0, 0.08, 160)
            df = pd.DataFrame(x, columns=FEATURES)
            df.insert(0, "group_id", f"{prefix}-group-{g:02d}")
            df.insert(0, "sample_id", [f"{prefix}-{g:02d}-{i:03d}" for i in range(len(labels))])
            if noisy:
                observed = labels.copy()
                corrupt = rng.choice(len(labels), round(0.35 * len(labels)), replace=False)
                observed[corrupt] = (observed[corrupt] + rng.integers(1, 6, len(corrupt))) % 6
                df["noisy_label"] = observed
            elif labeled:
                df["label"] = labels
            frames.append(df)
        return pd.concat(frames, ignore_index=True)
    train = split("demo-train", 10, noisy=True)
    dev = split("demo-dev", 2)
    test = split("demo-test", 2, labeled=False)
    for df, filename in zip((train, dev, test), FILENAMES[:3]):
        df.to_csv(out / filename, index=False)
    train[["sample_id"]].assign(noise_probability=0.0).to_csv(out / FILENAMES[3], index=False)
    test[["sample_id"]].assign(predicted_label=0).to_csv(out / FILENAMES[4], index=False)
    print(f"Synthetic data saved to {out}")

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir", type=Path, default=ROOT / "data" / "demo")
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    generate(a.output_dir, a.seed)
