"""Run preprocessing, noise estimation, final classification and evaluation."""
import argparse
from pathlib import Path
import os
import subprocess
import sys

ROOT = Path(__file__).resolve().parent

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "run")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--noise", type=Path, help="Optionally use precomputed noise scores instead of Task 1")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    data = args.data_dir.resolve()
    out = args.output_dir.resolve()
    expected = ["train_noisy.csv", "dev_clean.csv", "test.csv", "noise_score_template.csv", "prediction_template.csv"]
    missing = [name for name in expected if not (data / name).is_file()]
    if missing:
        parser.error(f"Missing data in {data}: {', '.join(missing)}. See data/README.md.")
    if out.exists() and any(out.iterdir()):
        parser.error(f"Choose an empty/new output directory to avoid overwriting: {out}")
    if args.noise and not args.noise.is_file():
        parser.error(f"Noise score file not found: {args.noise}")
    env = os.environ.copy()
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[key] = str(args.threads)
    env["MPLBACKEND"] = "Agg"
    def run(script, *flags):
        print(f"\n=== {script} ===", flush=True)
        subprocess.run([sys.executable, str(ROOT / script), *map(str, flags)], check=True, cwd=ROOT, env=env)
    run("preprocess.py", "--data-dir", data)
    noise = args.noise.resolve() if args.noise else out / "task1" / "train_noise_scores.csv"
    if not args.noise:
        run("task1.py", "--data-dir", data, "--output-dir", out / "task1", "--threads", args.threads)
    final = out / "task2"
    run("task2.py", "--final-only", "--data-dir", data, "--noise", noise, "--output-dir", final)
    run("evaluate.py", "--data-dir", data, "--noise", noise, "--predictions", final / "test_predictions.csv",
        "--dev", final / "dev_predictions.csv", "--output-dir", out / "evaluation")
    print(f"Completed. Results: {out}")

if __name__ == "__main__":
    main()
