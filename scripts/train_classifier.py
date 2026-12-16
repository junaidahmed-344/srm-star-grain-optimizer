"""Generate a labelled design set and train the SVM screen.

    python scripts/train_classifier.py --n 2000 --out models/srm_svc.joblib
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from srm_grain.classifier import save_classifier, train_classifier  # noqa: E402
from srm_grain.dataset import PARAM_NAMES, generate_dataset  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, default=2000, help="number of random designs")
    ap.add_argument("--threshold", type=float, default=0.08, help="sigma threshold for 'neutral'")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="models/srm_svc.joblib")
    ap.add_argument("--csv", default="models/dataset.csv", help="also save the dataset")
    a = ap.parse_args()

    X, y, sigma = generate_dataset(a.n, a.threshold, seed=a.seed)
    feasible = np.isfinite(sigma)
    print(f"{a.n} designs, {feasible.sum()} feasible, {y.sum()} labelled near-neutral "
          f"(sigma < {a.threshold})")
    model, acc = train_classifier(X, y)
    print(f"5-fold cross-validated accuracy: {acc:.3f}")
    save_classifier(model, a.out)
    Path(a.csv).parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(a.csv, np.column_stack([X, sigma, y]), delimiter=",",
               header=",".join(PARAM_NAMES + ["sigma", "label"]), comments="")
    print(f"saved model -> {a.out}, data -> {a.csv}")


if __name__ == "__main__":
    main()
