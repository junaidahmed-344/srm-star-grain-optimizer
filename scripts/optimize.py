"""Run the SVM-assisted genetic algorithm and report the best grain.

    python scripts/optimize.py --model models/srm_svc.joblib --gens 80 --pop 40
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from srm_grain.classifier import load_classifier  # noqa: E402
from srm_grain.dataset import PARAM_NAMES  # noqa: E402
from srm_grain.ga import GAConfig, run_ga  # noqa: E402
from srm_grain.geometry import StarGrain, burnback  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="models/srm_svc.joblib",
                    help="trained SVM (omit the file to run without the screen)")
    ap.add_argument("--pop", type=int, default=40)
    ap.add_argument("--gens", type=int, default=80)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="results/best_design.json")
    a = ap.parse_args()

    model = load_classifier(a.model) if Path(a.model).exists() else None
    if model is None:
        print("no SVM model found - running the plain GA")
    res = run_ga(GAConfig(pop_size=a.pop, n_gens=a.gens, seed=a.seed), model)

    g = StarGrain.from_vector(res.best_x)
    w, Ab, _ = burnback(res.best_x)
    summary = {
        "design": {k: float(v) for k, v in zip(PARAM_NAMES, res.best_x)},
        "sigma": res.best_sigma,
        "fitness": res.best_fitness,
        "web_thickness_mm": g.e1,
        "Ab_max_mm2": float(Ab.max()),
        "Ab_mean_operating_mm2": float(Ab[: int(0.8 * Ab.size)].mean()),
    }
    print(json.dumps(summary, indent=2))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({**summary, "history_best": res.history_best}, indent=2))
    np.savetxt(Path(a.out).with_suffix(".csv"), np.column_stack([w, Ab]), delimiter=",",
               header="w_mm,Ab_mm2", comments="")


if __name__ == "__main__":
    main()
