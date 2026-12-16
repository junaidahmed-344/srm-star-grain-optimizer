"""Plot the burnback curve of one design.

    python scripts/burnback.py --x 0.5 1.5 1.5 8 40 0.8 --out burnback.png
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from srm_grain.geometry import burnback  # noqa: E402
from srm_grain.metrics import neutrality_sigma  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--x", type=float, nargs=6, required=True,
                    metavar=("wf", "r1", "r2", "N", "eta", "eps"))
    ap.add_argument("--out", default="burnback.png")
    a = ap.parse_args()
    w, Ab, ok = burnback(a.x)
    if not ok:
        sys.exit("design is geometrically infeasible")
    plt.figure(figsize=(8, 4.5))
    plt.plot(w, Ab / 1e6, lw=2)
    plt.xlabel("web burnt, w [mm]")
    plt.ylabel(r"burning area, $A_b$ [m$^2$]")
    plt.title(f"sigma = {neutrality_sigma(Ab):.4f}")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(a.out, dpi=150)
    print(f"saved {a.out}")


if __name__ == "__main__":
    main()
