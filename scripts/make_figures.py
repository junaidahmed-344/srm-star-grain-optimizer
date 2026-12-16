"""Regenerate every figure in figures/ (needs a trained model and a GA run).

    python scripts/train_classifier.py && python scripts/optimize.py
    python scripts/make_figures.py
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from srm_grain.classifier import load_classifier  # noqa: E402
from srm_grain.geometry import StarGrain, burnback  # noqa: E402
from srm_grain.metrics import neutrality_sigma  # noqa: E402

FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
NAVY, ORANGE, TEAL, GREY = "#1f3b73", "#e07b39", "#2a9d8f", "#8d99ae"


def star_polygon(N, r_tip, r_valley, n_per=2):
    ang = np.linspace(0, 2 * np.pi, 2 * N, endpoint=False)
    r = np.where(np.arange(2 * N) % 2 == 0, r_tip, r_valley)
    return np.column_stack([r * np.cos(ang + np.pi / 2), r * np.sin(ang + np.pi / 2)])


def fig_cross_section():
    """Schematic cross-section and burn-front propagation (polygon star, Piobert's law)."""
    from shapely.geometry import Point, Polygon
    R = 60.0
    port = Polygon(star_polygon(7, 36, 16))
    case = Point(0, 0).buffer(R, 256)
    fig, ax = plt.subplots(figsize=(5.6, 5.6))
    ax.add_patch(plt.Circle((0, 0), R + 3, color="#444", zorder=0))
    ax.add_patch(plt.Circle((0, 0), R, color="#f4d7b5", zorder=1))
    cmap = plt.get_cmap("autumn")
    for k, w in enumerate([0, 5, 10, 15, 20, 26]):
        front = port.buffer(w, 64).intersection(case)
        geoms = getattr(front, "geoms", [front])
        for gm in geoms:
            x, y = gm.exterior.xy
            ax.plot(x, y, color=cmap(k / 6), lw=2 if k == 0 else 1.3, zorder=3)
    x, y = port.exterior.xy
    ax.fill(x, y, color="white", zorder=2)
    ax.annotate("", xy=(0, R), xytext=(0, 0), arrowprops=dict(arrowstyle="<->", color=NAVY))
    ax.text(2, R / 2, "R", color=NAVY, fontsize=13)
    ax.text(0, -R - 12, "propellant (tan) • star port (white) • burn fronts every 5 mm",
            ha="center", fontsize=9)
    ax.set_xlim(-R - 8, R + 8); ax.set_ylim(-R - 16, R + 8)
    ax.set_aspect("equal"); ax.axis("off")
    ax.set_title("Star grain: the flame front moves normal to the surface")
    fig.tight_layout(); fig.savefig(FIG / "grain_cross_section.png", dpi=170); plt.close(fig)


def fig_burnback_phases(x):
    g = StarGrain.from_vector(x)
    w, Ab, _ = burnback(x)
    fig, ax = plt.subplots(figsize=(8, 4.4))
    edges = [0, g.r2, g.e_star, g.e1, w[-1]]
    names = ["1 valley fillet", "2 star flanks", "3 arcs", "4 sliver"]
    cols = ["#dbe7f5", "#fde6d2", "#d8f0ec", "#eeeeee"]
    for a, b, n, c in zip(edges[:-1], edges[1:], names, cols):
        ax.axvspan(a, b, color=c, lw=0)
        ax.text((a + b) / 2, Ab.max() / 1e6 * 1.03, n, ha="center", fontsize=9, rotation=0)
    ax.plot(w, Ab / 1e6, color=NAVY, lw=2.2)
    k = int(0.8 * w.size)
    ax.axvline(w[k], color=GREY, ls="--", lw=1)
    ax.text(w[k], Ab.max() / 1e6 * 0.4, " 80 % of web:\n end of operating zone", fontsize=8, color=GREY)
    ax.set_xlabel("web burnt, w [mm]"); ax.set_ylabel(r"burning area $A_b$ [m$^2$]")
    ax.set_ylim(0, Ab.max() / 1e6 * 1.12)
    ax.set_title(f"Burnback of the optimised design (sigma = {neutrality_sigma(Ab):.4f})")
    fig.tight_layout(); fig.savefig(FIG / "burnback_phases.png", dpi=170); plt.close(fig)


def fig_parameter_sweep():
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    base = [0.5, 1.5, 1.5, 8, 40, 0.8]
    for N, c in zip([6, 8, 10, 12], plt.cm.viridis(np.linspace(0, 0.9, 4))):
        x = base.copy(); x[3] = N
        w, Ab, _ = burnback(x)
        axes[0].plot(w, Ab / 1e6, color=c, lw=2, label=f"N = {N}")
    axes[0].set_title("Effect of number of star points")
    for eta, c in zip([25, 35, 45, 55], plt.cm.plasma(np.linspace(0, 0.85, 4))):
        x = base.copy(); x[4] = eta
        w, Ab, _ = burnback(x)
        axes[1].plot(w, Ab / 1e6, color=c, lw=2, label=f"eta = {eta}°")
    axes[1].set_title("Effect of star-point angle")
    for ax in axes:
        ax.set_xlabel("web burnt, w [mm]"); ax.set_ylabel(r"$A_b$ [m$^2$]")
        ax.legend(frameon=False); ax.grid(alpha=0.25)
    fig.tight_layout(); fig.savefig(FIG / "parameter_sweep.png", dpi=170); plt.close(fig)


def fig_decision_map(model):
    """SVM decision regions in the (wf, eta) plane, other genes fixed."""
    wf = np.linspace(0.40, 0.60, 120)
    eta = np.linspace(20, 60, 120)
    WF, ET = np.meshgrid(wf, eta)
    fixed = dict(r1=1.5, r2=1.5, N=8, eps=0.8)
    Xg = np.column_stack([WF.ravel(), np.full(WF.size, fixed["r1"]), np.full(WF.size, fixed["r2"]),
                          np.full(WF.size, fixed["N"]), ET.ravel(), np.full(WF.size, fixed["eps"])])
    pred = model.predict(Xg).reshape(WF.shape)
    sig = np.array([neutrality_sigma(burnback(x)[1]) for x in Xg]).reshape(WF.shape)
    fig, ax = plt.subplots(figsize=(6.8, 5))
    cs = ax.contourf(WF, ET, sig, levels=20, cmap="RdYlGn_r")
    fig.colorbar(cs, ax=ax, label="true sigma (physics model)")
    ax.contour(WF, ET, pred, levels=[0.5], colors="k", linewidths=2)
    ax.contour(WF, ET, sig, levels=[0.08], colors="white", linewidths=1.5, linestyles="--")
    ax.set_xlabel("web fraction wf"); ax.set_ylabel("star-point angle eta [deg]")
    ax.set_title("SVM boundary (black) vs true sigma = 0.08 (white)\n"
                 "slice at r1 = r2 = 1.5 mm, N = 8, epsilon = 0.8", fontsize=10)
    fig.tight_layout(); fig.savefig(FIG / "svm_decision_map.png", dpi=170); plt.close(fig)


def fig_convergence(hist):
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(hist, color=ORANGE, lw=2.2)
    ax.set_xlabel("generation"); ax.set_ylabel("best fitness (sigma + penalty)")
    ax.set_title("Genetic-algorithm convergence"); ax.grid(alpha=0.25)
    fig.tight_layout(); fig.savefig(FIG / "ga_convergence.png", dpi=170); plt.close(fig)


def fig_pipeline():
    fig, ax = plt.subplots(figsize=(12, 2.4))
    ax.axis("off")
    boxes = [("Random designs\n[wf, r1, r2, N, eta, eps]", NAVY),
             ("Analytical burnback\nAb(w), 4 phases", TEAL),
             ("Neutrality metric\nsigma = std(Ab/mean)", TEAL),
             ("SVM screen\n(neutral / not)", ORANGE),
             ("Genetic algorithm\nselection, BLX, mutation", ORANGE),
             ("Optimal grain\n+ burnback curve", NAVY)]
    bw, gap = 0.135, 0.032
    xs = 0.01 + np.arange(len(boxes)) * (bw + gap)
    for (t, c), x in zip(boxes, xs):
        ax.add_patch(FancyBboxPatch((x, 0.22), bw, 0.56, boxstyle="round,pad=0.0,rounding_size=0.03",
                                    fc=c, ec="none", alpha=0.95, transform=ax.transAxes))
        ax.text(x + bw / 2, 0.5, t, ha="center", va="center", color="white", fontsize=9,
                transform=ax.transAxes)
    for x in xs[:-1]:
        ax.annotate("", xy=(x + bw + gap - 0.004, 0.5), xytext=(x + bw + 0.004, 0.5),
                    xycoords="axes fraction",
                    arrowprops=dict(arrowstyle="-|>", color="#333", lw=1.5))
    fig.tight_layout(); fig.savefig(FIG / "pipeline.png", dpi=170); plt.close(fig)


def fig_burn_animation(n_frames=40):
    """Animated burn-front of a schematic 7-point star port (Piobert's law).

    Left: the flame front, an inward-normal offset of the port, clipped by the case.
    Right: the front's perimeter inside the propellant, which is proportional to the
    burning area and hence to thrust. Computed with shapely, not the analytical model.
    """
    from matplotlib.animation import FuncAnimation, PillowWriter
    from shapely.geometry import Point, Polygon
    R = 60.0
    port = Polygon(star_polygon(7, 36, 16))
    case = Point(0, 0).buffer(R, 256)
    ws = np.linspace(0, 28, n_frames)
    per = []
    for w in ws:
        burnt = port.buffer(w, 64)
        per.append(burnt.boundary.intersection(case).length)
    per = np.array(per)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.6, 4.4),
                                 gridspec_kw={"width_ratios": [1, 1.25]})

    def draw(i):
        a1.clear(); a2.clear()
        a1.add_patch(plt.Circle((0, 0), R + 3, color="#444"))
        a1.add_patch(plt.Circle((0, 0), R, color="#f4d7b5"))
        burnt = port.buffer(ws[i], 64).intersection(case)
        for gm in getattr(burnt, "geoms", [burnt]):
            x, y = gm.exterior.xy
            a1.fill(x, y, color="white")
            a1.plot(x, y, color=ORANGE, lw=2)
        a1.set_xlim(-R - 6, R + 6); a1.set_ylim(-R - 6, R + 6)
        a1.set_aspect("equal"); a1.axis("off")
        a1.set_title(f"web burnt w = {ws[i]:4.1f} mm", fontsize=11)
        a2.plot(ws, per / per[0], color=GREY, lw=1.5)
        a2.plot(ws[: i + 1], per[: i + 1] / per[0], color=NAVY, lw=2.4)
        a2.plot(ws[i], per[i] / per[0], "o", color=ORANGE, ms=9)
        a2.set_xlabel("web burnt, w [mm]")
        a2.set_ylabel("burning perimeter / initial")
        a2.set_ylim(0, 1.15 * per.max() / per[0])
        a2.set_title("Burning area follows the front", fontsize=11)
        fig.tight_layout()

    anim = FuncAnimation(fig, draw, frames=n_frames)
    anim.save(FIG / "burn_front.gif", writer=PillowWriter(fps=8), dpi=90)
    plt.close(fig)


if __name__ == "__main__":
    res = json.loads((ROOT / "results/best_design.json").read_text())
    best = list(res["design"].values())
    model = load_classifier(ROOT / "models/srm_svc.joblib")
    fig_pipeline(); fig_cross_section(); fig_burnback_phases(best)
    fig_parameter_sweep(); fig_decision_map(model); fig_convergence(res["history_best"])
    fig_burn_animation()
    print("figures written to", FIG)
