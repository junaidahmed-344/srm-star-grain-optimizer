<div align="center">

# Star-Grain SRM Optimiser

**Finding the flattest-burning star grain for a solid rocket motor, with closed-form burnback, an SVM screen and a genetic algorithm**

![python](https://img.shields.io/badge/python-3.9%2B-1f3b73)
![license](https://img.shields.io/badge/license-MIT-2a9d8f)
![tests](https://img.shields.io/badge/tests-pytest-e07b39)
![result](https://img.shields.io/badge/best%20%CF%83-0.0185-2a9d8f)

<img src="figures/burn_front.gif" width="90%">

<sub>Schematic 7-point star port. The flame front moves normal to the burning surface (Piobert's law), and its length times the grain length is the burning area, which sets the thrust.</sub>

<img src="figures/pipeline.png" width="95%">

</div>

---

## At a glance

<table>
<tr>
<td align="center" width="50%"><img src="figures/grain_cross_section.png" width="92%"><br><b>Star grain and burn fronts</b><br><sub>Fronts every 5 mm through the web</sub></td>
<td align="center" width="50%"><img src="figures/burnback_phases.png" width="100%"><br><b>Burnback of the optimised grain</b><br><sub>Four closed-form phases, σ = 0.0185</sub></td>
</tr>
<tr>
<td align="center"><img src="figures/svm_decision_map.png" width="100%"><br><b>SVM screen</b><br><sub>Near-neutral vs non-neutral designs, 0.96 CV accuracy</sub></td>
<td align="center"><img src="figures/ga_convergence.png" width="100%"><br><b>Genetic algorithm</b><br><sub>Best fitness per generation, 80 generations</sub></td>
</tr>
</table>

<p align="center"><img src="figures/parameter_sweep.png" width="85%"><br><sub>How the number of star points and the star-point angle change the burnback curve</sub></p>

## Problem statement

The thrust of a solid rocket motor follows its **burning surface area** $A_b(w)$ as the
flame front eats through the propellant web $w$. Many missions, including rocket-assisted
take-off (RATO) boosters for UAVs, want a **neutral** burn: nearly constant $A_b$, and therefore
nearly constant chamber pressure and thrust.

A star-perforated grain is described by six design variables, and the burnback is a
piecewise closed-form function of them. The design space is cheap to evaluate but non-convex,
with large infeasible regions. The goal of this project is to **find the star geometry whose
burnback is as flat as possible**, quickly and automatically.

## What this repository does

| Step | Module | What happens |
|---|---|---|
| 1 | `srm_grain/geometry.py` | Closed-form star-grain burnback in four phases (valley fillet, star flanks, arcs, sliver burn-out) with a geometric feasibility check |
| 2 | `srm_grain/metrics.py` | Neutrality metric $\sigma = \mathrm{std}(A_b / \overline{A_b})$ over the first 80 % of the web |
| 3 | `srm_grain/dataset.py` | Random sampling of the design space and labelling (near-neutral if $\sigma < 0.08$) |
| 4 | `srm_grain/classifier.py` | Scaled RBF support-vector classifier that screens designs |
| 5 | `srm_grain/ga.py` | Real-coded genetic algorithm (tournament selection, BLX-α crossover, bounded mutation, elitism) minimising $\sigma$ + SVM penalty |

### Design variables

| Symbol | Meaning | Range |
|---|---|---|
| `wf` | web fraction, web thickness $e_1 = w_f R$ | 0.40 – 0.60 |
| `r1` | star-tip fillet radius [mm] | 1 – 2 |
| `r2` | star-valley fillet radius [mm] | 1 – 2 |
| `N` | number of star points (integer) | 6 – 12 |
| `eta` | star-point half angle [deg] | 20 – 60 |
| `epsilon` | angular fraction of a sector taken by a point | 0.60 – 0.95 |

Outer radius $R = 60$ mm and length $L = 850$ mm are fixed defaults (change them in
`geometry.py` or pass `R`, `L` to `burnback`).

## Highlights

Results below come from running the scripts in this repository with the default seeds.

- The physics model evaluates one design in about 4 ms, so a full 80-generation GA run with a
  population of 40 (about 3,200 evaluations) took 16 s when we re-ran it for this README.
- The SVM screen reaches **0.96 five-fold cross-validated accuracy** in separating near-neutral
  from non-neutral designs (2,000 samples, 18 % labelled near-neutral).
- The GA finds a grain with **σ = 0.0185** over the operating zone. For comparison, the best of
  2,000 random designs has σ = 0.0276 and the median random design has σ = 0.117.

In the burnback plot above, the sudden drop at the end of phase 3 is physical: it is the moment the circular arc of the
burning surface concentric with the case reaches the case wall and disappears at once.

## Quick start

```bash
git clone https://github.com/junaidahmed-344/srm-star-grain-optimizer.git
cd srm-star-grain-optimizer
python -m pip install -r requirements.txt

python scripts/train_classifier.py          # dataset + SVM  -> models/
python scripts/optimize.py                  # GA             -> results/best_design.json
python scripts/make_figures.py              # all figures    -> figures/
python scripts/burnback.py --x 0.5 1.5 1.5 8 40 0.8   # one design
python -m pytest -q                         # unit tests
```

## Repository layout

```
srm-star-grain-optimizer/
├── srm_grain/
│   ├── geometry.py        # StarGrain: feasibility check + 4-phase perimeter, burnback()
│   ├── metrics.py         # neutrality sigma over the operating zone
│   ├── dataset.py         # random designs + labels
│   ├── classifier.py      # StandardScaler + RBF SVC
│   └── ga.py              # real-coded GA with SVM penalty
├── scripts/
│   ├── train_classifier.py
│   ├── optimize.py
│   ├── burnback.py        # burnback of one design from the command line
│   └── make_figures.py    # every figure and the burn-front GIF
├── models/                # dataset.csv, srm_svc.joblib
├── results/               # best_design.json / .csv
├── tests/                 # pytest unit tests
└── figures/
```

## Changes from the first research version

- Phase boundaries use `<=`, so no web distance falls between phases with $A_b = 0$.
- `N` stays an integer throughout sampling, crossover and mutation.
- Infeasible geometries are detected explicitly instead of producing NaNs.
- The SVM is a `StandardScaler` + `SVC` pipeline, so the scaling used in training is always
  applied at prediction time.
- The GA gained crossover, tournament selection, elitism and cached fitness values.
- All random numbers come from seeded generators, so every run is reproducible.

## Limitations and next steps

- $A_b(w)$ is purely geometric. Coupling it to a 0-D ballistics model (Saint-Robert burn-rate
  law, nozzle throat) would turn σ into a real thrust-flatness objective.
- End burning, erosive burning and grain deformation are not modelled.
- Natural extensions: multi-objective GA (volumetric loading vs neutrality), and a surrogate
  of the thrust curve to replace the classifier.

## Reference

The four-phase star-grain burnback relations follow the analytical star-grain geometry
literature. **Add the exact citation of the paper these equations were taken from here.**

## Author

**Junaid Ahmed**, Mechanical Engineer.
GitHub: [junaidahmed-344](https://github.com/junaidahmed-344)

Released under the MIT License.
