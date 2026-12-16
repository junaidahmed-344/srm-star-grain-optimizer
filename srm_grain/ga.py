"""Real-coded genetic algorithm for neutral-burning star grains.

Fitness (minimised) = sigma(Ab) + penalty * [SVM predicts "not neutral"].
Operators: tournament selection, BLX-alpha crossover (uniform swap for the
integer N), Gaussian-like bounded mutation and elitism.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .dataset import BOUNDS, INT_GENES, sample_designs
from .geometry import burnback
from .metrics import neutrality_sigma

INFEASIBLE = 1e6


@dataclass
class GAConfig:
    pop_size: int = 40
    n_gens: int = 80
    cx_prob: float = 0.7
    mut_prob: float = 1 / 6
    mut_scale: float = 0.10
    blx_alpha: float = 0.5
    tournament_k: int = 3
    n_elite: int = 2
    penalty: float = 0.5
    op_fraction: float = 0.8
    seed: int = 42


@dataclass
class GAResult:
    best_x: np.ndarray
    best_fitness: float
    best_sigma: float
    history_best: list = field(default_factory=list)
    history_mean: list = field(default_factory=list)


def _clip(x: np.ndarray) -> np.ndarray:
    for j, (lo, hi) in enumerate(BOUNDS):
        x[j] = np.clip(x[j], lo, hi)
        if j in INT_GENES:
            x[j] = round(x[j])
    return x


def fitness(x, model=None, penalty: float = 0.5, op_fraction: float = 0.8):
    _, Ab, ok = burnback(x)
    if not ok or not np.any(Ab > 0):
        return INFEASIBLE, INFEASIBLE
    sigma = neutrality_sigma(Ab, op_fraction)
    pen = 0.0
    if model is not None and int(model.predict(np.asarray(x, float).reshape(1, -1))[0]) != 1:
        pen = penalty
    return sigma + pen, sigma


def run_ga(cfg: GAConfig = GAConfig(), model=None, verbose: bool = True) -> GAResult:
    rng = np.random.default_rng(cfg.seed)
    pop = sample_designs(cfg.pop_size, rng)
    scores = np.array([fitness(x, model, cfg.penalty, cfg.op_fraction) for x in pop])

    hist_best, hist_mean = [], []
    for gen in range(cfg.n_gens):
        order = np.argsort(scores[:, 0])
        new = [pop[i].copy() for i in order[:cfg.n_elite]]

        def tournament():
            idx = rng.choice(cfg.pop_size, cfg.tournament_k, replace=False)
            return pop[idx[np.argmin(scores[idx, 0])]].copy()

        while len(new) < cfg.pop_size:
            p1, p2 = tournament(), tournament()
            c1, c2 = p1.copy(), p2.copy()
            if rng.random() < cfg.cx_prob:
                for j in range(len(BOUNDS)):
                    if j in INT_GENES:
                        if rng.random() < 0.5:
                            c1[j], c2[j] = p2[j], p1[j]
                    else:
                        d = abs(p1[j] - p2[j])
                        lo = min(p1[j], p2[j]) - cfg.blx_alpha * d
                        hi = max(p1[j], p2[j]) + cfg.blx_alpha * d
                        c1[j], c2[j] = rng.uniform(lo, hi), rng.uniform(lo, hi)
            for c in (c1, c2):
                for j, (lo, hi) in enumerate(BOUNDS):
                    if rng.random() < cfg.mut_prob:
                        if j in INT_GENES:
                            c[j] = rng.integers(int(lo), int(hi) + 1)
                        else:
                            c[j] += rng.uniform(-1, 1) * cfg.mut_scale * (hi - lo)
                new.append(_clip(c))
        pop = np.array(new[:cfg.pop_size])
        scores = np.array([fitness(x, model, cfg.penalty, cfg.op_fraction) for x in pop])

        feas = scores[:, 0] < INFEASIBLE
        hist_best.append(float(scores[:, 0].min()))
        hist_mean.append(float(scores[feas, 0].mean()) if feas.any() else INFEASIBLE)
        if verbose and (gen % 10 == 0 or gen == cfg.n_gens - 1):
            print(f"gen {gen:3d} | best fitness {hist_best[-1]:.5f} | mean {hist_mean[-1]:.5f}")

    i = int(np.argmin(scores[:, 0]))
    return GAResult(pop[i], float(scores[i, 0]), float(scores[i, 1]), hist_best, hist_mean)
