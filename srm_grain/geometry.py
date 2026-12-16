"""Analytical burnback of a star-perforated grain.

The grain is a cylinder of outer radius ``R`` and length ``L`` with an
``N``-point star port. Burning proceeds normal to every exposed surface
(Piobert's law), so the port perimeter ``S(w)`` is a closed-form function
of the burnt web distance ``w``. The burning area is ``Ab(w) = S(w) * L``
(ends inhibited).

Design vector (same order everywhere in this package)::

    [wf, r1, r2, N, eta_deg, epsilon]

    wf       web fraction, web thickness e1 = wf * R          [-]
    r1       fillet radius at the star-point tip               [mm]
    r2       fillet radius at the star-valley root             [mm]
    N        number of star points (integer)                   [-]
    eta_deg  star-point half angle                             [deg]
    epsilon  angular fraction of each sector taken by a point  [-]

The burnback is split into four phases separated by the web distances
``r2``, ``e_star`` and ``e1``; phase 4 is sliver burn-out until the
flame front reaches the case at ``Rm``.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

FIXED_R = 60.0   # default outer grain radius [mm]
FIXED_L = 850.0  # default grain length [mm]


@dataclass(frozen=True)
class StarGrain:
    """Derived geometry of one star-grain design."""

    wf: float
    r1: float
    r2: float
    N: int
    eta_deg: float
    epsilon: float
    R: float = FIXED_R
    L: float = FIXED_L

    @classmethod
    def from_vector(cls, x, R: float = FIXED_R, L: float = FIXED_L) -> "StarGrain":
        wf, r1, r2, N, eta_deg, epsilon = x
        return cls(float(wf), float(r1), float(r2), int(round(N)),
                   float(eta_deg), float(epsilon), R, L)

    # --- derived quantities -------------------------------------------------
    @property
    def eta(self) -> float:
        return np.deg2rad(self.eta_deg)

    @property
    def e1(self) -> float:
        """Web thickness [mm]."""
        return self.wf * self.R

    @property
    def psi(self) -> float:
        """Half-angle of the star point [rad]."""
        return np.pi / self.N * self.epsilon

    @property
    def l(self) -> float:
        """Distance from the grain axis to the star-point fillet centre [mm]."""
        return self.R - self.e1 - self.r1

    @property
    def e_star(self) -> float:
        """Web distance at which the straight star flanks vanish [mm]."""
        return self.l * np.sin(self.psi) / np.cos(self.eta) - self.r1

    @property
    def Rm(self) -> float:
        """Web distance at final burn-out of the slivers [mm]."""
        return np.sqrt(self.R**2 + self.l**2 - 2 * self.R * self.l * np.cos(self.psi))

    def is_feasible(self) -> bool:
        """True when the closed-form phases are geometrically consistent."""
        return (self.l > 0) and (self.e_star > 0) and (self.Rm > self.r1) \
            and (self.r2 < self.l) and (self.N >= 3)

    # --- perimeter ----------------------------------------------------------
    def perimeter(self, w: float) -> float:
        """Burning perimeter S(w) [mm] at web distance ``w`` [mm]."""
        N, l, r1, r2 = self.N, self.l, self.r1, self.r2
        eps, psi, eta = self.epsilon, self.psi, self.eta
        pi_N = np.pi / N
        zeta = np.pi / 2 - eta

        if w <= r2:                                   # phase 1: valley fillet
            S = 2 * N * ((l + r1 + w) * (1 - eps) * pi_N
                         + (r1 + w) * (psi + np.pi / 2 - eta)
                         + l * np.sin(psi) / np.sin(eta)
                         - r1 / np.tan(eta)
                         - r2 * np.tan(zeta)
                         + (r2 - w) * zeta)
        elif w <= self.e_star:                        # phase 2: star flanks
            S = 2 * N * ((l + r1 + w) * (1 - eps) * pi_N
                         + (r1 + w) * (psi + np.pi / 2 - eta)
                         + l * np.sin(psi) / np.sin(eta)
                         - (r1 + w) / np.tan(eta))
        elif w <= self.e1:                            # phase 3: arcs
            arg = np.clip(l / (w + r1) * np.sin(psi), -1.0, 1.0)
            S = 2 * N * (l * (1 - eps) * pi_N
                         + (r1 + w) * (pi_N + np.arcsin(arg)))
        else:                                         # phase 4: sliver burn-out
            C = 1 + ((w + r1) / l) ** 2 - (self.R / l) ** 2
            D = 2 * (w + r1) / l
            v1 = np.clip(C / D, -1.0, 1.0)
            v2 = np.clip(np.sin(psi) / ((w + r1) / l), -1.0, 1.0)
            S = 2 * N * (w + r1) * (np.arccos(v1) - np.arccos(v2) - np.pi / 2 + psi)
            S = max(S, 0.0)
        return float(S)


def burnback(x, n: int = 1000, R: float = FIXED_R, L: float = FIXED_L):
    """Burning area history of design ``x``.

    Returns
    -------
    w : ndarray, shape (n,)   web distance burnt [mm]
    Ab : ndarray, shape (n,)  burning surface area [mm^2]
    feasible : bool           False when the geometry is inconsistent
                              (then ``Ab`` is all zeros)
    """
    g = StarGrain.from_vector(x, R, L)
    if not g.is_feasible():
        return np.linspace(0.0, 1.0, n), np.zeros(n), False
    dw = (g.Rm - g.r1) / n
    w = dw * np.arange(1, n + 1)
    Ab = np.array([g.perimeter(wi) for wi in w]) * g.L
    return w, Ab, True
