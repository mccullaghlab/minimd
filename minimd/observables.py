"""Observable calculations and trajectory recording."""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np
from .system import System


def instantaneous_pressure(system: System, temperature: float | None = None) -> float:
    """Compute pressure from kinetic term plus virial for 3D periodic systems.

    P = (2 K + virial) / (3 V). For an ideal gas this reduces to N T / V,
    apart from finite-size choices about center-of-mass removal.
    """
    if system.box is None:
        raise ValueError("Pressure requires a periodic box")
    return float((2.0 * system.kinetic_energy + system.virial) / (3.0 * system.volume))


def radial_distribution_function(positions: np.ndarray, box: np.ndarray, r_max: float, n_bins: int) -> tuple[np.ndarray, np.ndarray]:
    """Compute g(r) from one configuration using minimum-image PBC."""
    n = positions.shape[0]
    dr = r_max / n_bins
    edges = np.linspace(0.0, r_max, n_bins + 1)
    hist = np.zeros(n_bins, dtype=float)
    for i in range(n - 1):
        for j in range(i + 1, n):
            rij = positions[i] - positions[j]
            rij -= box * np.rint(rij / box)
            r = np.linalg.norm(rij)
            if r < r_max:
                hist[int(r / dr)] += 2.0
    r = 0.5 * (edges[:-1] + edges[1:])
    shell_vol = (4.0 / 3.0) * np.pi * (edges[1:]**3 - edges[:-1]**3)
    rho = n / np.prod(box)
    g = hist / (n * rho * shell_vol)
    return r, g


@dataclass
class TrajectoryRecorder:
    stride: int = 10
    times: list[float] = field(default_factory=list)
    temperatures: list[float] = field(default_factory=list)
    kinetic: list[float] = field(default_factory=list)
    potential: list[float] = field(default_factory=list)
    total: list[float] = field(default_factory=list)
    pressure: list[float] = field(default_factory=list)
    positions: list[np.ndarray] = field(default_factory=list)

    def maybe_record(self, step: int, time: float, system: System, save_positions: bool = False) -> None:
        if step % self.stride != 0:
            return
        self.times.append(time)
        self.temperatures.append(system.temperature)
        self.kinetic.append(system.kinetic_energy)
        self.potential.append(system.potential_energy)
        self.total.append(system.kinetic_energy + system.potential_energy)
        if system.box is not None:
            self.pressure.append(instantaneous_pressure(system))
        if save_positions:
            self.positions.append(system.positions.copy())

    def as_dict(self) -> dict[str, np.ndarray]:
        out = {
            "time": np.asarray(self.times),
            "temperature": np.asarray(self.temperatures),
            "kinetic": np.asarray(self.kinetic),
            "potential": np.asarray(self.potential),
            "total": np.asarray(self.total),
        }
        if self.pressure:
            out["pressure"] = np.asarray(self.pressure)
        if self.positions:
            out["positions"] = np.asarray(self.positions)
        return out
