"""Time integration and thermostatting."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from .system import System
from .forces import ForceField


@dataclass
class VelocityVerlet:
    """NVE velocity-Verlet integrator."""
    dt: float

    def step(self, system: System, forcefield: ForceField) -> None:
        inv_m = 1.0 / system.masses[:, None]
        system.velocities += 0.5 * self.dt * system.forces * inv_m
        system.positions += self.dt * system.velocities
        system.wrap()
        system.forces, system.potential_energy, system.virial = forcefield.compute(system)
        system.velocities += 0.5 * self.dt * system.forces * inv_m


@dataclass
class LangevinBAOAB:
    """BAOAB Langevin integrator for canonical/NVT sampling.

    Reduced units assume kB = 1. The friction gamma has units of 1/time.
    """
    dt: float
    temperature: float
    gamma: float = 1.0
    seed: int | None = None

    def __post_init__(self) -> None:
        self.rng = np.random.default_rng(self.seed)

    def step(self, system: System, forcefield: ForceField) -> None:
        dt = self.dt
        inv_m = 1.0 / system.masses[:, None]

        # B: half kick
        system.velocities += 0.5 * dt * system.forces * inv_m
        # A: half drift
        system.positions += 0.5 * dt * system.velocities
        system.wrap()
        # O: Ornstein-Uhlenbeck velocity update
        c = np.exp(-self.gamma * dt)
        noise_scale = np.sqrt((1.0 - c * c) * self.temperature / system.masses)[:, None]
        system.velocities = c * system.velocities + noise_scale * self.rng.normal(size=system.velocities.shape)
        # A: half drift
        system.positions += 0.5 * dt * system.velocities
        system.wrap()
        # update forces
        system.forces, system.potential_energy, system.virial = forcefield.compute(system)
        # B: half kick
        system.velocities += 0.5 * dt * system.forces * inv_m
