"""Convenience constructors for common toy systems."""
from __future__ import annotations
import numpy as np
from .system import System, cubic_lattice, random_positions, maxwell_boltzmann_velocities


def make_fluid(
    n_particles: int = 108,
    density: float = 0.8,
    temperature: float = 1.0,
    mass: float = 1.0,
    lattice: bool = True,
    seed: int | None = 123,
) -> System:
    """Create a cubic periodic fluid in Lennard-Jones reduced units."""
    rng = np.random.default_rng(seed)
    box_length = (n_particles / density) ** (1.0 / 3.0)
    if lattice:
        positions = cubic_lattice(n_particles, box_length)
    else:
        positions = random_positions(n_particles, box_length, rng)
    masses = np.full(n_particles, mass, dtype=float)
    velocities = maxwell_boltzmann_velocities(n_particles, temperature, masses, rng)
    system = System(positions=positions, velocities=velocities, masses=masses, box=np.array([box_length] * 3), periodic=True)
    system.remove_center_of_mass_momentum()
    return system
