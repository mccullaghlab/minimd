"""Core data structures for MiniMD."""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional
import numpy as np

Array = np.ndarray


@dataclass
class System:
    """A simple periodic-particle system in reduced units by default.

    Attributes
    ----------
    positions : (N, 3) float array
        Cartesian coordinates.
    velocities : (N, 3) float array
        Cartesian velocities.
    masses : (N,) float array
        Particle masses.
    box : (3,) float array
        Orthorhombic box lengths. Use periodic=True for minimum-image PBC.
    periodic : bool
        Whether to wrap positions and use periodic boundary conditions.
    """

    positions: Array
    velocities: Array
    masses: Array
    box: Optional[Array] = None
    periodic: bool = True
    forces: Array = field(init=False)
    potential_energy: float = field(default=0.0, init=False)
    virial: float = field(default=0.0, init=False)

    def __post_init__(self) -> None:
        self.positions = np.asarray(self.positions, dtype=float)
        self.velocities = np.asarray(self.velocities, dtype=float)
        self.masses = np.asarray(self.masses, dtype=float)
        if self.positions.ndim != 2 or self.positions.shape[1] != 3:
            raise ValueError("positions must have shape (N, 3)")
        if self.velocities.shape != self.positions.shape:
            raise ValueError("velocities must have the same shape as positions")
        if self.masses.shape != (self.positions.shape[0],):
            raise ValueError("masses must have shape (N,)")
        if self.box is not None:
            self.box = np.asarray(self.box, dtype=float)
            if self.box.shape != (3,):
                raise ValueError("box must have shape (3,)")
        self.forces = np.zeros_like(self.positions)
        self.wrap()

    @property
    def n_particles(self) -> int:
        return self.positions.shape[0]

    @property
    def volume(self) -> float:
        if self.box is None:
            raise ValueError("Cannot compute volume without a box")
        return float(np.prod(self.box))

    @property
    def kinetic_energy(self) -> float:
        return float(0.5 * np.sum(self.masses[:, None] * self.velocities**2))

    @property
    def temperature(self) -> float:
        # Removes center-of-mass momentum, so dof = 3N - 3.
        dof = max(1, 3 * self.n_particles - 3)
        return float(2.0 * self.kinetic_energy / dof)

    def wrap(self) -> None:
        if self.periodic and self.box is not None:
            self.positions %= self.box

    def remove_center_of_mass_momentum(self) -> None:
        total_mass = np.sum(self.masses)
        v_com = np.sum(self.masses[:, None] * self.velocities, axis=0) / total_mass
        self.velocities -= v_com


def maxwell_boltzmann_velocities(
    n_particles: int,
    temperature: float,
    masses: Array | float = 1.0,
    rng: Optional[np.random.Generator] = None,
) -> Array:
    """Draw velocities from the Maxwell-Boltzmann distribution with kB=1."""
    rng = np.random.default_rng() if rng is None else rng
    masses = np.full(n_particles, masses, dtype=float) if np.isscalar(masses) else np.asarray(masses, dtype=float)
    sigma = np.sqrt(temperature / masses)[:, None]
    velocities = rng.normal(0.0, sigma, size=(n_particles, 3))
    velocities -= np.mean(velocities, axis=0)  # good default for finite systems
    return velocities


def cubic_lattice(n_particles: int, box_length: float) -> Array:
    """Place particles on a simple cubic lattice inside a cubic box."""
    n_side = int(np.ceil(n_particles ** (1.0 / 3.0)))
    grid = np.linspace(0, box_length, n_side, endpoint=False) + 0.5 * box_length / n_side
    xyz = np.array(np.meshgrid(grid, grid, grid, indexing="ij")).reshape(3, -1).T
    return xyz[:n_particles].copy()


def random_positions(n_particles: int, box_length: float, rng: Optional[np.random.Generator] = None) -> Array:
    rng = np.random.default_rng() if rng is None else rng
    return rng.uniform(0.0, box_length, size=(n_particles, 3))
