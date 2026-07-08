"""Force-field components."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from .system import System


class ForceField:
    """Abstract force-field interface."""
    def compute(self, system: System) -> tuple[np.ndarray, float, float]:
        raise NotImplementedError


@dataclass
class IdealGas(ForceField):
    """Zero-force, zero-potential ideal gas."""
    def compute(self, system: System) -> tuple[np.ndarray, float, float]:
        return np.zeros_like(system.positions), 0.0, 0.0


@dataclass
class LennardJones(ForceField):
    """Pairwise Lennard-Jones interactions in reduced units.

    U(r) = 4 epsilon [(sigma/r)^12 - (sigma/r)^6]

    Uses O(N^2) loops for clarity. Suitable for teaching/small systems.
    The potential is shifted to zero at the cutoff by default.
    """

    epsilon: float = 1.0
    sigma: float = 1.0
    cutoff: float = 2.5
    shift: bool = True

    def compute(self, system: System) -> tuple[np.ndarray, float, float]:
        if system.box is None and system.periodic:
            raise ValueError("Periodic Lennard-Jones requires a box")

        n = system.n_particles
        forces = np.zeros_like(system.positions)
        potential = 0.0
        virial = 0.0
        rc = self.cutoff * self.sigma
        rc2 = rc * rc

        e_shift = 0.0
        if self.shift:
            sr2c = (self.sigma * self.sigma) / rc2
            sr6c = sr2c**3
            e_shift = 4.0 * self.epsilon * (sr6c**2 - sr6c)

        for i in range(n - 1):
            for j in range(i + 1, n):
                rij = system.positions[i] - system.positions[j]
                if system.periodic and system.box is not None:
                    rij -= system.box * np.rint(rij / system.box)
                r2 = float(np.dot(rij, rij))
                if r2 < rc2 and r2 > 1e-14:
                    sr2 = (self.sigma * self.sigma) / r2
                    sr6 = sr2**3
                    sr12 = sr6**2
                    pair_energy = 4.0 * self.epsilon * (sr12 - sr6) - e_shift
                    # F_vec = 24 eps / r^2 * (2 sr12 - sr6) * r_vec
                    fij = (24.0 * self.epsilon / r2) * (2.0 * sr12 - sr6) * rij
                    forces[i] += fij
                    forces[j] -= fij
                    potential += pair_energy
                    virial += float(np.dot(rij, fij))
        return forces, float(potential), float(virial)

@dataclass
class LennardJonesVectorized(ForceField):
    epsilon: float = 1.0
    sigma: float = 1.0
    cutoff: float = 2.5
    shift: bool = True

    def compute(self, system: System) -> tuple[np.ndarray, float, float]:
        pos = system.positions
        n = system.n_particles
        box = system.box

        rij = pos[:, None, :] - pos[None, :, :]

        if system.periodic and box is not None:
            rij -= box * np.rint(rij / box)

        r2 = np.sum(rij * rij, axis=-1)

        rc = self.cutoff * self.sigma
        rc2 = rc * rc

        mask = (r2 < rc2) & (r2 > 1e-14)

        sr2 = np.zeros_like(r2)
        sr2[mask] = (self.sigma * self.sigma) / r2[mask]

        sr6 = sr2**3
        sr12 = sr6**2

        pair_energy = np.zeros_like(r2)
        pair_energy[mask] = 4.0 * self.epsilon * (sr12[mask] - sr6[mask])

        if self.shift:
            sr2c = (self.sigma * self.sigma) / rc2
            sr6c = sr2c**3
            e_shift = 4.0 * self.epsilon * (sr6c**2 - sr6c)
            pair_energy[mask] -= e_shift

        force_scalar = np.zeros_like(r2)
        force_scalar[mask] = (
            24.0 * self.epsilon / r2[mask]
            * (2.0 * sr12[mask] - sr6[mask])
        )

        fij = force_scalar[:, :, None] * rij

        forces = np.sum(fij, axis=1)

        potential = 0.5 * np.sum(pair_energy)
        virial = 0.5 * np.sum(np.sum(rij * fij, axis=-1))

        return forces, float(potential), float(virial)
