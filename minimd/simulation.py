"""Simulation driver."""
from __future__ import annotations
from dataclasses import dataclass
from .system import System
from .forces import ForceField
from .observables import TrajectoryRecorder
import time

@dataclass
class Simulation:
    system: System
    forcefield: ForceField
    integrator: object

    def initialize_forces(self) -> None:
        self.system.forces, self.system.potential_energy, self.system.virial = self.forcefield.compute(self.system)

    def run(self, n_steps: int, recorder: TuajectoryRecorder | None = None, save_positions: bool = True) -> TrajectoryRecorder:
        if recorder is None:
            recorder = TrajectoryRecorder(stride=max(1, n_steps // 100))
        self.initialize_forces()
        dt = getattr(self.integrator, "dt")
        recorder.maybe_record(0, 0.0, self.system, save_positions=save_positions)
        start = time.perf_counter()
        for step in range(1, n_steps + 1):
            self.integrator.step(self.system, self.forcefield)
            recorder.maybe_record(step, step * dt, self.system, save_positions=save_positions)
            if step % 100000 == 0 and step > 0:
                elapsed = time.perf_counter() - start
                rate = step / elapsed
                remaining = (n_steps - step) / rate

                print(
                    f"{step:7d}/{n_steps} "
                    f"({100*step/n_steps:5.1f}%) "
                    f"ETA {remaining/60:6.1f} min"
                )

        return recorder
