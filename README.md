# MiniMD

A tiny, modular molecular dynamics engine for teaching and experimenting with 3D NVT simulations of:

1. an ideal gas, using a zero-force force field, and
2. a Lennard-Jones fluid with periodic boundary conditions.

The code is intentionally clear rather than optimized. The Lennard-Jones force is an `O(N^2)` pair loop, which is ideal for teaching but not production-scale simulation.

## Install

From this folder:

```bash
python -m pip install -e .
```

## Run examples

```bash
python examples/run_ideal_gas.py
python examples/run_lennard_jones.py
```

## Reduced units

The examples use Lennard-Jones reduced units:

- particle mass `m = 1`
- Boltzmann constant `kB = 1`
- Lennard-Jones `sigma = 1`
- Lennard-Jones `epsilon = 1`

Thus temperature, density, pressure, and time are dimensionless. For the ideal gas, the expected equation of state is approximately:

```text
P = rho T
```

Small finite-system deviations occur because the center-of-mass momentum is removed and because instantaneous pressure fluctuates.

## Package layout

```text
minimd/
  system.py        # System class, initialization helpers
  forces.py        # IdealGas and LennardJones force fields
  integrators.py   # VelocityVerlet and LangevinBAOAB
  observables.py   # temperature, pressure, RDF, recorder
  simulation.py    # simulation driver
  builders.py      # convenience constructors
examples/
  run_ideal_gas.py
  run_lennard_jones.py
```

## Minimal usage

```python
from minimd import make_fluid, LennardJones, LangevinBAOAB, Simulation, TrajectoryRecorder

system = make_fluid(n_particles=108, density=0.8, temperature=1.0, seed=1)
forcefield = LennardJones(epsilon=1.0, sigma=1.0, cutoff=2.5)
integrator = LangevinBAOAB(dt=0.002, temperature=1.0, gamma=1.0, seed=2)

sim = Simulation(system, forcefield, integrator)
rec = sim.run(n_steps=10_000, recorder=TrajectoryRecorder(stride=10), save_positions=False)
data = rec.as_dict()

print(data["temperature"].mean())
print(data["potential"].mean())
```

## Design notes

- Use `IdealGas()` for zero interactions.
- Use `LennardJones()` to turn on pair interactions.
- Use `LangevinBAOAB` for NVT sampling.
- Use `VelocityVerlet` for NVE tests.
- Orthorhombic periodic boundary conditions and the minimum-image convention are implemented.
- Pressure is computed from the virial expression `P = (2K + W)/(3V)`.

## Suggested exercises

- Verify that the ideal gas pressure scales as density times temperature.
- Compare NVE energy conservation using `VelocityVerlet` for the Lennard-Jones fluid.
- Plot the Lennard-Jones radial distribution function at different densities and temperatures.
- Add a neighbor list to improve the Lennard-Jones scaling.
