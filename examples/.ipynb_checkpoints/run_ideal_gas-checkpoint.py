"""Run a 3D NVT ideal-gas simulation with Langevin dynamics."""
import numpy as np
import matplotlib.pyplot as plt
from minimd import make_fluid, IdealGas, LangevinBAOAB, Simulation, TrajectoryRecorder


def main():
    system = make_fluid(n_particles=108, density=0.2, temperature=1.0, seed=1)
    sim = Simulation(
        system=system,
        forcefield=IdealGas(),
        integrator=LangevinBAOAB(dt=0.005, temperature=1.0, gamma=1.0, seed=2),
    )
    rec = sim.run(n_steps=1_000_000, recorder=TrajectoryRecorder(stride=20), save_positions=False)
    data = rec.as_dict()

    print(f"Mean T: {data['temperature'][200:].mean():.3f}")
    print(f"Mean P: {data['pressure'][200:].mean():.3f}")
    print(f"Ideal gas expected P = rho*T = {system.n_particles/system.volume:.3f}")

    kinetic = np.asarray(data["kinetic"])

    cumavg = np.cumsum(kinetic) / np.arange(1, len(kinetic) + 1)

    plt.figure()
    plt.plot(data["time"], cumavg)
    plt.axhline(1.5*108, linestyle="--")
    plt.xlabel("time")
    plt.ylabel("average kinetic energy")
    plt.title("Ideal gas NVT")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
