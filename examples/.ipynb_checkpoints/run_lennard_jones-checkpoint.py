"""Run a 3D NVT Lennard-Jones fluid simulation with Langevin dynamics."""
import numpy as np
import matplotlib.pyplot as plt
from minimd import (
    make_fluid,
    LennardJones,
    LangevinBAOAB,
    Simulation,
    TrajectoryRecorder,
    radial_distribution_function,
)


def main():
    system = make_fluid(n_particles=108, density=0.8, temperature=1.0, seed=3)
    sim = Simulation(
        system=system,
        forcefield=LennardJones(epsilon=1.0, sigma=1.0, cutoff=2.5, shift=True),
        integrator=LangevinBAOAB(dt=0.002, temperature=1.0, gamma=1.0, seed=4),
    )
    rec = sim.run(n_steps=50_000, recorder=TrajectoryRecorder(stride=50), save_positions=True)
    data = rec.as_dict()

    equil = 200
    print(f"Mean T: {data['temperature'][equil:].mean():.3f}")
    print(f"Mean U/N: {(data['potential'][equil:]/system.n_particles).mean():.3f}")
    print(f"Mean P: {data['pressure'][equil:].mean():.3f}")

    plt.figure()
    plt.plot(data["time"], data["temperature"], label="T")
    plt.axhline(1.0, linestyle="--", label="target")
    plt.xlabel("time")
    plt.ylabel("temperature")
    plt.title("Lennard-Jones NVT")
    plt.legend()
    plt.tight_layout()
    plt.show()

    plt.figure()
    plt.plot(data["time"], data["potential"] / system.n_particles)
    plt.xlabel("time")
    plt.ylabel("potential energy / particle")
    plt.title("Lennard-Jones potential energy")
    plt.tight_layout()
    plt.show()

    # Average g(r) over saved post-equilibration frames.
    r_max = min(system.box) / 2.0
    gs = []
    for xyz in data["positions"][equil::5]:
        r, g = radial_distribution_function(xyz, system.box, r_max=r_max, n_bins=80)
        gs.append(g)
    g_mean = np.mean(gs, axis=0)

    plt.figure()
    plt.plot(r, g_mean)
    plt.xlabel("r")
    plt.ylabel("g(r)")
    plt.title("Lennard-Jones radial distribution function")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
