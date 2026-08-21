"""Command-line runner for the recovered simulation package."""
from .engine import run_simulation
from .scenario import build_default_scenario


def main() -> None:
    history, population = run_simulation(build_default_scenario())
    peak_density = max(state.zone_densities["bottleneck"] for state in history)
    print(f"Recorded states: {len(history)}")
    print(f"Peak bottleneck density: {peak_density:.3f} persons/m²")
    print(
        f"Population: spawned={population.n_spawned}, "
        f"active={population.active.sum()}, exited={population.n_exited}"
    )


if __name__ == "__main__":
    main()
