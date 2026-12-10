from pathlib import Path

import cratermaker as cm

ROOT = Path(__file__).resolve().parents[1]
rng_seed = 1010
csv = "southpole_basins_psrs_inputsv2.csv"
resolution = 250
radius = 150
lon = 40.0
lat = -88.096

input_csv = ROOT / "southpole_inputcsv" / csv
simdir = (
    ROOT
    / "simulation_directories"
    / f"local_qmc_test_r{radius:g}_resolution{resolution}"
)

sim = cm.Simulation(
    target="Moon",
    surface="hireslocal",
    morphology="realmoon",
    seed=rng_seed,
    local_location=(lon, lat),
    local_radius=radius * 1000,
    resolution=resolution,
    do_counting=False,
    overwrite=True,
    simdir="sp_test2",
    save_actions="default",
    quasimc_file=input_csv,
)

sim.largest_crater = 200000
sim.run(time_start=4310.0, time_end=4100.0, n_intervals=10)
