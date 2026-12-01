from pathlib import Path
import argparse
import cratermaker as cm

ROOT = Path(__file__).resolve().parents[1]

parser = argparse.ArgumentParser()
parser.add_argument("rng_seed", type=int)
parser.add_argument("--csv", default="southpole_basins_psrs_inputsv2.csv")
parser.add_argument("--pix", type=int, default=750)
parser.add_argument("--radius", type=float, default=90)
parser.add_argument("--lon", type=float, default=40.0)
parser.add_argument("--lat", type=float, default=-88.096)
args = parser.parse_args()

input_csv = ROOT / "southpole_inputcsv" / args.csv
simdir = (
    ROOT / "simulation_directories"
    / f"realmoon_r{args.radius:g}_pix{args.pix}_{args.rng_seed:03d}"
)

sim = cm.Simulation(
    target="Moon",
    surface="hireslocal",
    morphology="realmoon",
    rng_seed=args.rng_seed,
    local_location=(args.lon, args.lat),
    local_radius=args.radius * 1000,
    pix=args.pix,
    do_counting=False,
    simdir=simdir,
    reset=True,
    ask_overwrite=False,
    quasimc_file=input_csv)

sim.largest_crater = 200000
sim.run(age=4310, time_interval=10)