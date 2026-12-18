from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import pandas as pd
import cratermaker as cm

ROOT = Path(__file__).resolve().parents[1]
NAME = "10-1-000838"

df = pd.read_csv(
    ROOT / "catalogues" / "CraterHostsforPSRuniques_v2_reprojected.csv")
row = df.loc[df["CRATER_ID"] == NAME].iloc[0]

diameter = float(row["diam_m"])
location = (float(row["longitude"]), float(row["latitude"]))

sim = cm.Simulation(
    surface="datasurface",
    local_location=location,
    local_radius=2 * diameter,
    simdir=ROOT / "simulation_directories" / "shoemaker_test",
    reset=True,
    ask_overwrite=False,
    dem_file_list=[ROOT / "Barker_LOLA_tifs" / "LDEM_60S_240MPP_ADJ.TIF"])

crater = cm.Crater(
    name=NAME,
    diameter=diameter,
    location=location)

measurement = sim.surface.measure_morphometry(
    crater,
    use_tags=False,
    update_crater=False)

measurement.plot(
    plotfile=ROOT / "plots" / "shoemaker_default_fit.png")