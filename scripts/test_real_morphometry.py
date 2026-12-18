from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import cratermaker as cm

ROOT = Path(__file__).resolve().parents[1]

df = pd.read_csv(
    ROOT / "catalogues" / "CraterHostsforPSRuniques_v2_reprojected.csv")

row = df.loc[df["CRATER_ID"] == "10-1-000838"].iloc[0]

diameter = float(row["diam_m"])
location = (float(row["longitude"]), float(row["latitude"]))

sim = cm.Simulation(
    target="Moon",
    surface="datasurface",
    morphology="basicmoon",
    local_location=location,
    local_radius=2 * diameter,
    simdir=ROOT / "simulation_directories" / "shoemaker_doc_test",
    reset=True,
    ask_overwrite=False,
    dem_file_list=[
        str(ROOT / "Barker_LOLA_tifs" / "LDEM_60S_240MPP_ADJ.TIF")])

crater = cm.Crater(
    diameter=diameter,
    location=location)

fit_crater = sim.surface.measure_morphometry(
    crater,
    use_tags=False)

print(fit_crater)
print(f"Converged: {fit_crater.converged}")

fig, (ax_map, ax_prof) = plt.subplots(
    1, 2, figsize=(14, 5), layout="constrained")

sim.surface.local.plot(
    plot_style="hillshade",
    variable_name="face_elevation",
    ax=ax_map,
    show=False,
    save=False,
    close_when_done=False,
    label="Shoemaker crater")

fit_crater.plot(ax=ax_prof)
fig.savefig(
    ROOT / "plots" / "shoemaker_doc_test.png",
    dpi=300, bbox_inches="tight")

plt.close(fig)