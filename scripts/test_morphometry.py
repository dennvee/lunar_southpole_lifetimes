from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import cratermaker as cm

diameter = 1000
radius = diameter / 2
location = (0.0, 0.0)
rim_height = 40
K_increment = 250

output_csv = f"morphometry_vs_K_rim_{rim_height}m.csv"
profile_dir = Path(f"profiles_rim_{rim_height}m")
profile_dir.mkdir(exist_ok=True)

sim = cm.Simulation(
    simdir=f"sim_rim_{rim_height}m",
    surface="hireslocal",
    morphology="basicmoon",
    local_location=location,
    local_radius=2 * diameter,
    pix=4.0,
    reset=True,
    conserve_volume=False,
    ask_overwrite=False)

crater = sim.Crater.maker(
    diameter=diameter,
    location=location,
    name=f"crater_rim_{rim_height}m",
    rim_height=rim_height)

sim.emplace(crater)

fit_vars = [
    "radius", "rim_height", "rim_width",
    "floor_elevation", "floor_radius",
    "wall_curvature", "floor_blend",
    "frac_ejrim", "ejprofile"]

results = []

for K in range(0, 75000, K_increment):
    print(f"K = {K} m^2", flush=True)

    if K > 0:
        sim.surface.apply_diffusion(K_increment)

    measurement = crater.measure_morphometry(
        surface=sim.surface,
        fast=False,
        fit_vars=fit_vars,
        n_radial_bins=100,
        fit_range=(0.0, 1.5),
        plane_annulus=(2.4, 3.0),
        fit_rim=True,
        use_tags=False,
        update_crater=False)

    row = measurement.as_dict()

    row.update({
        "K": K,
        "K_over_R2": K / radius**2,
        "rim_height_over_R": measurement.rim_height / radius,
        "floor_elevation_over_R": measurement.floor_elevation / radius,
        "floor_radius_over_R": measurement.floor_radius / radius})

    results.append(row)
    pd.DataFrame(results).to_csv(output_csv, index=False)

    measurement.plot(
        plotfile=profile_dir / f"K_{K:06d}.png",
        initial_crater=crater)

    plt.close("all")

    print(
        f"Rim height = {measurement.rim_height:.3f} m | "
        f"Floor elevation = {measurement.floor_elevation:.3f} m | "
        f"Converged = {measurement.converged}",
        flush=True)

df = pd.read_csv(output_csv)

parameters = [
    ("rim_height", r"$h_{\mathrm{rim}}/R$", "hotpink"),
    ("floor_elevation", r"$h_{\mathrm{floor}}/R$", "darkviolet"),
    ("floor_radius", r"$r_{\mathrm{floor}}/R$", "cyan")]

for parameter, label, color in parameters:
    plt.figure()
    plt.errorbar(
        df["K_over_R2"],
        df[parameter] / radius,
        yerr=df[f"{parameter}_std"] / radius,
        fmt="o", capsize=1,
        color=color, markerfacecolor="none", markersize=2)

    plt.xlabel(r"Normalized degradation state $K/R^2$")
    plt.ylabel(label)
    plt.title(f"{parameter.replace('_', ' ').capitalize()} vs. K")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{parameter}_vs_K_rim_{rim_height}m.png", dpi=300)
    plt.close()