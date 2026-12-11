from pathlib import Path
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import cratermaker as cm

ROOT = Path(__file__).resolve().parents[1]

rim_height_initial = float(sys.argv[1])
seed = 42
name = f"a_rim_{rim_height_initial:g}m_seed_{seed}"

output_csv = ROOT / "data" / f"a_morphometry_vs_K_{name}.csv"
profile_dir = ROOT / "plots" / f"a_profiles_{name}"

output_csv.parent.mkdir(parents=True, exist_ok=True)
profile_dir.mkdir(parents=True, exist_ok=True)

diameter = 1000
radius = diameter / 2
location = (0.0, 0.0)
K_increment = 250
K_values = range(0, 75000, K_increment)

sim = cm.Simulation(
    simdir=ROOT / "simulation_directories" / name,
    surface="hireslocal",
    morphology="basicmoon",
    rng_seed=seed,
    local_location=location,
    local_radius=2 * diameter,
    pix=4.0,
    reset=True,
    conserve_volume=False,
    ask_overwrite=False)

crater = sim.Crater.maker(
    diameter=diameter,
    location=location,
    name=name,
    rim_height=rim_height_initial)

sim.emplace(crater)
print(crater)
(profile_dir / "initial_crater.txt").write_text(str(crater))

fit_vars = [
    "radius", "rim_height", "rim_width",
    "floor_elevation", "floor_radius",
    "wall_curvature", "floor_blend",
    "frac_ejrim", "ejprofile"]

for K in K_values:

    if K > 0:
        sim.surface.apply_diffusion(K_increment)

    measurement = crater.measure_morphometry(
        surface=sim.surface,
        fast=False,
        fit_vars=fit_vars,
        n_radial_bins=100,
        fit_range=(0.0, 1.5),
        warp_to_rim=False,
        use_tags=False,
        update_crater=False)

    fast = crater.measure_morphometry(
        surface=sim.surface,
        fast=True,
        warp_to_rim=False,
        use_tags=False,
        update_crater=False)

    fit = measurement.parameters

    row = {
        "name": crater.name,
        "seed": seed,
        **fit,
        **{f"{key}_std": value
           for key, value in measurement.uncertainties.items()},
        "K": K,
        "K_over_R2": K / radius**2,
        "rim_height_over_R": fit["rim_height"] / radius,
        "floor_elevation_over_R": fit["floor_elevation"] / radius,
        "floor_radius_over_R": fit["floor_radius"] / radius,
        "converged": measurement.converged,
        "rms_misfit": measurement.rms_misfit,
        "plane_rms": measurement.plane_rms,
        "fast_radius": fast.radius,
        "fast_rim_height": fast.rim_height,
        "fast_floor_elevation": fast.floor_elevation,
        "fast_rim_height_over_R": fast.rim_height / radius,
        "fast_floor_elevation_over_R": fast.floor_elevation / radius}

    pd.DataFrame([row]).to_csv(
        output_csv,
        mode="w" if K == 0 else "a",
        header=K == 0,
        index=False)

    if K % 2500 == 0 or K == K_values[-1]:
        measurement.plot(
            plotfile=profile_dir / f"K_{K:06d}.png",
            initial_crater=crater)
        plt.close("all")

df = pd.read_csv(output_csv)

parameters = [
    ("rim_height", r"$h_{\mathrm{rim}}/R$", "hotpink"),
    ("floor_elevation", r"$h_{\mathrm{floor}}/R$", "darkviolet"),
    ("floor_radius", r"$r_{\mathrm{floor}}/R$", "cyan")]

for parameter, label, color in parameters:

    plt.figure()
    plt.errorbar(
        df["K_over_R2"],
        df[f"{parameter}_over_R"],
        yerr=df[f"{parameter}_std"] / radius,
        fmt="o",
        capsize=1,
        color=color,
        markerfacecolor="none",
        markersize=2)

    plt.title(
        f"{parameter.replace('_', ' ').capitalize()} vs. K "
        f"— initial rim = {rim_height_initial:g} m")

    plt.xlabel(r"Normalized degradation state $K/R^2$")
    plt.ylabel(label)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(
        ROOT / "plots" / f"{parameter}_vs_K_{name}.png",
        dpi=300)
    plt.close()