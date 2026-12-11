from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import cratermaker as cm

ROOT = Path(__file__).resolve().parents[1]

CSV_FILE = ROOT / "catalogues" / "CraterHostsforPSRuniques_v2_reprojected.csv"

DEM_DIR = ROOT / "Barker_LOLA_tifs"
DEM_10MPP = DEM_DIR / "LDEM_83S_10MPP_ADJ.TIF"
DEM_20MPP = DEM_DIR / "LDEM_80S_20MPP_ADJ.TIF"
DEM_240MPP = DEM_DIR / "LDEM_60S_240MPP_ADJ.TIF"

OUTPUT_CSV = ROOT / "data" / "a_real_crater_morphometry_localpsr.csv"
PROFILE_DIR = ROOT / "plots" / "a_binned_profiles_localpsr"
OUTPUT_DIR = ROOT / "simulation_directories"

OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
PROFILE_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

crater_names = [
    "HNP_754199_1480595",
    "HNP_748843_2120819",
    "10-2-007973",
    "10-2-003032",
    "10-2-002276",
    "10-2-001898",
    "10-2-001784",
    "10-2-001656",
    "10-1-096961",
    "10-1-000851",
    "10-1-000876",
    "10-2-001488",
    "10-2-001557",
    "10-1-000838",
    "10-1-000916",
    "10-1-001007",
    "10-1-090536",
    "10-2-002068",
    "HNP_873241_2761777",
    "HNP_873186_1906545",
    "HNP_873056_0628731",
    "HNP_873015_1315378",
    "HNP_872790_2758489",
    "HNP_872710_1296321",
    "HNP_872396_1386545",
    "HNP_872369_2620971",
    "HNP_872297_1021763",
    "HNP_871968_1109466",
    "HNP_871763_2708413",
    "HNP_871736_2269161",
    "HNP_871733_1373653",
    "HNP_870984_1088641",
    "HNP_870757_1352440",
    "10-2-001602_124259",
    "10-2-001667_53360",
    "10-2-001784_245",
    "10-2-001880_121682",
    "10-2-002276_399",
    "10-2-003032_513",
    "10-2-004499_1559",
    "10-2-004672_896",
    "10-2-010355_42704",
    "HNP_776376_2804694",
    "HNP_787910_1058143",
    "HNP_790379_0710497",
    "HNP_793754_2319556",
    "HNP_803298_2645101",
    "HNP_814120_3061047",
    "HNP_825168_0999817",
    "HNP_831228_0942543",
    "HNP_835206_1719940",
    "HNP_836631_1738453",
    "HNP_838163_3362681",
    "HNP_844062_0223354",
    "HNP_844139_2357454",
    "HNP_844437_1604770",
    "HNP_846334_0177556",
    "HNP_846550_1021673",
    "HNP_847280_2299446",
    "HNP_847552_1898435",
    "HNP_848386_1483531",
    "HNP_848600_0582213",
    "HNP_848838_0738836",
    "HNP_849406_2242994",
    "HNP_850660_3318176",
    "HNP_851879_0572727",
    "HNP_851987_3073026",
    "HNP_852016_1527212",
    "HNP_852241_2890742",
    "HNP_852663_1480965",
    "HNP_852793_1856572",
    "HNP_853177_1049666",
    "HNP_853765_2099637",
    "HNP_854158_2440932",
    "HNP_854752_2814300",
    "HNP_855501_2377155",
    "HNP_855622_2114568",
    "HNP_856308_2159603",
    "HNP_856518_3239151",
    "HNP_856624_1827423",
    "HNP_856763_2398668",
    "HNP_856814_1868991",
    "HNP_857721_2139922",
    "HNP_857930_2719566",
    "HNP_858392_2177552",
    "HNP_858648_2474502",
    "HNP_859708_2891283",
    "HNP_859820_1056427",
    "HNP_860299_2190570",
    "HNP_860806_1037338",
    "HNP_860985_2159477",
    "HNP_861061_1384423",
    "HNP_861223_0910048",
    "HNP_861660_1151556",
    "HNP_862198_2343763",
    "HNP_862315_2767583",
    "HNP_862550_2557350",
    "HNP_862882_2455357",
    "HNP_863098_1685838",
    "HNP_863226_1834056",
    "HNP_863506_1038286",
    "HNP_864282_3548261",
    "HNP_864565_1095931"
]

fit_vars = [
    "radius", "rim_height", "rim_width",
    "floor_elevation", "floor_radius",
    "wall_curvature", "floor_blend",
    "frac_ejrim", "ejprofile"]

df = pd.read_csv(CSV_FILE)
results = []

for count, crater_name in enumerate(crater_names, start=1):

    try:
        match = df[
            (df["CRATER_ID"].astype(str) == crater_name)
            | (df["PSR_NAME"].astype(str) == crater_name)]

        if len(match) != 1:
            print(f"Skipping {crater_name}: {len(match)} matches")
            continue

        row = match.iloc[0]

        diameter = float(row["diam_m"])
        radius = diameter / 2
        lon = float(row["longitude"])
        lat = float(row["latitude"])

        if diameter < 1000:
            dem_file = DEM_10MPP
        elif diameter > 10000:
            dem_file = DEM_240MPP
        else:
            dem_file = DEM_20MPP

        print(f"\nProcessing {count} of {len(crater_names)}")
        print(f"Crater: {crater_name}")
        print(f"Location: ({lon}, {lat})")
        print(f"Diameter: {diameter:.1f} m")
        print(f"DEM: {dem_file.name}")

        sim = cm.Simulation(
            surface="datasurface",
            local_location=(lon, lat),
            local_radius=2 * diameter,
            simdir=OUTPUT_DIR / f"a_simdata_{crater_name}",
            reset=True,
            ask_overwrite=False,
            dem_file_list=[str(dem_file)])

        crater = sim.Crater.maker(
            name=crater_name,
            diameter=diameter,
            location=(lon, lat),
            peak_height=0)

        measurement = crater.measure_morphometry(
            surface=sim.surface,
            fast=False,
            fit_vars=fit_vars,
            n_radial_bins=100,
            fit_range=(0.0, 1.5),
            plane_annulus=(2.4, 3.0),
            warp_to_rim=True,
            use_tags=False,
            update_crater=False)

        fast = crater.measure_morphometry(
            surface=sim.surface,
            fast=True,
            plane_annulus=(2.4, 3.0),
            warp_to_rim=True,
            use_tags=False,
            update_crater=False)

        fit = measurement.parameters
        uncertainty = measurement.uncertainties
        fitted_radius = fit["radius"]

        results.append({
            "CRATER_ID": row["CRATER_ID"],
            "PSR_NAME": row["PSR_NAME"],
            "longitude": lon,
            "latitude": lat,
            "dem_file": dem_file.name,
            "catalogue_diameter_m": diameter,
            "catalogue_radius_m": radius,
            "fitted_radius_m": fitted_radius,
            "fitted_radius_std": uncertainty["radius"],
            "rim_height_m": fit["rim_height"],
            "rim_height_std": uncertainty["rim_height"],
            "rim_height_over_R": fit["rim_height"] / fitted_radius,
            "rim_width_m": fit["rim_width"],
            "rim_width_std": uncertainty["rim_width"],
            "floor_elevation_m": fit["floor_elevation"],
            "floor_elevation_std": uncertainty["floor_elevation"],
            "floor_elevation_over_R": fit["floor_elevation"] / fitted_radius,
            "floor_radius_m": fit["floor_radius"],
            "floor_radius_std": uncertainty["floor_radius"],
            "floor_radius_over_R": fit["floor_radius"] / fitted_radius,
            "wall_curvature": fit["wall_curvature"],
            "wall_curvature_std": uncertainty["wall_curvature"],
            "floor_blend": fit["floor_blend"],
            "floor_blend_std": uncertainty["floor_blend"],
            "frac_ejrim": fit["frac_ejrim"],
            "frac_ejrim_std": uncertainty["frac_ejrim"],
            "ejprofile": fit["ejprofile"],
            "ejprofile_std": uncertainty["ejprofile"],
            "converged": measurement.converged,
            "rms_misfit": measurement.rms_misfit,
            "plane_rms": measurement.plane_rms,
            "fast_radius": fast.radius,
            "fast_rim_height": fast.rim_height,
            "fast_floor_elevation": fast.floor_elevation,
            "fast_rim_height_over_R": fast.rim_height / fitted_radius,
            "fast_floor_elevation_over_R": fast.floor_elevation / fitted_radius})

        pd.DataFrame(results).to_csv(OUTPUT_CSV, index=False)

        measurement.plot(
            plotfile=PROFILE_DIR / f"{crater_name}.png")

        print(f"Fitted radius: {fitted_radius:.3f} m")
        print(f"Rim height: {measurement.rim_height:.3f} m")
        print(f"Floor elevation: {measurement.floor_elevation:.3f} m")
        print(f"Fast rim height: {fast.rim_height:.3f} m")
        print(f"Fast floor elevation: {fast.floor_elevation:.3f} m")
        print(f"RMS misfit: {measurement.rms_misfit:.4f} m")
        print(f"Converged: {measurement.converged}", flush=True)

    except Exception as error:
        print(f"Failed {crater_name}: {error}")

    finally:
        plt.close("all")

print(f"Successfully measured {len(results)} of {len(crater_names)} craters.")