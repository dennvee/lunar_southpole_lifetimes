from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sympy as sp
from pysr import PySRRegressor

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
PLOT_DIR = ROOT / "plots"
PLOT_DIR.mkdir(exist_ok=True)

heights = [26, 30, 34, 38, 41, 45, 48, 52]
min_fit_x = 0.0
max_fit_x = 0.15
selected_complexities = [5, 6, 7, 9]
datasets = []
for h in heights:
    df = pd.read_csv(
        DATA_DIR / f"morphometry_vs_K_rim_{h}m_seed_24.csv")

    print(f"{h} m: {len(df)} total, {df['converged'].eq(True).sum()} converged")

    x = df["K_over_R2"].to_numpy(dtype=float)
    y = df["rim_height_over_R"].to_numpy(dtype=float)

    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError(f"Invalid morphometry in the {h} m simulation.")

    if df["K_over_R2"].duplicated().any():
        raise ValueError(f"Duplicate degradation states in the {h} m simulation.")

    datasets.append(pd.Series(y, index=x, name=h).sort_index())

shared = pd.concat(datasets, axis=1, join="inner").sort_index()
print(f"Shared states: {len(shared)}")

shared.index.name = "K_over_R2"
shared = shared.loc[
    (shared.index >= min_fit_x)
    & (shared.index <= max_fit_x)
    & (shared > 0).all(axis=1)]

print(f"Shared positive states within fitting range: {len(shared)}")

if len(shared) < 4:
    raise ValueError("Not enough shared degradation states.")

x = shared.index.to_numpy(dtype=float)
y = shared.mean(axis=1).to_numpy()

df_mean = pd.DataFrame({
    "K_over_R2": x,
    "rim_height_mean": y,
    "rim_height_std": shared.std(axis=1, ddof=1).to_numpy(),
    "n": len(heights)})

df_mean.to_csv(
    DATA_DIR / "pysr_rim_mean_fixedR_005.csv", index=False)

shared.rename_axis(columns="initial_rim_height").stack().rename(
    "rim_height_over_R0").reset_index().to_csv(
    DATA_DIR / "pysr_rim_individual_fixedR_005.csv", index=False)

model = PySRRegressor(
    niterations=100,
    binary_operators=["+", "-", "*", "/"],
    unary_operators=["exp"],
    random_state=42,
    deterministic=True,
    parallelism="serial")

model.fit(x.reshape(-1, 1), y, variable_names=["x"])

eq = model.equations_
eq.to_csv(
    DATA_DIR / "pysr_rim_equations_fixedR_005.csv", index=False)

selected = [
    eq.index[eq["complexity"] == c][0]
    for c in selected_complexities
    if (eq["complexity"] == c).any()]

if not selected:
    raise ValueError("None of the selected complexities were found.")

x_line = np.linspace(x.min(), x.max(), 500)
colors = ["#f8bbd0", "#f48fb1", "#ec407a", "#ad1457"]

fig, (ax, ax_eq) = plt.subplots(
    1, 2, figsize=(17, 7),
    gridspec_kw={"width_ratios": [1.4, 1]})

ax.scatter(
    x, y, color="navy", s=25, alpha=0.7,
    label=f"Mean of {len(heights)} simulations", zorder=3)

ax_eq.axis("off")

for i, idx in enumerate(selected):
    color = colors[i]
    complexity = int(eq.loc[idx, "complexity"])

    ax.plot(
        x_line,
        model.predict(x_line.reshape(-1, 1), index=idx),
        color=color, lw=2.5,
        label=f"Complexity {complexity}")

    expr = model.sympy(index=idx)

    constants = list(dict.fromkeys(
        node for node in sp.preorder_traversal(expr)
        if isinstance(node, sp.Float)))

    names = ["a", "p", "b", "c", "d", "e", "f", "g", "j", "k"]
    parameters = [sp.Symbol(name) for name in names[:len(constants)]]

    symbolic = expr.xreplace(dict(zip(constants, parameters)))

    values = ", ".join(
        rf"{sp.latex(name)}={float(value):.4g}"
        for name, value in zip(parameters, constants))

    y_pos = 0.95 - i * 0.23

    ax_eq.text(
        0.02, y_pos, f"Complexity {complexity}",
        color=color, fontsize=12, fontweight="bold",
        transform=ax_eq.transAxes, va="top")

    ax_eq.text(
        0.02, y_pos - 0.06,
        rf"$y={sp.latex(symbolic)}$",
        fontsize=12, transform=ax_eq.transAxes, va="top")

    if values:
        ax_eq.text(
            0.02, y_pos - 0.12,
            rf"${values}$",
            fontsize=10, transform=ax_eq.transAxes, va="top")

ax.set_xlabel(r"$K/R_0^2$ ($R_0=500$ m)")
ax.set_ylabel(r"$h_{\mathrm{rim}}/R_0$")
ax.set_title("PySR Rim Height Calibration — Mean Simulations")
ax.legend()
ax.grid(alpha=0.25)

fig.tight_layout()
fig.savefig(
    PLOT_DIR / "pysr_rim_calibration_mean_fixedR_005.png",
    dpi=300, bbox_inches="tight")
plt.close(fig)

print(f"Input states per simulation: {[len(d) for d in datasets]}")
print(f"Simulations per state: {len(heights)}")
print(f"Number of averaged degradation states: {len(shared)}")
print(f"Fitting range: {x.min():.6f} to {x.max():.6f}")
print(eq[["complexity", "loss", "score", "equation"]])