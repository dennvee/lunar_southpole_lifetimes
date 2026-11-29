from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR, PLOT_DIR = ROOT / 'data', ROOT / 'plots'
PLOT_DIR.mkdir(exist_ok=True)
TAG = 'fixedR_004'


def c6(x, A, a):
    return A * np.exp(-a*x)


def c8(x, A, a, b):
    return c6(x, A, a) + b


def residual_model(predicted, residuals):
    valid = (predicted > 0) & np.isfinite(residuals) & (np.abs(residuals) > 1e-12)
    if valid.sum() < 3:
        raise ValueError('Not enough nonzero residuals.')
    return np.polyfit(np.log(predicted[valid]), np.log(residuals[valid]**2), 1)


mean = pd.read_csv(DATA_DIR / f'pysr_floorelev_mean_{TAG}.csv')
individual = pd.read_csv(DATA_DIR / f'pysr_floorelev_individual_{TAG}.csv')
x, y = mean[['K_over_R2', 'floor_depth_mean']].to_numpy(float).T
xi, yi = individual[['K_over_R2', 'floor_depth_over_R0']].to_numpy(float).T
for xx, yy in [(x, y), (xi, yi)]:
    if len(xx) < 4 or not np.isfinite([xx, yy]).all() or (xx < 0).any() or (yy <= 0).any():
        raise ValueError('Expected finite positive depths and nonnegative degradation states.')
if not np.array_equal(np.unique(xi), np.unique(x)) or len(np.unique(x)) != len(x):
    raise ValueError('Mean and individual calibration states do not match.')
check = individual.groupby('K_over_R2')['floor_depth_over_R0'].agg(['mean', 'count']).reindex(x)
if not (check['count'] == 4).all() or not np.allclose(check['mean'], y):
    raise ValueError('Individual data do not reproduce the four-simulation mean.')

models = {6: (c6, [0.32788604, 8.796599], '#e76f9b'),
          8: (c8, [0.31907374, 10.440555, 0.018970076], '#a31960')}
rows = []
x_fit = np.linspace(x.min(), x.max(), 1000)
xlabel, ylabel = r'$K/R_0^2$ ($R_0=500$ m)', r'$-h_{\mathrm{floor}}/R_0$'
comparison, ax_compare = plt.subplots(figsize=(9, 6))
ax_compare.scatter(x, y, s=13, color='navy', label='Mean of 4 simulations')

for complexity, (func, p0, color) in models.items():
    lower = [1e-12, 1e-12] + ([0] if complexity == 8 else [])
    popt, pcov = curve_fit(func, x, y, p0=p0, bounds=(lower, np.inf), maxfev=30000)
    errors = np.sqrt(np.diag(pcov))
    yhat, yhat_i = func(x, *popt), func(xi, *popt)
    r, ri = y-yhat, yi-yhat_i
    alpha, c = residual_model(yhat, r)
    alpha_i, c_i = residual_model(yhat_i, ri)
    mse = np.mean(r**2)
    rows.append(dict(complexity=complexity, A=popt[0], a=popt[1],
                     b=popt[2] if complexity == 8 else 0.0,
                     A_err=errors[0], a_err=errors[1],
                     b_err=errors[2] if complexity == 8 else np.nan,
                     alpha=alpha, c=c, alpha_individual=alpha_i, c_individual=c_i,
                     MSE=mse, RMSE=np.sqrt(mse), RMSE_individual=np.sqrt(np.mean(ri**2)),
                     x_min=x.min(), x_max=x.max(), n_states=len(x), n_individual=len(xi), R0_m=500))
    fit = func(x_fit, *popt)
    sigma = np.exp(c_i/2)*fit**(alpha_i/2)
    ax_compare.plot(x_fit, fit, color=color, lw=2, label=f'C{complexity} (RMSE={np.sqrt(mse):.5f})')
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.scatter(xi, yi, s=8, alpha=0.15, color='steelblue', label='Individual simulations')
    ax.scatter(x, y, s=13, color='navy', label='Mean of 4 simulations')
    for k, shade in [(1.96, 'lightblue'), (1, 'lightpink')]:
        ax.fill_between(x_fit, np.maximum(fit-k*sigma, 0), fit+k*sigma,
                        color=shade, alpha=0.5, label=f'{k:g}σ individual residual band')
    ax.plot(x_fit, fit, 'k-', lw=2, label=f'Complexity {complexity} fit')
    equation = r'$y=Ae^{-ax}$' if complexity == 6 else r'$y=Ae^{-ax}+b$'
    params = '\n'.join(f'{name}={val:.7f} ± {err:.7f}' for name, val, err in zip('Aab', popt, errors))
    ax.text(0.97, 0.97, equation+'\n'+params, transform=ax.transAxes, ha='right', va='top',
            bbox=dict(facecolor='white', alpha=0.85, edgecolor='none'))
    ax.set(xlabel=xlabel, ylabel=ylabel, title=f'Fixed-radius floor-depth calibration: C{complexity}')
    ax.legend(fontsize=8); ax.grid(alpha=0.25); fig.tight_layout()
    fig.savefig(PLOT_DIR / f'floor_calibration_c{complexity}_{TAG}.png', dpi=300)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, pred, res, al, co, label in [(axes[0], yhat, r, alpha, c, 'Mean curve'),
                                        (axes[1], yhat_i, ri, alpha_i, c_i, 'Individual simulations')]:
        order = np.argsort(pred)
        ax.scatter(pred, res**2, s=10, alpha=0.3)
        ax.plot(pred[order], np.exp(co)*pred[order]**al, 'k-')
        ax.set(xlabel='Predicted normalized floor depth', ylabel='Squared residual', title=label)
        ax.grid(alpha=0.25)
    fig.tight_layout(); fig.savefig(PLOT_DIR / f'floor_variance_c{complexity}_{TAG}.png', dpi=300)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.scatter(xi, ri, s=8, alpha=0.2, label='Individual simulations')
    ax.scatter(x, r, s=12, label='Mean curve')
    ax.axhline(0, color='black', ls='--'); ax.legend(); ax.grid(alpha=0.25)
    ax.set(xlabel=xlabel, ylabel='Observed − fitted', title=f'Floor-depth residuals: C{complexity}')
    fig.tight_layout(); fig.savefig(PLOT_DIR / f'floor_residuals_c{complexity}_{TAG}.png', dpi=300)
    plt.close(fig)
    print(f'Complexity {complexity}: {params.replace(chr(10), "; ")}')
    print(f'Mean RMSE={np.sqrt(mse):.7f}; individual RMSE={np.sqrt(np.mean(ri**2)):.7f}')
    print(f'Mean: alpha={alpha:.6f}, c={c:.6f}; individual: alpha={alpha_i:.6f}, c={c_i:.6f}')
    print(f'Initial fitted normalized floor depth={func(0, *popt):.6f}; states={len(x)}')

ax_compare.set(xlabel=xlabel, ylabel=ylabel, title='Floor-depth calibration: complexity 6 vs 8')
ax_compare.legend(); ax_compare.grid(alpha=0.25); comparison.tight_layout()
comparison.savefig(PLOT_DIR / f'floor_calibration_compare_c6_c8_{TAG}.png', dpi=300)
plt.close(comparison)
pd.DataFrame(rows).to_csv(DATA_DIR / f'floor_calibration_compare_c6_c8_individual_{TAG}.csv', index=False)
