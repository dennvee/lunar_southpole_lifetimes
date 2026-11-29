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
TAG = 'complexity5_fixedR_004'


def func(x, a, b):
    return a / (x + b)


def residual_model(predicted, residuals):
    valid = (predicted > 0) & np.isfinite(residuals) & (np.abs(residuals) > 1e-12)
    if valid.sum() < 3:
        raise ValueError('Not enough nonzero residuals.')
    return np.polyfit(np.log(predicted[valid]), np.log(residuals[valid]**2), 1)


mean = pd.read_csv(DATA_DIR / 'pysr_rim_mean_fixedR_004.csv')
individual = pd.read_csv(DATA_DIR / 'pysr_rim_individual_fixedR_004.csv')
x, y = mean[['K_over_R2', 'rim_height_mean']].to_numpy(float).T
xi, yi = individual[['K_over_R2', 'rim_height_over_R0']].to_numpy(float).T
for xx, yy in [(x, y), (xi, yi)]:
    if len(xx) < 4 or not np.isfinite([xx, yy]).all() or (xx < 0).any() or (yy <= 0).any():
        raise ValueError('Expected finite positive heights and nonnegative degradation states.')
if not np.array_equal(np.unique(xi), np.unique(x)) or len(np.unique(x)) != len(x):
    raise ValueError('Mean and individual calibration states do not match.')
check = individual.groupby('K_over_R2')['rim_height_over_R0'].agg(['mean', 'count']).reindex(x)
if not (check['count'] == 4).all() or not np.allclose(check['mean'], y):
    raise ValueError('Individual data do not reproduce the four-simulation mean.')

popt, pcov = curve_fit(func, x, y, p0=[0.0031443192, 0.03702582],
                       bounds=(1e-12, np.inf), maxfev=30000)
a, b = popt
a_err, b_err = np.sqrt(np.diag(pcov))
yhat, yhat_i = func(x, *popt), func(xi, *popt)
r, ri = y - yhat, yi - yhat_i
alpha, c = residual_model(yhat, r)
alpha_individual, c_individual = residual_model(yhat_i, ri)
mse = np.mean(r**2)
pd.DataFrame([dict(complexity=5, a=a, b=b, a_err=a_err, b_err=b_err,
                   alpha=alpha, c=c, alpha_individual=alpha_individual,
                   c_individual=c_individual, MSE=mse, RMSE=np.sqrt(mse),
                   RMSE_individual=np.sqrt(np.mean(ri**2)), x_min=x.min(),
                   x_max=x.max(), n_states=len(x), n_individual=len(xi), R0_m=500)]
             ).to_csv(DATA_DIR / f'rim_calibration_{TAG}.csv', index=False)

x_fit = np.linspace(x.min(), x.max(), 1000)
y_fit = func(x_fit, *popt)
fig, ax = plt.subplots(figsize=(9, 6))
ax.scatter(xi, yi, s=8, alpha=0.15, color='steelblue', label='Individual simulations')
ax.scatter(x, y, s=13, color='navy', label='Mean of 4 simulations')
for k, color in [(1.96, 'lightblue'), (1, 'lightpink')]:
    s = np.exp(c_individual / 2) * y_fit**(alpha_individual / 2)
    ax.fill_between(x_fit, np.maximum(y_fit-k*s, 0), y_fit+k*s, color=color,
                    alpha=0.5, label=f'{k:g}σ individual residual band')
ax.plot(x_fit, y_fit, 'k-', lw=2, label='Complexity 5 fit')
ax.text(0.97, 0.97, rf'$y=a/(x+b)$' + '\n' + f'a={a:.7f} ± {a_err:.7f}\nb={b:.7f} ± {b_err:.7f}',
        transform=ax.transAxes, ha='right', va='top', bbox=dict(facecolor='white', alpha=0.85, edgecolor='none'))
ax.set(xlabel=r'$K/R_0^2$ ($R_0=500$ m)', ylabel=r'$h_{\mathrm{rim}}/R_0$', title='Fixed-radius rim-height calibration')
ax.legend(fontsize=8); ax.grid(alpha=0.25); fig.tight_layout()
fig.savefig(PLOT_DIR / f'curve_fit_rim_{TAG}.png', dpi=300)
plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for ax, pred, res, al, co, label in [(axes[0], yhat, r, alpha, c, 'Mean curve'),
                                       (axes[1], yhat_i, ri, alpha_individual, c_individual, 'Individual simulations')]:
    order = np.argsort(pred)
    ax.scatter(pred, res**2, s=10, alpha=0.3)
    ax.plot(pred[order], np.exp(co)*pred[order]**al, 'k-')
    ax.set(xlabel='Predicted normalized rim height', ylabel='Squared residual', title=label)
    ax.grid(alpha=0.25)
fig.tight_layout(); fig.savefig(PLOT_DIR / f'rim_variance_{TAG}.png', dpi=300)
plt.close(fig)

fig, ax = plt.subplots(figsize=(9, 5))
ax.scatter(xi, ri, s=8, alpha=0.2, label='Individual simulations')
ax.scatter(x, r, s=12, label='Mean curve')
ax.axhline(0, color='black', ls='--'); ax.legend(); ax.grid(alpha=0.25)
ax.set(xlabel=r'$K/R_0^2$', ylabel='Observed − fitted', title='Rim-height residuals')
fig.tight_layout(); fig.savefig(PLOT_DIR / f'rim_residuals_{TAG}.png', dpi=300)
plt.close(fig)
print(f'a={a:.7f} ± {a_err:.7f}, b={b:.7f} ± {b_err:.7f}')
print(f'Mean RMSE={np.sqrt(mse):.7f}; individual RMSE={np.sqrt(np.mean(ri**2)):.7f}')
print(f'Mean: alpha={alpha:.6f}, c={c:.6f}; individual: alpha={alpha_individual:.6f}, c={c_individual:.6f}')
print(f'Initial fitted normalized rim height={a/b:.6f}; states={len(x)}')