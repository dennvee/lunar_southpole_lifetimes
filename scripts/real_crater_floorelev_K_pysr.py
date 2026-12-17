from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR, PLOT_DIR = ROOT / 'data', ROOT / 'plots'
PLOT_DIR.mkdir(exist_ok=True)
real_csv = DATA_DIR / 'real_crater_morphometry_localpsr.csv'
calibrations = pd.read_csv(DATA_DIR / 'floor_calibration_compare_c6_c8_individual_fixedR_005.csv')
real = pd.read_csv(real_csv)
radius = real['fitted_radius_m'].to_numpy(float)
valid = np.isfinite(radius) & (radius > 0)
with np.errstate(divide='ignore', invalid='ignore'):
    depth = -real['floor_elevation_m'].to_numpy(float)/radius
    y_real = np.where(valid & (depth > 0), depth, np.nan)
    yerr = np.where(valid, real['floor_elevation_std'].to_numpy(float)/radius, np.nan)

tag = 'real_floor_K_localpsrs_c8_fixedR_005_allfits'
cal = calibrations.loc[calibrations['complexity'] == 8].iloc[0]
A, a, b, x_min, x_max = cal[['A', 'a', 'b', 'x_min', 'x_max']]
alpha, c = cal[['alpha_individual', 'c_individual']]
if not (A > 0 and a > 0 and b >= 0 and 0 <= x_min < x_max):
    raise ValueError('Invalid calibration parameters or range.')
x_fit = np.linspace(x_min, x_max, 10001)
y_fit = A*np.exp(-a*x_fit)+b
sigma = np.exp(c/2)*y_fit**(alpha/2)
with np.errstate(divide='ignore', invalid='ignore'):
    x_best = -np.log((y_real-b)/A)/a
inside = np.isfinite(x_best) & (y_real > b) & (x_best >= x_min) & (x_best <= x_max)
x_best = np.where(inside, x_best, np.nan)

def interval(y, k):
    if not np.isfinite(y) or y <= 0:
        return np.nan, np.nan, False
    margin = k*sigma - np.abs(y-y_fit)
    idx = np.flatnonzero(margin >= 0)
    if not len(idx):
        return np.nan, np.nan, False
    if np.any(np.diff(idx) > 1):
        raise ValueError('Disconnected residual-band inversion; inspect calibration.')
    i, j = idx[0], idx[-1]
    lo = x_fit[0] if i == 0 else np.interp(0, margin[i-1:i+1], x_fit[i-1:i+1])
    hi = x_fit[-1] if j == len(x_fit)-1 else np.interp(0, margin[j:j+2][::-1], x_fit[j:j+2][::-1])
    return lo, hi, i == 0 or j == len(x_fit)-1

results = real.copy()
results['reference_radius_m'] = radius
results['floor_depth_over_R0_proxy'] = y_real
results['K_over_R2_best'] = x_best
results['within_calibration_range'] = inside
results['K_m2_best'] = x_best*radius**2
fig, ax = plt.subplots(figsize=(9, 6))
for k, label, color in [(1.96, '95', 'lightblue'), (1, '68', 'lightpink')]:
    bounds = np.array([interval(y, k) for y in y_real])
    for j, side in enumerate(['low', 'high']):
        results[f'K_over_R2_{label}_{side}'] = bounds[:, j]
        results[f'K_m2_{label}_{side}'] = bounds[:, j]*radius**2
    results[f'band_{label}_boundary_limited'] = bounds[:, 2].astype(bool)
    ax.fill_between(x_fit, np.maximum(y_fit-k*sigma, 0), y_fit+k*sigma,
                    color=color, alpha=0.5, label=f'{k:g}σ individual residual band')
ax.plot(x_fit, y_fit, 'k-', lw=2, label='Complexity 8 fit')

exclude = [
    'HNP_859820_1056427',
    'HNP_850660_3318176',
    'HNP_848386_1483531',
    'HNP_855622_2114568'
]

mask = inside & ~real['PSR_NAME'].isin(exclude).to_numpy()
eligible = np.flatnonzero(mask & np.isfinite(yerr) & (yerr >= 0))
if eligible.size:
    worst = eligible[np.argmax(yerr[eligible])]
    mask[worst] = False
    print(f'Excluded from plot: {real.iloc[worst]["PSR_NAME"]}')
ax.errorbar(
    x_best[mask], y_real[mask],
    yerr=np.where(yerr[mask] >= 0, yerr[mask], np.nan),
    fmt='o', color='red', capsize=2,
    label='South Pole craters'
)

#ax.errorbar(x_best, y_real, yerr=np.where(yerr >= 0, yerr, np.nan), fmt='o', color='red', capsize=2, label='South Pole craters')
equation = r'$y=Ae^{-ax}+b$'
params = '\n'.join(f'{name}={cal[name]:.7f} ± {cal[name+"_err"]:.7f}'
                   for name in ('A', 'a', 'b'))
ax.text(0.98, 0.98, equation+'\n'+params, transform=ax.transAxes, ha='right', va='top',
        bbox=dict(facecolor='white', alpha=0.85, edgecolor='none'))
ax.set(xlabel=r'$K/R^2$', ylabel=r'$-h_{\mathrm{floor}}/R_0$ (measured radius proxy)', title='Real crater floor-depth degradation')
ax.legend(fontsize=8); ax.grid(alpha=0.25); fig.tight_layout()
fig.savefig(PLOT_DIR / f'{tag}_TEST.png', dpi=300)
plt.close(fig)
results.to_csv(DATA_DIR / f'{tag}.csv', index=False)
print('Complexity 8')
print(results[['PSR_NAME', 'K_over_R2_best', 'K_over_R2_68_low', 'K_over_R2_68_high', 'K_over_R2_95_low', 'K_over_R2_95_high']].to_string(index=False))
print(f'Outside calibrated mean curve: {(~inside).sum()} of {len(real)}')
print('68/95 columns are nominal residual-band bounds, not validated confidence intervals.')
print('Measured radius is used as a proxy for the original radius; morphometry error bars are not propagated.')