"""
analysis_7: Monte Carlo of the applicability criterion (synthetic data, known nu), with the error levels measured in this work.

nu = 0.30, 0.35, 0.40, 0.50; random components 1.91 um (transverse) and 3.88 um (axial); drift 0.072 um/s; base 24 mm; 10 000 runs per q;
bias, SD, RMSE, relative error; generalisation q* = c / r*.
The tracking algorithm is not involved: the synthetic series replace the tracked lengths and go through the same strain definition
(engineering strain relative to the first frame) and the same OLS slope as the pipeline.

Model of one run (frames at equal spacing, linear axial ramp, n frames over T):
    La_i = La0 (1 + eps_i) + w_a,i              w_a ~ N(0, sigma_a^2)           sigma_a = 3.88 um
    Lt_i = Lt0 (1 - nu eps_i) + d t_i + w_t,i    w_t ~ N(0, sigma_r^2), d ~ N(0, u(d)^2)   sigma_r = 1.91 um, u(d) = 0.0723 um/s
    eps_i = d_eps * t_i / T,  d_eps chosen so that q = nu d_eps Lt0 / uc(T) takes the requested value, uc(T) = [sigma_r^2 + (u(d) T)^2]^0.5
The drift is drawn once per run (sign not reproducible, as measured in the four stationary sessions).

What this does and does not show: it verifies the arithmetic of the criterion (q -> dispersion of nu_hat) and the size of the attenuation
caused by the axial random component. The error model is the one used to define u_c, so it cannot validate that model; the section 'compare'
below confronts it with the dispersion observed in the real tests.

Outputs (OUT_DIR, default ../results/tables): monte_carlo_grid.csv, monte_carlo_qstar.csv, monte_carlo_rate_sweep.csv, monte_carlo_vs_observed.csv
"""
import os, sys, csv
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy import stats
import poisson_core as c

OUT = os.environ.get('OUT_DIR', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results', 'tables'))
os.makedirs(OUT, exist_ok=True)
RUNS = int(os.environ.get('MC_RUNS', 10000))
SIG_T, SIG_A, U_D = c.SIG_T, c.SIG_A, c.U_D
LA0 = LT0 = 24000.0                                   # um
NUS = (0.30, 0.35, 0.40, 0.50)
rng = np.random.default_rng(20261025)

def uc_of(T):
    return np.sqrt(SIG_T ** 2 + (U_D * T) ** 2)

def kn2(n):
    return 12.0 * (n - 1) / (n * (n + 1))

def simulate(nu, d_eps, t, runs, sig_t=SIG_T, sig_a=SIG_A, ud=U_D, ud_a=0.0):
    """returns nu_hat for `runs` realisations. t: array of frame times (s)."""
    n = len(t); T = t[-1] - t[0]
    eps = d_eps * (t - t[0]) / T
    La = LA0 * (1 + eps)[None, :] + rng.normal(0, sig_a, (runs, n))
    Lt = LT0 * (1 - nu * eps)[None, :] + rng.normal(0, sig_t, (runs, n)) + rng.normal(0, ud, (runs, 1)) * (t - t[0])[None, :]
    if ud_a:
        La = La + rng.normal(0, ud_a, (runs, 1)) * (t - t[0])[None, :]
    ea = (La - La[:, :1]) / La[:, :1]
    et = (Lt - Lt[:, :1]) / Lt[:, :1]
    xm = ea.mean(1, keepdims=True); ym = et.mean(1, keepdims=True)
    slope = ((ea - xm) * (et - ym)).sum(1) / ((ea - xm) ** 2).sum(1)
    return -slope

def summarise(nh, nu):
    err = nh - nu
    q1, q3 = np.percentile(nh, [25, 75])
    return dict(mean=nh.mean(), bias=err.mean(), rel_bias=err.mean() / nu, sd=nh.std(ddof=1), rmse=np.sqrt(np.mean(err ** 2)),
                rel_rmse=np.sqrt(np.mean(err ** 2)) / nu, median=np.median(nh), iqr=q3 - q1,
                p10=np.mean(np.abs(err) <= 0.10 * nu), p20=np.mean(np.abs(err) <= 0.20 * nu), frac_neg=np.mean(nh < 0))

def analytic(nu, q, n, T):
    """first-order prediction: SD(nu_hat) from random part (OLS factor) and drift; attenuation from the axial random component."""
    uc = uc_of(T); dLt = q * uc
    sd = np.sqrt(kn2(n) * SIG_T ** 2 + (U_D * T) ** 2) / dLt * nu
    d_eps = q * uc / (nu * LT0)
    var_x_len = (d_eps * LA0) ** 2 * (n + 1) / (12.0 * (n - 1))          # population variance of the axial length ramp (um^2)
    lam = var_x_len / (var_x_len + SIG_A ** 2 * (n - 1) / n)              # (n-1)/n: sample-variance convention of the noise
    return sd, lam

QGRID = np.array([1, 2, 3, 4, 5, 7, 10, 15, 20, 30, 50, 100], float)
CONFIGS = {'A: n=6, T=10 s (PLA2 / flax-like)': (6, 10.0),
           'B: n=13, T=63 s (PLA1-1)': (13, 63.0),
           'C: n=25, T=12 s (dense sampling)': (25, 12.0)}

rows = []
print('=' * 110)
print(f'B1. Monte Carlo, {RUNS} runs per cell.  sigma_r={SIG_T:.2f} um, sigma_a={SIG_A:.2f} um, u(d)={U_D:.4f} um/s, bases {LA0/1e3:.0f} mm')
for cname, (n, T) in CONFIGS.items():
    t = np.linspace(0, T, n)
    print(f'\n--- config {cname}:  uc(T) = {uc_of(T):.2f} um;  OLS factor k_n = {np.sqrt(kn2(n)):.3f};  drift share of uc^2 = {(U_D*T)**2/uc_of(T)**2*100:.0f} %')
    print('     nu    q   | mean   bias  rel.bias |   SD    RMSE  rel.RMSE |  SD(analytic)  lambda | P(|e|<=10%) P(|e|<=20%) | median   IQR  | share nu_hat<0')
    for nu in NUS:
        for q in QGRID:
            d_eps = q * uc_of(T) / (nu * LT0)
            nh = simulate(nu, d_eps, t, RUNS)
            s = summarise(nh, nu); sd_a, lam = analytic(nu, q, n, T)
            rows.append(dict(cfg=cname[0], n=n, T=T, nu=nu, q=q, d_eps_pct=d_eps * 100, sd_pred=sd_a, lam=lam, **s))
            if q in (1, 3, 5, 10, 20, 50):
                print(f'    {nu:.2f} {q:5.0f} | {s["mean"]:6.3f} {s["bias"]:+6.3f} {s["rel_bias"]*100:+6.1f} % | {s["sd"]:6.3f} {s["rmse"]:6.3f} {s["rel_rmse"]*100:6.1f} % |   {sd_a:6.3f}      {lam:5.3f} |   {s["p10"]*100:5.1f} %    {s["p20"]*100:5.1f} %  | {s["median"]:6.3f} {s["iqr"]:6.3f} | {s["frac_neg"]*100:5.1f} %')
with open(os.path.join(OUT, 'monte_carlo_grid.csv'), 'w', newline='') as fh:
    wr = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); wr.writeheader()
    for r in rows:
        wr.writerow({k: (f'{v:.6g}' if isinstance(v, float) else v) for k, v in r.items()})

# ------------------------------------------------------------------ q* as a function of the admissible relative uncertainty r*
print()
print('=' * 110)
print('B2. Generalised criterion: smallest q for which the relative RMSE (RMSE/nu) is <= r*, and for which P(|nu_hat-nu| <= r* nu) >= 95 %')
print('    (fine grid, interpolated; compare with the proposal q* = 1/r*)')
FINE = np.exp(np.linspace(np.log(0.7), np.log(300), 46))

def last_crossing(q, y, level, rising):
    """q at which y crosses `level` for the last time (log-linear interpolation on the grid).
    rising=False: y decreases with q and must stay <= level beyond the crossing; rising=True: y increases and must stay >= level."""
    bad = np.where(y > level)[0] if not rising else np.where(y < level)[0]
    if len(bad) == 0:
        return float(q[0])
    j = bad[-1]
    if j == len(q) - 1:
        return np.nan
    x0, x1 = np.log(q[j]), np.log(q[j + 1]); y0, y1 = y[j], y[j + 1]
    return float(np.exp(x0 + (level - y0) * (x1 - x0) / (y1 - y0))) if y1 != y0 else float(q[j + 1])

qrows = []
for cname, (n, T) in CONFIGS.items():
    t = np.linspace(0, T, n)
    for nu in NUS:
        rr, pp = [], {0.05: [], 0.10: [], 0.20: []}
        for q in FINE:
            d_eps = q * uc_of(T) / (nu * LT0)
            nh = simulate(nu, d_eps, t, max(RUNS // 2, 2000))
            rr.append(np.sqrt(np.mean((nh - nu) ** 2)) / nu)
            for r in pp:
                pp[r].append(np.mean(np.abs(nh - nu) <= r * nu))
        rr = np.array(rr)
        for r in (0.05, 0.10, 0.20):
            qs = last_crossing(FINE, rr, r, rising=False)
            q95 = last_crossing(FINE, np.array(pp[r]), 0.95, rising=True)
            qrows.append(dict(cfg=cname[0], n=n, T=T, nu=nu, r_star=r, q_rmse=qs, q_star_proposed=1 / r, ratio=qs * r, q_p95=q95))
print('    cfg  nu   r*    q (rel.RMSE<=r*)   1/r*   q*r*   | q for P(|e|<=r*nu)>=95 %   (about 2/r* expected)')
for r in qrows:
    print(f'    {r["cfg"]}   {r["nu"]:.2f} {r["r_star"]*100:4.0f} %      {r["q_rmse"]:7.1f}        {r["q_star_proposed"]:5.1f}   {r["ratio"]:5.2f}  |        {r["q_p95"]:7.1f}   ({r["q_p95"]*r["r_star"]:.2f}/r*)')
with open(os.path.join(OUT, 'monte_carlo_qstar.csv'), 'w', newline='') as fh:
    wr = csv.DictWriter(fh, fieldnames=list(qrows[0].keys())); wr.writeheader()
    for r in qrows:
        wr.writerow({k: (f'{v:.6g}' if isinstance(v, float) else v) for k, v in r.items()})

# ------------------------------------------------------------------ fixed strain rate: the drift ceiling q_inf
print()
print('=' * 110)
print('B3. Fixed strain rate (PLA-like, 2.1e-4 /s, nu = 0.35, frames every 2 s): relative RMSE against window duration -> the drift ceiling q_inf = nu Lt0 rate / u(d)')
RATE = 2.1e-4
nu = 0.35
q_inf = nu * LT0 * RATE / U_D
print(f'    q_inf = {q_inf:.1f}  ->  floor of the relative uncertainty 1/q_inf = {100/q_inf:.1f} %')
print('    T(s)  n   d_eps(%)  q_pred | rel.RMSE   rel.bias | SD     | analytic SD(rel) | P(|e|<=10%)')
rrows = []
for T in (4, 6, 8, 10, 14, 20, 30, 45, 63, 100, 200, 400, 1000):
    n = int(T / 2) + 1
    t = np.linspace(0, T, n)
    d_eps = RATE * T
    q = nu * d_eps * LT0 / uc_of(T)
    nh = simulate(nu, d_eps, t, RUNS); s = summarise(nh, nu)
    sd_a = np.sqrt(kn2(n) * SIG_T ** 2 + (U_D * T) ** 2) / (nu * d_eps * LT0)
    rrows.append(dict(T=T, n=n, d_eps_pct=d_eps * 100, q_pred=q, **s))
    print(f'  {T:5d} {n:3d}   {d_eps*100:6.3f}  {q:6.1f} |  {s["rel_rmse"]*100:6.1f} %  {s["rel_bias"]*100:+6.1f} % | {s["sd"]:.3f} |   {sd_a*100:6.1f} %        | {s["p10"]*100:5.1f} %')
with open(os.path.join(OUT, 'monte_carlo_rate_sweep.csv'), 'w', newline='') as fh:
    wr = csv.DictWriter(fh, fieldnames=list(rrows[0].keys())); wr.writeheader()
    for r in rrows:
        wr.writerow({k: (f'{v:.6g}' if isinstance(v, float) else v) for k, v in r.items()})

# ------------------------------------------------------------------ confront the model with the dispersion observed in the real tests
print()
print('=' * 110)
print('B4. Noise-model prediction at the real conditions of each test (actual frame times and axial strain span) versus the observed dispersion of nu_hat')
print('    The observed dispersion is the standard deviation between tests on one specimen (s_T, as in Table 10), i.e. repeatability of the whole chain.')
def real_windows(mat):
    out = []
    for sp, tests in c.SETS[mat].items():
        for test in tests:
            res = []
            for f in c.readings_for(mat, test):
                d, _ = c.clean(c.read_track(f), mat != 'Steel 1008')
                i0, i1 = c.window(d, test)
                ea = (d['La'] - d['La'][0]) / d['La'][0]
                res.append((d['t'][i0:i1] - d['t'][i0], ea[i0:i1] - ea[i0], c.regress(d, i0, i1)['nu']))
            nuhat = np.mean([r[2] for r in res])
            out.append((sp, test, res[0][0], np.mean([r[1][-1] for r in res]), nuhat))
    return out
NU_REF = {'PDMS': c.MAT['PDMS']['nu_ref'], 'PLA': 0.35, 'PLA + flax': 0.35, 'Steel 1008': c.MAT['Steel 1008']['nu_ref']}
cmp_rows = []
for mat in ('PDMS', 'PLA', 'PLA + flax', 'Steel 1008'):
    nu_ref = NU_REF[mat]
    per_spec = {}
    for sp, test, t, dea, nuhat in real_windows(mat):
        if mat == 'Steel 1008':
            dea = 0.9 * c.MAT[mat]['sp_over_E']
        nh = simulate(nu_ref, dea, t, RUNS)
        per_spec.setdefault(sp, []).append((test, len(t), t[-1], dea, nh.std(ddof=1), np.mean(nh) - nu_ref, nuhat))
    # pooled within-specimen SD of the observed test means, and rms of the predicted SD
    num = den = 0.0; pred2 = []; dof = 0
    for sp, v in per_spec.items():
        obs = np.array([x[6] for x in v])
        if len(obs) > 1:
            num += np.var(obs, ddof=1) * (len(obs) - 1); dof += len(obs) - 1
        pred2 += [x[4] ** 2 for x in v if len(obs) > 1]
    s_T = np.sqrt(num / dof) if dof else np.nan
    pred = np.sqrt(np.mean(pred2)) if pred2 else np.nan
    print(f'    {mat:11s}: tests {sum(len(v) for v in per_spec.values()):2d}, pooled within-specimen SD of the test means s_T = {s_T:.4f} ({dof} dof); '
          f'predicted SD (rms over tests, noise model) = {pred:.4f};  observed/predicted = {s_T/pred:.2f}')
    for sp, v in per_spec.items():
        for x in v:
            print(f'        {x[0]:10s} n={x[1]:2d} T={x[2]:5.0f} s  d_eps={x[3]*100:6.3f} %  predicted SD={x[4]:.4f} (bias {x[5]:+.4f})   observed nu_hat={x[6]:+.3f}')
    cmp_rows.append(dict(mat=mat, n_tests=sum(len(v) for v in per_spec.values()), dof=dof, s_T=s_T, sd_pred=pred, ratio=s_T / pred if pred else np.nan))
with open(os.path.join(OUT, 'monte_carlo_vs_observed.csv'), 'w', newline='') as fh:
    wr = csv.DictWriter(fh, fieldnames=list(cmp_rows[0].keys())); wr.writeheader()
    for r in cmp_rows:
        wr.writerow({k: (f'{v:.6g}' if isinstance(v, float) else v) for k, v in r.items()})
print('\nCSV written to', OUT)
