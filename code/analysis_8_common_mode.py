"""
analysis_8: simulation of the common-mode scale error of Eq. (6) and the convergence of nu_hat towards -1 (synthetic data + the steel tests).

Start from a known nu, add to both strain channels a common error delta(t),
    eps_a,m = eps_a + delta(t),      eps_t,m = -nu eps_a + delta(t),
increase |delta| progressively and follow nu_hat as it leaves nu and converges on -1. The tracking algorithm is not involved.

Closed forms used as the reference (OLS slope of eps_t,m on eps_a,m, R = SD(delta)/SD(eps_a) over the window):
    (a) delta independent of eps_a           nu_hat = (nu - R^2) / (1 + R^2)            -> -1
    (b) delta = k eps_a (scale error growing with the load, e.g. the recession of the imaged face)   nu_hat = (nu - k) / (1 + k)   -> -1
    (g) anisotropic: transverse error g*delta                                          nu_hat -> -g
    relative bias:  -R^2 (1 + nu) / (nu (1 + R^2))  ->  |bias| <= r*  requires  R^2 <= r* nu / (1 + nu - r* nu) =: X(r*, nu)   (same X for k in (b))
Out-of-plane translation of the imaged face by dz changes the scale of both axes by delta = -dz / Z  (Z = 150 mm: 6.7e3 ue per mm).

Outputs (OUT_DIR, default ../results/tables): common_mode_curves.csv, common_mode_tolerance.csv, common_mode_steel_anchor.csv,
common_mode_steel_first_m_frames.csv
"""
import os, sys, csv
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import poisson_core as c

OUT = os.environ.get('OUT_DIR', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results', 'tables'))
os.makedirs(OUT, exist_ok=True)
RUNS = int(os.environ.get('MC_RUNS', 20000))
Z_MM = 150.0
rng = np.random.default_rng(20261026)
np.set_printoptions(precision=3, suppress=True, linewidth=170)

def ols_nu(x, y):
    xm = x.mean(-1, keepdims=True); ym = y.mean(-1, keepdims=True)
    return -((x - xm) * (y - ym)).sum(-1) / ((x - xm) ** 2).sum(-1)

def X(rstar, nu):
    return rstar * nu / (1 + nu - rstar * nu)

# ------------------------------------------------------------------ C1. nu_hat against the size of the common-mode error
N = 13
eps = np.linspace(0, 1, N)                       # normalised axial ramp; only ratios matter
sd_eps = eps.std(ddof=1)
RS = np.array([0, 0.02, 0.05, 0.1, 0.163, 0.3, 0.5, 1, 2, 3, 5, 10, 30, 100])
rows = []
print('=' * 104)
print(f'C1. nu_hat against R = SD(delta)/SD(eps_a), n = {N} frames, {RUNS} runs; analytic values in brackets')
print('    nu    R   | (a) delta independent of eps_a: mean [analytic]  P10-P90  | (b) delta = k eps_a, k=R: [analytic] | (g) anisotropic g=0.5 | g=2')
for nu in (0.30, 0.35, 0.40, 0.50):
    for R in RS:
        s = R * sd_eps
        d = rng.normal(0, s, (RUNS, N)) if R > 0 else np.zeros((RUNS, N))
        x = eps[None, :] + d
        y = -nu * eps[None, :] + d
        nh = ols_nu(x, y)
        an_a = (nu - R ** 2) / (1 + R ** 2)
        # (b) proportional
        xb = eps * (1 + R); yb = -nu * eps + R * eps
        nb = -np.polyfit(xb, yb, 1)[0]; an_b = (nu - R) / (1 + R)
        # (g) anisotropic, transverse error g*delta
        ng = {g: ols_nu(x, -nu * eps[None, :] + g * d).mean() for g in (0.5, 2.0)}
        p10, p90 = np.percentile(nh, [10, 90])
        rows.append(dict(nu=nu, R=R, mean_a=nh.mean(), p10_a=p10, p90_a=p90, analytic_a=an_a, nu_b=nb, analytic_b=an_b, g05=ng[0.5], g2=ng[2.0]))
        if nu == 0.35 or R in (0, 0.163, 1, 100):
            print(f'    {nu:.2f} {R:6.3f} |       {nh.mean():+7.3f} [{an_a:+7.3f}]   {p10:+7.3f} {p90:+7.3f}            |      {nb:+7.3f} [{an_b:+7.3f}]        |    {ng[0.5]:+7.3f}        | {ng[2.0]:+7.3f}')
with open(os.path.join(OUT, 'common_mode_curves.csv'), 'w', newline='') as fh:
    wr = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); wr.writeheader()
    for r in rows:
        wr.writerow({k: (f'{v:.6g}' if isinstance(v, float) else v) for k, v in r.items()})

# ------------------------------------------------------------------ C1b. load-application transient (step-like, common to both channels) at the start of the window
print()
print('=' * 104)
print('C1b. Step-like common-mode transient delta(t) = -d0 (1 - exp(-t/tau)), tau = one frame interval, ramp with the strain span and duration of each case')
print('     window starting at frame 0 (transient inside) against window starting after 3 discarded frames (rule of the paper)')
cases = {'steel-like (nu 0.2667, span 0.135 %, 22 frames, 2 s)': (0.2667, 0.00135, 22, 2.0),
         'PLA1-1-like (nu 0.35, span 0.9 %, 13 frames, 5 s)': (0.35, 0.0090, 16, 5.0),
         'flax-like (nu 0.35, span 0.23 %, 9 frames, 2 s)': (0.35, 0.0023, 9, 2.0)}
for lab, (nu, span, n, dt) in cases.items():
    t = np.arange(n) * dt
    e = span * (t / t[-1])
    print(f'   {lab}')
    print('      d0 (ue)   d0/span | nu_hat window from frame 0 | from frame 3')
    for d0 in (0, 100, 300, 600, 1100, 2000, 5000):
        dd = -d0 * 1e-6 * (1 - np.exp(-t / dt))
        n0 = ols_nu(e + dd, -nu * e + dd)
        n3 = ols_nu((e + dd)[3:], (-nu * e + dd)[3:])
        print(f'      {d0:6d}   {d0*1e-6/span:7.2f} |        {float(n0):+7.3f}            |  {float(n3):+7.3f}')

# ------------------------------------------------------------------ C2. tolerance: how large a common-mode error the criterion tolerates
print()
print('=' * 104)
print('C2. Tolerated common-mode error for a relative bias <= r*.  X = r* nu / (1 + nu - r* nu);  (a) R <= sqrt(X);  (b) k <= X')
print('     nu     r*      X     R_max=sqrt(X)')
tol = []
for nu in (0.30, 0.35, 0.40, 0.50):
    for rs in (0.05, 0.10, 0.20):
        x = X(rs, nu)
        print(f'    {nu:.2f}  {rs*100:4.0f} %  {x:7.4f}   {np.sqrt(x):6.3f}')
print()
print('    Equivalent out-of-plane motion for the executed windows (nu_ref as in Table 9; SD of eps_a over the retained window; Z = 150 mm; r* = 10 %)')
print('    window            nu_ref  n   span(%)  SD(eps_a)(ue) | (a) delta_rms,max (ue)  dz_rms,max (um) | (b) k_max=X: delta at window end (ue)  dz at window end (um)')
NU_REF = {'PDMS': c.MAT['PDMS']['nu_ref'], 'PLA': 0.35, 'PLA + flax': 0.35, 'Steel 1008': c.MAT['Steel 1008']['nu_ref']}
agg = {}
for mat, specs in c.SETS.items():
    for sp, tests in specs.items():
        for test in tests:
            vals = []
            for f in c.readings_for(mat, test)[:1]:
                d, _ = c.clean(c.read_track(f), mat != 'Steel 1008')
                i0, i1 = c.window(d, test)
                ea = (d['La'] - d['La'][0]) / d['La'][0]
                span = ea[i1 - 1] - ea[i0]
                sd = ea[i0:i1].std(ddof=0)     # root-mean-square deviation of eps_a over the window (same normalisation as the steel ramp below and as the root-mean-square delta of Table 9)
                if mat == 'Steel 1008':          # elastic strain is not observable; use the protocol limit as an upper bound for the signal
                    span = 0.9 * c.MAT[mat]['sp_over_E']; sd = span * np.sqrt((i1 - i0 + 1) / (12.0 * (i1 - i0 - 1)))
                vals.append((i1 - i0, span, sd))
            agg.setdefault(mat, []).append((test,) + vals[0])
sel = [('PDMS', 'PDMS_T5_1'), ('PLA', 'PVT1'), ('PLA', 'PVT2_1'), ('PLA + flax', 'PLT2_2'), ('Steel 1008', 'PAT1_2')]
for mat, test in sel:
    for tt in agg[mat]:
        if tt[0] == test:
            _, n, span, sd = tt
            nu = NU_REF[mat]; x = X(0.10, nu)
            dr = np.sqrt(x) * sd; kmax_ue = x * span
            print(f'    {test:10s}        {nu:.3f}  {n:2d}  {span*100:7.3f}  {sd*1e6:9.0f}     |  {dr*1e6:12.0f}            {dr*Z_MM*1e3:9.1f}      |        {kmax_ue*1e6:10.0f}                      {kmax_ue*Z_MM*1e3:8.1f}')
            tol.append(dict(test=test, nu=nu, n=n, span=span, sd_eps=sd, X=x, delta_rms_max_ue=dr * 1e6, dz_rms_max_um=dr * Z_MM * 1e3,
                            delta_end_max_ue=kmax_ue * 1e6, dz_end_max_um=kmax_ue * Z_MM * 1e3))
with open(os.path.join(OUT, 'common_mode_tolerance.csv'), 'w', newline='') as fh:
    wr = csv.DictWriter(fh, fieldnames=list(tol[0].keys())); wr.writeheader()
    for r in tol:
        wr.writerow({k: (f'{v:.6g}' if isinstance(v, float) else v) for k, v in r.items()})

# ------------------------------------------------------------------ C3. the steel tests: robustness of the "-1" and the common-mode anchor
print()
print('=' * 104)
print('C3. Steel: nu_hat for windows that include the load-application frames (mean of the 3 readings of each test; individual readings in brackets)')
def steel_nu(test, sel):
    v = []
    for f in c.readings_for('Steel 1008', test):
        d, _ = c.clean(c.read_track(f), False)
        N = len(d['La']); i0, i1 = c.window(d, test)
        s, e = sel(N)
        v.append(c.regress(d, s, e)['nu'])
    return np.array(v)
W = [('all frames [0, N)', lambda N: (0, N)), ('all but the last frame [0, N-1)', lambda N: (0, N - 1)), ('[0, N-3)  (end discarded, start kept)', lambda N: (0, N - 3)),
     ('first six frames [0, 6)', lambda N: (0, 6)), ('retained window [3, N-3)', lambda N: (3, N - 3))]
print('    window                                   ' + '   '.join(f'{t:>26s}' for t in ('PAT1_1', 'PAT1_2', 'PAT1_3')))
anchor = []
for lab, fn in W:
    cells = []
    for t in ('PAT1_1', 'PAT1_2', 'PAT1_3'):
        v = steel_nu(t, fn); cells.append(f'{v.mean():+6.3f} ({v.min():+.2f}..{v.max():+.2f})')
        anchor.append(dict(window=lab, test=t, mean=v.mean(), lo=v.min(), hi=v.max()))
    print(f'    {lab:40s} ' + '   '.join(f'{x:>26s}' for x in cells))
d1, _ = c.clean(c.read_track(c.readings_for('Steel 1008', 'PAT1_1')[0]), False)
print(f'    (PAT1_1 reading 1: last frame at t = {d1["t"][-1]:.0f} s, {d1["t"][-1]-d1["t"][-2]:.0f} s after the previous one; it alone moves the all-frames value from about -0.7 to -1.08)')

print()
print('C3b. Steel: how robust is "nu_hat ~ -1" to the length m of the window that starts at frame 0?  windows [0, m), mean of the 3 readings of each test')
print('     m   |    PAT1_1     PAT1_2     PAT1_3   | mean of the 3 tests')
sens = []
for m in (4, 5, 6, 7, 8, 9, 10, 12):
    vals = [steel_nu(t, lambda N, m=m: (0, m)).mean() for t in ('PAT1_1', 'PAT1_2', 'PAT1_3')]
    sens.append(dict(m=m, PAT1_1=vals[0], PAT1_2=vals[1], PAT1_3=vals[2], mean=float(np.mean(vals))))
    print(f'    {m:2d}   |  {vals[0]:+7.3f}   {vals[1]:+7.3f}   {vals[2]:+7.3f}   |  {np.mean(vals):+7.3f}')
with open(os.path.join(OUT, 'common_mode_steel_first_m_frames.csv'), 'w', newline='') as fh:
    wr = csv.DictWriter(fh, fieldnames=list(sens[0].keys())); wr.writeheader()
    for r in sens:
        wr.writerow({k: (f'{v:.6g}' if isinstance(v, float) else v) for k, v in r.items()})

print()
print('    Decomposition of the first six frames with the strain-gauge value nu = 0.2667 (isotropic model: eps = (x - y)/(1 + nu), delta = (nu x + y)/(1 + nu))')
print('    test     reading | nu_hat(OLS) | SD(eps_hat) ue  SD(delta_hat) ue   R_hat | nu_hat from R_hat via (a) | transient amplitude (ue) | elastic strain expected in these frames (ue)')
nu_s = c.MAT['Steel 1008']['nu_ref']
for t in ('PAT1_1', 'PAT1_2', 'PAT1_3'):
    for k, f in enumerate(c.readings_for('Steel 1008', t)):
        d, _ = c.clean(c.read_track(f), False)
        x = (d['La'][:6] - d['La'][0]) / d['La'][0]; y = (d['Lt'][:6] - d['Lt'][0]) / d['Lt'][0]
        eh = (x - y) / (1 + nu_s); dh = (nu_s * x + y) / (1 + nu_s)
        R = dh.std(ddof=1) / eh.std(ddof=1)
        # elastic strain expected in the first six frames: protocol limit spread linearly over the retained window duration
        i0, i1 = c.window(d, t)
        T_ret = d['t'][i1 - 1] - d['t'][i0]
        exp_el = 0.9 * c.MAT['Steel 1008']['sp_over_E'] * (d['t'][5] - d['t'][0]) / T_ret
        print(f'    {t}    R{k+1}   |   {-np.polyfit(x, y, 1)[0]:+7.3f}   |  {eh.std(ddof=1)*1e6:9.0f}   {dh.std(ddof=1)*1e6:12.0f}   {R:7.2f} |        {(nu_s-R**2)/(1+R**2):+7.3f}          |  {abs(dh[-1]-dh[0])*1e6:9.0f}              |  {exp_el*1e6:7.0f}')
with open(os.path.join(OUT, 'common_mode_steel_anchor.csv'), 'w', newline='') as fh:
    wr = csv.DictWriter(fh, fieldnames=list(anchor[0].keys())); wr.writeheader()
    for r in anchor:
        wr.writerow({k: (f'{v:.6g}' if isinstance(v, float) else v) for k, v in r.items()})
print('\nCSV written to', OUT)
