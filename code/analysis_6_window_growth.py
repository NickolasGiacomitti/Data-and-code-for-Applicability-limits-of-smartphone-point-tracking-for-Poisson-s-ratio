"""
analysis_6: nu as a function of the quantification ratio q with a progressively growing window (existing data only).

For PLA1-1 (PVT1) and the other PLA / PLA + flax tests, nu is recomputed with a window that grows from the start of the retained window, and
for every window the maximum axial strain, the transverse displacement, the duration, q = |dLt| / uc(T), nu and R^2 are stored.
The tracking algorithm and the pipeline of poisson_analysis.py are not touched: windows are cut from the cleaned series returned by
poisson_core (same cleaning, same first-frame referencing, same OLS slope as Table A.1).

Outputs (OUT_DIR, default ../results/tables):
  window_growth_cumulative.csv  one row per reading x window (mode 'after' = start at the first retained frame, i.e. 3 frames discarded;
                                mode 'from0' = start at frame 0, transient included)
  window_growth_sliding.csv     one row per reading x fixed-length sliding window (non-nested)
Printed: PVT1 table, pooled summaries, and a comparison of observed and noise-model-predicted dispersion.

Notes on interpretation:
  * Cumulative windows are nested, so they converge to the full-window value by construction; the sliding windows are the check
    that this convergence is not trivial.
  * q_meas contains the measured slope (nu_hat = q_meas * uc / (Lt0 * d_eps_a)), so it is coupled to nu_hat;
    q_pred = nu_ref * d_eps_a * Lt0 / uc (nu_ref = 0.35 for PLA and PLA + flax) is independent of the measured slope. Both are stored.
  * All windows of one test overlap and the three readings of one test are the same images: results are descriptive.
"""
import os, sys, csv
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy import stats
import poisson_core as c

OUT = os.environ.get('OUT_DIR', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results', 'tables'))
os.makedirs(OUT, exist_ok=True)
np.set_printoptions(precision=3, suppress=True, linewidth=170)

NU_REF = {'PLA': 0.35, 'PLA + flax': 0.35, 'PDMS': c.MAT['PDMS']['nu_ref'], 'Steel 1008': c.MAT['Steel 1008']['nu_ref']}
SIG_R = c.SIG_T          # in-test transverse random component (um)
U_D = c.U_D              # drift-rate standard uncertainty (um/s)

def kn2(n):
    """variance factor of an OLS slope on n equally spaced points: 12 (n-1) / (n (n+1))"""
    return 12.0 * (n - 1) / (n * (n + 1))

def readings():
    for mat, specs in c.SETS.items():
        polymer = mat != 'Steel 1008'
        for sp, tests in specs.items():
            for test in tests:
                for f in c.readings_for(mat, test):
                    d, flags = c.clean(c.read_track(f), polymer)
                    i0, i1 = c.window(d, test)
                    yield mat, sp, test, os.path.basename(f)[-6:-4], d, i0, i1

def one_window(d, s, e, mat):
    La, Lt, t = d['La'], d['Lt'], d['t']
    ea = (La - La[0]) / La[0]; et = (Lt - Lt[0]) / Lt[0]
    lr = stats.linregress(ea[s:e], et[s:e])
    T = float(t[e - 1] - t[s]); uc = c.uc(T)
    dLa = La[e - 1] - La[s]
    dLt = stats.linregress(La[s:e], Lt[s:e]).slope * dLa
    dea = dLa / La[0]
    nu_ref = NU_REF[mat]
    if mat == 'Steel 1008':
        # elastic strain is not observable at this q; use the protocol limit (0.9 sigma_p/E) spread over the retained window as upper bound
        dea_ind = 0.9 * c.MAT[mat]['sp_over_E']
    else:
        dea_ind = dea
    q_pred = abs(nu_ref * dea_ind * Lt[0]) / uc
    # noise-model prediction of the standard deviation of nu_hat for this window (random part with OLS factor, drift as a slope bias)
    dLt_ref = abs(nu_ref * dea_ind * Lt[0])
    sd_rel_pred = np.sqrt(kn2(e - s) * SIG_R ** 2 + (U_D * T) ** 2) / dLt_ref
    return dict(n=e - s, s=s, e=e, T=T, ea_max=float(ea[e - 1]), dea=float(dea), dLt=float(dLt), uc=uc,
                q_meas=abs(dLt) / uc, q_pred=q_pred, nu=-lr.slope, R2=lr.rvalue ** 2, se=lr.stderr,
                sd_rel_pred=sd_rel_pred)

cum_rows, sld_rows = [], []
for mat, sp, test, rd, d, i0, i1 in readings():
    if len(d['La']) - 0 < 6:
        continue
    for mode, s in (('after', i0), ('from0', 0)):
        for e in range(s + 3, i1 + 1):
            w = one_window(d, s, e, mat)
            cum_rows.append(dict(mat=mat, spec=sp, test=test, reading=rd, mode=mode, **w))
    for k in range(3, i1 - i0 + 1):
        for a in range(i0, i1 - k + 1):
            w = one_window(d, a, a + k, mat)
            sld_rows.append(dict(mat=mat, spec=sp, test=test, reading=rd, k=k, **w))

def dump(rows, name):
    keys = list(rows[0].keys())
    with open(os.path.join(OUT, name), 'w', newline='') as fh:
        wr = csv.DictWriter(fh, fieldnames=keys); wr.writeheader()
        for r in rows:
            wr.writerow({k: (f'{v:.6g}' if isinstance(v, float) else v) for k, v in r.items()})
dump(cum_rows, 'window_growth_cumulative.csv'); dump(sld_rows, 'window_growth_sliding.csv')

def mean_over_readings(rows, test, mode, n):
    sel = [r for r in rows if r['test'] == test and r['mode'] == mode and r['n'] == n]
    keys = ['T', 'ea_max', 'dea', 'dLt', 'uc', 'q_meas', 'q_pred', 'nu', 'R2', 'se', 'sd_rel_pred']
    return {k: float(np.mean([r[k] for r in sel])) for k in keys}, len(sel)

print('=' * 100)
print('A1. PLA1-1 (PVT1): cumulative windows, mean of the 3 readings.  mode = after (start at first retained frame)')
print(f'   nu_ref for q_pred = {NU_REF["PLA"]}; sigma_r = {SIG_R:.2f} um; u(d) = {U_D:.3f} um/s')
print('   n   T(s)  ea_max(%)  d_ea(%)  dLt(um)   uc(um)  q_meas  q_pred   nu_hat    R2     se(nu)  pred.SD(nu)/nu')
for mode in ('after', 'from0'):
    if mode == 'from0':
        print('   --- mode from0 (start at frame 0, load-application transient included) ---')
    ns = sorted(set(r['n'] for r in cum_rows if r['test'] == 'PVT1' and r['mode'] == mode))
    for n in ns:
        m, _ = mean_over_readings(cum_rows, 'PVT1', mode, n)
        print(f'  {n:3d}  {m["T"]:5.1f}  {m["ea_max"]*100:8.3f}  {m["dea"]*100:7.3f}  {abs(m["dLt"]):7.1f}  {m["uc"]:6.2f}  {m["q_meas"]:6.1f}  {m["q_pred"]:6.1f}  {m["nu"]:7.3f}  {m["R2"]:6.3f}  {m["se"]:7.3f}   {m["sd_rel_pred"]:6.3f}')

print()
print('=' * 100)
print('A2. All PLA and PLA+flax tests, cumulative windows (mode after): nu_hat at n = 3 .. full window (mean of 3 readings); q_pred in brackets')
for mat in ('PLA', 'PLA + flax'):
    tests = sorted(set(r['test'] for r in cum_rows if r['mat'] == mat and r['mode'] == 'after'))
    for test in tests:
        ns = sorted(set(r['n'] for r in cum_rows if r['test'] == test and r['mode'] == 'after'))
        cells = []
        for n in ns:
            m, _ = mean_over_readings(cum_rows, test, 'after', n)
            cells.append(f'{m["nu"]:6.3f}[{m["q_pred"]:4.1f}]')
        print(f'  {test:8s} ' + ' '.join(cells))

print()
print('=' * 100)
print('A3. Pooled PLA + PLA+flax cumulative windows (mode after): deviation of nu_hat from the test\'s full-window value and from nominal 0.35, binned by q_pred')
print('    (nested windows -> deviation from the full-window value shrinks by construction; the nominal-value column carries specimen-level differences)')
bins = [0, 3, 5, 7, 10, 15, 100]
sel = [r for r in cum_rows if r['mat'] in ('PLA', 'PLA + flax') and r['mode'] == 'after']
# full-window value per reading
full = {}
for r in sel:
    key = (r['test'], r['reading'])
    if key not in full or r['n'] > full[key]['n']:
        full[key] = r
print('   q_pred bin      windows tests | median |nu-nu_full|/nu_full  P90 | median |nu-0.35|/0.35  P90 | share within +/-10 % of nu_full | within +/-10 % of 0.35')
for lo, hi in zip(bins[:-1], bins[1:]):
    s = [r for r in sel if lo <= r['q_pred'] < hi]
    if not s:
        continue
    dev_f = np.array([abs(r['nu'] - full[(r['test'], r['reading'])]['nu']) / abs(full[(r['test'], r['reading'])]['nu']) for r in s])
    dev_n = np.array([abs(r['nu'] - 0.35) / 0.35 for r in s])
    print(f'   {lo:>3}-{hi:<3}        {len(s):6d} {len(set(r["test"] for r in s)):5d} |  {np.median(dev_f)*100:8.1f} %  {np.percentile(dev_f,90)*100:8.1f} % |  {np.median(dev_n)*100:8.1f} % {np.percentile(dev_n,90)*100:8.1f} % |  {np.mean(dev_f<=0.10)*100:6.0f} %  |  {np.mean(dev_n<=0.10)*100:6.0f} %')

print()
print('=' * 100)
print('A4. Sliding (non-nested) windows of fixed length k, PLA and PLA+flax: observed spread of nu_hat about the test full-window value vs noise-model prediction')
print('    z = (nu_hat_w - nu_full_test) / (nu_full_test * pred.SD_rel(w)).  SD(z) ~ 1 would mean the random+drift model accounts for the sub-window scatter.')
print('    (sub-windows are subsets of the same data as the reference: their scatter is expected to be somewhat BELOW the independent-noise prediction)')
print('    k   windows  tests  median q_pred  SD(nu_hat)/nu_full (obs)  pred.SD_rel (mean)  robust SD(z)  SD(z)')
fullnu = {}
for r in cum_rows:
    if r['mode'] == 'after':
        key = (r['test'], r['reading'])
        if key not in fullnu or r['n'] > fullnu[key][0]:
            fullnu[key] = (r['n'], r['nu'])
for k in range(3, 14):
    s = [r for r in sld_rows if r['mat'] in ('PLA', 'PLA + flax') and r['k'] == k]
    if len(s) < 3:
        continue
    nuf = np.array([fullnu[(r['test'], r['reading'])][1] for r in s])
    nu_w = np.array([r['nu'] for r in s])
    pred = np.array([r['sd_rel_pred'] for r in s])      # relative to nu_ref = 0.35 -> convert to the test's own scale
    z = (nu_w - nuf) / (0.35 * pred)
    obs_rel = np.std((nu_w - nuf) / nuf, ddof=1)
    mad = 1.4826 * np.median(np.abs(z - np.median(z)))
    print(f'  {k:3d}  {len(s):7d}  {len(set(r["test"] for r in s)):5d}  {np.median([r["q_pred"] for r in s]):9.1f}   {obs_rel:12.3f}              {np.mean(pred):8.3f}    {mad:8.2f}   {np.std(z, ddof=1):6.2f}')

print()
print('=' * 100)
print('A5. Test-level (full retained window) nu_hat versus the noise-model prediction at the nominal value 0.35')
print('    test      n   T(s)  q_pred  q_meas | nu_hat (3 readings mean) | pred.SD(nu)  z = (nu_hat-0.35)/pred.SD')
tz = []
for mat in ('PLA', 'PLA + flax'):
    tests = sorted(set(r['test'] for r in cum_rows if r['mat'] == mat and r['mode'] == 'after'))
    for test in tests:
        n_full = max(r['n'] for r in cum_rows if r['test'] == test and r['mode'] == 'after')
        m, _ = mean_over_readings(cum_rows, test, 'after', n_full)
        psd = 0.35 * m['sd_rel_pred']
        z = (m['nu'] - 0.35) / psd
        tz.append((mat, test, m['nu'], psd, z))
        print(f'   {test:8s} {n_full:3d} {m["T"]:6.1f} {m["q_pred"]:6.1f} {m["q_meas"]:6.1f} |   {m["nu"]:6.3f}                |  {psd:6.3f}      {z:+6.2f}')
for mat in ('PLA', 'PLA + flax'):
    v = np.array([x[2] for x in tz if x[0] == mat]); p = np.array([x[3] for x in tz if x[0] == mat])
    print(f'   {mat:11s}: tests {len(v)}, mean nu {v.mean():.3f}, observed SD between tests {v.std(ddof=1):.3f}, rms predicted noise SD {np.sqrt(np.mean(p**2)):.3f}, '
          f'ratio observed/predicted {v.std(ddof=1)/np.sqrt(np.mean(p**2)):.2f}')
allv = np.array([x[2] for x in tz]); allp = np.array([x[3] for x in tz])
print(f'   pooled PLA + flax (11 tests): SD {allv.std(ddof=1):.3f} vs rms predicted {np.sqrt(np.mean(allp**2)):.3f} -> ratio {allv.std(ddof=1)/np.sqrt(np.mean(allp**2)):.2f}')

print()
print('=' * 100)
print('A6. Transient: nu_hat with the window starting at frame 0 vs at the first retained frame (full retained end), mean of 3 readings')
for mat, test in (('PLA', 'PVT1'), ('Steel 1008', 'PAT1_1'), ('Steel 1008', 'PAT1_2'), ('Steel 1008', 'PAT1_3'), ('PLA + flax', 'PLT1_1'), ('PLA', 'PVT2_1')):
    out = {}
    for mode in ('after', 'from0'):
        ns = [r['n'] for r in cum_rows if r['test'] == test and r['mode'] == mode]
        m, _ = mean_over_readings(cum_rows, test, mode, max(ns))
        out[mode] = (max(ns), m['nu'], m['q_pred'], m['R2'])
    print(f'   {test:8s} after: n={out["after"][0]:2d} nu={out["after"][1]:+.3f} R2={out["after"][3]:.2f} q_pred={out["after"][2]:5.1f}   |  from0: n={out["from0"][0]:2d} nu={out["from0"][1]:+.3f} R2={out["from0"][3]:.2f} q_pred={out["from0"][2]:5.1f}')
print('\nCSV written to', OUT)
