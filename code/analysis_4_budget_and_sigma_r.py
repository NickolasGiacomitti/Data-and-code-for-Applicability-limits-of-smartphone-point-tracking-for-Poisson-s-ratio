"""
analysis_4: uncertainty budget. Adds the window-rule component (rectangular, half-range of the 2 + 2, 3 + 3 and 4 + 4 means) to the PLA and
PLA + flax budgets; q_pred with other random components; out-of-plane equivalent of the steel load-application transient.
"""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, poisson_core as c
from scipy import stats
res = json.load(open(os.environ.get('RESULTS_JSON', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results', 'pipeline', 'results.json'))))
print(list(res.keys())[:30])
S = res['SUM'] if 'SUM' in res else res.get('summary')
for m in ['PLA', 'PLA + flax']:
    s = S[m]
    print(m, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in s.items() if k in ('nu', 'uA', 'nuA', 'uB', 'nuB', 'uc_nu', 'nu_eff', 'k', 'U', 's_T', 'dof_T', 'Ntests', 'q_pred', 'q_meas', 'Tw_med', 'ea_w_med')})

# (1) add the window-rule component (rectangular, half-range from 2+2 .. 4+4) to the budget
def budget(m, hw, dof_w):
    s = S[m]
    uA, nuA, uB, nuB = s['uA'], s['nuA'], s['uB'], s['nuB']
    uW = hw / np.sqrt(3)
    ucn = np.sqrt(uA**2 + uB**2 + uW**2)
    nueff = ucn**4 / (uA**4/nuA + uB**4/nuB + uW**4/dof_w)
    k = stats.t.ppf(0.975, np.floor(nueff))
    return uW, ucn, nueff, k, k*ucn
for m, hw in [('PLA', 0.018), ('PLA + flax', 0.093)]:
    for dof_w in (5, 1e6):
        uW, ucn, ne, k, U = budget(m, hw, dof_w)
        print(f'{m}: window half-range {hw}, u_W {uW:.3f}, dof_W {dof_w:g} -> u_c {ucn:.3f}, nu_eff {ne:.1f}, k {k:.2f}, U = {U:.3f}')

# (2) q_pred with a polymer sigma_r of 2.9 um instead of 1.91
def uc2(T, sr): return np.sqrt(sr**2 + (c.U_D*T)**2)
for m in ['PLA', 'PLA + flax']:
    qs = []; qs2 = []
    for r in c.R:
        if r['mat'] == m and 'q_pred' in r:
            T = r['fixed']['Tw']
            num = r['q_pred'] * r['uc']
            qs.append(r['q_pred']); qs2.append(num / uc2(T, 2.9))
    print(f'{m}: median q_pred {np.median(qs):.1f} (sigma_r 1.91) -> {np.median(qs2):.1f} (sigma_r 2.9)')

# (3) equivalent out-of-plane displacement of the steel transient
for dL in (25.0, 27.0):
    print(f'steel transient {dL} um on a 24 mm base: apparent strain {dL/24000*1e6:.0f} ue -> out-of-plane displacement {dL/24000*150:.3f} mm at Z=150 mm')
# (4) relative uncertainty of sigma_r and u(d)
print('u(d): n=4 sessions, 3 dof -> relative uncertainty of an SD with 3 dof ~ %.0f %%' % (100/np.sqrt(2*3)))
print('sigma_r: 3 tests, 2 dof -> %.0f %%' % (100/np.sqrt(2*2)))
# (5) attainable q with better sigma_r (e.g. 2x zoom halves sigma_r and u(d) in um if both are px-limited) for PLA at 0.9 sigma_p/E over 90 s
for sr, ud, lab in [(1.91, 0.0723, 'present'), (0.955, 0.0362, 'both halved')]:
    eps = 0.0091; T = eps/2.5e-4*1.0   # 0.91 % at 2.5e-4 1/s -> 36 s
    uc = np.sqrt(sr**2 + (ud*T)**2); dLt = 0.33*eps*24000
    print(f'{lab}: PLA to 0.91 % at 2.5e-4/s (T={T:.0f}s): dLt {dLt:.0f} um, u_c {uc:.2f}, q {dLt/uc:.0f}')
