"""
analysis_1: noise, common-mode content and window sensitivity of the tracked series (existing data only).
  A  residual standard deviation of the polymers about a linear trend, against the random component of steel
  E  random component per steel test
  B  correlation of the axial and transverse residuals
  C  start x end window sensitivity
  D  relative error of nu against q in sub-windows
"""
import os, sys, glob
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy import stats
import poisson_core as c

np.set_printoptions(precision=3, suppress=True)

def iter_readings(mats=None):
    for mat, specs in c.SETS.items():
        if mats and mat not in mats:
            continue
        polymer = mat != 'Steel 1008'
        for sp, tests in specs.items():
            for test in tests:
                for f in c.readings_for(mat, test):
                    d, flags = c.clean(c.read_track(f), polymer)
                    i0, i1 = c.window(d, test)
                    yield mat, sp, test, os.path.basename(f)[-6:-4], d, i0, i1

def res_sd(x, y, deg=1):
    p = np.polyfit(x, y, deg); r = y - np.polyval(p, x)
    dof = len(y) - (deg + 1)
    return (np.sqrt(np.sum(r ** 2) / dof) if dof > 0 else np.nan), r

print('=' * 78)
print('A. Transfer of the in-test random component: residual SD about a trend in time (retained window)')
print('   steel reference sigma_r =', round(c.SIG_T, 2), 'um (mean of 9 readings); axial', round(c.SIG_A, 2))
rows = {}
for mat, sp, test, rd, d, i0, i1 in iter_readings():
    t = d['t'][i0:i1]
    if len(t) < 5:
        continue
    lt, la = d['Lt'][i0:i1], d['La'][i0:i1]
    s1 = res_sd(t, lt, 1)[0]; s2 = res_sd(t, lt, 2)[0]
    sa = res_sd(t, la, 1)[0]
    sreg = res_sd(la, lt, 1)[0]          # residual about the nu-regression (um)
    rows.setdefault(mat, []).append((test, rd, len(t), s1, s2, sa, sreg))
for mat, v in rows.items():
    a = np.array([[x[2], x[3], x[4], x[5], x[6]] for x in v])
    # test-level means (3 readings per test)
    tests = sorted(set(x[0] for x in v))
    tm = np.array([[np.mean([x[3] for x in v if x[0] == t]), np.mean([x[5] for x in v if x[0] == t])] for t in tests])
    print(f'{mat:11s} n_readings={len(v):2d} frames(med)={np.median(a[:,0]):.0f} | Lt lin-in-time SD: mean {a[:,1].mean():.2f} med {np.median(a[:,1]):.2f} '
          f'range {a[:,1].min():.2f}-{a[:,1].max():.2f} rms {np.sqrt((a[:,1]**2).mean()):.2f} | quad {np.nanmean(a[:,2]):.2f} '
          f'| La lin SD mean {a[:,3].mean():.2f} | nu-regression resid {a[:,4].mean():.2f}')
    print(f'{"":11s} test means (Lt lin): ' + ', '.join(f'{t}:{m[0]:.2f}' for t, m in zip(tests, tm)))

print()
print('E. sigma_r by steel test (mean of 3 readings) -> independent units are the tests')
for t in ['PAT1_1', 'PAT1_2', 'PAT1_3']:
    v = [x for x in rows['Steel 1008'] if x[0] == t]
    print(f'   {t}: Lt {np.mean([x[3] for x in v]):.2f} um (readings {", ".join(f"{x[3]:.2f}" for x in v)}), La {np.mean([x[5] for x in v]):.2f}, frames {v[0][2]}')
st = np.array([np.mean([x[3] for x in rows["Steel 1008"] if x[0] == t]) for t in ['PAT1_1', 'PAT1_2', 'PAT1_3']])
print(f'   mean {st.mean():.2f}, SD between tests {st.std(ddof=1):.2f}, rel. {st.std(ddof=1)/st.mean()*100:.0f} %  (dof between tests = 2)')

print()
print('=' * 78)
print('B. Is the noise common-mode? correlation of detrended axial and transverse residuals')
for s, f in c.SESS:
    d = c.read_track(f)
    ra = res_sd(d['t'], d['La'])[1]; rt = res_sd(d['t'], d['Lt'])[1]
    r = np.corrcoef(ra, rt)[0, 1]
    print(f'   static {s}: n={len(ra)}, r = {r:+.2f}, SD axial {ra.std(ddof=2):.2f}, transverse {rt.std(ddof=2):.2f} um, arms {d["La"][0]/1e3:.2f}/{d["Lt"][0]/1e3:.2f} mm')
rs = []
for mat, sp, test, rd, d, i0, i1 in iter_readings(['Steel 1008']):
    t = d['t'][i0:i1]
    ra = res_sd(t, d['La'][i0:i1])[1]; rt = res_sd(t, d['Lt'][i0:i1])[1]
    rs.append((test, rd, np.corrcoef(ra, rt)[0, 1]))
print('   steel retained windows: r = ' + ', '.join(f'{x[0][-3:]}{x[1]}:{x[2]:+.2f}' for x in rs))
print(f'   steel mean r = {np.mean([x[2] for x in rs]):+.2f}')
# whole series incl. transient, steel
rs2 = []
for mat, sp, test, rd, d, i0, i1 in iter_readings(['Steel 1008']):
    t = d['t']
    ra = res_sd(t, d['La'])[1]; rt = res_sd(t, d['Lt'])[1]
    rs2.append(np.corrcoef(ra, rt)[0, 1])
print(f'   steel full series (transient included): mean r = {np.mean(rs2):+.2f}  values {np.round(rs2,2)}')

print()
print('=' * 78)
print('C. Window sensitivity: nu (mean of specimen means) for c_start (rows) x c_end (cols) frames discarded')
def nu_window(d, test, cs, ce):
    N = len(d['La'])
    i0 = cs; i1 = N - ce
    if test == 'PVT1':
        i1 = c.window(d, test)[1]
    if i1 - i0 < 3:
        return np.nan
    La, Lt = d['La'], d['Lt']
    ea = (La - La[0]) / La[0]; et = (Lt - Lt[0]) / Lt[0]
    return -stats.linregress(ea[i0:i1], et[i0:i1]).slope
grid = {}
for mat in ['PDMS', 'PLA', 'PLA + flax']:
    G = np.full((6, 6), np.nan)
    data = {}
    for m, sp, test, rd, d, i0, i1 in iter_readings([mat]):
        data.setdefault(sp, {}).setdefault(test, []).append(d)
    for cs in range(6):
        for ce in range(6):
            sm = []
            for sp, tt in data.items():
                tm = []
                for test, ds in tt.items():
                    vals = [nu_window(d, test, cs, ce) for d in ds]
                    tm.append(np.mean(vals))
                sm.append(np.mean(tm))
            G[cs, ce] = np.mean(sm)     # nan if any test lacks frames
    grid[mat] = G
    print(f'--- {mat}  (rows c_start 0..5, cols c_end 0..5)')
    print(G)
    print(f'    3+3 = {G[3,3]:.3f};  start-only (c_end=3): ' + ', '.join(f'{G[k,3]:.3f}' for k in range(0, 6)) + ';  end-only (c_start=3): ' + ', '.join(f'{G[3,k]:.3f}' for k in range(0, 6)))
# Type B from the symmetric rule options 2+2, 3+3, 4+4
for mat in ['PDMS', 'PLA', 'PLA + flax']:
    G = grid[mat]
    v = np.array([G[2, 2], G[3, 3], G[4, 4]])
    hw = (v.max() - v.min()) / 2
    print(f'{mat:11s} 2+2/3+3/4+4 = {v.round(3)}  half-range {hw:.3f}  rectangular u = {hw/np.sqrt(3):.3f}')

print()
print('=' * 78)
print('D. Sub-window scan: relative error of nu against the predicted quantification ratio of the sub-window')
def subwindows(d, test, mat, kmin, kmax, nu_ref=None):
    out = []
    i0, i1 = c.window(d, test)
    La, Lt, t = d['La'], d['Lt'], d['t']
    ea = (La - La[0]) / La[0]; et = (Lt - Lt[0]) / Lt[0]
    Tfull = t[i1 - 1] - t[i0]
    for k in range(kmin, kmax + 1):
        for a in range(i0, i1 - k + 1):
            b = a + k
            lr = stats.linregress(ea[a:b], et[a:b])
            nu_w = -lr.slope
            Tw = t[b - 1] - t[a]
            ucw = c.uc(Tw)
            if mat == 'PDMS':
                etm = (1 + ea) ** -0.5 - 1
                ref = -np.polyfit(ea[a:b], etm[a:b], 1)[0]
                dea = (La[b - 1] - La[a]) / La[0]
            elif mat == 'Steel 1008':
                ref = 0.2667
                dea = 0.9 * 0.285e3 / 190000.0 * (Tw / Tfull)     # protocol limit spread evenly over the window (upper bound)
            else:
                ref = nu_ref
                dea = (La[b - 1] - La[a]) / La[0]
            qp = abs(ref * dea * Lt[0]) / ucw
            dLt = stats.linregress(La[a:b], Lt[a:b]).slope * (La[b - 1] - La[a])
            qm = abs(dLt) / ucw
            out.append((k, a, nu_w, ref, abs(nu_w - ref) / ref, qp, qm, Tw))
    return out
allp = {'PDMS': [], 'PLA1-1': [], 'Steel 1008': []}
for mat, sp, test, rd, d, i0, i1 in iter_readings(['PDMS']):
    allp['PDMS'] += subwindows(d, test, 'PDMS', 3, 6)
for mat, sp, test, rd, d, i0, i1 in iter_readings(['PLA']):
    if test == 'PVT1':
        allp['PLA1-1'] += subwindows(d, test, 'PLA', 4, 9, nu_ref=0.3103)
for mat, sp, test, rd, d, i0, i1 in iter_readings(['Steel 1008']):
    allp['Steel 1008'] += subwindows(d, test, 'Steel 1008', 8, 16)
bins = [0, 0.5, 1, 2, 5, 10, 20, 50, 1e9]
for name, v in allp.items():
    a = np.array([[x[5], x[4]] for x in v])
    print(f'--- {name}: {len(a)} sub-windows (overlapping; descriptive only); q_pred range {a[:,0].min():.2f}-{a[:,0].max():.1f}')
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (a[:, 0] >= lo) & (a[:, 0] < hi)
        if m.sum():
            print(f'    q_pred {lo:>5}-{hi if hi<1e8 else "inf":<5}: n={m.sum():4d}, median rel. error {np.median(a[m,1])*100:7.1f} %, 90th pct {np.percentile(a[m,1],90)*100:8.1f} %, 1/q at bin centre {1/np.sqrt(max(lo,0.1)*min(hi,200))*100:6.1f} %')
