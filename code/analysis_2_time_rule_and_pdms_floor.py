"""
analysis_2: rule by time instead of rule by frames (frames recorded before t_c are discarded) and noise floor of the PDMS tests
(residual standard deviation about cubic and quartic polynomials in time).
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, poisson_core as c
from scipy import stats
np.set_printoptions(precision=1, suppress=True, linewidth=200)

def readings(mat):
    for sp, tests in c.SETS[mat].items():
        for test in tests:
            for f in c.readings_for(mat, test):
                d, fl = c.clean(c.read_track(f), mat != 'Steel 1008')
                yield sp, test, os.path.basename(f)[-6:-4], d

# 1. PDMS noise floor: residual SD about cubic / quartic polynomial in time (physical smooth response)
res3, res4 = [], []
for sp, test, rd, d in readings('PDMS'):
    i0, i1 = c.window(d, test); t = d['t'][i0:i1]; y = d['Lt'][i0:i1]
    for deg, store in ((3, res3), (4, res4)):
        p = np.polyfit(t, y, deg); r = y - np.polyval(p, t)
        store.append(np.sqrt(np.sum(r**2) / (len(y) - deg - 1)))
print('PDMS residual SD about cubic in time: mean %.2f median %.2f range %.2f-%.2f um; quartic: mean %.2f' % (np.mean(res3), np.median(res3), min(res3), max(res3), np.mean(res4)))

# 2. PDMS early frames (is there a load-application transient?)
for test in ['PDMS_T3_1', 'PDMS_T5_2', 'PDMS_T9_1']:
    d, fl = c.clean(c.read_track(f"{c.B}/FinalAnalisys/PDMS/{test} R1.csv"), True)
    print(test, 'N', len(d['La']), 't', d['t'][:8])
    print('   dLa', (d['La'] - d['La'][0])[:8]); print('   dLt', (d['Lt'] - d['Lt'][0])[:8])

# 3. time-based start rule: discard frames with t < tc (from first frame after pre-load rule), last 3 frames
print('\nTime-based start rule (t >= tc), last 3 frames discarded; mean of specimen means; n_min = frames in shortest window')
def nu_tc(d, test, tc, ce=3, nmin=3):
    N = len(d['La']); t = d['t']
    i0 = int(np.searchsorted(t, tc - 1e-9)); i1 = N - ce
    if test == 'PVT1': i1 = min(i1, c.window(d, test)[1])
    if i1 - i0 < nmin: return np.nan, i1 - i0
    La, Lt = d['La'], d['Lt']; ea = (La - La[0]) / La[0]; et = (Lt - Lt[0]) / Lt[0]
    return -stats.linregress(ea[i0:i1], et[i0:i1]).slope, i1 - i0
for mat in ['PDMS', 'PLA', 'PLA + flax']:
    print('---', mat)
    for tc in (0, 6, 8, 10, 12, 14):
        sm = []; nmins = []; nbad = 0
        data = {}
        for sp, test, rd, d in readings(mat):
            v, n = nu_tc(d, test, tc); data.setdefault(sp, {}).setdefault(test, []).append(v); nmins.append(n)
        spm = [np.nanmean([np.nanmean(v) if not np.all(np.isnan(v)) else np.nan for v in tt.values()]) for tt in data.values()]
        nan_tests = sum(1 for tt in data.values() for v in tt.values() if np.all(np.isnan(v)))
        print(f'   tc={tc:>2} s: nu = {np.nanmean(spm):.3f}   frames in window: median {np.median(nmins):.0f}, min {min(nmins)};  tests with <3 frames: {nan_tests}')
