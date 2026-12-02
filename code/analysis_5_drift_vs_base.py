"""
analysis_5: in-test slopes of the steel series on the 24 mm bases, against the stationary drift measured on 8 mm arms.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, poisson_core as c
rows = []
for sp, tests in c.SETS['Steel 1008'].items():
    for test in tests:
        for f in c.readings_for('Steel 1008', test):
            d, fl = c.clean(c.read_track(f), False)
            i0, i1 = c.window(d, test)
            t = d['t'][i0:i1]
            sl_t = np.polyfit(t, d['Lt'][i0:i1], 1)[0]; sl_a = np.polyfit(t, d['La'][i0:i1], 1)[0]
            rows.append((test, os.path.basename(f)[-6:-4], d['Lt'][0]/1e3, d['La'][0]/1e3, sl_t, sl_a, t[-1]-t[0]))
for r in rows: print('%s %s arms %.1f/%.1f mm  slope Lt %+.3f um/s  La %+.3f um/s  window %.0f s' % r)
st = np.array([r[4] for r in rows]); sa = np.array([r[5] for r in rows])
# elastic expectation at the protocol limit over the window (upper bound): 8.6 um / T and +32.4 um / T
print('transverse slopes: mean %+.3f, SD %.3f um/s (expected elastic <= -%.3f um/s)' % (st.mean(), st.std(ddof=1), 8.6/np.median([r[6] for r in rows])))
print('axial slopes     : mean %+.3f, SD %.3f um/s (expected elastic <= +%.3f um/s)' % (sa.mean(), sa.std(ddof=1), 32.4/np.median([r[6] for r in rows])))
print('static u(d) (8 mm arms) = %.3f um/s; if scale-like and scaled to 24 mm: %.3f um/s' % (c.U_D, c.U_D*3))
def qpred(T, ud, nu=0.35, eps=0.0023, Lt0=24000.0): 
    return nu*eps*Lt0/np.sqrt(c.SIG_T**2 + (ud*T)**2)
for lab, ud in (('u(d)=0.072', c.U_D), ('u(d)x3 =0.217', 3*c.U_D)):
    print(lab, ' PLA q_pred(T=11 s) = %.1f ; PDMS (T=42 s, nu .458, eps .118) = %.0f ; q_inf(PLA, eps_rate 2.1e-4) = %.1f ; q_inf(PDMS 2.8e-3) = %.0f' % (
        qpred(11, ud), 0.458*0.118*24000/np.sqrt(c.SIG_T**2+(ud*42)**2), 0.35*24000*2.1e-4/ud, 0.458*24000*2.8e-3/ud))
