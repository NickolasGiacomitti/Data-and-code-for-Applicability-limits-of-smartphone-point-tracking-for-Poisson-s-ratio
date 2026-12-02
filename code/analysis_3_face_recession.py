"""
analysis_3: PDMS, apparent shift of the Poisson ratio caused by the recession of the imaged face when the thickness contracts (t / 2Z).
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, poisson_core as c
from scipy import stats

def readings(mat):
    for sp, tests in c.SETS[mat].items():
        for test in tests:
            for f in c.readings_for(mat, test):
                d, fl = c.clean(c.read_track(f), mat != 'Steel 1008')
                yield sp, test, os.path.basename(f)[-6:-4], d

def model(mat, thick, Z, nu_true=None):
    """Predicted nu for an incompressible (PDMS) or given-nu solid whose face recedes by half the thickness change."""
    out = {}
    for sp, test, rd, d in readings(mat):
        i0, i1 = c.window(d, test)
        ea_meas = (d['La'] - d['La'][0]) / d['La'][0]
        ea = ea_meas.copy()                                   # take the measured axial strain as the true one (error < 1 %)
        if nu_true is None:                                   # volume preserving, finite strain
            lam_z = (1 + ea) ** -0.5
            et = (1 + ea) ** -0.5 - 1
        else:                                                 # small-strain isotropic with nu_true
            lam_z = 1 - nu_true * ea
            et = -nu_true * ea
        dz = (1 - lam_z) * thick / 2                          # recession of the face seen by the camera (mm)
        delta = -dz / Z                                       # apparent strain, same on both axes
        ea_m = ea + delta; et_m = et + delta
        nu0 = -stats.linregress(ea[i0:i1], et[i0:i1]).slope
        num = -stats.linregress(ea_m[i0:i1], et_m[i0:i1]).slope
        out.setdefault(sp, []).append((nu0, num))
    spm = np.array([np.mean(v, axis=0) for v in out.values()])
    return spm.mean(axis=0)

meas = {}
for mat in ['PDMS']:
    for sp, test, rd, d in readings(mat):
        i0, i1 = c.window(d, test)
        ea = (d['La'] - d['La'][0]) / d['La'][0]; et = (d['Lt'] - d['Lt'][0]) / d['Lt'][0]
        meas.setdefault(sp, []).append(-stats.linregress(ea[i0:i1], et[i0:i1]).slope)
nu_meas = np.mean([np.mean(v) for v in meas.values()])
print('PDMS measured (3+3, eng. strain): %.4f' % nu_meas)
for Z in (150.0,):
    for t in (3.8, 4.0, 4.2):
        n0, nm = model('PDMS', t, Z)
        print(f'PDMS t={t} mm, Z={Z:.0f} mm: incompressible finite-strain {n0:.4f} -> with face recession {nm:.4f}  (shift {nm-n0:+.4f});  measured - incompressible = {nu_meas-n0:+.4f}; measured - model = {nu_meas-nm:+.4f}')
# analytic small-strain estimate
for nu, t, Z in [(0.446, 4, 150), (0.4974, 4, 150), (0.33, 4, 150), (0.27, 1.5, 150)]:
    k = nu * t / (2 * Z)
    num = nu * (1 + t / (2 * Z)) / (1 - k)
    print(f'analytic: nu={nu}, t={t}, Z={Z}: nu_meas={num:.4f} (shift {num-nu:+.4f}, {100*(num/nu-1):.1f} %)')
# PLA and flax (small strain, nu_true 0.33) and steel
for mat, t, nut in [('PLA', 4.0, 0.33), ('PLA + flax', 4.0, 0.33), ('Steel 1008', 1.5, 0.2667)]:
    n0, nm = model(mat, t, 150.0, nu_true=nut)
    print(f'{mat}: small-strain nu_true {nut}: shift due to face recession {nm-n0:+.4f} ({100*(nm/n0-1):.1f} %)')
# sensitivity: apparent strain per mm of recession
print('apparent strain per mm at Z=150: %.2e (= %.0f microstrain/mm); PDMS max recession at 12.6 %% strain: %.3f mm -> %.0f microstrain' % (1/150, 1e6/150, (1-(1.126)**-0.5)*4/2, 1e6*(1-(1.126)**-0.5)*4/2/150))
