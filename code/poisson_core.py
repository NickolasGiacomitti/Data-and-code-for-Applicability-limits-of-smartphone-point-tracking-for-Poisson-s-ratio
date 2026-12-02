"""
Reproducible analysis: Poisson's ratio by four-point smartphone tracking.
Run from code/ (the data folder is ../data; set POISSON_CALC_DIR to use another folder).
Single source of the per-reading results, the stationary sessions and the uncertainty budget of the paper.
Inputs: tracking CSVs (filename, axial_mm, transverse_mm), stationary recordings, P3 strain-gauge files.
The elastic constants of the materials (E, sigma_p; characterisation and supplier data) are entered as constants in MAT.
"""
import csv, glob, os, re, json
import numpy as np
from datetime import datetime
from scipy import stats

def _find_base():
    """Data folder: POISSON_CALC_DIR, or ../data (layout of the repository), or the first parent folder that contains FinalAnalisys/."""
    env = os.environ.get('POISSON_CALC_DIR')
    if env:
        return env
    d = os.path.dirname(os.path.abspath(__file__))
    pk = os.path.normpath(os.path.join(d, '..', 'data'))
    if os.path.isdir(os.path.join(pk, 'FinalAnalisys')):
        return pk
    for _ in range(8):
        if os.path.isdir(os.path.join(d, 'FinalAnalisys')):
            return d
        d = os.path.dirname(d)
    raise SystemExit('Set POISSON_CALC_DIR to the "Poisson calc" folder')
B = _find_base()
HERE = os.path.dirname(os.path.abspath(__file__))
PX_MM = 0.018          # projected pixel size, mm/px (measured, 10 campaigns, +/-5 %)
CUT = 3                # frames discarded at each end of every sequence

# ------------------------------------------------------------------ I/O
def read_track(f):
    with open(f, newline='', encoding='latin1') as fh:
        rows = list(csv.reader(fh))
    fn, a, t = [], [], []
    for r in rows[1:]:
        if len(r) < 3 or '' in r[:3]:
            continue
        fn.append(r[0]); a.append(float(r[1])); t.append(float(r[2]))
    ts = []
    for x in fn:
        m = re.search(r'(\d{8})_(\d{6})', x)
        ts.append(datetime.strptime(m.group(1) + m.group(2), '%Y%m%d%H%M%S') if m else None)
    tt = np.array([(x - ts[0]).total_seconds() for x in ts]) if all(ts) else None
    return dict(fn=fn, La=np.array(a) * 1e3, Lt=np.array(t) * 1e3, t=tt, file=f)   # lengths in um

def resid_sd(x, y):
    p = np.polyfit(x, y, 1); r = y - np.polyval(p, x)
    return np.sqrt(np.sum(r ** 2) / (len(y) - 2)), p[0], r

# ------------------------------------------------------------------ 1. stationary recordings (static random component, drift)
SESS = [('S1', f'{B}/OLD/Output/Acc_Test6.csv'), ('S2', f'{B}/OLD/Output/Acc_Test7.csv'),
        ('S3', f'{B}/OLD/Output/Acc_Test8.csv'), ('S4', f'{B}/0_Results_25mm/Acc_Test9.csv')]
static = {}
for s, f in SESS:
    d = read_track(f)
    out = dict(n=len(d['t']), T=float(d['t'][-1]), first=d['fn'][0], La0_mm=float(d['La'][0] / 1e3))
    for ch in ('Lt', 'La'):
        sd, slope, r = resid_sd(d['t'], d[ch])
        se = np.sqrt(np.sum(r ** 2) / (len(r) - 2) / np.sum((d['t'] - d['t'].mean()) ** 2))
        y = d[ch]; r2 = 1 - np.sum(r ** 2) / np.sum((y - y.mean()) ** 2)
        out[ch] = dict(sd=sd, slope=slope, tstat=slope / se, R2=r2)
    static[s] = out
SIG_STAT_T = np.mean([static[s]['Lt']['sd'] for s in static])
SIG_STAT_A = np.mean([static[s]['La']['sd'] for s in static])
DRIFT_T = np.array([static[s]['Lt']['slope'] for s in static])
DRIFT_A = np.array([static[s]['La']['slope'] for s in static])
U_D = float(np.std(DRIFT_T, ddof=1))          # Type B standard uncertainty of drift rate, um/s (3 dof)

# ------------------------------------------------------------------ 2. dataset definition
SETS = {
    'PDMS':  {'PDMS1': ['PDMS_T3_1', 'PDMS_T3_2', 'PDMS_T3_3'],
              'PDMS2': ['PDMS_T5_1', 'PDMS_T5_2', 'PDMS_T5_3'],
              'PDMS3': ['PDMS_T9_1', 'PDMS_T9_2']},            # PDMS_T9_3 = same images as PDMS_T9_1 -> excluded
    'PLA':   {'PLA1': ['PVT1'], 'PLA2': ['PVT2_1', 'PVT2_2', 'PVT2_3', 'PVT2_4']},
    'PLA + flax': {'FLX1': ['PLT1_1', 'PLT1_2', 'PLT1_3'], 'FLX2': ['PLT2_1', 'PLT2_2', 'PLT2_3']},
    'Steel 1008': {'ST1': ['PAT1_1', 'PAT1_2', 'PAT1_3']},   # PAT2_1 excluded: not acquired with the smartphone
}
FOLDER = {'PDMS': 'PDMS', 'PLA': 'PVT', 'PLA + flax': 'PLT', 'Steel 1008': 'PAT'}
EXCLUDED = {'PDMS_T9_3': 'identical image sequence to PDMS_T9_1',
            'PAT2_1': 'images from a different camera (Canon EOS R6, April 2026), outside the smartphone configuration'}

# material data (characterisation tests, supplier data, reference values)
MAT = {
    'PDMS':       dict(E=None, sp=None, sp_over_E=None, nu_ref=0.4974, speed=5.0, t_mm=4.0),
    'PLA':        dict(E=2621.0, sp=26.5, speed=1.0, t_mm=4.0, nu_ref=0.35),
    'PLA + flax': dict(E=2770.0, sp=24.1, speed=1.0, t_mm=4.0, nu_ref=0.35),
    'Steel 1008': dict(E=190000.0, sp=285.0, speed=0.7, t_mm=1.5, nu_ref=0.2667),
}
for m in MAT:
    if MAT[m].get('E') and MAT[m].get('sp'):
        MAT[m]['sp_over_E'] = MAT[m]['sp'] / MAT[m]['E']
PLA_ELASTIC_LIMIT = 0.9 * MAT['PLA']['sp_over_E']    # protocol limit: 0.9 sigma_p / E

PRELOAD_GAP = 3.0      # leading frames separated by more than this multiple of the median interval are pre-load frames

def clean(d, polymer=True):
    flags = []
    if d['t'] is not None and len(d['t']) > 8:          # drop frames recorded before loading started
        dt = np.diff(d['t']); med = np.median(dt); lead = 0
        for k in range(min(5, len(dt))):
            if dt[k] > PRELOAD_GAP * med: lead = k + 1
            else: break
        if lead:
            for k in ('La', 'Lt', 'fn'):
                d[k] = d[k][lead:]
            d['t'] = d['t'][lead:] - d['t'][lead]
            flags.append(f'{lead} frame(s) before the start of loading discarded')
    if polymer and (d['La'][-1] - d['La'][0]) < 0 and (d['Lt'][-1] - d['Lt'][0]) > 0:
        d['La'], d['Lt'] = d['Lt'].copy(), d['La'].copy(); flags.append('axes swapped in file; corrected')
    dA = np.abs(np.diff(d['La'])); dT = np.abs(np.diff(d['Lt']))
    N = len(d['La'])
    for i in range(len(dA)):
        if dA[i] > max(60, 24 * np.median(dA)) or dT[i] > max(60, 24 * np.median(dT)):
            N = i + 1; flags.append(f'tracking lost after frame {N} of {len(d["La"])}'); break
    for k in ('La', 'Lt', 'fn'):
        d[k] = d[k][:N]
    if d['t'] is not None:
        d['t'] = d['t'][:N]
    return d, flags

def window(d, test):
    N = len(d['La']); i0, i1 = CUT, N - CUT
    if test == 'PVT1':
        ea = (d['La'] - d['La'][0]) / d['La'][0]
        i1 = min(i1, int(np.where(ea <= PLA_ELASTIC_LIMIT)[0][-1]) + 1)
    return i0, i1

def regress(d, i0, i1, strain='eng'):
    La, Lt = d['La'], d['Lt']
    if strain == 'eng':
        ea = (La - La[0]) / La[0]; et = (Lt - Lt[0]) / Lt[0]
    else:
        ea = np.log(La / La[0]); et = np.log(Lt / Lt[0])
    x, y = ea[i0:i1], et[i0:i1]
    lr = stats.linregress(x, y)
    b = stats.linregress(La[i0:i1], Lt[i0:i1]).slope
    dLa = La[i1 - 1] - La[i0]
    t = d['t'] if d['t'] is not None else np.arange(len(La), dtype=float) * np.nan
    return dict(n=i1 - i0, nu=-lr.slope, R2=lr.rvalue ** 2, se=lr.stderr, Tw=float(t[i1 - 1] - t[i0]),
                dLa=dLa, dLt=b * dLa, ea_w=dLa / La[0], Lt0=Lt[0],
                var_La=np.var(La[i0:i1], ddof=1))

def readings_for(mat, test):
    return sorted(glob.glob(f'{B}/FinalAnalisys/{FOLDER[mat]}/{test} R*.csv'))

# ------------------------------------------------------------------ 3. in-test random component (steel, retained window)
st_sd_t, st_sd_a = [], []
for sp, tests in SETS['Steel 1008'].items():
    for test in tests:
        for f in readings_for('Steel 1008', test):
            d, _ = clean(read_track(f), polymer=False)
            N = len(d['La']); x = d['t'] if d['t'] is not None else np.arange(N, dtype=float)
            i0, i1 = CUT, N - CUT
            st_sd_t.append(resid_sd(x[i0:i1], d['Lt'][i0:i1])[0]); st_sd_a.append(resid_sd(x[i0:i1], d['La'][i0:i1])[0])
            # full-series values, for the record
SIG_T = float(np.mean(st_sd_t)); SIG_A = float(np.mean(st_sd_a))
def uc(T):
    return float(np.sqrt(SIG_T ** 2 + (U_D * T) ** 2))

# full-series residual (as in the superseded analysis)
st_full_t = []
for sp, tests in SETS['Steel 1008'].items():
    for test in tests:
        for f in readings_for('Steel 1008', test):
            d, _ = clean(read_track(f), polymer=False); N = len(d['La'])
            x = d['t'] if d['t'] is not None else np.arange(N, dtype=float)
            st_full_t.append(resid_sd(x, d['Lt'])[0])

# ------------------------------------------------------------------ 4. per-reading results
R = []
for mat, specs in SETS.items():
    polymer = mat != 'Steel 1008'
    for sp, tests in specs.items():
        for test in tests:
            for f in readings_for(mat, test):
                d0 = read_track(f)
                d, flags = clean(d0, polymer)
                N = len(d['La']); i0, i1 = window(d, test)
                fx = regress(d, i0, i1)
                full = regress(d, 0, N)
                sens = {c: regress(d, c, N - c if test != 'PVT1' else window(d, test)[1]) for c in (2, 4)}
                log = regress(d, i0, i1, 'log') if mat == 'PDMS' else None
                # seating transient: change over the first CUT frames
                tr = dict(dLa=float(d['La'][CUT] - d['La'][0]), dLt=float(d['Lt'][CUT] - d['Lt'][0]),
                          dt=float(d['t'][CUT] - d['t'][0]) if d['t'] is not None else None)
                T = fx['Tw'] if not np.isnan(fx['Tw']) else None
                rec = dict(mat=mat, spec=sp, test=test, reading=os.path.basename(f)[-6:-4], N=len(d0['La']),
                           Nvalid=N, i0=i0, i1=i1, flags=flags, fixed=fx, full=full, cut2=sens[2], cut4=sens[4],
                           log=log, transient=tr)
                if T is not None:
                    u = uc(T)
                    ea_ind = fx['ea_w'] if polymer else 0.9 * MAT[mat]['sp_over_E']
                    rec['uc'] = u
                    rec['q_meas'] = abs(fx['dLt']) / u
                    rec['q_pred'] = MAT[mat]['nu_ref'] * ea_ind * fx['Lt0'] / u
                    rec['u_drift_nu'] = U_D * T / (abs(fx['ea_w']) * fx['Lt0']) if polymer else None
                    rec['eps_rate'] = fx['ea_w'] / T if T > 0 else None
                # regression dilution factor from the axial random component
                rec['lambda'] = fx['var_La'] / (fx['var_La'] + SIG_A ** 2)
                R.append(rec)
