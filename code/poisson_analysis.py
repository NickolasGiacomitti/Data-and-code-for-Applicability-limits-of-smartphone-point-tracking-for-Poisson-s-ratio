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

# ------------------------------------------------------------------ 5. aggregation
def pooled_sd(groups):
    num = sum((len(g) - 1) * np.var(g, ddof=1) for g in groups if len(g) > 1)
    dof = sum(len(g) - 1 for g in groups if len(g) > 1)
    return (np.sqrt(num / dof) if dof else float('nan')), dof

SUM = {}
for mat, specs in SETS.items():
    recs = [r for r in R if r['mat'] == mat]
    test_means, spec_means, within_test, tests_by_spec = {}, {}, [], []
    for sp, tests in specs.items():
        tm = []
        for test in tests:
            v = [r['fixed']['nu'] for r in recs if r['test'] == test]
            within_test.append(v); test_means[test] = float(np.mean(v)); tm.append(test_means[test])
        tests_by_spec.append(tm); spec_means[sp] = float(np.mean(tm))
    s_r, dof_r = pooled_sd(within_test)
    s_T, dof_T = pooled_sd(tests_by_spec)
    sm = np.array(list(spec_means.values()))
    s_S = float(np.std(sm, ddof=1)) if len(sm) > 1 else float('nan')
    nu = float(np.mean(sm))
    Ntests = sum(len(t) for t in specs.values())
    out = dict(nu=nu, spec_means=spec_means, test_means=test_means, a=len(sm), Ntests=Ntests, Nread=len(recs),
               s_r=s_r, dof_r=dof_r, s_T=s_T, dof_T=dof_T, s_S=s_S, dof_S=len(sm) - 1,
               R2=float(np.mean([r['fixed']['R2'] for r in recs])),
               R2_full=float(np.mean([r['full']['R2'] for r in recs])),
               nu_full=float(np.mean([np.mean([r['full']['nu'] for r in recs if r['spec'] == sp]) for sp in specs])),
               nu_cut2=float(np.mean([np.mean([r['cut2']['nu'] for r in recs if r['spec'] == sp]) for sp in specs])),
               nu_cut4=float(np.mean([np.mean([r['cut4']['nu'] for r in recs if r['spec'] == sp]) for sp in specs])),
               R2_cut2=float(np.mean([r['cut2']['R2'] for r in recs])), R2_cut4=float(np.mean([r['cut4']['R2'] for r in recs])))
    withT = [r for r in recs if 'q_meas' in r]
    out['q_meas'] = float(np.median([r['q_meas'] for r in withT]))
    out['q_pred'] = float(np.median([r['q_pred'] for r in withT]))
    out['Tw_med'] = float(np.median([r['fixed']['Tw'] for r in withT]))
    out['uc_med'] = float(np.median([r['uc'] for r in withT]))
    out['dLt_med'] = float(np.median([abs(r['fixed']['dLt']) for r in withT]))
    out['ea_w_med'] = float(np.median([r['fixed']['ea_w'] for r in recs]))
    out['lambda_med'] = float(np.median([r['lambda'] for r in recs]))
    if mat != 'Steel 1008':
        out['eps_rate_med'] = float(np.median([r['eps_rate'] for r in withT]))
        # A2: combined standard uncertainty of the material mean, between-specimen component excluded
        uA = s_T / np.sqrt(Ntests); nuA = dof_T
        uB = float(np.mean([np.mean([r['u_drift_nu'] for r in recs if r['test'] == t]) for s in specs.values() for t in s]))
        nuB = 3
        ucn = float(np.sqrt(uA ** 2 + uB ** 2))
        nueff = ucn ** 4 / (uA ** 4 / nuA + uB ** 4 / nuB)
        k = float(stats.t.ppf(0.975, np.floor(nueff)))
        out.update(uA=float(uA), nuA=nuA, uB=uB, nuB=nuB, uc_nu=ucn, nu_eff=float(nueff), k=k, U=k * ucn,
                   uS=float(s_S / np.sqrt(len(sm))), tS=float(stats.t.ppf(0.975, len(sm) - 1)))
    SUM[mat] = out

# median frame interval per material
for mat in SETS:
    iv=[]
    for r in R:
        if r['mat']==mat:
            d=read_track(r and [f for f in glob.glob(f"{B}/FinalAnalisys/{FOLDER[mat]}/{r['test']} {r['reading']}.csv")][0])
            if d['t'] is not None: iv += list(np.diff(d['t']))
    SUM[mat]['frame_interval_med'] = float(np.median(iv)) if iv else None
    SUM[mat]['frame_interval_range'] = [float(np.percentile(iv,5)), float(np.percentile(iv,95))] if iv else None
# PDMS strain-measure sensitivity
pd = [r for r in R if r['mat'] == 'PDMS']
SUM['PDMS']['nu_log'] = float(np.mean([np.mean([r['log']['nu'] for r in pd if r['spec'] == sp]) for sp in SETS['PDMS']]))
# PDMS restricted to eps_a <= 5 %
def pdms_small(limit=0.05):
    vals = {}
    for sp, tests in SETS['PDMS'].items():
        for test in tests:
            for f in readings_for('PDMS', test):
                d, _ = clean(read_track(f), True)
                ea = (d['La'] - d['La'][0]) / d['La'][0]
                i1 = int(np.where(ea <= limit)[0][-1]) + 1
                if i1 - CUT >= 3:
                    vals.setdefault(sp, []).append((regress(d, CUT, i1)['nu'], i1 - CUT))
    return float(np.mean([np.mean([v[0] for v in vs]) for vs in vals.values()])), int(np.median([v[1] for vs in vals.values() for v in vs]))
SUM['PDMS']['nu_eng_le5'], SUM['PDMS']['n_le5'] = pdms_small()

# incompressible expectation over the same windows (engineering strain, finite strain kinematics)
def pdms_incompressible():
    per = {}
    for sp, tests in SETS['PDMS'].items():
        for test in tests:
            for f in readings_for('PDMS', test):
                d, _ = clean(read_track(f), True)
                i0, i1 = window(d, test)
                ea = (d['La'] - d['La'][0]) / d['La'][0]
                et = (1 + ea) ** -0.5 - 1                      # volume-preserving transverse strain
                per.setdefault(sp, []).append(-np.polyfit(ea[i0:i1], et[i0:i1], 1)[0])
    allv = [v for vs in per.values() for v in vs]
    return float(np.mean([np.mean(vs) for vs in per.values()])), [float(min(allv)), float(max(allv))]
SUM['PDMS']['nu_incompressible'], SUM['PDMS']['nu_incompressible_range'] = pdms_incompressible()
SUM['PDMS']['ea_full_max'] = float(max(r['full']['ea_w'] for r in pd))

# ------------------------------------------------------------------ 6. original (R2-selected window) values
# the readings originally selected (window chosen by R2) are in a CSV extracted from the workbook of the first analysis
orig = {}
with open(f'{B}/FinalAnalisys/original_R2_selected_readings.csv', newline='', encoding='utf8') as fh:
    for rw in csv.DictReader(fh):
        cat, samp, num = rw['category'], rw['sample'], int(rw['test'])
        reads = [float(rw[k]) for k in ('read_1', 'read_2', 'read_3')]
        r2s = [float(rw[k]) for k in ('r2_1', 'r2_2', 'r2_3')]
        r2s = [None if abs(v - reads[i]) < 1e-9 else v for i, v in enumerate(r2s)]      # an R2 cell that repeats the reading is a blank
        orig.setdefault(cat, {}).setdefault(samp, {})[num] = (reads, r2s)
MAPNAME = {'PDMS': 'PDMS', 'PLA': 'PLA', 'PLA + flax': 'PLA w/ flax', 'Steel 1008': 'Steel'}
for mat in SETS:
    o = orig[MAPNAME[mat]]
    sp_means = []; r2all = []
    for samp, tests in o.items():
        tms = []
        for num, (reads, r2s) in tests.items():
            if (mat == 'PDMS' and samp == 'PDMS3' and num == 3) or (mat == 'Steel 1008' and samp == 'PAT2'):
                continue          # duplicate sequence; different camera
            tms.append(np.mean(reads)); r2all += [v for v in r2s if isinstance(v, (int, float))]
        if tms:
            sp_means.append(np.mean(tms))
    SUM[mat]['nu_sel'] = float(np.mean(sp_means)); SUM[mat]['R2_sel'] = float(np.mean(r2all))

# ------------------------------------------------------------------ 7. steel: common-mode transient and full-series slope
st = [r for r in R if r['mat'] == 'Steel 1008']
SUM['Steel 1008']['full_nu_PAT1_1'] = [round(r['full']['nu'], 3) for r in st if r['test'] == 'PAT1_1']
SUM['Steel 1008']['fixed_nu_range'] = [float(min(r['fixed']['nu'] for r in st)), float(max(r['fixed']['nu'] for r in st))]
SUM['Steel 1008']['fixed_R2_max'] = float(max(r['fixed']['R2'] for r in st))
SUM['Steel 1008']['dLt_meas'] = [float(r['fixed']['dLt']) for r in st]
SUM['Steel 1008']['dLa_meas_range'] = [float(min(r['fixed']['dLa'] for r in st)), float(max(r['fixed']['dLa'] for r in st))]
ea_st = 0.9 * MAT['Steel 1008']['sp_over_E']
SUM['Steel 1008']['ea_protocol'] = ea_st
SUM['Steel 1008']['dLt_pred_um'] = MAT['Steel 1008']['nu_ref'] * ea_st * 24000
SUM['Steel 1008']['dLa_pred_um'] = ea_st * 24000

# ------------------------------------------------------------------ 8. strain-gauge reference
sg = []
for f in sorted(glob.glob(f'{B}/0_Aço/P3Data*.txt')):
    A = []; T = []
    for line in open(f, encoding='latin1'):
        p = line.rstrip('\n').split('\t')
        if len(p) >= 3 and re.match(r'^[+-]\d+$', p[1].strip() or 'x') and re.match(r'^[+-]\d+$', p[2].strip() or 'x'):
            A.append(int(p[1])); T.append(int(p[2]))
    A = np.array(A, float); T = np.array(T, float)
    imax = int(np.argmax(A)); ramp = slice(0, imax + 1)
    m = np.ones(imax + 1, dtype=bool)
    lr = stats.linregress(A[ramp][m], T[ramp][m])
    sg.append(dict(file=os.path.basename(f), n=int(m.sum()), ea=float(A[imax]), et=float(T[ramp][m][-1]), nu=-lr.slope, se=lr.stderr, R2=lr.rvalue ** 2))
nus = np.array([s['nu'] for s in sg])
SG = dict(tests=sg, mean=float(nus.mean()), sd=float(nus.std(ddof=1)), U95=float(stats.t.ppf(0.975, len(nus) - 1) * nus.std(ddof=1) / np.sqrt(len(nus))),
          ea_mean=float(np.mean([s['ea'] for s in sg])), ea_range=[float(min(s['ea'] for s in sg)), float(max(s['ea'] for s in sg))])

# ------------------------------------------------------------------ 9. applicability numbers
def eps_min(T, nu, L=24000.0):
    return 10 * uc(T) / (nu * L)
APP = {}
for mat in SETS:
    s = SUM[mat]; nu_r = MAT[mat]['nu_ref']
    T = s['Tw_med']
    APP[mat] = dict(T=T, uc=uc(T), eps_min=eps_min(T, nu_r), avail=MAT[mat].get('sp_over_E'),
                    achieved=s['ea_w_med'] if mat != 'Steel 1008' else None)
    if mat != 'Steel 1008':
        APP[mat]['q_asym'] = nu_r * 24000 * s['eps_rate_med'] / U_D
# eq. (11): minimum axial strain at the campaign strain rate; eq. (10): drift-limited asymptote
for mat in ['PDMS', 'PLA', 'PLA + flax']:
    nu_r = MAT[mat]['nu_ref']; qinf = APP[mat]['q_asym']
    APP[mat]['eps_min_rate'] = (10 * SIG_T / (nu_r * 24000)) / np.sqrt(1 - (10 / qinf) ** 2) if qinf > 10 else float('inf')
    APP[mat]['eps_min_nodrift'] = 10 * SIG_T / (nu_r * 24000)
APP['Steel 1008']['eps_min_nodrift'] = 10 * SIG_T / (MAT['Steel 1008']['nu_ref'] * 24000)
APP['Steel 1008']['q_nodrift_bound'] = MAT['Steel 1008']['nu_ref'] * 0.9 * MAT['Steel 1008']['sp_over_E'] * 24000 / SIG_T
# PLA1-1 (elastic part) quantification ratios
pv1 = [r for r in R if r['test'] == 'PVT1']
APP['PLA']['PLA1_q_pred'] = float(np.mean([r['q_pred'] for r in pv1])); APP['PLA']['PLA1_q_meas'] = float(np.mean([r['q_meas'] for r in pv1]))
pv2 = [r for r in R if r['spec'] == 'PLA2']
APP['PLA']['PLA2_q_pred_med'] = float(np.median([r['q_pred'] for r in pv2]))
# steel: required transverse base
nu_s = MAT['Steel 1008']['nu_ref']
APP['Steel 1008']['L_req_present_um'] = 10 * uc(SUM['Steel 1008']['Tw_med']) / (nu_s * ea_st)
APP['Steel 1008']['L_req_nodrift_um'] = 10 * SIG_T / (nu_s * ea_st)
APP['eps_min_120s_035'] = eps_min(120, 0.35); APP['eps_min_10s_035'] = eps_min(10, 0.35)
APP['uc_120'] = uc(120); APP['uc_10'] = uc(10)

# rank order (descriptive)
order = sorted(SETS, key=lambda m: -SUM[m]['q_pred'])
RANK = dict(by_q_pred=order, by_R2=sorted(SETS, key=lambda m: -SUM[m]['R2']),
            spearman=stats.spearmanr([SUM[m]['q_pred'] for m in SETS], [SUM[m]['R2'] for m in SETS]).correlation,
            p_min_perfect_n4=2 / 24)

RES = dict(static=static, SIG_STAT_T=SIG_STAT_T, SIG_STAT_A=SIG_STAT_A, DRIFT_T=DRIFT_T.tolist(), DRIFT_A=DRIFT_A.tolist(),
           U_D=U_D, DRIFT_T_mean=float(DRIFT_T.mean()),
           SIG_T=SIG_T, SIG_A=SIG_A, SIG_T_range=[float(min(st_sd_t)), float(max(st_sd_t))],
           SIG_A_range=[float(min(st_sd_a)), float(max(st_sd_a))], SIG_T_full_mean=float(np.mean(st_full_t)),
           SIG_T_full_range=[float(min(st_full_t)), float(max(st_full_t))],
           PX_MM=PX_MM, CUT=CUT, PLA_ELASTIC_LIMIT=PLA_ELASTIC_LIMIT, MAT=MAT, SUM=SUM, SG=SG, APP=APP, RANK=RANK,
           EXCLUDED=EXCLUDED, readings=R)
RESULTS_OUT = os.environ.get('RESULTS_JSON', os.path.join(HERE, '..', 'results', 'pipeline', 'results.json'))
os.makedirs(os.path.dirname(RESULTS_OUT), exist_ok=True)
json.dump(RES, open(RESULTS_OUT, 'w'), indent=1, default=lambda o: float(o) if isinstance(o, (np.floating, np.integer)) else str(o))

if __name__ == '__main__':
    print(f"static floor: transverse {SIG_STAT_T:.3f} um ({SIG_STAT_T/1e3/PX_MM:.3f} px), axial {SIG_STAT_A:.3f} um ({SIG_STAT_A/1e3/PX_MM:.3f} px)")
    for s in static: print('  ', s, static[s]['first'], f"T={static[s]['T']:.0f}s n={static[s]['n']} La0={static[s]['La0_mm']:.2f}mm",
                           'Lt: sd=%.2f slope=%+.4f t=%.1f R2=%.3f' % tuple(static[s]['Lt'][k] for k in ('sd', 'slope', 'tstat', 'R2')),
                           '| La: sd=%.2f slope=%+.4f' % (static[s]['La']['sd'], static[s]['La']['slope']))
    print(f"drift slopes T: {np.round(DRIFT_T,3)} mean {DRIFT_T.mean():+.4f} SD {U_D:.4f}; axial {np.round(DRIFT_A,3)}")
    print(f"in-test random (steel, window): T {SIG_T:.3f} um [{min(st_sd_t):.2f},{max(st_sd_t):.2f}] ({SIG_T/1e3/PX_MM:.3f} px); A {SIG_A:.3f} [{min(st_sd_a):.2f},{max(st_sd_a):.2f}] ({SIG_A/1e3/PX_MM:.3f} px); full-series T {np.mean(st_full_t):.2f} [{min(st_full_t):.2f},{max(st_full_t):.2f}]")
    print(f"uc(10)={uc(10):.2f} uc(120)={uc(120):.2f}  eps_min(120s,0.35)={eps_min(120,0.35)*100:.3f}%  eps_min(10s,0.35)={eps_min(10,0.35)*100:.3f}%")
    print('PLA elastic limit used for PVT1:', round(PLA_ELASTIC_LIMIT * 100, 3), '%')
    for mat, s in SUM.items():
        print(f"\n== {mat}: nu={s['nu']:.4f} specs={ {k: round(v,4) for k,v in s['spec_means'].items()} } a={s['a']} Ntests={s['Ntests']} Nread={s['Nread']}")
        print(f"   s_r={s['s_r']:.4f}(dof {s['dof_r']}) s_T={s['s_T']:.4f}(dof {s['dof_T']}) s_S={s['s_S']:.4f}(dof {s['dof_S']})  R2={s['R2']:.4f}")
        print(f"   full: nu={s['nu_full']:.4f} R2={s['R2_full']:.4f} | cut2 nu={s['nu_cut2']:.4f} R2={s['R2_cut2']:.4f} | cut4 nu={s['nu_cut4']:.4f} R2={s['R2_cut4']:.4f} | selected(orig) nu={s['nu_sel']:.4f} R2={s['R2_sel']:.4f}")
        print(f"   q_meas={s['q_meas']:.2f} q_pred={s['q_pred']:.2f} Tw_med={s['Tw_med']:.1f} uc_med={s['uc_med']:.2f} |dLt|med={s['dLt_med']:.1f} ea_w_med={s['ea_w_med']*100:.3f}% lambda_med={s['lambda_med']:.3f}")
        if 'uc_nu' in s:
            print(f"   A2: uA={s['uA']:.4f}(dof {s['nuA']}) uB={s['uB']:.4f}(dof {s['nuB']}) uc={s['uc_nu']:.4f} nu_eff={s['nu_eff']:.1f} k={s['k']:.2f} U={s['U']:.4f} | between-spec u={s['uS']:.4f} t={s['tS']:.2f} | eps_rate={s['eps_rate_med']:.2e}/s")
    print('\nPDMS log:', round(SUM['PDMS']['nu_log'], 4), ' eng<=5%:', round(SUM['PDMS']['nu_eng_le5'], 4), 'n', SUM['PDMS']['n_le5'], ' max full strain', round(SUM['PDMS']['ea_full_max']*100,2))
    print('Steel: full PAT1_1', SUM['Steel 1008']['full_nu_PAT1_1'], ' fixed range', np.round(SUM['Steel 1008']['fixed_nu_range'],3), 'R2max', round(SUM['Steel 1008']['fixed_R2_max'],3))
    print('Steel dLt meas', np.round(SUM['Steel 1008']['dLt_meas'],1), ' dLa range', np.round(SUM['Steel 1008']['dLa_meas_range'],1), ' pred dLt', round(SUM['Steel 1008']['dLt_pred_um'],2), 'pred dLa', round(SUM['Steel 1008']['dLa_pred_um'],1))
    print('SG:', [(s['file'], s['n'], round(s['ea']), round(s['et']), round(s['nu'],4), round(s['se'],4), round(s['R2'],5)) for s in SG['tests']], 'mean', round(SG['mean'],4), 'sd', round(SG['sd'],4), 'U95', round(SG['U95'],4), 'ea_mean', round(SG['ea_mean']))
    print('APP:', json.dumps(APP, indent=0, default=float))
    print('RANK:', RANK)
    print('\nTransients (first 3 frames, mean over readings):')
    for mat, specs in SETS.items():
        for sp, tests in specs.items():
            for test in tests:
                rr = [r for r in R if r['test'] == test]
                print(f"  {mat:11} {test:10} dLa={np.mean([r['transient']['dLa'] for r in rr]):7.1f} dLt={np.mean([r['transient']['dLt'] for r in rr]):7.1f} dt={rr[0]['transient']['dt']}  flags={set(sum([r['flags'] for r in rr],[]))}")
