"""
compute_numbers.py: every number of the paper that is not produced by poisson_analysis.py, and Supplementary Tables S1 and S2.

It re-uses the pipeline (poisson_core.py), the summary written by poisson_analysis.py (results/pipeline/results.json) and the CSV files written
by analysis_6, analysis_7 and analysis_8 (results/tables/), and it adds: the window component of the uncertainty budget, the start x end
map of the frame rule, the duration of the discarded frames, the correlation of the residuals, the face-recession model, the sensitivity of
q_pred to the random component and to the drift, the noise-only expectation for steel and the tolerance table.
The tracking algorithm is not touched. Writes numbers.json, S1_start_end_map.csv, S1b_start_end_map_by_test.csv, S2_time_rule.csv and
S2b_discarded_durations.csv in OUT_DIR (default ../results/tables).
"""
import os, sys, json, csv
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy import stats
import poisson_core as c

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.environ.get('OUT_DIR', os.path.join(HERE, '..', 'results', 'tables'))
os.makedirs(OUT, exist_ok=True)
RESULTS_JSON = os.environ.get('RESULTS_JSON', os.path.join(HERE, '..', 'results', 'pipeline', 'results.json'))
RES = json.load(open(RESULTS_JSON))
S = RES['SUM']
MATS = ['PDMS', 'PLA', 'PLA + flax', 'Steel 1008']
POLY = ['PDMS', 'PLA', 'PLA + flax']
N = {}                                    # everything that goes to numbers.json


def rd(name):
    with open(os.path.join(OUT, name), newline='') as fh:
        return list(csv.DictReader(fh))


def f(x):
    return float(x)


def iter_readings(mats=None):
    for mat, specs in c.SETS.items():
        if mats and mat not in mats:
            continue
        polymer = mat != 'Steel 1008'
        for sp, tests in specs.items():
            for test in tests:
                for fn in c.readings_for(mat, test):
                    d, flags = c.clean(c.read_track(fn), polymer)
                    i0, i1 = c.window(d, test)
                    yield mat, sp, test, os.path.basename(fn)[-6:-4], d, i0, i1


def res_resid(x, y):
    p = np.polyfit(x, y, 1)
    return y - np.polyval(p, x)


# ======================================================================================= 0. consistency with results.json
assert abs(c.SIG_T - RES['SIG_T']) < 1e-9 and abs(c.U_D - RES['U_D']) < 1e-12, 'pipeline differs from results.json'
for m in MATS:
    assert abs(np.mean([np.mean([r['fixed']['nu'] for r in c.R if r['spec'] == sp]) for sp in c.SETS[m]]) - S[m]['nu']) < 1e-9
N['core'] = dict(SIG_T=c.SIG_T, SIG_A=c.SIG_A, U_D=c.U_D, SIG_STAT_T=c.SIG_STAT_T, SIG_STAT_A=c.SIG_STAT_A,
                 sigma_r_by_test={t: float(np.mean([r for r in []])) if False else None for t in []})

# sigma_r by steel test (independent units are the tests)
sr_test = {}
for mat, sp, test, rdg, d, i0, i1 in iter_readings(['Steel 1008']):
    t = d['t'][i0:i1]
    sr_test.setdefault(test, []).append(float(np.sqrt(np.sum(res_resid(t, d['Lt'][i0:i1]) ** 2) / (len(t) - 2))))
srt = {k: float(np.mean(v)) for k, v in sr_test.items()}
vals = np.array(list(srt.values()))
N['sigma_r'] = dict(by_test=srt, mean=float(vals.mean()), sd_between_tests=float(vals.std(ddof=1)),
                    rel_sd=float(vals.std(ddof=1) / vals.mean()), se=float(vals.std(ddof=1) / np.sqrt(len(vals))), dof=len(vals) - 1,
                    n_readings=int(sum(len(v) for v in sr_test.values())))
N['u_d'] = dict(value=c.U_D, sessions=4, dof=3, rel_uncertainty_of_sd=float(1 / np.sqrt(2 * 3)),
                slopes=[float(x) for x in c.DRIFT_T], axial_slopes=[float(x) for x in c.DRIFT_A])

# ======================================================================================= 1. start x end map and window component
def nu_window(d, test, cs, ce):
    n_ = len(d['La'])
    i0, i1 = cs, n_ - ce
    if test == 'PVT1':
        i1 = c.window(d, test)[1]
    if i1 - i0 < 3:
        return np.nan
    La, Lt = d['La'], d['Lt']
    ea = (La - La[0]) / La[0]
    et = (Lt - Lt[0]) / Lt[0]
    return -stats.linregress(ea[i0:i1], et[i0:i1]).slope


grid = {}
for mat in MATS:
    G = np.full((6, 6), np.nan)
    data = {}
    for m, sp, test, rdg, d, i0, i1 in iter_readings([mat]):
        data.setdefault(sp, {}).setdefault(test, []).append(d)
    for cs in range(6):
        for ce in range(6):
            sm = []
            for sp, tt in data.items():
                tm = [np.mean([nu_window(d, test, cs, ce) for d in ds]) for test, ds in tt.items()]
                sm.append(np.mean(tm))
            G[cs, ce] = np.mean(sm)
    grid[mat] = G
N['start_end_map'] = {m: [[None if np.isnan(x) else round(float(x), 6) for x in row] for row in grid[m]] for m in MATS}
with open(os.path.join(OUT, 'S1_start_end_map.csv'), 'w', newline='') as fh:
    wr = csv.writer(fh)
    wr.writerow(['material', 'frames_discarded_at_start', 'frames_discarded_at_end', 'nu_mean_of_specimen_means'])
    for m in MATS:
        for cs in range(6):
            for ce in range(6):
                v = grid[m][cs, ce]
                wr.writerow([m, cs, ce, '' if np.isnan(v) else f'{v:.6f}'])

# the same map for every test (mean of the three readings of the test); empty where fewer than three frames remain
with open(os.path.join(OUT, 'S1b_start_end_map_by_test.csv'), 'w', newline='') as fh:
    wr = csv.writer(fh)
    wr.writerow(['material', 'specimen', 'test', 'frames_discarded_at_start', 'frames_discarded_at_end', 'nu_mean_of_readings'])
    for mat in MATS:
        per = {}
        for m, sp, test, rdg, d, i0, i1 in iter_readings([mat]):
            per.setdefault((sp, test), []).append(d)
        for (sp, test), ds in per.items():
            for cs in range(6):
                for ce in range(6):
                    vals = [nu_window(d, test, cs, ce) for d in ds]
                    v = float(np.mean(vals)) if not np.any(np.isnan(vals)) else float('nan')
                    wr.writerow([mat, sp, test, cs, ce, '' if np.isnan(v) else f'{v:.6f}'])

# symmetric rules: all frames, 2+2, 3+3, 4+4 (Table 2) and the window component
tab2 = {}
for m in MATS:
    G = grid[m]
    allf = float(np.mean([np.mean([r['full']['nu'] for r in c.R if r['spec'] == sp]) for sp in c.SETS[m]]))
    tab2[m] = dict(all=allf, w22=float(G[2, 2]), w33=float(G[3, 3]), w44=float(G[4, 4]), sel=S[m]['nu_sel'])
    assert abs(tab2[m]['w33'] - S[m]['nu']) < 1e-9 and abs(tab2[m]['w22'] - S[m]['nu_cut2']) < 1e-9 and abs(tab2[m]['w44'] - S[m]['nu_cut4']) < 1e-9
N['table2'] = tab2


def budget(mat, dof_w):
    s = S[mat]
    G = grid[mat]
    v = np.array([G[2, 2], G[3, 3], G[4, 4]])
    hw = (v.max() - v.min()) / 2
    uW = hw / np.sqrt(3)
    uA, nuA, uB, nuB = s['uA'], s['nuA'], s['uB'], s['nuB']
    ucn = float(np.sqrt(uA ** 2 + uB ** 2 + uW ** 2))
    den = uA ** 4 / nuA + uB ** 4 / nuB + (uW ** 4 / dof_w if np.isfinite(dof_w) else 0.0)
    nueff = ucn ** 4 / den
    k = float(stats.t.ppf(0.975, np.floor(nueff)))
    return dict(half_range=float(hw), uW=float(uW), uA=uA, nuA=nuA, uB=uB, nuB=nuB, uc=ucn, nu_eff=float(nueff), nu_eff_int=int(np.floor(nueff)), k=k, U=k * ucn)


N['budget_without_window'] = {m: dict(uc=S[m]['uc_nu'], nu_eff=S[m]['nu_eff'], k=S[m]['k'], U=S[m]['U']) for m in POLY}
N['budget_inf'] = {m: budget(m, np.inf) for m in POLY}
N['budget_dof5'] = {m: budget(m, 5.0) for m in POLY}

# ======================================================================================= 2. duration of the frames discarded by the frame rule
durs = {}
per_reading = {}
for mat, sp, test, rdg, d, i0, i1 in iter_readings():
    t = d['t']
    n_ = len(t)
    rec = dict(mat=mat, frames=int(n_), lead3_s=float(t[3] - t[0]), trail3_s=float(t[n_ - 1] - t[n_ - 4]),
               before_first_retained_s=float(t[i0] - t[0]), after_last_retained_s=float(t[n_ - 1] - t[i1 - 1]),
               window_s=float(t[i1 - 1] - t[i0]), n_window=int(i1 - i0),
               median_interval=float(np.median(np.diff(t))), max_interval=float(np.max(np.diff(t))))
    per_reading.setdefault(test, {})[rdg] = rec
    if rdg == 'R1':
        durs[test] = {k: rec[k] for k in ('mat', 'frames', 'lead3_s', 'trail3_s', 'window_s', 'n_window', 'median_interval', 'max_interval')}
N['discarded_durations'] = durs                 # reading R1 of every test
N['discarded_durations_by_reading'] = per_reading
# Supplementary Table S2b: median over the readings of a test (the readings can differ when the tracking was lost earlier in one of them)
with open(os.path.join(OUT, 'S2b_discarded_durations.csv'), 'w', newline='') as fh:
    wr = csv.writer(fh)
    wr.writerow(['material', 'test', 'readings', 'frames', 'seconds_before_first_retained_frame', 'seconds_after_last_retained_frame',
                 'retained_window_s', 'retained_frames', 'interval_median_s', 'interval_max_s', 'readings_differ'])
    for test, rr in per_reading.items():
        md = lambda k: float(np.median([r[k] for r in rr.values()]))
        differ = len({(r['frames'], r['n_window']) for r in rr.values()}) > 1
        wr.writerow([rr['R1']['mat'], test, len(rr), f"{md('frames'):.0f}", f"{md('before_first_retained_s'):.0f}", f"{md('after_last_retained_s'):.0f}",
                     f"{md('window_s'):.0f}", f"{md('n_window'):.0f}", f"{md('median_interval'):.0f}", f"{md('max_interval'):.0f}", int(differ)])

# ======================================================================================= 3. time-based rule (sensitivity; Supplementary Table S2)
def nu_tc(d, test, tc, ce=3, nmin=3):
    n_ = len(d['La'])
    t = d['t']
    i0 = int(np.searchsorted(t, tc - 1e-9))
    i1 = n_ - ce
    if test == 'PVT1':
        i1 = min(i1, c.window(d, test)[1])
    if i1 - i0 < nmin:
        return np.nan, i1 - i0
    La, Lt = d['La'], d['Lt']
    ea = (La - La[0]) / La[0]
    et = (Lt - Lt[0]) / Lt[0]
    return -stats.linregress(ea[i0:i1], et[i0:i1]).slope, i1 - i0


trule = {}
rows_s2 = []
for mat in POLY:
    trule[mat] = {}
    for tc in (0, 6, 8, 10, 12, 14):
        data = {}
        nmins = []
        for m, sp, test, rdg, d, i0, i1 in iter_readings([mat]):
            v, n_ = nu_tc(d, test, tc)
            data.setdefault(sp, {}).setdefault(test, []).append(v)
            nmins.append(n_)
        spm = []
        for tt in data.values():
            tms = [np.nanmean(v) if not np.all(np.isnan(v)) else np.nan for v in tt.values()]
            spm.append(np.nanmean(tms))
        nan_tests = sum(1 for tt in data.values() for v in tt.values() if np.all(np.isnan(v)))
        rec = dict(nu=float(np.nanmean(spm)), frames_median=float(np.median(nmins)), frames_min=int(min(nmins)), tests_below_3=int(nan_tests))
        trule[mat][str(tc)] = rec
        rows_s2.append([mat, tc, f"{rec['nu']:.3f}", f"{rec['frames_median']:g}", rec['frames_min'], rec['tests_below_3']])
N['time_rule'] = trule
with open(os.path.join(OUT, 'S2_time_rule.csv'), 'w', newline='') as fh:
    wr = csv.writer(fh)
    wr.writerow(['material', 'start_time_s', 'nu_mean_of_specimen_means', 'frames_in_window_median', 'frames_in_window_min', 'tests_with_fewer_than_3_frames'])
    wr.writerows(rows_s2)

# ======================================================================================= 4. correlation of the residuals (common-mode content)
corr = {}
st_static = []
for s, fn in c.SESS:
    d = c.read_track(fn)
    ra = res_resid(d['t'], d['La'])
    rt = res_resid(d['t'], d['Lt'])
    st_static.append(float(np.corrcoef(ra, rt)[0, 1]))
corr['static'] = st_static
ret, full = [], []
for mat, sp, test, rdg, d, i0, i1 in iter_readings(['Steel 1008']):
    t = d['t'][i0:i1]
    ret.append(float(np.corrcoef(res_resid(t, d['La'][i0:i1]), res_resid(t, d['Lt'][i0:i1]))[0, 1]))
    full.append(float(np.corrcoef(res_resid(d['t'], d['La']), res_resid(d['t'], d['Lt']))[0, 1]))
corr['steel_retained'] = ret
corr['steel_retained_mean'] = float(np.mean(ret))
corr['steel_full'] = full
corr['steel_full_mean'] = float(np.mean(full))
corr['steel_full_range'] = [float(min(full)), float(max(full))]
N['correlation'] = corr

# in-test slopes of the 24 mm bases of steel in the retained windows (check_5): empirical bound on a drift that scales with the base
sl_t, sl_a, sl_T = [], [], []
for mat, sp, test, rdg, d, i0, i1 in iter_readings(['Steel 1008']):
    t = d['t'][i0:i1]
    sl_t.append(float(np.polyfit(t, d['Lt'][i0:i1], 1)[0]))
    sl_a.append(float(np.polyfit(t, d['La'][i0:i1], 1)[0]))
    sl_T.append(float(t[-1] - t[0]))
N['steel_slopes'] = dict(n=len(sl_t), transverse=sl_t, axial=sl_a, window_s=sl_T,
                         transverse_mean=float(np.mean(sl_t)), transverse_sd=float(np.std(sl_t, ddof=1)),
                         axial_mean=float(np.mean(sl_a)), axial_sd=float(np.std(sl_a, ddof=1)),
                         u_d=c.U_D, u_d_times3=3 * c.U_D)

# ======================================================================================= 5. steel: anchor windows, first-m frames, decomposition
anc = {}
for r in rd('common_mode_steel_anchor.csv'):
    anc.setdefault(r['window'], {})[r['test']] = dict(mean=f(r['mean']), lo=f(r['lo']), hi=f(r['hi']))
N['steel_anchor_windows'] = anc
N['steel_first_m'] = [{k: f(v) for k, v in r.items()} for r in rd('common_mode_steel_first_m_frames.csv')]
fm = {int(r['m']): f(r['mean']) for r in rd('common_mode_steel_first_m_frames.csv')}
six = anc['first six frames [0, 6)']
N['steel_six'] = dict(tests={t: six[t]['mean'] for t in six}, mean=float(np.mean([six[t]['mean'] for t in six])),
                      reading_range=[min(six[t]['lo'] for t in six), max(six[t]['hi'] for t in six)],
                      m_range=[min(min(r['PAT1_1'], r['PAT1_2'], r['PAT1_3']) for r in N['steel_first_m']),
                               max(max(r['PAT1_1'], r['PAT1_2'], r['PAT1_3']) for r in N['steel_first_m'])],
                      mean_m4=fm[4], mean_m6=fm[6], mean_m12=fm[12])
# the single late frame that moves the all-frames value
d1, _ = c.clean(c.read_track(c.readings_for('Steel 1008', 'PAT1_1')[0]), False)
dd = np.diff(d1['t'])
N['steel_last_frame'] = dict(t_last=float(d1['t'][-1]), gap_before=float(dd[-1]), median_interval=float(np.median(dd)),
                             n_frames=int(len(d1['t'])))
all_frames_readings = []
for fn in c.readings_for('Steel 1008', 'PAT1_1'):
    d, _ = c.clean(c.read_track(fn), False)
    all_frames_readings.append(c.regress(d, 0, len(d['La']))['nu'])
N['steel_last_frame']['PAT1_1_all_frames_readings'] = [float(x) for x in all_frames_readings]

# decomposition of the first six frames with the strain-gauge Poisson's ratio
nu_s = c.MAT['Steel 1008']['nu_ref']
dec = []
for t in ('PAT1_1', 'PAT1_2', 'PAT1_3'):
    for k, fn in enumerate(c.readings_for('Steel 1008', t)):
        d, _ = c.clean(c.read_track(fn), False)
        x = (d['La'][:6] - d['La'][0]) / d['La'][0]
        y = (d['Lt'][:6] - d['Lt'][0]) / d['Lt'][0]
        eh = (x - y) / (1 + nu_s)
        dh = (nu_s * x + y) / (1 + nu_s)
        R_ = dh.std(ddof=1) / eh.std(ddof=1)
        i0, i1 = c.window(d, t)
        T_ret = d['t'][i1 - 1] - d['t'][i0]
        exp_el = 0.9 * c.MAT['Steel 1008']['sp_over_E'] * (d['t'][5] - d['t'][0]) / T_ret
        dec.append(dict(test=t, reading=f'R{k+1}', nu_ols=float(-np.polyfit(x, y, 1)[0]), sd_eps_ue=float(eh.std(ddof=1) * 1e6),
                        sd_delta_ue=float(dh.std(ddof=1) * 1e6), R=float(R_), nu_from_R=float((nu_s - R_ ** 2) / (1 + R_ ** 2)),
                        amplitude_ue=float(abs(dh[-1] - dh[0]) * 1e6), elastic_expected_ue=float(exp_el * 1e6)))
N['steel_decomposition'] = dec
amp = [r['amplitude_ue'] for r in dec]
N['steel_decomposition_summary'] = dict(
    amp_min=float(min(amp)), amp_max=float(max(amp)),
    amp_ST11_ST12_range=[float(min(r['amplitude_ue'] for r in dec if r['test'] in ('PAT1_1', 'PAT1_2'))),
                         float(max(r['amplitude_ue'] for r in dec if r['test'] in ('PAT1_1', 'PAT1_2')))],
    amp_ST13_range=[float(min(r['amplitude_ue'] for r in dec if r['test'] == 'PAT1_3')), float(max(r['amplitude_ue'] for r in dec if r['test'] == 'PAT1_3'))],
    elastic_range=[float(min(r['elastic_expected_ue'] for r in dec)), float(max(r['elastic_expected_ue'] for r in dec))],
    R_range=[float(min(r['R'] for r in dec)), float(max(r['R'] for r in dec))],
    nu_from_R_range=[float(min(r['nu_from_R'] for r in dec)), float(max(r['nu_from_R'] for r in dec))],
    nu_ols_range=[float(min(r['nu_ols'] for r in dec)), float(max(r['nu_ols'] for r in dec))])

# the transient in length units (25-27 um on each 24 mm base) and its out-of-plane equivalent at Z = 150 mm
Z_MM = 150.0
N['steel_transient'] = {str(dl): dict(strain_ue=dl / 24000 * 1e6, dz_mm=dl / 24000 * Z_MM) for dl in (25.0, 27.0)}

# noise-only expectation of the mean nu of the three steel tests at the protocol limit (Monte Carlo, same error model as check_7)
rng = np.random.default_rng(20261027)
LA0 = LT0 = 24000.0


def simulate(nu, d_eps, t, runs):
    n_ = len(t)
    T = t[-1] - t[0]
    eps = d_eps * (t - t[0]) / T
    La = LA0 * (1 + eps)[None, :] + rng.normal(0, c.SIG_A, (runs, n_))
    Lt = LT0 * (1 - nu * eps)[None, :] + rng.normal(0, c.SIG_T, (runs, n_)) + rng.normal(0, c.U_D, (runs, 1)) * (t - t[0])[None, :]
    ea = (La - La[:, :1]) / La[:, :1]
    et = (Lt - Lt[:, :1]) / Lt[:, :1]
    xm = ea.mean(1, keepdims=True)
    ym = et.mean(1, keepdims=True)
    return -((ea - xm) * (et - ym)).sum(1) / ((ea - xm) ** 2).sum(1)


RUNS = 40000
exp = {}
for lab, frac in (('protocol_limit', 1.0), ('half_of_protocol_limit', 0.5)):
    ms, sds = [], []
    for sp, tests in c.SETS['Steel 1008'].items():
        for test in tests:
            fn = c.readings_for('Steel 1008', test)[0]
            d, _ = c.clean(c.read_track(fn), False)
            i0, i1 = c.window(d, test)
            t = d['t'][i0:i1] - d['t'][i0]
            nh = simulate(nu_s, frac * 0.9 * c.MAT['Steel 1008']['sp_over_E'], t, RUNS)
            ms.append(float(nh.mean()))
            sds.append(float(nh.std(ddof=1)))
    mean_exp = float(np.mean(ms))
    sd_mean = float(np.sqrt(np.sum(np.array(sds) ** 2)) / len(sds))
    obs = S['Steel 1008']['nu']
    exp[lab] = dict(per_test_mean=ms, per_test_sd=sds, expected=mean_exp, sd_of_mean=sd_mean, observed=obs, z=float((obs - mean_exp) / sd_mean))
N['steel_noise_only'] = exp

# ======================================================================================= 6. face recession of the imaged surface
def recession_model(mat, thick, Z, nu_true=None):
    out = {}
    for m, sp, test, rdg, d, i0, i1 in iter_readings([mat]):
        ea = (d['La'] - d['La'][0]) / d['La'][0]
        if nu_true is None:
            lam_z = (1 + ea) ** -0.5
            et = (1 + ea) ** -0.5 - 1
        else:
            lam_z = 1 - nu_true * ea
            et = -nu_true * ea
        dz = (1 - lam_z) * thick / 2
        delta = -dz / Z
        ea_m, et_m = ea + delta, et + delta
        nu0 = -stats.linregress(ea[i0:i1], et[i0:i1]).slope
        num = -stats.linregress(ea_m[i0:i1], et_m[i0:i1]).slope
        out.setdefault(sp, []).append((nu0, num))
    spm = np.array([np.mean(v, axis=0) for v in out.values()])
    return [float(x) for x in spm.mean(axis=0)]


n0, nm = recession_model('PDMS', 4.0, Z_MM)
meas = S['PDMS']['nu']
rec = dict(pdms_incompressible=n0, pdms_with_recession=nm, shift=nm - n0, measured=meas, excess_over_incompressible=meas - n0,
           excess_remaining=meas - nm, share_explained=(nm - n0) / (meas - n0))
for t in (3.8, 4.2):
    a, b = recession_model('PDMS', t, Z_MM)
    rec[f'shift_t{t}'] = b - a
an = {}
for lab, nu, t in (('PDMS_incomp', n0, 4.0), ('PDMS_ref', 0.4974, 4.0), ('PLA_0.33', 0.33, 4.0), ('steel', 0.2667, 1.5)):
    k = nu * t / (2 * Z_MM)
    num = (nu + k) / (1 - k)
    an[lab] = dict(nu=nu, t=t, nu_apparent=num, shift=num - nu, rel=num / nu - 1, linear_rel=(1 + nu) * t / (2 * Z_MM))
rec['analytic'] = an
rec['k_over_nu_PDMS'] = 4.0 / (2 * Z_MM)           # delta/eps_a = -nu t/(2Z)  ->  per unit nu
rec['k_PLA'] = 0.33 * 4.0 / (2 * Z_MM)
rec['per_mm_ue'] = 1e6 / Z_MM
rec['pdms_max_recession_mm'] = float((1 - (1 + S['PDMS']['ea_full_max']) ** -0.5) * 4.0 / 2)
N['recession'] = rec

# ======================================================================================= 7. sensitivities of q_pred, q_inf and the budget
def uc2(T, sr, ud):
    return float(np.sqrt(sr ** 2 + (ud * T) ** 2))


sens = {}
for mat in POLY:
    rs = [r for r in c.R if r['mat'] == mat and 'q_pred' in r]
    base = float(np.median([r['q_pred'] for r in rs]))
    a29 = float(np.median([r['q_pred'] * r['uc'] / uc2(r['fixed']['Tw'], 2.9, c.U_D) for r in rs]))
    u3 = float(np.median([r['q_pred'] * r['uc'] / uc2(r['fixed']['Tw'], c.SIG_T, 3 * c.U_D) for r in rs]))
    both = float(np.median([r['q_pred'] * r['uc'] / uc2(r['fixed']['Tw'], 2.9, 3 * c.U_D) for r in rs]))
    qinf = RES['APP'][mat]['q_asym']
    sens[mat] = dict(q_pred=base, q_pred_sr29=a29, q_pred_ud3=u3, q_pred_both=both, q_inf=qinf, q_inf_ud3=qinf / 3)
N['sensitivity'] = sens
# residual of the polymer windows about a linear trend in time (upper bound of sigma_r for those windows)
lin = {}
for mat in POLY:
    v = []
    for m, sp, test, rdg, d, i0, i1 in iter_readings([mat]):
        t = d['t'][i0:i1]
        if len(t) >= 5:
            v.append(float(np.sqrt(np.sum(res_resid(t, d['Lt'][i0:i1]) ** 2) / (len(t) - 2))))
    lin[mat] = dict(mean=float(np.mean(v)), lo=float(min(v)), hi=float(max(v)), n=len(v))
N['polymer_linear_residual'] = lin

# q_pred of the steel readings (Section 6.3): median of the nine readings and mean by test (each reading with its measured base and duration)
_sq = [r for r in c.R if r['mat'] == 'Steel 1008']
N['steel_q_pred'] = dict(median=float(np.median([r['q_pred'] for r in _sq])),
                         by_test={t: float(np.mean([r['q_pred'] for r in _sq if r['test'] == t])) for t in sorted(set(r['test'] for r in _sq))},
                         duration_by_test={t: float(np.mean([r['fixed']['Tw'] for r in _sq if r['test'] == t])) for t in sorted(set(r['test'] for r in _sq))})

# ======================================================================================= 8. tolerance of the common-mode error
def X_(rstar, nu):
    return rstar * nu / (1 + nu - rstar * nu)


tol = []
for nu in (0.30, 0.35, 0.40, 0.50):
    for rs in (0.05, 0.10, 0.20):
        x = X_(rs, nu)
        tol.append(dict(nu=nu, r_star=rs, X=x, R_max=float(np.sqrt(x))))
N['tolerance'] = tol
N['tolerance_windows'] = [{k: (v if k == 'test' else f(v)) for k, v in r.items()} for r in rd('common_mode_tolerance.csv')]
# out-of-plane displacement tolerated in the retained windows of PLA and PLA + flax (executed windows)
tw = {r['test']: r for r in N['tolerance_windows']}
N['tolerance_summary'] = dict(
    pla_flax_a_um=[min(tw[t]['dz_rms_max_um'] for t in ('PVT1', 'PVT2_1', 'PLT2_2')), max(tw[t]['dz_rms_max_um'] for t in ('PVT1', 'PVT2_1', 'PLT2_2'))],
    pla_flax_b_um=[min(tw[t]['dz_end_max_um'] for t in ('PVT1', 'PVT2_1', 'PLT2_2')), max(tw[t]['dz_end_max_um'] for t in ('PVT1', 'PVT2_1', 'PLT2_2'))],
    steel_a_um=tw['PAT1_2']['dz_rms_max_um'], steel_b_um=tw['PAT1_2']['dz_end_max_um'])

# ======================================================================================= 9. operating characteristic (Monte Carlo of check_7)
grid_mc = rd('monte_carlo_grid.csv')
oc = {}
for r in grid_mc:
    if abs(f(r['nu']) - 0.35) > 1e-9:
        continue
    oc.setdefault(r['cfg'], {})[int(round(f(r['q'])))] = dict(n=int(r['n']), T=f(r['T']), rel_bias=f(r['rel_bias']), rel_rmse=f(r['rel_rmse']),
                                                              p10=f(r['p10']), p20=f(r['p20']), frac_neg=f(r['frac_neg']), sd=f(r['sd']),
                                                              mean=f(r['mean']), uc=None)
N['operating_characteristic_nu035'] = oc
# bias at q = 10 and share of runs with the wrong sign at q = 1, every nu of the grid (the text states the scope: nu = 0.35 and nu = 0.30-0.50)
N['mc_bias_q10_all_nu'] = {r['cfg'] + '|' + r['nu']: f(r['rel_bias']) for r in grid_mc if int(round(f(r['q']))) == 10}
N['mc_fracneg_q1_all_nu'] = {r['cfg'] + '|' + r['nu']: f(r['frac_neg']) for r in grid_mc if int(round(f(r['q']))) == 1}
curve = {}
for r in grid_mc:
    curve.setdefault(r['cfg'] + '|' + r['nu'], []).append((f(r['q']), f(r['rel_rmse']), f(r['p10']), f(r['rel_bias'])))
N['operating_curves'] = {k: v for k, v in curve.items()}
qs = {}
for r in rd('monte_carlo_qstar.csv'):
    qs.setdefault(r['cfg'], {}).setdefault(r['r_star'], []).append(dict(nu=f(r['nu']), q_rmse=f(r['q_rmse']), c=f(r['ratio']), q_p95=f(r['q_p95'])))
N['qstar'] = qs
qsum = {}
for cfg, byr in qs.items():
    for rs, lst in byr.items():
        qsum[f'{cfg}|{rs}'] = dict(c_min=min(x['c'] for x in lst), c_max=max(x['c'] for x in lst),
                                   q_rmse_035=[x['q_rmse'] for x in lst if abs(x['nu'] - 0.35) < 1e-9][0],
                                   q_rmse_range=[min(x['q_rmse'] for x in lst), max(x['q_rmse'] for x in lst)],
                                   q95_035=[x['q_p95'] for x in lst if abs(x['nu'] - 0.35) < 1e-9][0],
                                   q95_range=[min(x['q_p95'] for x in lst), max(x['q_p95'] for x in lst)])
N['qstar_summary'] = qsum
sweep = [{k: f(v) for k, v in r.items()} for r in rd('monte_carlo_rate_sweep.csv')]
N['rate_sweep'] = sweep
RATE, NU_R = 2.1e-4, 0.35
N['drift_floor'] = dict(rate=RATE, nu=NU_R, q_inf=NU_R * LT0 * RATE / c.U_D, floor_pct=100 * c.U_D / (NU_R * LT0 * RATE))


def interp_T(level):
    Ts = np.array([r['T'] for r in sweep])
    ys = np.array([r['rel_rmse'] for r in sweep])
    for i in range(len(Ts) - 1):
        if ys[i] >= level >= ys[i + 1]:
            T_ = Ts[i] + (ys[i] - level) / (ys[i] - ys[i + 1]) * (Ts[i + 1] - Ts[i])
            return float(T_), float(RATE * T_ * 100)
    return None


N['rate_sweep_levels'] = dict(rmse10=interp_T(0.10), rmse05=interp_T(0.05))
N['observed_vs_model'] = [{k: (v if k == 'mat' else f(v)) for k, v in r.items()} for r in rd('monte_carlo_vs_observed.csv')]

# ======================================================================================= 10. window growth on the long PLA test (check_6)
cum = rd('window_growth_cumulative.csv')


def growth(test, mode):
    byn = {}
    for r in cum:
        if r['test'] == test and r['mode'] == mode:
            byn.setdefault(int(r['n']), []).append(r)
    out = []
    for n_ in sorted(byn):
        rr = byn[n_]
        out.append(dict(n=n_, T=float(np.mean([f(x['T']) for x in rr])), q_pred=float(np.mean([f(x['q_pred']) for x in rr])),
                        q_meas=float(np.mean([f(x['q_meas']) for x in rr])), nu=float(np.mean([f(x['nu']) for x in rr])),
                        R2=float(np.mean([f(x['R2']) for x in rr])), ea_max=float(np.mean([f(x['ea_max']) for x in rr])),
                        dea=float(np.mean([f(x['dea']) for x in rr])),            # axial strain over the window (Table B.2); ea_max is the cumulative strain from frame 0
                        se=float(np.mean([f(x['se']) for x in rr])), sd_rel_pred=float(np.mean([f(x['sd_rel_pred']) for x in rr]))))
    return out


gA = growth('PVT1', 'after')
gB = growth('PVT1', 'from0')
N['growth_PLA11_after'] = gA
N['growth_PLA11_from0'] = gB
plateau = [x['nu'] for x in gA if x['n'] >= 6]
N['growth_summary'] = dict(nu_n3=gA[0]['nu'], q_n3=gA[0]['q_pred'], nu_n6=[x for x in gA if x['n'] == 6][0]['nu'], q_n6=[x for x in gA if x['n'] == 6][0]['q_pred'],
                           plateau_min=min(plateau), plateau_max=max(plateau), nu_last=gA[-1]['nu'], q_last=gA[-1]['q_pred'],
                           from0_last=gB[-1], from0_n=gB[-1]['n'],
                           n4_excess=gA[1]['nu'] / np.mean(plateau) - 1, n3_excess=gA[0]['nu'] / np.mean(plateau) - 1)
# all PLA and PLA + flax tests: start of the cumulative window against the full-window value
start = {}
for test in sorted(set(r['test'] for r in cum if r['mat'] in ('PLA', 'PLA + flax') and r['mode'] == 'after')):
    g = growth(test, 'after')
    start[test] = dict(nu_n3=g[0]['nu'], nu_full=g[-1]['nu'], rel=g[0]['nu'] / g[-1]['nu'] - 1, n_full=g[-1]['n'])
N['growth_all_tests_start'] = start
rels = [v['rel'] for v in start.values()]
above = [v['rel'] for v in start.values() if v['rel'] > 0]
N['growth_all_summary'] = dict(n_tests=len(rels), n_above=len(above), above_min=min(above), above_max=max(above), above_median=float(np.median(above)))

# ======================================================================================= 11. force limits and other design numbers
area = 25.0 * 4.0
N['force'] = dict(area_mm2=area, tensile_area_mm2=40.0,
                  PLA_coupon_N=0.9 * 26.5 * area, flax_coupon_N=0.9 * 24.1 * area,
                  PLA_tensile_N=0.9 * 26.5 * 40.0, flax_tensile_N=0.9 * 24.1 * 40.0)
N['sg'] = dict(mean=RES['SG']['mean'], U95=RES['SG']['U95'])

# ======================================================================================= 12. further numbers quoted in the text
# 12a. closed forms against the simulation of the regression (check_8, common_mode_curves.csv)
cc = rd('common_mode_curves.csv')
dev_a = [abs(f(r['mean_a']) - f(r['analytic_a'])) for r in cc]
dev_b = [abs(f(r['nu_b']) - f(r['analytic_b'])) for r in cc]
dev_g = []
for r in cc:
    R_, nu_ = f(r['R']), f(r['nu'])
    dev_g.append(abs(f(r['g05']) - (nu_ - 0.5 * R_ ** 2) / (1 + R_ ** 2)))
    dev_g.append(abs(f(r['g2']) - (nu_ - 2.0 * R_ ** 2) / (1 + R_ ** 2)))
N['closed_form_deviation'] = dict(max_a=float(max(dev_a)), max_b=float(max(dev_b)), max_g=float(max(dev_g)), n_points=len(cc))

# 12b. steel: first six frames (time covered, individual readings) and the retained window in the (eps, delta) decomposition
six_rows, ret_rows = [], []
for t in ('PAT1_1', 'PAT1_2', 'PAT1_3'):
    for k, fn in enumerate(c.readings_for('Steel 1008', t)):
        d, _ = c.clean(c.read_track(fn), False)
        x = (d['La'][:6] - d['La'][0]) / d['La'][0]
        y = (d['Lt'][:6] - d['Lt'][0]) / d['Lt'][0]
        six_rows.append(dict(test=t, reading=f'R{k+1}', nu6=float(-np.polyfit(x, y, 1)[0]), t6=float(d['t'][5] - d['t'][0]), t4=float(d['t'][3] - d['t'][0])))
        i0, i1 = c.window(d, t)
        xa = (d['La'][i0:i1] - d['La'][i0]) / d['La'][i0]
        ya = (d['Lt'][i0:i1] - d['Lt'][i0]) / d['Lt'][i0]
        eh_ = (xa - ya) / (1 + nu_s)
        dh_ = (nu_s * xa + ya) / (1 + nu_s)
        tt = d['t'][i0:i1] - d['t'][i0]
        T_ = tt[-1] - tt[0]
        ret_rows.append(dict(test=t, reading=f'R{k+1}', n=int(i1 - i0), T=float(T_),
                             d_eps_ue=float(np.polyfit(tt, eh_, 1)[0] * T_ * 1e6), d_delta_ue=float(np.polyfit(tt, dh_, 1)[0] * T_ * 1e6),
                             nu_ols=float(-np.polyfit(xa, ya, 1)[0])))
N['steel_six_readings'] = six_rows
N['steel_retained_decomposition'] = ret_rows
N['steel_six_time'] = dict(t6_min=min(r['t6'] for r in six_rows), t6_max=max(r['t6'] for r in six_rows), t4_min=min(r['t4'] for r in six_rows), t4_max=max(r['t4'] for r in six_rows))
# the constant of Eq. (6b) that would turn the strain-gauge value into the observed mean, and its out-of-plane equivalent at the protocol limit
nu_obs = S['Steel 1008']['nu']
kap = (nu_s - nu_obs) / (1 + nu_obs)
ea_lim = 0.9 * c.MAT['Steel 1008']['sp_over_E']
N['steel_kappa'] = dict(kappa=float(kap), delta_end_ue=float(kap * ea_lim * 1e6), dz_mm=float(kap * ea_lim * Z_MM), ea_limit=float(ea_lim))

# 12c. what the executed tests would have given at 0.9 sigma_p / E (campaign strain rates)
ex = {}
for mat in ('PLA', 'PLA + flax'):
    ea_t = 0.9 * c.MAT[mat]['sp_over_E']
    rate = S[mat]['eps_rate_med']
    T_ = ea_t / rate
    uc_ = float(np.sqrt(c.SIG_T ** 2 + (c.U_D * T_) ** 2))
    q_ = c.MAT[mat]['nu_ref'] * LT0 * ea_t / uc_
    e_min = RES['APP'][mat]['eps_min_rate']
    ex[mat] = dict(ea_target=ea_t, rate=rate, T=T_, q=q_, q_inf=RES['APP'][mat]['q_asym'], eps_min=e_min,
                   force_at_eps_min_N=float(e_min * c.MAT[mat]['E'] * area), force_limit_N=float(0.9 * c.MAT[mat]['sp'] * area))
N['execution_prediction'] = ex

# 12d. relative uncertainty of nu_hat delivered by the simulation at the executed q_pred (6-frame window, nu = 0.35)
cA = sorted(oc['A'].items())
qa = np.array([q_ for q_, v in cA], float)
ra = np.array([v['rel_rmse'] for q_, v in cA], float)
N['rmse_at_executed_q'] = {m: float(np.exp(np.interp(np.log(S[m]['q_pred']), np.log(qa), np.log(ra)))) for m in ('PLA', 'PLA + flax')}

# 12e. observed dispersion against the noise model: 95 % interval of the ratio (chi-square on the degrees of freedom of s_T)
for r in N['observed_vs_model']:
    dof_ = r['dof']
    lo_ = np.sqrt(dof_ / stats.chi2.ppf(0.975, dof_))
    hi_ = np.sqrt(dof_ / stats.chi2.ppf(0.025, dof_))
    r['ratio_lo'] = float(r['ratio'] * lo_)
    r['ratio_hi'] = float(r['ratio'] * hi_)
    r['rel_s_T'] = float(r['s_T'] / abs(S[r['mat']]['nu']))

# 12f. frames discarded by the 3 + 3 rule, in seconds, by material (first reading of each test)
dsum = {}
for t, v in durs.items():
    g_ = dsum.setdefault(v['mat'] if t != 'PVT1' else 'PLA1-1', dict(lead=[], trail=[], window=[]))
    g_['lead'].append(v['lead3_s']); g_['trail'].append(v['trail3_s']); g_['window'].append(v['window_s'])
N['discarded_summary'] = {m: dict(lead_min=min(g_['lead']), lead_max=max(g_['lead']), trail_min=min(g_['trail']), trail_max=max(g_['trail']),
                                  window_min=min(g_['window']), window_max=max(g_['window'])) for m, g_ in dsum.items()}
# PLA2 and PLA + flax only (the short tests), separately from PLA1-1
short = [v for t, v in durs.items() if v['mat'] in ('PLA', 'PLA + flax') and t != 'PVT1']
N['discarded_short_polymer_tests'] = dict(lead_min=min(v['lead3_s'] for v in short), lead_max=max(v['lead3_s'] for v in short),
                                          trail_min=min(v['trail3_s'] for v in short), trail_max=max(v['trail3_s'] for v in short),
                                          window_min=min(v['window_s'] for v in short), window_max=max(v['window_s'] for v in short))

# ======================================================================================= output
with open(os.path.join(OUT, 'numbers.json'), 'w') as fh:
    json.dump(N, fh, indent=1, default=lambda o: float(o) if isinstance(o, (np.floating, np.integer)) else str(o))

if __name__ == '__main__':
    np.set_printoptions(precision=4, suppress=True, linewidth=160)
    print('sigma_r by test', {k: round(v, 3) for k, v in N['sigma_r']['by_test'].items()}, 'mean %.3f SD %.3f rel %.1f %% se %.3f dof %d' % (
        N['sigma_r']['mean'], N['sigma_r']['sd_between_tests'], 100 * N['sigma_r']['rel_sd'], N['sigma_r']['se'], N['sigma_r']['dof']))
    print('u(d): rel. uncertainty of an SD with 3 dof = %.0f %%' % (100 * N['u_d']['rel_uncertainty_of_sd']))
    print('\nTable 2 (symmetric rules):')
    for m, v in tab2.items():
        print(f'  {m:11s} all {v["all"]:+.3f}  2+2 {v["w22"]:+.3f}  3+3 {v["w33"]:+.3f}  4+4 {v["w44"]:+.3f}  sel {v["sel"]:+.3f}')
    print('\nBudget with the window component')
    for m in POLY:
        b4, b, b5 = N['budget_without_window'][m], N['budget_inf'][m], N['budget_dof5'][m]
        print(f'  {m:11s} without window component: uc {b4["uc"]:.4f} nu_eff {b4["nu_eff"]:.1f} k {b4["k"]:.2f} U {b4["U"]:.4f} | half-range {b["half_range"]:.4f} uW {b["uW"]:.4f} -> '
              f'uc {b["uc"]:.4f} nu_eff {b["nu_eff"]:.1f} ({b["nu_eff_int"]}) k {b["k"]:.2f} U {b["U"]:.4f} | dof_W=5: nu_eff {b5["nu_eff"]:.1f} k {b5["k"]:.2f} U {b5["U"]:.4f}')
    print('\nDuration of the frames discarded by the 3 + 3 rule (first reading of each test):')
    for t, v in durs.items():
        print(f'  {t:10s} {v["mat"]:11s} frames {v["frames"]:3d}  first 3 frames cover {v["lead3_s"]:5.1f} s, last 3 {v["trail3_s"]:5.1f} s, window {v["window_s"]:5.1f} s ({v["n_window"]} frames), median interval {v["median_interval"]:.1f} s, max {v["max_interval"]:.0f} s')
    print('\nTime rule:')
    for m in POLY:
        print('  ', m, {tc: (round(v['nu'], 3), int(v['frames_median']), v['frames_min'], v['tests_below_3']) for tc, v in trule[m].items()})
    print('\nCorrelation of residuals: static', np.round(corr['static'], 2), '| steel retained', np.round(corr['steel_retained'], 2), 'mean %+.2f' % corr['steel_retained_mean'],
          '| steel full', np.round(corr['steel_full'], 2), 'mean %+.2f' % corr['steel_full_mean'])
    print('\nSteel six frames:', {k: round(v, 3) for k, v in N['steel_six']['tests'].items()}, 'mean %.3f' % N['steel_six']['mean'], 'readings', np.round(N['steel_six']['reading_range'], 2),
          'm range', np.round(N['steel_six']['m_range'], 2), 'm=4/6/12:', round(fm[4], 3), round(fm[6], 3), round(fm[12], 3))
    print('Steel last frame:', N['steel_last_frame'])
    print('Decomposition summary:', {k: np.round(v, 2) if isinstance(v, list) else round(v, 2) for k, v in N['steel_decomposition_summary'].items()})
    print('Steel transient out of plane:', N['steel_transient'])
    for lab, v in exp.items():
        print(f'Steel noise-only expectation ({lab}): {v["expected"]:+.3f} +/- {v["sd_of_mean"]:.3f}; observed {v["observed"]:+.3f}; z = {v["z"]:+.1f}')
    print('\nFace recession:', {k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items() if k != 'analytic'})
    for k, v in an.items():
        print('   analytic', k, {kk: round(vv, 4) for kk, vv in v.items()})
    print('\nSensitivity of q_pred and q_inf:')
    for m, v in sens.items():
        print('  ', m, {k: round(x, 1) for k, x in v.items()})
    print('Polymer linear-in-time residual:', {m: {k: round(x, 2) for k, x in v.items()} for m, v in lin.items()})
    print('\nTolerance X(r*, nu):')
    for r in tol:
        print(f'   nu {r["nu"]:.2f} r* {r["r_star"]*100:3.0f} %  X {r["X"]:.4f}  R_max {r["R_max"]:.3f}')
    print('   executed windows:', N['tolerance_summary'])
    print('\nOperating characteristic (nu = 0.35):')
    for cfg, byq in oc.items():
        print(' cfg', cfg, [(q_, round(100 * v['rel_bias'], 1), round(100 * v['rel_rmse'], 1), round(100 * v['p10'], 0), round(100 * v['frac_neg'], 0)) for q_, v in sorted(byq.items()) if q_ in (1, 3, 5, 10, 20, 50)])
    print('q* summary:')
    for k, v in qsum.items():
        if k.endswith('|0.1'):
            print('  ', k, {kk: (np.round(vv, 2) if isinstance(vv, list) else round(vv, 2)) for kk, vv in v.items()})
    print('Drift floor:', N['drift_floor'], ' T at 10 %%, 5 %% RMSE:', N['rate_sweep_levels'])
    print('Observed vs model:', N['observed_vs_model'])
    print('\nWindow growth PLA1-1 (after):')
    for x in gA:
        print('   n=%2d T=%5.1f q_pred=%5.1f q_meas=%5.1f nu=%.3f R2=%.3f' % (x['n'], x['T'], x['q_pred'], x['q_meas'], x['nu'], x['R2']))
    print('   from frame 0, last:', gB[-1])
    print('   summary:', {k: (round(v, 3) if isinstance(v, float) else v) for k, v in N['growth_summary'].items() if k != 'from0_last'})
    print('   all tests start vs full:', {t: round(v['rel'], 2) for t, v in start.items()}, N['growth_all_summary'])
    print('\nForce limits:', N['force'])
    print('\nwritten', os.path.join(OUT, 'numbers.json'))
