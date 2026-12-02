#!/usr/bin/env python3
"""
Runs the complete analysis in order and writes everything to ../results/.

    python run_all.py              # everything (about one minute)
    python run_all.py --no-figures # numbers and tables only

The data are read from ../data (set POISSON_CALC_DIR to use another folder).  Requires Python 3 with numpy, scipy and matplotlib
(see requirements.txt).  Each script can also be run on its own; the order below is the dependency order.
"""
import os, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, 'results')
env = dict(os.environ)
env.setdefault('POISSON_CALC_DIR', os.path.join(ROOT, 'data'))
env.update(RESULTS_JSON=os.path.join(RES, 'pipeline', 'results.json'), OUT_DIR=os.path.join(RES, 'tables'),
           FIG_DIR=os.path.join(RES, 'figures'), MPLBACKEND='Agg')
for d in ('pipeline', 'tables', 'figures'):
    os.makedirs(os.path.join(RES, d), exist_ok=True)

STEPS = [
    ('poisson_analysis.py', 'per-reading results, stationary sessions, uncertainty budget -> results/pipeline/results.json', False),
    ('analysis_0_reproduce_table_A1.py', 'recomputes the 22 per-test means (Table A.1)', False),
    ('analysis_1_noise_commonmode_window_qscan.py', 'residuals, common-mode correlation, start x end window sensitivity, q scan', False),
    ('analysis_2_time_rule_and_pdms_floor.py', 'time-based start rule; PDMS residual about polynomial trends', False),
    ('analysis_3_face_recession.py', 'PDMS: apparent shift of the Poisson ratio from the recession of the imaged face', False),
    ('analysis_4_budget_and_sigma_r.py', 'window component of the budget; q_pred; out-of-plane equivalent of the steel transient', False),
    ('analysis_5_drift_vs_base.py', 'in-test slopes on steel against the stationary drift', False),
    ('analysis_6_window_growth.py', 'estimate against q as the window grows -> window_growth_*.csv', False),
    ('analysis_7_monte_carlo.py', 'Monte Carlo of the processing chain, q* = c/r* -> monte_carlo_*.csv', False),
    ('analysis_8_common_mode.py', 'common-mode error, closed forms, tolerance table, steel anchor -> common_mode_*.csv', False),
    ('compute_numbers.py', 'every other number of the paper and Supplementary Tables S1, S2 -> numbers.json, S*.csv', False),
    ('figures_4_7_10.py', 'Figures 4, 7 and 10 -> results/figures', True),
    ('figures.py', 'Figures 5, 6, 8, 9 and 11 -> results/figures', True),
    ('fig_pipeline.py', 'Figure 1 -> results/figures', True),
    ('fig_geometry.py', 'Figure 2 -> results/figures', True),
]
skip_fig = '--no-figures' in sys.argv
log = open(os.path.join(RES, 'tables', 'run_log.txt'), 'w', encoding='utf8')
t_all = time.time()
for script, what, is_fig in STEPS:
    if is_fig and skip_fig:
        continue
    print('>>', script, '-', what, flush=True)
    log.write('\n' + '=' * 110 + '\n' + script + ' - ' + what + '\n' + '=' * 110 + '\n'); log.flush()
    t0 = time.time()
    r = subprocess.run([sys.executable, os.path.join(HERE, script)], cwd=HERE, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                       text=True, encoding='utf8', errors='replace')
    log.write(r.stdout.replace(ROOT, '<repository>')); log.flush()          # no absolute paths in the log
    print('   %s in %.0f s' % ('ok' if r.returncode == 0 else 'FAILED (%d)' % r.returncode, time.time() - t0), flush=True)
    if r.returncode != 0:
        print(r.stdout[-2000:])
        sys.exit(r.returncode)
print('done in %.0f s; results in %s' % (time.time() - t_all, RES))
