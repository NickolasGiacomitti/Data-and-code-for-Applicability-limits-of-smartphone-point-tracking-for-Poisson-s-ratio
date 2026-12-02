"""
figures_4_7_10.py: Figures 4, 7 and 10 of the paper.

    Figure 4  (a) strain-gauge reference, (b) steel, test ST1-1 reading 1: first six frames and retained window
    Figure 7  2 x 2: (a) u_c(T) and (b) q(eps_a); (c) window growth on test PLA1-1; (d) operating characteristic of the criterion
    Figure 10 (a) slope against the size of a common-mode error, closed forms and the steel readings; (b) steel, windows [0, m)

Reads poisson_core.py (tracking files, P3 files), results/pipeline/results.json and results/tables/numbers.json (compute_numbers.py).
Writes Figure_N.png (2400 px wide) and Figure_N.pdf (vector) to FIG_DIR (default ../results/figures).
"""
import os, sys, json, glob, re
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['pdf.fonttype'] = 42
plt.rcParams['ps.fonttype'] = 42
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import poisson_core as c

OUTN = os.environ.get('OUT_DIR', os.path.join(HERE, '..', 'results', 'tables'))
RESULTS_JSON = os.environ.get('RESULTS_JSON', os.path.join(HERE, '..', 'results', 'pipeline', 'results.json'))
RES = json.load(open(RESULTS_JSON))
N = json.load(open(os.path.join(OUTN, 'numbers.json')))
FIG = os.environ.get('FIG_DIR', os.path.join(HERE, '..', 'results', 'figures'))
os.makedirs(FIG, exist_ok=True)

INK, INK2, GRID = '#0b0b0b', '#52514e', '#d9d8d4'
COL = {'PDMS': '#1baf7a', 'PLA': '#2a78d6', 'PLA + flax': '#4a3aa7', 'Steel 1008': '#eb6834'}
MRK = {'PDMS': 'o', 'PLA': 's', 'PLA + flax': '^', 'Steel 1008': 'D'}
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8.5, 'axes.linewidth': 0.7,
                     'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK2,
                     'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False,
                     'figure.dpi': 300, 'savefig.dpi': 300, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.05,
                     'lines.linewidth': 1.4})
SIG, UD = RES['SIG_T'], RES['U_D']
S = RES['SUM']


def uc(T):
    return np.sqrt(SIG ** 2 + (UD * T) ** 2)


def title(ax, s):
    ax.set_title(s, fontsize=8.8, color=INK, loc='left')


def save(name, width_px=2400):
    pdf = os.path.join(FIG, name + '.pdf')
    plt.savefig(pdf)
    # PNG with the width used in the manuscript (2400 px) whatever the bounding box
    fig = plt.gcf()
    w_in = fig.get_tightbbox(fig.canvas.get_renderer()).width
    plt.savefig(os.path.join(FIG, name + '.png'), dpi=width_px / w_in)


# ------------------------------------------------------------------------------------------ Figure 4
fig, axs = plt.subplots(1, 2, figsize=(6.9, 2.7))
sgc = ['#1baf7a', '#4a3aa7', '#2a78d6', '#eb6834']
for i, fn in enumerate(sorted(glob.glob(f'{c.B}/0_Aço/P3Data*.txt'))):
    A_, T_ = [], []
    for line in open(fn, encoding='latin1'):
        p = line.rstrip('\n').split('\t')
        if len(p) >= 3 and re.match(r'^[+-]\d+$', p[1].strip() or 'x'):
            A_.append(int(p[1])); T_.append(int(p[2]))
    A_ = np.array(A_); T_ = np.array(T_); im = int(np.argmax(A_))
    axs[0].plot(A_[:im + 1], T_[:im + 1], '-', color=sgc[i], lw=1.3, label=os.path.basename(fn)[7:-4])
axs[0].set_xlabel(r'Axial strain $\varepsilon_a$ (µε)')
axs[0].set_ylabel(r'Transverse strain $\varepsilon_t$ (µε)')
axs[0].legend(fontsize=7, loc='lower left', ncol=2, handlelength=1.2)
title(axs[0], f"(a) Strain gauge: ν = {RES['SG']['mean']:.4f} ± {RES['SG']['U95']:.4f}")
d0 = c.read_track(f'{c.B}/FinalAnalisys/PAT/PAT1_1 R1.csv')
d, _ = c.clean(d0, polymer=False)
ea = (d['La'] - d['La'][0]) / d['La'][0] * 1e6
et = (d['Lt'] - d['Lt'][0]) / d['Lt'][0] * 1e6
n_ = len(ea)
keep = np.zeros(n_, bool); keep[3:n_ - 3] = True
six = np.zeros(n_, bool); six[:6] = True
B_ = axs[1]
TR = COL['Steel 1008']
B_.plot(ea[~keep], et[~keep], 'o', ms=4.5, mfc='white', mec=TR, mew=1.0, label='discarded frames')
B_.plot(ea[keep], et[keep], 'o', ms=4.5, color=TR, mec='white', mew=0.5, label='retained window')
B_.plot(ea[six], et[six], 'o', ms=8.0, mfc='none', mec=INK, mew=0.8, label='first six frames')
p6 = np.polyfit(ea[six], et[six], 1)
pk = np.polyfit(ea[keep], et[keep], 1)
xs = np.linspace(ea[six].min() - 150, ea[six].max() + 150, 20)
B_.plot(xs, np.polyval(p6, xs), '--', color=INK2, lw=1.0)
xk = np.linspace(ea[keep].min(), ea[keep].max(), 20)
B_.plot(xk, np.polyval(pk, xk), '-', color=INK, lw=1.1)
B_.plot(1350, -0.2667 * 1350, '*', ms=12, color='#1baf7a', mec='white', mew=0.6, zorder=6)
B_.annotate('expected at 0.9σ$_p$/E', (1350, -360), (430, 330), fontsize=7, color=INK2, ha='left', arrowprops=dict(arrowstyle='-', color=INK2, lw=0.6))
B_.text(0.03, 0.62, f"six frames: slope {p6[0]:+.2f}\nretained: slope {pk[0]:+.2f}", transform=B_.transAxes, va='top', ha='left', fontsize=7.2, color=INK)
B_.axhline(0, color=GRID, lw=0.6); B_.axvline(0, color=GRID, lw=0.6)
B_.set_xlabel('Apparent axial strain (µε)'); B_.set_ylabel('Apparent transverse strain (µε)')
B_.legend(fontsize=7, loc='lower right', handletextpad=0.3)
title(B_, '(b) Optical method, steel, test ST1-1')
plt.tight_layout(w_pad=2)
save('Figure_4'); plt.close()
print('Figure 4: first six frames slope %+.3f (nu %.3f), retained slope %+.3f, last frame at (%.0f, %.0f)' % (p6[0], -p6[0], pk[0], ea[-1], et[-1]))

# ------------------------------------------------------------------------------------------ Figure 7
fig, axs = plt.subplots(2, 2, figsize=(7.0, 5.5))
# (a) u_c(T)
A = axs[0, 0]
T = np.linspace(0, 150, 300)
A.fill_between(T, 0, SIG, color='#8a8986', alpha=0.18, lw=0, label=f'random component, {SIG:.2f} µm')
A.plot(T, UD * T, ':', color=INK2, lw=1.1, label=r'drift, $u(d)\,T$')
A.plot(T, uc(T), '-', color=INK, lw=1.6, label=r'combined $u_c(T)$')
for m in S:
    A.plot(S[m]['Tw_med'], uc(S[m]['Tw_med']), MRK[m], ms=6.5, color=COL[m], mec='white', mew=0.8, zorder=5)
    if m == 'PLA + flax':
        continue
    dx = {'PDMS': 3, 'PLA': -6, 'Steel 1008': 3}[m]
    dy = {'PDMS': -0.9, 'PLA': 1.1, 'Steel 1008': -1.0}[m]
    A.text(S[m]['Tw_med'] + dx, uc(S[m]['Tw_med']) + dy, {'PLA': 'PLA, flax', 'Steel 1008': 'steel'}.get(m, m), fontsize=7, color=INK, ha='left')
A.set_xlim(0, 150); A.set_ylim(0, 12); A.set_xlabel(r'Duration of the retained window $T$ (s)')
A.set_ylabel(r'Standard uncertainty of $\Delta L_t$ (µm)'); A.legend(fontsize=7, loc='upper left')
title(A, '(a) Transverse displacement')
# (b) q(eps_a)
Bq = axs[0, 1]
eps = np.logspace(-4, -0.7, 400)
for m in ['PDMS', 'PLA', 'PLA + flax']:
    rate = S[m]['eps_rate_med']; nu = RES['MAT'][m]['nu_ref']
    q = nu * eps * 24000 / np.sqrt(SIG ** 2 + (UD * eps / rate) ** 2)
    Bq.plot(eps * 100, q, '-', color=COL[m], lw=1.3)
    Bq.plot(S[m]['ea_w_med'] * 100, S[m]['q_pred'], MRK[m], ms=6.5, color=COL[m], mec='white', mew=0.8, zorder=5)
st = S['Steel 1008']; nu_s = RES['MAT']['Steel 1008']['nu_ref']
qs = nu_s * eps * 24000 / SIG
Bq.plot(eps * 100, qs, '--', color=COL['Steel 1008'], lw=1.1)
Bq.plot(st['ea_protocol'] * 100, st['q_pred'], MRK['Steel 1008'], ms=6.5, color=COL['Steel 1008'], mec='white', mew=0.8, zorder=5)
Bq.axhline(10, color=INK, ls='--', lw=0.9); Bq.text(0.0125, 11.5, 'q = 10', fontsize=7, color=INK)
labels = {'PDMS': ('PDMS', 5.0, 520), 'PLA': ('PLA', 3.0, 14.0), 'PLA + flax': ('flax', 3.0, 34.0), 'Steel 1008': ('steel', 0.19, 0.95)}
for m, (lab, x, y) in labels.items():
    Bq.text(x, y, lab, fontsize=7, color=INK)
Bq.text(0.03, 0.2, 'steel, drift-free bound', fontsize=6.5, color=INK2)
Bq.set_xscale('log'); Bq.set_yscale('log'); Bq.set_xlim(0.01, 20); Bq.set_ylim(0.1, 2000)
Bq.set_xlabel(r'Axial strain over the window $\varepsilon_a$ (%)'); Bq.set_ylabel(r'Quantification ratio $q$')
title(Bq, '(b) Attainable q at each campaign strain rate')
# (c) window growth, test PLA1-1
Cc = axs[1, 0]
gA, gB = N['growth_PLA11_after'], N['growth_PLA11_from0']
Cc.axhspan(0.28, 0.31, color='#8a8986', alpha=0.18, lw=0)
Cc.axvline(10, color=INK, ls='--', lw=0.8)
Cc.plot([x['q_pred'] for x in gB if x['n'] >= 6], [x['nu'] for x in gB if x['n'] >= 6], ':o', color=COL['PLA'], lw=0.9, ms=4.2, mfc='white', mec=COL['PLA'], mew=0.9,
        label='window from frame 0 (n ≥ 6)')
Cc.plot([x['q_pred'] for x in gA], [x['nu'] for x in gA], '-o', color=COL['PLA'], lw=1.3, ms=4.5, mec='white', mew=0.5, label='window from the first retained frame')
for x in gA:
    if x['n'] == 3:
        Cc.text(x['q_pred'] - 0.3, x['nu'] - 0.045, 'n = 3', fontsize=7, color=INK, ha='right')
    elif x['n'] in (6, 13):
        Cc.text(x['q_pred'], x['nu'] + 0.05, f"n = {x['n']}", fontsize=7, color=INK, ha='center')
Cc.set_xlim(0, 17); Cc.set_ylim(0.2, 0.8)
Cc.text(10.2, 0.215, 'q = 10', fontsize=7, color=INK)
Cc.set_xlabel(r'Predicted quantification ratio of the window $q_{pred}$'); Cc.set_ylabel(r'Slope estimate $\hat{\nu}$')
Cc.legend(fontsize=7, loc='upper left', handlelength=1.6)
title(Cc, '(c) Window growth, test PLA1-1')
# (d) operating characteristic
Dd = axs[1, 1]
curves = N['operating_curves']
qq = np.logspace(0, 2, 100)
Dd.plot(qq, 100 / qq, '-', color=GRID, lw=2.4, zorder=1, label=r'$1/q$')
style = {'A': ('#4a3aa7', '-', '6 frames, 10 s'), 'B': ('#2a78d6', '--', '13 frames, 63 s'), 'C': ('#8a8986', ':', '25 frames, 12 s')}
for cfg, (colr, ls, lab) in style.items():
    arr = np.array(curves[f'{cfg}|0.35'])
    Dd.plot(arr[:, 0], arr[:, 1] * 100, ls, color=colr, lw=1.4, label=lab)
Dd.axhline(10, color=INK, ls='--', lw=0.7); Dd.axvline(10, color=INK, ls='--', lw=0.7)
Dd.text(1.1, 11.0, '10 %', fontsize=7, color=INK); Dd.text(10.5, 1.15, 'q = 10', fontsize=7, color=INK)
Dd.set_xscale('log'); Dd.set_yscale('log'); Dd.set_xlim(1, 100); Dd.set_ylim(1, 120)
Dd.set_xlabel(r'Quantification ratio $q$'); Dd.set_ylabel(r'Relative RMSE of $\hat{\nu}$ (%)')
h_, l_ = Dd.get_legend_handles_labels(); Dd.legend(h_[1:] + h_[:1], l_[1:] + l_[:1], fontsize=7, loc='lower left', handlelength=1.8)
title(Dd, '(d) Operating characteristic, Monte Carlo')
plt.tight_layout(w_pad=2.2, h_pad=1.8)
save('Figure_7'); plt.close()

# ------------------------------------------------------------------------------------------ Figure 10 (new)
fig, axs = plt.subplots(1, 2, figsize=(6.9, 2.8), gridspec_kw=dict(width_ratios=[1.15, 1]))
A = axs[0]
Rg = np.logspace(-2, 2, 400)
nu = 0.2667
A.axhline(nu, color=GRID, lw=0.8); A.axhline(-1, color=GRID, lw=0.8)
A.plot(Rg, (nu - Rg ** 2) / (1 + Rg ** 2), '-', color=INK, lw=1.5, label='Eq. (6a)')
A.plot(Rg, (nu - Rg) / (1 + Rg), '--', color=INK2, lw=1.2, label=r'Eq. (6b), $\kappa = \rho$')
A.plot(Rg, (nu - 0.5 * Rg ** 2) / (1 + Rg ** 2), ':', color=INK2, lw=1.0)
A.plot(Rg, (nu - 2.0 * Rg ** 2) / (1 + Rg ** 2), ':', color=INK2, lw=1.0, label='Eq. (6c), g = 0.5 and 2')
dec = N['steel_decomposition']
A.plot([r['R'] for r in dec], [r['nu_ols'] for r in dec], 'D', ms=5.0, color=COL['Steel 1008'], mec='white', mew=0.6, zorder=5, label='steel, first six frames')
A.set_xscale('log'); A.set_xlim(0.01, 100); A.set_ylim(-2.15, 0.45)
A.set_xlabel(r'Size of the common-mode error $\rho = \mathrm{SD}(\delta)/\mathrm{SD}(\varepsilon_a)$'); A.set_ylabel(r'Slope estimate $\hat{\nu}$')
A.text(0.012, nu + 0.05, 'true value 0.2667', fontsize=6.8, color=INK2)
A.text(0.012, -1.0 + 0.05, r'$-1$', fontsize=7, color=INK2)
A.legend(fontsize=6.6, loc='lower left', handlelength=1.8, bbox_to_anchor=(0.0, 0.0))
title(A, r'(a) Eqs. (6a)–(6c), $\nu = 0.2667$')
Bp = axs[1]
fm = N['steel_first_m']
ms_ = [r['m'] for r in fm]
mk = {'PAT1_1': 'o', 'PAT1_2': 's', 'PAT1_3': '^'}
nm = {'PAT1_1': 'ST1-1', 'PAT1_2': 'ST1-2', 'PAT1_3': 'ST1-3'}
Bp.axhline(-1, color=GRID, lw=0.8); Bp.axhline(0.2667, color=GRID, lw=0.8)
anc = N['steel_anchor_windows']['retained window [3, N-3)']
for t in ('PAT1_1', 'PAT1_2', 'PAT1_3'):
    Bp.plot(ms_, [r[t] for r in fm], '-' + mk[t], color=COL['Steel 1008'], lw=1.1, ms=4.3, mec='white', mew=0.5, label=nm[t])
    Bp.plot([14.6], [anc[t]['mean']], mk[t], ms=5, mfc='white', mec=COL['Steel 1008'], mew=1.0)
Bp.text(14.6, -0.62, 'retained\nwindow', fontsize=6.8, color=INK2, ha='center', va='top')
Bp.set_xlim(3, 16); Bp.set_ylim(-1.3, 0.45)
Bp.set_xticks([4, 6, 8, 10, 12]); Bp.set_xlabel(r'First $m$ frames, window $[0, m)$')
Bp.set_ylabel(r'Slope estimate $\hat{\nu}$')
Bp.text(3.2, 0.2667 + 0.04, '0.2667', fontsize=6.8, color=INK2)
Bp.legend(fontsize=7, loc='center left', handlelength=1.6, bbox_to_anchor=(0.02, 0.5))
title(Bp, '(b) Steel, windows from frame 0')
plt.tight_layout(w_pad=2.0)
save('Figure_10'); plt.close()
print('figures written to', FIG)
