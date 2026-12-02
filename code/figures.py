"""
figures.py: Figures 5, 6, 8, 9 and 11 of the paper (Figure_5, Figure_6, Figure_8, Figure_9, Figure_11) from results.json and the tracking files.
"""
import json, glob, os, re, sys
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['pdf.fonttype'] = 42; plt.rcParams['ps.fonttype'] = 42
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import poisson_analysis as PA

R = json.load(open(os.environ.get('RESULTS_JSON', os.path.join(HERE, '..', 'results', 'pipeline', 'results.json'))))
OUT = os.environ.get('FIG_DIR', os.path.join(HERE, '..', 'results', 'figures')) + os.sep; os.makedirs(OUT, exist_ok=True)

SUPERSEDED = ('f_extenso', 'f_budget')      # replaced by Figures 4 and 7 of figures_4_7_10.py; not written
def save(name):
    if name in SUPERSEDED:
        return
    plt.savefig(OUT + name + '.png', dpi=600)      # raster preview
    plt.savefig(OUT + name + '.pdf')               # vector file for submission
INK, INK2, GRID = '#0b0b0b', '#52514e', '#d9d8d4'
COL = {'PDMS': '#1baf7a', 'PLA': '#2a78d6', 'PLA + flax': '#4a3aa7', 'Steel 1008': '#eb6834'}
MRK = {'PDMS': 'o', 'PLA': 's', 'PLA + flax': '^', 'Steel 1008': 'D'}
AX, TR = '#2a78d6', '#eb6834'      # axial / transverse channel colours
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8.5, 'axes.linewidth': 0.7,
                     'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK2,
                     'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False,
                     'figure.dpi': 300, 'savefig.dpi': 300, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.05,
                     'lines.linewidth': 1.4})
SIG, SIGA, UD = R['SIG_T'], R['SIG_A'], R['U_D']
S = R['SUM']
def uc(T): return np.sqrt(SIG ** 2 + (UD * T) ** 2)
def title(ax, s): ax.set_title(s, fontsize=8.8, color=INK, loc='left')

# ---------------------------------------------------------------- Fig 5: one stationary session (S4)
d = PA.read_track(PA.SESS[3][1])
fig, axs = plt.subplots(1, 2, figsize=(6.9, 2.3), sharey=True)
for a, ch, lab, c in [(axs[0], 'La', 'Axial channel', AX), (axs[1], 'Lt', 'Transverse channel', TR)]:
    y = d[ch] - d[ch].mean(); sd, sl, r = PA.resid_sd(d['t'], d[ch])
    a.axhspan(-2 * sd, 2 * sd, color=c, alpha=0.12, lw=0)
    a.plot(d['t'], y, '-o', color=c, ms=2.5, lw=1.0)
    p = np.polyfit(d['t'], y, 1); a.plot(d['t'], np.polyval(p, d['t']), '--', color=INK2, lw=0.9)
    title(a, f"{lab}: s = {sd:.2f} µm, trend {sl:+.3f} µm s$^{{-1}}$")
    a.set_xlabel('Elapsed time (s)'); a.grid(axis='y', color=GRID, lw=0.5)
axs[0].set_ylabel('Deviation from mean (µm)')
plt.tight_layout(); save('Figure_5'); plt.close()

# ---------------------------------------------------------------- Fig 6: four sessions, drift not reproducible
fig, axs = plt.subplots(1, 2, figsize=(6.9, 2.5), gridspec_kw=dict(width_ratios=[1.6, 1]))
grey = ['#8a8986', '#52514e', '#2a78d6', '#eb6834']
for i, (s, f) in enumerate(PA.SESS):
    dd = PA.read_track(f)
    axs[0].plot(dd['t'], dd['Lt'] - dd['Lt'].mean(), '-', lw=1.1, color=['#1baf7a', '#4a3aa7', '#2a78d6', '#eb6834'][i], label=s)
axs[0].axhline(0, color=GRID, lw=0.6); axs[0].legend(ncol=4, fontsize=7, loc='upper left', handlelength=1.2)
axs[0].set_xlabel('Elapsed time (s)'); axs[0].set_ylabel('Transverse deviation (µm)')
title(axs[0], '(a) Four stationary recordings')
sl = np.array(R['DRIFT_T'])
axs[1].bar(range(4), sl, width=0.55, color=['#1baf7a', '#4a3aa7', '#2a78d6', '#eb6834'])
axs[1].axhline(0, color=INK2, lw=0.7)
axs[1].axhspan(sl.mean() - sl.std(ddof=1), sl.mean() + sl.std(ddof=1), color='#8a8986', alpha=0.15, lw=0)
axs[1].axhline(sl.mean(), ls='--', color=INK2, lw=0.9)
axs[1].set_xticks(range(4)); axs[1].set_xticklabels(['S1', 'S2', 'S3', 'S4'])
axs[1].set_ylabel('Transverse drift rate (µm s$^{-1}$)')
axs[1].text(0.03, 0.03, f"mean {sl.mean():+.3f}, SD {sl.std(ddof=1):.3f}", transform=axs[1].transAxes, ha='left', va='bottom', fontsize=7.2, color=INK2)
title(axs[1], '(b) Fitted drift rate')
plt.tight_layout(w_pad=2); save('Figure_6'); plt.close()

# ---------------------------------------------------------------- (replaced by Figure 4 of figures_4_7_10.py) strain gauge and optical steel
fig, axs = plt.subplots(1, 2, figsize=(6.9, 2.7))
sgc = ['#1baf7a', '#4a3aa7', '#2a78d6', '#eb6834']
for i, f in enumerate(sorted(glob.glob(f'{PA.B}/0_Aço/P3Data*.txt'))):
    A = []; T = []
    for line in open(f, encoding='latin1'):
        p = line.rstrip('\n').split('\t')
        if len(p) >= 3 and re.match(r'^[+-]\d+$', p[1].strip() or 'x'):
            A.append(int(p[1])); T.append(int(p[2]))
    A = np.array(A); T = np.array(T); im = int(np.argmax(A))
    axs[0].plot(A[:im + 1], T[:im + 1], '-', color=sgc[i], lw=1.3, label=os.path.basename(f)[7:-4])
axs[0].set_xlabel(r'Axial strain $\varepsilon_a$ (µε)'); axs[0].set_ylabel(r'Transverse strain $\varepsilon_t$ (µε)')
axs[0].legend(fontsize=7, loc='lower left', ncol=2, handlelength=1.2)
title(axs[0], f"(a) Strain gauge: ν = {R['SG']['mean']:.4f} ± {R['SG']['U95']:.4f}")
# optical steel PAT1_1 R1
d0 = PA.read_track(f'{PA.B}/FinalAnalisys/PAT/PAT1_1 R1.csv'); d, _ = PA.clean(d0, polymer=False)
ea = (d['La'] - d['La'][0]) / d['La'][0] * 1e6; et = (d['Lt'] - d['Lt'][0]) / d['Lt'][0] * 1e6
N = len(ea); keep = np.zeros(N, bool); keep[3:N - 3] = True
B = axs[1]
B.plot(ea[~keep], et[~keep], 'o', ms=4.5, mfc='white', mec=TR, mew=1.0, label='discarded frames')
B.plot(ea[keep], et[keep], 'o', ms=4.5, color=TR, mec='white', mew=0.5, label='retained window')
pa = np.polyfit(ea, et, 1); pk = np.polyfit(ea[keep], et[keep], 1)
xs = np.linspace(ea.min(), ea.max(), 20); B.plot(xs, np.polyval(pa, xs), '--', color=INK2, lw=1.0)
xk = np.linspace(ea[keep].min(), ea[keep].max(), 20); B.plot(xk, np.polyval(pk, xk), '-', color=INK, lw=1.1)
B.plot(1350, -0.2667 * 1350, '*', ms=12, color='#1baf7a', mec='white', mew=0.6, zorder=6)
B.annotate('expected at 0.9σ$_p$/E', (1350, -360), (250, -900), fontsize=7, color=INK2, arrowprops=dict(arrowstyle='-', color=INK2, lw=0.6))
B.text(0.98, 0.98, f"all frames: slope {pa[0]:+.2f}\nretained: slope {pk[0]:+.2f}", transform=B.transAxes, va='top', ha='right', fontsize=7.2, color=INK)
B.axhline(0, color=GRID, lw=0.6); B.axvline(0, color=GRID, lw=0.6)
B.set_xlabel(r'Apparent axial strain (µε)'); B.set_ylabel(r'Apparent transverse strain (µε)')
B.legend(fontsize=7, loc='lower right', handletextpad=0.3)
title(B, '(b) Optical method, steel, test ST1-1')
plt.tight_layout(w_pad=2); save('f_extenso'); plt.close()

# ---------------------------------------------------------------- (replaced by Figure 7 of figures_4_7_10.py) budget and quantification ratio
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.8))
A = axs[0]; T = np.linspace(0, 150, 300)
A.fill_between(T, 0, SIG, color='#8a8986', alpha=0.18, lw=0, label=f'random component, {SIG:.2f} µm')
A.plot(T, UD * T, ':', color=INK2, lw=1.1, label=r'drift, $u(d)\,T$')
A.plot(T, uc(T), '-', color=INK, lw=1.6, label=r'combined $u_c(T)$')
for m in S:
    A.plot(S[m]['Tw_med'], uc(S[m]['Tw_med']), MRK[m], ms=6.5, color=COL[m], mec='white', mew=0.8, zorder=5)
    dx = {'PDMS': 3, 'PLA': 3, 'PLA + flax': -3, 'Steel 1008': 3}[m]; dy = {'PDMS': -0.9, 'PLA': 0.5, 'PLA + flax': -1.1, 'Steel 1008': -1.0}[m]
    A.text(S[m]['Tw_med'] + dx, uc(S[m]['Tw_med']) + dy, {'PLA + flax': 'flax', 'Steel 1008': 'steel'}.get(m, m), fontsize=7, color=INK,
           ha='left' if dx > 0 else 'right')
A.set_xlim(0, 150); A.set_ylim(0, 12); A.set_xlabel(r'Duration of the retained window $T$ (s)')
A.set_ylabel(r'Standard uncertainty of $\Delta L_t$ (µm)'); A.legend(fontsize=7, loc='upper left')
title(A, '(a) Transverse displacement')
Bq = axs[1]; eps = np.logspace(-4, -0.7, 400)
for m in ['PDMS', 'PLA', 'PLA + flax']:
    rate = S[m]['eps_rate_med']; nu = R['MAT'][m]['nu_ref']
    q = nu * eps * 24000 / np.sqrt(SIG ** 2 + (UD * eps / rate) ** 2)
    Bq.plot(eps * 100, q, '-', color=COL[m], lw=1.3)
    Bq.plot(S[m]['ea_w_med'] * 100, S[m]['q_pred'], MRK[m], ms=6.5, color=COL[m], mec='white', mew=0.8, zorder=5)
st = S['Steel 1008']; nu_s = R['MAT']['Steel 1008']['nu_ref']
qs = nu_s * eps * 24000 / SIG
Bq.plot(eps * 100, qs, '--', color=COL['Steel 1008'], lw=1.1)
Bq.plot(st['ea_protocol'] * 100, st['q_pred'], MRK['Steel 1008'], ms=6.5, color=COL['Steel 1008'], mec='white', mew=0.8, zorder=5)
Bq.axhline(10, color=INK, ls='--', lw=0.9); Bq.text(0.0125, 11.5, 'q = 10', fontsize=7, color=INK)
labels = {'PDMS': ('PDMS', 5.0, 520), 'PLA': ('PLA', 3.0, 14.0), 'PLA + flax': ('flax', 3.0, 34.0), 'Steel 1008': ('steel', 0.19, 0.95)}
for m, (lab, x, y) in labels.items():
    Bq.text(x, y, lab, fontsize=7, color=INK)
Bq.text(0.03, 0.2, 'steel, drift-free bound', fontsize=6.5, color=INK2, rotation=0)
Bq.set_xscale('log'); Bq.set_yscale('log'); Bq.set_xlim(0.01, 20); Bq.set_ylim(0.1, 2000)
Bq.set_xlabel(r'Axial strain over the window $\varepsilon_a$ (%)'); Bq.set_ylabel(r'Quantification ratio $q$')
title(Bq, '(b) Attainable q at each campaign strain rate')
plt.tight_layout(w_pad=2.2); save('f_budget'); plt.close()

# ---------------------------------------------------------------- Fig 8: steel raw traces
fig, axs = plt.subplots(1, 3, figsize=(7.1, 2.35), sharey=True)
tests = ['PAT1_1', 'PAT1_2', 'PAT1_3']; names = ['ST1-1', 'ST1-2', 'ST1-3']
for k, (t, nm) in enumerate(zip(tests, names)):
    d0 = PA.read_track(f'{PA.B}/FinalAnalisys/PAT/{t} R1.csv'); d, _ = PA.clean(d0, polymer=False)
    x = np.arange(len(d['La'])); N = len(x)
    a = axs[k]
    a.axvspan(-0.5, 2.5, color='#8a8986', alpha=0.15, lw=0); a.axvspan(N - 3.5, N - 0.5, color='#8a8986', alpha=0.15, lw=0)
    a.axhspan(-2 * SIG, 2 * SIG, color=TR, alpha=0.10, lw=0)
    a.plot(x, d['La'] - d['La'][0], '-', color=AX, lw=1.1, label='axial')
    a.plot(x, d['Lt'] - d['Lt'][0], '-', color=TR, lw=1.1, label='transverse')
    a.axhline(st['dLa_pred_um'], ls='--', color=AX, lw=0.8); a.axhline(-st['dLt_pred_um'], ls='--', color=TR, lw=0.8)
    title(a, nm); a.set_xlabel('Frame')
axs[0].set_ylabel('Change in length (µm)'); axs[0].set_ylim(-80, 50)
axs[2].legend(fontsize=7, loc='lower right', handlelength=1.2)
plt.tight_layout(w_pad=0.6); save('Figure_8'); plt.close()

# ---------------------------------------------------------------- Fig 9: strain-strain regressions
cases = [('PDMS', 'PDMS', 'PDMS_T3_1 R1', '(a) PDMS'), ('PLA', 'PVT', 'PVT1 R1', '(b) PLA, test PLA1-1'),
         ('PLA + flax', 'PLT', 'PLT2_2 R2', '(c) PLA + flax, test FLX2-2'), ('Steel 1008', 'PAT', 'PAT1_1 R1', '(d) Steel, test ST1-1')]
fig, axs = plt.subplots(1, 4, figsize=(7.1, 2.3))
for ax, (m, fold, fn, ttl) in zip(axs, cases):
    d0 = PA.read_track(f'{PA.B}/FinalAnalisys/{fold}/{fn}.csv'); d, _ = PA.clean(d0, polymer=(m != 'Steel 1008'))
    test = fn.split(' ')[0]; i0, i1 = PA.window(d, test)
    ea = (d['La'] - d['La'][0]) / d['La'][0] * 100; et = (d['Lt'] - d['Lt'][0]) / d['Lt'][0] * 100
    keep = np.zeros(len(ea), bool); keep[i0:i1] = True
    ax.plot(ea[~keep], et[~keep], MRK[m], ms=3.6, mfc='white', mec=COL[m], mew=0.8)
    ax.plot(ea[keep], et[keep], MRK[m], ms=3.6, color=COL[m], mec='white', mew=0.3)
    r = PA.regress(d, i0, i1); p = np.polyfit(ea[keep], et[keep], 1)
    xs = np.linspace(ea[keep].min(), ea[keep].max(), 20); ax.plot(xs, np.polyval(p, xs), '-', color=INK, lw=1.0)
    pos = (0.97, 0.03, 'right', 'bottom') if m == 'Steel 1008' else (0.97, 0.97, 'right', 'top')
    title(ax, ttl); ax.text(pos[0], pos[1], f"ν = {r['nu']:.3f}\nR² = {r['R2']:.3f}", transform=ax.transAxes, ha=pos[2], va=pos[3], fontsize=7, color=INK)
    ax.set_xlabel(r'$\varepsilon_a$ (%)'); ax.tick_params(labelsize=7)
axs[0].set_ylabel(r'$\varepsilon_t$ (%)')
plt.tight_layout(w_pad=0.8); save('Figure_9'); plt.close()

# ---------------------------------------------------------------- Fig 11: measured vs predicted q, and R2
fig, axs = plt.subplots(1, 2, figsize=(6.9, 2.8))
A = axs[0]; lim = (0.08, 1000)
A.plot(lim, lim, '-', color=GRID, lw=1.0); A.axvline(10, color=INK, ls='--', lw=0.8); A.axhline(10, color=INK, ls='--', lw=0.8)
for m in S:
    A.plot(S[m]['q_pred'], S[m]['q_meas'], MRK[m], ms=7, color=COL[m], mec='white', mew=0.8, zorder=5)
off = {'PDMS': (0.55, 1.6), 'PLA': (1.25, 1.35), 'PLA + flax': (1.25, 0.62), 'Steel 1008': (1.25, 1.0)}
for m in S:
    A.text(S[m]['q_pred'] * off[m][0], S[m]['q_meas'] * off[m][1], {'PLA + flax': 'flax', 'Steel 1008': 'steel'}.get(m, m), fontsize=7, color=INK)
A.set_xscale('log'); A.set_yscale('log'); A.set_xlim(lim); A.set_ylim(lim)
A.set_xlabel(r'$q_{pred}$ (independent axial strain)'); A.set_ylabel(r'$q_{meas}$ (measured $\Delta L_t$)')
title(A, '(a) Measured against predicted q')
Bx = axs[1]
for m in S:
    Bx.plot(S[m]['q_pred'], S[m]['R2'], MRK[m], ms=7, color=COL[m], mec='white', mew=0.8, zorder=5)
    Bx.text(S[m]['q_pred'] * 1.25, S[m]['R2'] - {'PDMS': 0.05, 'PLA': -0.02, 'PLA + flax': 0.06, 'Steel 1008': 0.0}[m],
            {'PLA + flax': 'flax', 'Steel 1008': 'steel'}.get(m, m), fontsize=7, color=INK)
Bx.axvline(10, color=INK, ls='--', lw=0.8)
Bx.set_xscale('log'); Bx.set_xlim(0.5, 1000); Bx.set_ylim(0, 1.05)
Bx.set_xlabel(r'$q_{pred}$'); Bx.set_ylabel(r'Mean $R^2$ over readings')
title(Bx, '(b) Linearity of the fit')
plt.tight_layout(w_pad=2.2); save('Figure_11'); plt.close()
print('figures ok')
