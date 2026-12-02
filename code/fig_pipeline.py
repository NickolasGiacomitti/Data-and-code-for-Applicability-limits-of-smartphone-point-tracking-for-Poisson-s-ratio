"""fig_pipeline.py: Figure 1 of the paper (processing chain)."""
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['pdf.fonttype'] = 42; plt.rcParams['ps.fonttype'] = 42
from matplotlib.patches import FancyBboxPatch
INK, INK2 = '#0b0b0b', '#52514e'
MAN, AUTO, ACQ = '#fde3cf', '#dbe8f8', '#d9f2e6'
fig, ax = plt.subplots(figsize=(7.2, 3.0)); ax.set_xlim(0, 118); ax.set_ylim(4, 49); ax.axis('off')
def box(x, y, w, h, txt, fc):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.3,rounding_size=1.2', fc=fc, ec=INK2, lw=0.8))
    ax.text(x + w / 2, y + h / 2, txt, ha='center', va='center', fontsize=7.2, color=INK)
def arrow(x0, y0, x1, y1):
    ax.annotate('', xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle='-|>', color=INK2, lw=0.9, shrinkA=0, shrinkB=0))
box(2, 38, 27, 8, 'Image acquisition\n(Table 3)', ACQ)
box(34, 38, 27, 8, 'Select 4 marker and\n2 ruler points (frame 1)', MAN)
box(66, 38, 27, 8, 'Sub-pixel refinement\nof the selected points', AUTO)
box(66, 24, 27, 8, 'Pyramidal Lucas–Kanade\ntracking, frame to frame', AUTO)
box(34, 24, 27, 8, 'Arm lengths $L_a$, $L_t$,\nscaled by the ruler', AUTO)
box(2, 24, 27, 8, 'CSV file:\n$L_a$, $L_t$ (mm) per frame', AUTO)
box(2, 8, 27, 9, 'Discard 3 frames per end;\ntruncate at tracking loss', AUTO)
box(34, 8, 27, 9, 'Strains, eq. (3);\nfitted slope, eq. (4)', AUTO)
box(66, 8, 27, 9, '$\\nu$, $R^2$, $q$, $u_c(\\nu)$\n(Sections 4–6)', AUTO)
arrow(29.5, 42, 33.5, 42); arrow(61.5, 42, 65.5, 42); arrow(79.5, 37.5, 79.5, 32.5); arrow(65.5, 28, 61.5, 28); arrow(33.5, 28, 29.5, 28)
arrow(15.5, 23.5, 15.5, 17.5); arrow(29.5, 12.5, 33.5, 12.5); arrow(61.5, 12.5, 65.5, 12.5)
for i, (fc, lab) in enumerate([(ACQ, 'acquisition'), (MAN, 'operator input'), (AUTO, 'automated')]):
    ax.add_patch(FancyBboxPatch((98, 40 - 6 * i), 3, 3, boxstyle='round,pad=0.1,rounding_size=0.5', fc=fc, ec=INK2, lw=0.7))
    ax.text(102.5, 41.5 - 6 * i, lab, fontsize=7.2, va='center', color=INK)
import os; HERE = os.path.dirname(os.path.abspath(__file__)); FIGDIR = os.environ.get('FIG_DIR', os.path.join(HERE, '..', 'results', 'figures')); os.makedirs(FIGDIR, exist_ok=True)
plt.savefig(os.path.join(FIGDIR, 'Figure_1.png'), dpi=600, bbox_inches='tight', pad_inches=0.05)
plt.savefig(os.path.join(FIGDIR, 'Figure_1.pdf'), bbox_inches='tight', pad_inches=0.05); plt.close()
print('ok')
