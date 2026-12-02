"""fig_geometry.py: Figure 2 of the paper (geometry of the four-point measurement)."""
"""Figure 2: specimen geometry and marker layout (vector)."""
import os
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['pdf.fonttype'] = 42; plt.rcParams['ps.fonttype'] = 42
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
HERE = os.path.dirname(os.path.abspath(__file__))
INK, INK2, MK = '#0b0b0b', '#52514e', '#eb6834'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8.5})
L, W, a = 170.0, 25.0, 24.0
fig, ax = plt.subplots(figsize=(6.3, 1.75))
ax.add_patch(FancyBboxPatch((0, 0), L, W, boxstyle='round,pad=0,rounding_size=4', fc='#f4f3f0', ec=INK, lw=1.3))
cx, cy = L / 2, W / 2
ax.plot([cx - a / 2, cx + a / 2], [cy, cy], color=MK, lw=2.2, solid_capstyle='butt', zorder=3)
ax.plot([cx, cx], [cy - a / 2, cy + a / 2], color=MK, lw=2.2, solid_capstyle='butt', zorder=3)
for (x, y) in [(cx - a / 2, cy), (cx + a / 2, cy), (cx, cy - a / 2), (cx, cy + a / 2)]:
    ax.plot(x, y, 'o', ms=6.5, mfc=MK, mec='white', mew=1.0, zorder=4)
def dim(x0, y0, x1, y1, text, tx, ty, rot=0):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle='<->', mutation_scale=8, lw=0.8, color=INK2))
    ax.text(tx, ty, text, ha='center', va='center', rotation=rot, fontsize=8.5, color=INK)
dim(0, -6, L, -6, '170', L / 2, -9.5)
dim(L + 6, 0, L + 6, W, '25', L + 10.5, W / 2, rot=90)
ax.plot([cx - a / 2] * 2, [cy + 1, W + 5.5], ':', color=INK2, lw=0.7); ax.plot([cx + a / 2] * 2, [cy + 1, W + 5.5], ':', color=INK2, lw=0.7)
dim(cx - a / 2, W + 4.5, cx + a / 2, W + 4.5, r'$L_{a0}$ = 24.0 (axial base)', cx, W + 8.5)
ax.annotate(r'$L_{t0}$ = 24.0 (transverse base)', xy=(cx + 0.9, cy + 7.5), xytext=(cx + 14, cy + 6.5), fontsize=8.5, color=INK,
            ha='left', va='center', arrowprops=dict(arrowstyle='-', lw=0.7, color=INK2, shrinkA=1, shrinkB=0))
ax.text(4, 4, 'load axis →', fontsize=8, color=INK2, ha='left', va='center')
ax.text(0, -15.5, 'Dimensions in mm. Thickness 4.0 mm (PDMS, PLA, PLA + flax) and 1.5 mm (steel).', fontsize=7.8, color=INK2, ha='left')
ax.set_xlim(-3, L + 15); ax.set_ylim(-18, W + 12); ax.set_aspect('equal'); ax.axis('off')
FIGDIR = os.environ.get('FIG_DIR', os.path.join(HERE, '..', 'results', 'figures')); os.makedirs(FIGDIR, exist_ok=True)
plt.savefig(os.path.join(FIGDIR, 'Figure_2.pdf'), bbox_inches='tight', pad_inches=0.03)
plt.savefig(os.path.join(FIGDIR, 'Figure_2.png'), dpi=600, bbox_inches='tight', pad_inches=0.03)
print('ok')
