# -*- coding: utf-8 -*-
r"""
p25c_figura.py
===================================================================
P2.5c -- Figura y CSV FINALES de sensibilidad a imperfecciones,
incorporando el refinamiento de p25b (punto limite Lf/500).
- La curva Lf/500 de p25_trayectorias.csv se TRUNCA en el salto de
  rama (el tramo saltado no es fisicamente alcanzable cuasi-estatica-
  mente) y se anexa el punto limite refinado de p25b (4.8658).
- Knockdowns finales: perfecta 0.9648 (bifurcacion), Lf/2000 0.9902,
  Lf/1000 0.9975 (cruces), Lf/500 0.9041 (PUNTO LIMITE, p25b).
Regenera: figuras/16_imperfection_sensitivity.png
Reescribe: resultados/p25_imperfecciones.csv (con columna naturaleza)
===================================================================
"""
import csv
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, '..', 'resultados')
FIGDIR = os.path.join(HERE, '..', 'figuras')

LAM_LINEAL = 5.382
# (caso, e0_mm, lam_lim, knockdown, naturaleza)
RESUMEN = [
    ('perfect geometry', 0.0, 5.193, 0.9648, 'bifurcation (A3)'),
    ('$e_0=L_f/2000$', 10.6, 5.329, 0.9902, 'eigmin crossing'),
    ('$e_0=L_f/1000$', 21.2, 5.369, 0.9975, 'eigmin crossing'),
    ('$e_0=L_f/500$', 42.4, 4.866, 0.9041, 'limit point (refined, P2.5b)'),
]
CASOS_CSV = {'perfecta (ref. A3)': 0, 'Lf/2000': 1, 'Lf/1000': 2, 'Lf/500': 3}
COLORES = ['#1a5276', '#1e8449', '#b9770e', '#c0392b']

# ---------------- curvas ----------------
curvas = {k: [] for k in CASOS_CSV}
with open(os.path.join(RES, 'p25_trayectorias.csv'), encoding='utf-8') as f:
    for r in csv.DictReader(f):
        curvas[r['caso']].append((float(r['lam']), float(r['defl_mm'])))

# truncar Lf/500 en el salto de rama
tr = curvas['Lf/500']
recorte = []
for (l0, d0), (l1, d1) in zip(tr[:-1], tr[1:]):
    recorte.append((l0, d0))
    if d1 > 3 * d0 + 1.0:
        break
else:
    recorte = tr
curvas['Lf/500'] = recorte + [(4.866, 1437.0)]      # punto limite refinado (p25b)

fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.8))
ax = axs[0]
for nombre, idx in CASOS_CSV.items():
    et, e0, lam_lim, k, nat = RESUMEN[idx]
    # truncar cada curva en su punto critico (mas alla: rama inestable /
    # rama saltada, no alcanzables cuasi-estaticamente)
    pts = [p for p in curvas[nombre] if p[0] <= lam_lim + 1e-9]
    ax.plot([p[1] for p in pts], [p[0] for p in pts], 'o-', ms=2.5, lw=1.6,
            color=COLORES[idx], label=et)
    if len(pts) >= 2 and abs(pts[-1][0] - lam_lim) > 1e-3:
        # tramo final DISCONTINUO: deflexion extrapolada con la pendiente
        # local (cota inferior; el paso grueso no capturo ese trecho)
        (l0_, d0_), (l1_, d1_) = pts[-2], pts[-1]
        d_ext = d1_ + (d1_ - d0_) / max(l1_ - l0_, 1e-9) * (lam_lim - l1_)
        ax.plot([d1_, d_ext], [l1_, lam_lim], '--', lw=1.4, color=COLORES[idx])
        ax.plot(d_ext, lam_lim, 'x', ms=9, mew=2.2, color=COLORES[idx])
    else:
        ax.plot(pts[-1][1], pts[-1][0], 'x', ms=9, mew=2.2, color=COLORES[idx])
ax.axhline(LAM_LINEAL, color='k', ls='--', lw=1)
ax.text(30, LAM_LINEAL + 0.08, f'linear $\\lambda_{{cr}}$={LAM_LINEAL:.3f}', fontsize=8.5)
ax.set_xlabel('Max vertical deflection (mm)')
ax.set_ylabel('Load factor $\\lambda$')
ax.set_xlim(0, 1600)
ax.set_title('(a) Equilibrium paths, truncated at each critical point ($\\times$);\n'
             'unstable/jumped branches not shown', fontsize=9.5)
ax.legend(fontsize=8.5, loc='lower right')
ax.grid(alpha=0.3)

ax = axs[1]
e_v = [r[1] for r in RESUMEN]
k_v = [r[3] for r in RESUMEN]
ax.plot(e_v, k_v, 'o-', color='#1a5276', ms=8)
ax.axhline(0.95, color='#c0392b', ls='--', lw=1.4)
ax.text(0.5, 0.9515, 'knowledge factor 0.95 adopted in the design',
        fontsize=8.5, color='#c0392b')
offs = [(6, -12), (6, 5), (6, 5), (-6, 8)]
for (et, e0, lam_lim, k, nat), (dx, dy) in zip(RESUMEN, offs):
    ax.annotate(et.replace('$', ''), (e0, k), textcoords='offset points',
                xytext=(dx, dy), fontsize=8,
                ha='left' if dx > 0 else 'right')
ax.annotate('limit point\n(erection tolerance exceeded)', (42.4, 0.9041),
            textcoords='offset points', xytext=(-14, 26), fontsize=8,
            ha='right', color='#c0392b',
            arrowprops=dict(arrowstyle='->', color='#c0392b', lw=0.9))
ax.axvspan(0, 21.2, color='#1e8449', alpha=0.07, lw=0)
ax.text(10.6, 0.885, 'within $L_f/1000$\nerection tolerance', fontsize=7.5,
        ha='center', color='#1e8449')
ax.set_ylim(0.87, 1.02)
ax.set_xlabel('Imperfection amplitude $e_0$ (mm)')
ax.set_ylabel('$\\lambda_{crit}\\,/\\,\\lambda_{cr,linear}$')
ax.set_title('(b) Knockdown vs imperfection amplitude (non-monotonic)', fontsize=10)
ax.grid(alpha=0.3)

fig.suptitle('Imperfection sensitivity of the closure design '
             '($D$=50 m, 100$\\times$414 mm, $D$+water, mode-1 imperfection)',
             fontsize=11)
fig.tight_layout(rect=[0, 0, 1, 0.93])
out = os.path.join(FIGDIR, '16_imperfection_sensitivity.png')
fig.savefig(out, dpi=300)
print(f'Figura: {os.path.abspath(out)}')

# ---------------- CSV resumen corregido ----------------
path = os.path.join(RES, 'p25_imperfecciones.csv')
with open(path, 'w', newline='', encoding='utf-8') as f:
    w = csv.writer(f)
    w.writerow(['caso', 'e0_mm', 'lam_crit', 'knockdown', 'naturaleza'])
    for et, e0, lam_lim, k, nat in RESUMEN:
        w.writerow([et.replace('$', ''), e0, lam_lim, k, nat])
print(f'CSV: {os.path.abspath(path)}')
