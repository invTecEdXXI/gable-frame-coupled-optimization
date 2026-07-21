# -*- coding: utf-8 -*-
r"""
p23_p24_convergencia_modos.py
===================================================================
P2.3 -- CONVERGENCIA DE MALLA DEL PORTICO COMPLETO
P2.4 -- FORMAS MODALES DE PANDEO
(plan de mejoras para Structures: documento/07_plan_mejoras_structures.md)
-------------------------------------------------------------------
P2.3: el estudio de convergencia formal del proyecto existia solo para
la viga IGA aislada (iga_bspline_core); del portico solo habia un
chequeo ne=10 vs 16 en A3.  Aqui: ne en {2,4,8,16,32,64} sobre la
CONFIGURACION DE CIERRE (D=50, alpha=20.7, 100x414, s=12, D+agua),
tabulando flecha, sigma y lambda_cr con su variacion relativa frente a
la malla mas fina.  CSV: resultados/p23_convergencia_malla.csv

P2.4: buckling_analysis() del core calcula los autovectores y los
descarta (return lam_min, None).  El core VERIFICADO no se toca: la
extraccion de modos se reimplementa aqui con el MISMO ensamblaje de Kg
(mismas element_geometric_local/T/dofs), devolviendo los k primeros
pares (lambda_i, modo_i).  Se grafican los 3 primeros modos de:
  (a) la configuracion de cierre (lambda_1~5.39), y
  (b) el control de peralte bajo del forense (f=2 m, 120x200, 16
      apoyos, lambda_1~0.49 -- inestable).
Figura: figuras/15_buckling_modes.png (ingles, 300 dpi)
Control de consistencia: lambda_1 de la reimplementacion debe coincidir
con fr.buckling_analysis() a tolerancia de maquina (se verifica).

Uso:  python -u p23_p24_convergencia_modos.py
===================================================================
"""
import csv
import os
import numpy as np
from scipy.linalg import eig

from frame_solver import build_gable, element_geometric_local

COVER   = 12.0
D_WATER = 0.05

# configuracion de cierre (tesis / log_reoptimizacion_cierre.txt)
CIERRE = dict(alpha=20.7, L=21.18, L1=10.38, b=0.100, h=0.414, s=12.0)
# control de peralte bajo del forense (f=2 m): D=50, L1=8, 120x200, 16 apoyos
D50, L1F = 50.0, 8.0
PROJ = (D50 - L1F) / 2.0
F_BAJO = dict(alpha=float(np.degrees(np.arctan2(2.0, PROJ))),
              L=float(np.hypot(PROJ, 2.0)), L1=L1F, b=0.12, h=0.20,
              s=np.pi * D50 / 16)

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, '..', 'resultados')
FIGDIR = os.path.join(HERE, '..', 'figuras')


def modelo(cfg, ne, water=D_WATER):
    fr, geom = build_gable(cfg['alpha'], cfg['L'], cfg['L1'], cfg['b'], cfg['h'],
                           q_kgm=0.0, covering_kgm2=COVER, s_trib=cfg['s'],
                           water_depth_m=water, wind_uplift_kgm2=0.0,
                           ne_incl=ne, ne_cent=ne, support='pinned')
    return fr, geom


# ================================================================
# P2.3 -- convergencia de malla
# ================================================================

def convergencia():
    print("=" * 74)
    print("P2.3 -- CONVERGENCIA DE MALLA, CONFIG. DE CIERRE (D=50, 100x414, D+agua)")
    print("=" * 74)
    nes = [2, 4, 8, 16, 32, 64]
    filas = []
    for ne in nes:
        fr, _ = modelo(CIERRE, ne)
        defl = fr.max_vertical_deflection()
        sig = max(m['sigma'] for m in fr.member_forces())
        lam, _ = fr.buckling_analysis()
        filas.append(dict(ne=ne, defl_mm=defl * 1000, sigma_MPa=sig / 1e6, lam=lam))
    ref = filas[-1]
    print(f"{'ne':>4} {'flecha(mm)':>11} {'d%':>8} {'sigma(MPa)':>11} {'d%':>8} "
          f"{'lambda':>8} {'d%':>8}")
    for r in filas:
        print(f"{r['ne']:>4} {r['defl_mm']:>11.3f} "
              f"{100*(r['defl_mm']/ref['defl_mm']-1):>8.3f} "
              f"{r['sigma_MPa']:>11.3f} {100*(r['sigma_MPa']/ref['sigma_MPa']-1):>8.3f} "
              f"{r['lam']:>8.4f} {100*(r['lam']/ref['lam']-1):>8.3f}")
    print(f"\n(d% = variacion relativa frente a la malla mas fina ne={nes[-1]})")
    n16 = next(r for r in filas if r['ne'] == 16)
    print(f"ne=16 (malla de produccion) vs ne=64: flecha {100*(n16['defl_mm']/ref['defl_mm']-1):+.3f}% | "
          f"sigma {100*(n16['sigma_MPa']/ref['sigma_MPa']-1):+.3f}% | "
          f"lambda {100*(n16['lam']/ref['lam']-1):+.3f}%")
    path = os.path.join(RES, 'p23_convergencia_malla.csv')
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=['ne', 'defl_mm', 'sigma_MPa', 'lam'])
        w.writeheader()
        w.writerows([{k: (round(v, 6) if isinstance(v, float) else v)
                      for k, v in r.items()} for r in filas])
    print(f"CSV: {os.path.abspath(path)}")


# ================================================================
# P2.4 -- formas modales de pandeo
# ================================================================

def buckling_modes(fr, k=3):
    """Mismos K y Kg que fr.buckling_analysis() (core intacto), pero
    devolviendo los k primeros pares (lambda_i, phi_i) con phi en los
    gdl completos."""
    ndof = 3 * len(fr.nodes)
    Kg = np.zeros((ndof, ndof))
    for cache, forces in zip(fr._elem_cache, fr.member_forces()):
        P = forces['N']
        Le, T, dofs = cache['Le'], cache['T'], cache['dofs']
        kg_g = T.T @ element_geometric_local(P, Le) @ T
        for a in range(6):
            for b in range(6):
                Kg[dofs[a], dofs[b]] += kg_g[a, b]
    free = fr.free
    Kff = fr.K[np.ix_(free, free)]
    Kgff = Kg[np.ix_(free, free)]
    vals, vecs = eig(Kff, -Kgff)
    ok = np.isfinite(vals) & (np.abs(vals.imag) < 1e-6 * (np.abs(vals.real) + 1))
    vals, vecs = vals[ok].real, vecs[:, ok].real
    pos = vals > 1e-8
    vals, vecs = vals[pos], vecs[:, pos]
    orden = np.argsort(vals)[:k]
    modos = []
    for i in orden:
        phi = np.zeros(ndof)
        phi[free] = vecs[:, i]
        modos.append((float(vals[i]), phi))
    return modos


def figura_modos():
    print("\n" + "=" * 74)
    print("P2.4 -- FORMAS MODALES DE PANDEO (3 primeros modos, 2 configuraciones)")
    print("=" * 74)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    casos = [
        ('Closure design\n$D$=50 m, 100$\\times$414 mm', CIERRE, D_WATER),
        ('Very shallow control\n$f$=2 m, 120$\\times$200 mm', F_BAJO, 0.0),
    ]
    fig, axs = plt.subplots(2, 3, figsize=(12.5, 5.6))
    for fila, (titulo, cfg, water) in enumerate(casos):
        fr, geom = modelo(cfg, 24, water=water)
        lam_core, _ = fr.buckling_analysis()
        modos = buckling_modes(fr, k=3)
        dif = abs(modos[0][0] / lam_core - 1)
        print(f"  {titulo}: lambda_1(core)={lam_core:.4f}  "
              f"lambda_1(modos)={modos[0][0]:.4f}  diff={dif:.2e} "
              f"{'OK' if dif < 1e-9 else 'REVISAR'}")
        X = np.array([n[0] for n in fr.nodes])
        Y = np.array([n[1] for n in fr.nodes])
        span = X.max() - X.min()
        for col, (lam_i, phi) in enumerate(modos):
            ax = axs[fila, col]
            ux, uy = phi[0::3], phi[1::3]
            amp = 0.08 * span / max(np.max(np.hypot(ux, uy)), 1e-12)
            for cache in fr._elem_cache:
                n1, n2 = cache['el']['n1'], cache['el']['n2']
                ax.plot([X[n1], X[n2]], [Y[n1], Y[n2]], '-', color='0.75', lw=1.0)
                ax.plot([X[n1] + amp * ux[n1], X[n2] + amp * ux[n2]],
                        [Y[n1] + amp * uy[n1], Y[n2] + amp * uy[n2]],
                        '-', color='#1a5276' if fila == 0 else '#c0392b', lw=1.8)
            for nd in fr.supports:
                ax.plot(X[nd], Y[nd], '^', ms=7, mfc='k', mec='k')
            ax.set_title(f'mode {col+1}: $\\lambda_{{{col+1}}}$={lam_i:.3f}', fontsize=9)
            ax.set_aspect('equal')
            ax.set_xticks([]); ax.set_yticks([])
            if col == 0:
                ax.text(0.02, 0.04, titulo, transform=ax.transAxes,
                        fontsize=8.5, fontweight='bold', va='bottom')
    fig.suptitle('Linear buckling mode shapes (gray = undeformed; scaled modal displacement)',
                 fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out = os.path.join(FIGDIR, '15_buckling_modes.png')
    fig.savefig(out, dpi=300)
    print(f"  Figura: {os.path.abspath(out)}")


if __name__ == "__main__":
    os.makedirs(RES, exist_ok=True)
    os.makedirs(FIGDIR, exist_ok=True)
    convergencia()
    figura_modos()
    print("\nFIN.")
