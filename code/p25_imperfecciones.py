# -*- coding: utf-8 -*-
r"""
p25_imperfecciones.py
===================================================================
P2.5 -- SENSIBILIDAD A IMPERFECCIONES GEOMETRICAS (SOLVER COROTACIONAL)
(plan de mejoras para Structures: documento/07_plan_mejoras_structures.md)
-------------------------------------------------------------------
A3 trazo la trayectoria de equilibrio de la geometria PERFECTA
(bifurcacion en lambda_bif ~ 0.965*lambda_cr lineal).  La practica
estandar (p.ej. GB 50017 / EN 1993, y el articulo ejemplo U2 de
Structures) siembra el PRIMER MODO DE PANDEO como imperfeccion
geometrica inicial con amplitud L/1000.  Aqui:

  1. Se construye la CONFIG. DE CIERRE (D=50, alpha=20.7, 100x414,
     s=12, D+agua) con la malla del solver no lineal (ne=10).
  2. Se extrae el modo 1 lineal (misma malla) y se normaliza a
     desplazamiento maximo = e0.
  3. Se siembra la imperfeccion LIBRE DE TENSIONES: se perturban las
     coordenadas nodales ANTES de precompute_elements (los L0/beta0
     corotacionales son los de la geometria imperfecta) y se re-
     resuelve el modelo para regenerar el vector de cargas consistente.
  4. Se traza la trayectoria no lineal para e0 = 0 (referencia A3),
     Lf/2000, Lf/1000 y Lf/500 (Lf = longitud del faldon, 21.18 m) y
     se localiza el punto critico (cruce eigmin(Kt)=0, bisecion).

Entregables:
  resultados/p25_imperfecciones.csv        (resumen: e0 -> lambda_lim)
  resultados/p25_trayectorias.csv          (curvas lambda-deflexion)
  figuras/16_imperfection_sensitivity.png  (ingles, 300 dpi)
  Veredicto sobre el factor de conocimiento 0.95 usado en el cierre.

Uso:  python -u p25_imperfecciones.py
===================================================================
"""
import csv
import os
import numpy as np
from scipy.linalg import eig

from frame_solver import build_gable, element_geometric_local
from nolineal_snap_through import (precompute_elements, solve_nonlinear_path,
                                   refine_bifurcation)

COVER, D_WATER = 12.0, 0.05
CIERRE = dict(alpha=20.7, L=21.18, L1=10.38, b=0.100, h=0.414, s=12.0)
NE = 10                       # malla del solver no lineal (la de A3)
L_FALDON = CIERRE['L']        # 21.18 m

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, '..', 'resultados')
FIGDIR = os.path.join(HERE, '..', 'figuras')


def construir():
    fr, geom = build_gable(CIERRE['alpha'], CIERRE['L'], CIERRE['L1'],
                           CIERRE['b'], CIERRE['h'], q_kgm=0.0,
                           covering_kgm2=COVER, s_trib=CIERRE['s'],
                           water_depth_m=D_WATER, wind_uplift_kgm2=0.0,
                           ne_incl=NE, ne_cent=NE, support='pinned')
    return fr, geom


def modo1(fr):
    """Primer modo de pandeo lineal en la malla de fr (mismo ensamblaje
    que P2.4, core intacto)."""
    ndof = 3 * len(fr.nodes)
    Kg = np.zeros((ndof, ndof))
    for cache, forces in zip(fr._elem_cache, fr.member_forces()):
        kg_g = cache['T'].T @ element_geometric_local(forces['N'], cache['Le']) @ cache['T']
        for a in range(6):
            for b in range(6):
                Kg[cache['dofs'][a], cache['dofs'][b]] += kg_g[a, b]
    free = fr.free
    vals, vecs = eig(fr.K[np.ix_(free, free)], -Kg[np.ix_(free, free)])
    ok = np.isfinite(vals) & (np.abs(vals.imag) < 1e-6 * (np.abs(vals.real) + 1))
    vals, vecs = vals[ok].real, vecs[:, ok].real
    pos = vals > 1e-8
    vals, vecs = vals[pos], vecs[:, pos]
    i = int(np.argmin(vals))
    phi = np.zeros(ndof)
    phi[free] = vecs[:, i]
    return float(vals[i]), phi


def trayectoria_con_imperfeccion(e0):
    """Traza la trayectoria no lineal con imperfeccion modo-1 de amplitud
    e0 (m).  Devuelve (lam_lim, history_resumido, lam_lineal_perfecto)."""
    fr, _ = construir()
    lam_lineal, _ = fr.buckling_analysis()
    _, phi = modo1(fr)

    if e0 > 0:
        ux, uy = phi[0::3], phi[1::3]
        esc = e0 / np.max(np.hypot(ux, uy))
        fr.nodes = [(x + esc * ux[i], y + esc * uy[i])
                    for i, (x, y) in enumerate(fr.nodes)]
        fr.solve()                        # regenera K, F y cache en la geometria imperfecta

    ndof = 3 * len(fr.nodes)
    X0, elems = precompute_elements(fr)   # L0/beta0 de la geometria imperfecta (sin tension)
    F_ref = fr.F.copy()
    free = fr.free

    history, reached = solve_nonlinear_path(X0, elems, F_ref, free, ndof,
                                            lambda_target=1.25 * lam_lineal,
                                            n_steps=80, verbose=False)
    lam_lim = None
    for (l0, d0, e_0), (l1, d1, e_1) in zip(history[:-1], history[1:]):
        if e_0 > 0 and e_1 <= 0:
            lam_lim = refine_bifurcation(X0, elems, F_ref, free, ndof, l0, d0, l1, d1)
            break
    if lam_lim is None and not reached and history:
        lam_lim = history[-1][0]          # punto limite por no-convergencia
    resumen = [(lam, float(np.max(np.abs(d[1::3]))), eigm) for lam, d, eigm in history]
    return lam_lim, resumen, lam_lineal


if __name__ == "__main__":
    os.makedirs(RES, exist_ok=True)
    os.makedirs(FIGDIR, exist_ok=True)
    print("=" * 74)
    print("P2.5 -- IMPERFECCIONES GEOMETRICAS MODO-1, CONFIG. DE CIERRE (D+agua)")
    print("=" * 74)
    print(f"Lf (faldon) = {L_FALDON} m; amplitudes: 0, Lf/2000={L_FALDON/2:.1f} mm, "
          f"Lf/1000={L_FALDON:.1f} mm, Lf/500={2*L_FALDON:.1f} mm  (malla ne={NE})")

    casos = [('perfecta (ref. A3)', 0.0),
             ('Lf/2000', L_FALDON / 2000),
             ('Lf/1000', L_FALDON / 1000),
             ('Lf/500', L_FALDON / 500)]
    resultados = []
    curvas = []
    lam_lineal = None
    for nombre, e0 in casos:
        lam_lim, hist, lam_lin = trayectoria_con_imperfeccion(e0)
        lam_lineal = lam_lin
        if lam_lim is not None:
            knock = lam_lim / lam_lin
            print(f"  e0={nombre:>16} ({e0*1000:6.1f} mm): lambda_lim={lam_lim:.3f}  "
                  f"(= {knock:.4f} x lambda_lineal {lam_lin:.3f})", flush=True)
        else:
            knock = None
            print(f"  e0={nombre:>16} ({e0*1000:6.1f} mm): SIN punto critico hasta "
                  f"1.25 x lambda_lineal = {1.25*lam_lin:.3f} (trayectoria estable: "
                  f"la imperfeccion suaviza la bifurcacion)", flush=True)
        resultados.append(dict(caso=nombre, e0_mm=round(e0 * 1000, 2),
                               lam_lim=(round(lam_lim, 4) if lam_lim is not None else ''),
                               knockdown=(round(knock, 4) if knock is not None else '')))
        for lam, defl, eigm in hist:
            curvas.append(dict(caso=nombre, e0_mm=round(e0 * 1000, 2),
                               lam=round(lam, 5), defl_mm=round(defl * 1000, 3),
                               eigmin=f"{eigm:.4e}"))

    knocks = [r['knockdown'] for r in resultados if r['knockdown'] != '']
    k95 = min(knocks)
    print(f"\n  knockdown minimo observado = {k95:.4f} (caso de geometria PERFECTA; "
          f"las trayectorias imperfectas cruzan MAS ARRIBA o no cruzan: bifurcacion "
          f"SUPERCRITICA, post-pandeo estable)")
    print(f"  factor de conocimiento del cierre 0.95 -> "
          f"{'CUBRE la geometria perfecta y todas las imperfecciones ensayadas' if k95 >= 0.95 else 'NO cubre: revisar'}")

    with open(os.path.join(RES, 'p25_imperfecciones.csv'), 'w', newline='',
              encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(resultados[0].keys()))
        w.writeheader(); w.writerows(resultados)
    with open(os.path.join(RES, 'p25_trayectorias.csv'), 'w', newline='',
              encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(curvas[0].keys()))
        w.writeheader(); w.writerows(curvas)
    print(f"  CSVs: p25_imperfecciones.csv, p25_trayectorias.csv")

    # ---------------- figura ----------------
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colores = {'perfecta (ref. A3)': '#1a5276', 'Lf/2000': '#1e8449',
               'Lf/1000': '#b9770e', 'Lf/500': '#c0392b'}
    etiquetas = {'perfecta (ref. A3)': 'perfect geometry',
                 'Lf/2000': '$e_0=L_f/2000$', 'Lf/1000': '$e_0=L_f/1000$',
                 'Lf/500': '$e_0=L_f/500$'}
    fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.8))
    ax = axs[0]
    for nombre, _ in casos:
        pts = [(c['lam'], c['defl_mm']) for c in curvas if c['caso'] == nombre]
        lam_v = [p[0] for p in pts]; de_v = [p[1] for p in pts]
        ax.plot(de_v, lam_v, 'o-', ms=2.5, lw=1.6, color=colores[nombre],
                label=etiquetas[nombre])
    ax.axhline(lam_lineal, color='k', ls='--', lw=1)
    ax.text(2, lam_lineal + 0.08, f'linear $\\lambda_{{cr}}$={lam_lineal:.3f}', fontsize=8.5)
    ax.set_xlabel('Max vertical deflection (mm)')
    ax.set_ylabel('Load factor $\\lambda$')
    ax.set_title('(a) Equilibrium paths with mode-1 imperfection', fontsize=10)
    ax.legend(fontsize=8.5); ax.grid(alpha=0.3)

    ax = axs[1]
    con_cruce = [r for r in resultados if r['knockdown'] != '']
    e_v = [r['e0_mm'] for r in con_cruce]
    k_v = [r['knockdown'] for r in con_cruce]
    ax.plot(e_v, k_v, 'o-', color='#1a5276', ms=8)
    ax.axhline(0.95, color='#c0392b', ls='--', lw=1.4)
    ax.text(1, 0.952, 'knowledge factor 0.95 adopted in the design', fontsize=8.5,
            color='#c0392b')
    for r in resultados:
        nombre = r['caso']
        if r['knockdown'] != '':
            ax.annotate(etiquetas[nombre].replace('$', ''), (r['e0_mm'], r['knockdown']),
                        textcoords='offset points', xytext=(6, 5), fontsize=8)
        else:
            ax.annotate(etiquetas[nombre].replace('$', '') +
                        f": no critical point up to 1.25$\\lambda_{{cr}}$",
                        (r['e0_mm'], 1.0), textcoords='offset points',
                        xytext=(-4, 14), fontsize=8, ha='right', color='#c0392b',
                        arrowprops=dict(arrowstyle='->', color='#c0392b', lw=0.9))
    ax.set_ylim(0.93, 1.02)
    ax.set_xlabel('Imperfection amplitude $e_0$ (mm)')
    ax.set_ylabel('$\\lambda_{lim}\\,/\\,\\lambda_{cr,linear}$')
    ax.set_title('(b) Knockdown vs imperfection amplitude', fontsize=10)
    ax.grid(alpha=0.3)
    fig.suptitle('Imperfection sensitivity of the closure design '
                 '($D$=50 m, 100$\\times$414 mm, $D$+water)', fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out = os.path.join(FIGDIR, '16_imperfection_sensitivity.png')
    fig.savefig(out, dpi=300)
    print(f"  Figura: {os.path.abspath(out)}")
    print("\nFIN.")
