# -*- coding: utf-8 -*-
r"""
p22_multiarranque.py
===================================================================
P2.2 -- ROBUSTEZ DEL OPTIMO: MULTI-ARRANQUE Y CONVERGENCIA
(plan de mejoras para Structures: documento/07_plan_mejoras_structures.md)
-------------------------------------------------------------------
Repite la optimizacion ACOPLADA de cierre (D=50 m, mismas
restricciones y receta que P1.1: DE maxiter=120 popsize=22 ne=16 +
SLSQP) con distintas semillas del generador aleatorio, registrando:
  - el optimo de cada semilla (peso, alpha, L, L1, h, s, margenes);
  - el historial de convergencia (mejor peso por generacion, via
    callback de differential_evolution -- peso_total es algebraico,
    no cuesta FEM).

Cada semilla escribe SUS PROPIOS archivos (seguro para lanzar varias
consolas en paralelo):
  resultados/p22_multiarranque_seed<N>.csv   (1 fila: el optimo)
  resultados/p22_convergencia_seed<N>.csv    (historial por generacion)

El modo --resumen junta todos los seed-files existentes y produce:
  resultados/p22_multiarranque_resumen.csv
  figuras/14_multistart_convergence.png      (ingles, para el manuscrito)

USO (consola, desde disenioJun2026/codigo):
  python -u p22_multiarranque.py --seeds 1 2 3 4 5     # tanda 1
  python -u p22_multiarranque.py --seeds 6 7 8 9 10    # tanda 2 (otra consola, opcional)
  python -u p22_multiarranque.py --resumen             # al final
Cada semilla toma ~10-15 min.  --smoke reduce DE para probar (no valido).
===================================================================
"""
import argparse
import csv
import glob
import os
import numpy as np
from scipy.optimize import differential_evolution, minimize

import p11_barrido_D_dual as p11

D_OBJ = 50.0
HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, '..', 'resultados')
FIGDIR = os.path.join(HERE, '..', 'figuras')


def optimizar_con_semilla(seed, de_maxiter, de_popsize):
    """Version de p11.optimizar (formulacion ACOPLADA) con semilla propia
    y registro del historial de convergencia."""
    D = D_OBJ

    def desglose(z):
        alpha, L, s, b, h = z
        L1 = D - 2 * L * np.cos(np.radians(alpha))
        return alpha, L, L1, b, h, s

    def obj(z):
        alpha, L, L1, b, h, s = desglose(z)
        if L1 < p11.L1_MIN or L1 > p11.L1_MAX or h < b:
            return 1e12
        try:
            diag = p11.diagnostico_completo(D, alpha, L, L1, b, h, s, ne=p11.NE_OPT)
        except Exception:
            return 1e12
        m = p11.margenes_acoplada(diag)
        pen = float(np.sum(np.maximum(0.0, -m)))
        W = p11.peso_total(D, alpha, L, L1, b, h, s)
        return W * (1 + 50 * pen) + 1e6 * pen

    historial = []

    def callback(xk, convergence=0.0):
        alpha, L, L1, b, h, s = desglose(xk)
        historial.append(dict(gen=len(historial) + 1,
                              W_best=round(p11.peso_total(D, alpha, L, L1, b, h, s), 1),
                              convergence=round(float(convergence), 6)))

    res = differential_evolution(obj, p11.BOUNDS, maxiter=de_maxiter,
                                 popsize=de_popsize, tol=1e-9, seed=seed,
                                 polish=True, disp=False, callback=callback)

    def constraint_vec(z):
        alpha, L, L1, b, h, s = desglose(z)
        if L1 < p11.L1_MIN or L1 > p11.L1_MAX or h < b:
            return -1e3 * np.ones(7)
        try:
            diag = p11.diagnostico_completo(D, alpha, L, L1, b, h, s, ne=p11.NE_OPT)
        except Exception:
            return -1e3 * np.ones(7)
        return p11.margenes_acoplada(diag)

    def obj_smooth(z):
        alpha, L, L1, b, h, s = desglose(z)
        return p11.peso_total(D, alpha, L, L1, b, h, s)

    res_local = minimize(obj_smooth, res.x, method='SLSQP', bounds=p11.BOUNDS,
                         constraints=[{'type': 'ineq', 'fun': constraint_vec}],
                         options={'maxiter': 100, 'ftol': 1e-8})
    m_local = constraint_vec(res_local.x)
    usa = (res_local.success and np.all(m_local > -1e-4)
           and obj_smooth(res_local.x) <= obj_smooth(res.x) * 1.02)
    x = res_local.x if usa else res.x
    return desglose(x), historial, usa, res.nfev


def correr_semilla(seed, smoke=False):
    de_maxiter, de_popsize = (15, 8) if smoke else (p11.DE_MAXITER, p11.DE_POPSIZE)
    print(f"\n[seed={seed}] optimizacion acoplada D={D_OBJ:.0f} "
          f"(DE maxiter={de_maxiter}, popsize={de_popsize}, ne={p11.NE_OPT})...", flush=True)
    (alpha, L, L1, b, h, s), hist, slsqp_ok, nfev = optimizar_con_semilla(
        seed, de_maxiter, de_popsize)
    diag = p11.diagnostico_completo(D_OBJ, alpha, L, L1, b, h, s, ne=p11.NE_VERIF)
    m = p11.margenes_acoplada(diag)
    W = p11.peso_total(D_OBJ, alpha, L, L1, b, h, s)
    r, h1 = diag['r_agua'], diag['h1_agua']
    print(f"  seed={seed}: W={W:,.0f} kg  alpha={alpha:.2f}  h={h*1000:.1f} mm  "
          f"s={s:.2f}  U={h1['U']:.3f}  margen_min={m.min():+.4f}  "
          f"SLSQP={'si' if slsqp_ok else 'no'}  nfev={nfev}", flush=True)

    fila = dict(seed=seed, W_kg=round(W, 0), alpha_deg=round(alpha, 3),
                L_m=round(L, 3), L1_m=round(L1, 3), b_mm=round(b * 1000, 1),
                h_mm=round(h * 1000, 1), s_m=round(s, 3),
                sigma_MPa=round(r['sigma'] / 1e6, 2), lam=round(r['lam'], 3),
                U_h1=round(h1['U'], 4), margen_min=round(float(m.min()), 5),
                slsqp=int(slsqp_ok), nfev=nfev, generaciones=len(hist),
                smoke=int(smoke))
    path = os.path.join(RES, f'p22_multiarranque_seed{seed}.csv')
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(fila.keys()))
        w.writeheader(); w.writerow(fila)
    path_h = os.path.join(RES, f'p22_convergencia_seed{seed}.csv')
    with open(path_h, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=['gen', 'W_best', 'convergence'])
        w.writeheader(); w.writerows(hist)
    print(f"  escritos: {os.path.basename(path)}, {os.path.basename(path_h)}", flush=True)


def resumen():
    files = sorted(glob.glob(os.path.join(RES, 'p22_multiarranque_seed*.csv')))
    if not files:
        print("No hay seed-files todavia. Corra primero --seeds ...")
        return
    filas = []
    for fp in files:
        with open(fp, encoding='utf-8') as f:
            filas.extend(csv.DictReader(f))
    filas = [r for r in filas if not int(r.get('smoke', 0))]
    if not filas:
        print("Solo hay corridas --smoke (no validas). Corra las semillas reales.")
        return
    W = np.array([float(r['W_kg']) for r in filas])
    al = np.array([float(r['alpha_deg']) for r in filas])
    hh = np.array([float(r['h_mm']) for r in filas])
    U = np.array([float(r['U_h1']) for r in filas])
    print("=" * 70)
    print(f"RESUMEN MULTI-ARRANQUE (D={D_OBJ:.0f} m, acoplada) -- {len(filas)} semillas")
    print("=" * 70)
    print(f"{'seed':>5} {'W(kg)':>10} {'alpha':>7} {'h(mm)':>7} {'U':>6} {'margen':>8}")
    for r in sorted(filas, key=lambda x: float(x['W_kg'])):
        print(f"{r['seed']:>5} {float(r['W_kg']):>10,.0f} {float(r['alpha_deg']):>7.2f} "
              f"{float(r['h_mm']):>7.1f} {float(r['U_h1']):>6.3f} {float(r['margen_min']):>8.4f}")
    print("-" * 70)
    print(f"peso:  mejor={W.min():,.0f}  peor={W.max():,.0f}  media={W.mean():,.0f}  "
          f"dispersion=(max-min)/min={100*(W.max()-W.min())/W.min():.2f}%")
    print(f"alpha: {al.min():.2f}-{al.max():.2f} deg | h: {hh.min():.0f}-{hh.max():.0f} mm | "
          f"U: {U.min():.3f}-{U.max():.3f}")
    print(f"referencia cierre tesis: 224,355 kg (alpha=20.7, h=414)")

    path = os.path.join(RES, 'p22_multiarranque_resumen.csv')
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(filas[0].keys()))
        w.writeheader(); w.writerows(filas)
    print(f"CSV resumen: {os.path.abspath(path)}")

    # figura: historiales de convergencia + dispersion final
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.6))
    ax = axs[0]
    for r in filas:
        s = r['seed']
        fh = os.path.join(RES, f'p22_convergencia_seed{s}.csv')
        if not os.path.exists(fh):
            continue
        with open(fh, encoding='utf-8') as f:
            hist = list(csv.DictReader(f))
        g = [int(x['gen']) for x in hist]
        wb = [float(x['W_best']) / 1000 for x in hist]
        ax.plot(g, wb, '-', lw=1.2, alpha=0.8, label=f"seed {s}")
    ax.axhline(W.min() / 1000, color='k', ls='--', lw=1)
    ax.set_xlabel('DE generation')
    ax.set_ylabel('Best feasible-penalized weight (t)')
    ax.set_title('(a) Convergence history per random seed', fontsize=10)
    ax.legend(fontsize=7, ncol=2)
    ax.grid(alpha=0.3)
    ax = axs[1]
    ax.plot(al, W / 1000, 'o', ms=8, mfc='#1a5276', mec='k')
    ax.set_xlabel(r'Optimal roof angle $\alpha$ (deg)')
    ax.set_ylabel('Optimized weight (t)')
    ax.set_title(f'(b) Final optima across {len(filas)} seeds '
                 f'(spread {100*(W.max()-W.min())/W.min():.1f}%)', fontsize=10)
    ax.grid(alpha=0.3)
    fig.suptitle(f'Multi-start robustness of the coupled optimum, $D$={D_OBJ:.0f} m',
                 fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = os.path.join(FIGDIR, '14_multistart_convergence.png')
    fig.savefig(out, dpi=300)
    print(f"Figura: {os.path.abspath(out)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="P2.2 multi-arranque de la optimizacion acoplada")
    ap.add_argument('--seeds', type=int, nargs='+', help='semillas a correr, ej: --seeds 1 2 3')
    ap.add_argument('--resumen', action='store_true', help='consolidar seed-files y graficar')
    ap.add_argument('--smoke', action='store_true', help='DE reducido, solo para probar')
    args = ap.parse_args()
    if args.seeds:
        for s in args.seeds:
            correr_semilla(s, smoke=args.smoke)
    if args.resumen:
        resumen()
    if not args.seeds and not args.resumen:
        print(__doc__)
