# -*- coding: utf-8 -*-
r"""
p25b_refina_L500.py
===================================================================
P2.5b -- REFINAMIENTO DEL PUNTO LIMITE PARA e0 = Lf/500
-------------------------------------------------------------------
La corrida de p25_imperfecciones.py con e0=Lf/500 SALTO de rama bajo
control de carga (flecha 0.83 m -> 14.6 m entre lambda=4.697 y 5.034):
el "sin punto critico" del log era un artefacto del salto, no una
trayectoria estable.  Aqui se re-traza SOLO ese caso con objetivo
corto (lambda_target=5.2) y paso fino (n_steps=200, min_dlam=1e-5)
para acotar el punto limite real antes del salto.
Salida: consola (redirigir a log) -- actualiza el veredicto del 0.95.
===================================================================
"""
import numpy as np
from p25_imperfecciones import construir, modo1, L_FALDON
from nolineal_snap_through import (precompute_elements, solve_nonlinear_path,
                                   refine_bifurcation)

E0 = L_FALDON / 500.0

if __name__ == "__main__":
    print("=" * 74)
    print(f"P2.5b -- refinamiento del punto limite, e0=Lf/500={E0*1000:.1f} mm")
    print("=" * 74)
    fr, _ = construir()
    lam_lineal, _ = fr.buckling_analysis()
    _, phi = modo1(fr)
    ux, uy = phi[0::3], phi[1::3]
    esc = E0 / np.max(np.hypot(ux, uy))
    fr.nodes = [(x + esc * ux[i], y + esc * uy[i])
                for i, (x, y) in enumerate(fr.nodes)]
    fr.solve()
    ndof = 3 * len(fr.nodes)
    X0, elems = precompute_elements(fr)
    history, reached = solve_nonlinear_path(X0, elems, fr.F.copy(), fr.free, ndof,
                                            lambda_target=5.2, n_steps=200,
                                            min_dlam=1e-5, verbose=False)
    print(f"lambda_lineal (perfecta) = {lam_lineal:.4f}")
    print(f"pasos convergidos: {len(history)}; alcanzo 5.2: {reached}")
    print("ultimos pasos (lambda, flecha mm, eigmin):")
    for lam, d, eigm in history[-8:]:
        print(f"  {lam:8.5f}  {np.max(np.abs(d[1::3]))*1000:10.2f}  {eigm: .4e}")
    lam_lim = None
    for (l0, d0, e_0), (l1, d1, e_1) in zip(history[:-1], history[1:]):
        defl0 = np.max(np.abs(d0[1::3])); defl1 = np.max(np.abs(d1[1::3]))
        if defl1 > 3 * defl0 + 1.0:
            print(f"  [SALTO de rama detectado entre lambda={l0:.5f} y {l1:.5f} "
                  f"(flecha {defl0*1000:.0f} -> {defl1*1000:.0f} mm) -- punto limite <= {l1:.5f}]")
            lam_lim = l0
            break
        if e_0 > 0 and e_1 <= 0:
            lam_lim = refine_bifurcation(X0, elems, fr.F.copy(), fr.free, ndof,
                                         l0, d0, l1, d1)
            print(f"  [cruce eigmin=0 refinado por biseccion]")
            break
    if lam_lim is None and not reached and history:
        lam_lim = history[-1][0]
        print(f"  [punto limite por no-convergencia del paso minimo]")
    if lam_lim is not None:
        print(f"\nRESULTADO: lambda_lim(Lf/500) = {lam_lim:.4f}  "
              f"knockdown = {lam_lim/lam_lineal:.4f}  "
              f"({'>=0.95: el factor CUBRE' if lam_lim/lam_lineal >= 0.95 else '<0.95: el factor NO cubre Lf/500'})")
    else:
        print("\nRESULTADO: sin punto limite hasta 5.2 (revisar manualmente)")
