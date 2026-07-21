# -*- coding: utf-8 -*-
r"""
p3_paquete.py
===================================================================
P3 -- EXPLOTACION DE CAPACIDADES YA IMPLEMENTADAS (paquete completo)
(plan de mejoras para Structures: documento/07_plan_mejoras_structures.md)
-------------------------------------------------------------------
P3.1  Trayectorias de equilibrio de A3 exportadas y graficadas:
      config. de cierre (D+agua) + control de peralte bajo f=2 m.
      (La de cierre ya existe en p25_trayectorias.csv -- caso
      "perfecta"; aqui se anade el control f=2 y la figura conjunta.)
      -> resultados/p31_trayectorias_A3.csv
      -> figuras/17_equilibrium_paths.png

P3.2  Tabla sismica E.030 COMPLETA (12 combinaciones Z2/Z3/Z4 x S1/S2
      x R=3/4) sobre la CONFIGURACION DE CIERRE (la de A2 se corrio
      sobre la config. antigua 100x361), ampliada con el indice de
      interaccion U(H1) por combinacion -- columna que A2 no tenia.
      -> resultados/p32_sismo_cierre.csv

P3.3  Sensibilidad a la separacion de correas Lb en {1.5, 3, 4.5, 6} m:
      regimen F11 activado, Mn y U(H1) del cierre en D+agua y peor
      sismo.  Neutraliza la objecion "Lb=1.5 m es un supuesto" y
      activa por fin los regimenes LTB inelastico/elastico ya
      programados.
      -> resultados/p33_sensibilidad_Lb.csv

USO (consola, desde disenioJun2026/codigo):
  python -u p3_paquete.py                # todo (~5-10 min)
  python -u p3_paquete.py --solo 32 33   # partes especificas
===================================================================
"""
import argparse
import csv
import os
import numpy as np

from frame_solver import build_gable
from herramienta_parametrica import ponding_Cp
from aisc_h1_ltb import ltb_F11, h1_interaction, LB_CORREA
from sismo_E030 import Z_TABLE, S_TABLE, U_CATEGORIA_C, factor_C, estimate_period
from nolineal_snap_through import precompute_elements, solve_nonlinear_path

SY, FS = 250e6, 3.0
SIGMA_ADM = SY / FS
COVER, D_WATER = 12.0, 0.05
CIERRE = dict(alpha=20.7, L=21.18, L1=10.38, b=0.100, h=0.414, s=12.0)
D50, L1F = 50.0, 8.0
PROJ = (D50 - L1F) / 2.0
F_BAJO = dict(alpha=float(np.degrees(np.arctan2(2.0, PROJ))),
              L=float(np.hypot(PROJ, 2.0)), L1=L1F, b=0.12, h=0.20,
              s=np.pi * D50 / 16)

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, '..', 'resultados')
FIGDIR = os.path.join(HERE, '..', 'figuras')


def construir(cfg, water=0.0, kx=0.0, ne=20):
    fr, geom = build_gable(cfg['alpha'], cfg['L'], cfg['L1'], cfg['b'], cfg['h'],
                           q_kgm=0.0, covering_kgm2=COVER, s_trib=cfg['s'],
                           water_depth_m=water, wind_uplift_kgm2=0.0,
                           seismic_kx=kx, ne_incl=ne, ne_cent=ne, support='pinned')
    return fr, geom


def analizar(cfg, water=0.0, kx=0.0, ne=20):
    fr, geom = construir(cfg, water, kx, ne)
    mf = fr.member_forces()
    crit = max(mf, key=lambda m: m['sigma'])
    lam, _ = fr.buckling_analysis()
    return dict(sigma=crit['sigma'], N=crit['N'], M=crit['Mmax'], lam=lam,
                defl=fr.max_vertical_deflection(), geom=geom)


# ================================================================
def p31():
    print("=" * 74)
    print("P3.1 -- TRAYECTORIAS DE EQUILIBRIO A3 (cierre + control f=2 m)")
    print("=" * 74)
    filas = []
    curvas = {}
    for nombre, cfg, water in [('cierre D+agua', CIERRE, D_WATER),
                               ('control f=2 m', F_BAJO, 0.0)]:
        fr, _ = construir(cfg, water=water, ne=10)
        lam_lin, _ = fr.buckling_analysis()
        ndof = 3 * len(fr.nodes)
        X0, elems = precompute_elements(fr)
        hist, _ = solve_nonlinear_path(X0, elems, fr.F.copy(), fr.free, ndof,
                                       lambda_target=1.25 * lam_lin,
                                       n_steps=80, verbose=False)
        pts = [(lam, float(np.max(np.abs(d[1::3]))), eig) for lam, d, eig in hist]
        curvas[nombre] = (pts, lam_lin)
        print(f"  {nombre}: lambda_lineal={lam_lin:.3f}, {len(pts)} pasos, "
              f"ultimo lambda={pts[-1][0]:.3f}")
        for lam, defl, eig in pts:
            filas.append(dict(caso=nombre, lam=round(lam, 5),
                              defl_mm=round(defl * 1000, 3), eigmin=f"{eig:.4e}"))
    path = os.path.join(RES, 'p31_trayectorias_A3.csv')
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=['caso', 'lam', 'defl_mm', 'eigmin'])
        w.writeheader(); w.writerows(filas)
    print(f"  CSV: {os.path.abspath(path)}")

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.6))
    for ax, (nombre, color, et) in zip(axs, [
            ('cierre D+agua', '#1a5276', 'Closure design ($D$+water)'),
            ('control f=2 m', '#c0392b', 'Very shallow control ($f$=2 m)')]):
        pts, lam_lin = curvas[nombre]
        # truncar en el primer cruce eigmin<=0 (rama estable unicamente)
        est = []
        for lam, defl, eig in pts:
            if eig <= 0:
                break
            est.append((lam, defl))
        ax.plot([p[1] * 1000 for p in est], [p[0] for p in est], 'o-',
                ms=3, lw=1.8, color=color)
        ax.axhline(lam_lin, color='k', ls='--', lw=1)
        ax.text(0.03, 0.93, f'linear $\\lambda_{{cr}}$={lam_lin:.3f}',
                transform=ax.transAxes, fontsize=8.5)
        ax.set_xlabel('Max vertical deflection (mm)')
        ax.set_ylabel('Load factor $\\lambda$')
        ax.set_title(et, fontsize=10)
        ax.grid(alpha=0.3)
    fig.suptitle('Nonlinear equilibrium paths (corotational solver, stable branch)',
                 fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = os.path.join(FIGDIR, '17_equilibrium_paths.png')
    fig.savefig(out, dpi=300)
    print(f"  Figura: {os.path.abspath(out)}")


# ================================================================
def p32():
    print("=" * 74)
    print("P3.2 -- TABLA SISMICA E.030 COMPLETA SOBRE LA CONFIG. DE CIERRE (+U H1)")
    print("=" * 74)
    T, W_total, _ = estimate_period(CIERRE['alpha'], CIERRE['L'], CIERRE['L1'],
                                    CIERRE['b'], CIERRE['h'], COVER, CIERRE['s'])
    print(f"  Periodo (Rayleigh) T={T:.3f} s | peso permanente W={W_total/1e3:.1f} kN")
    ltb = ltb_F11(CIERRE['b'], CIERRE['h'], Lb=LB_CORREA)
    base = analizar(CIERRE, water=D_WATER)
    h1_base = h1_interaction(base['N'], base['M'], base['lam'], ltb['Mn'], FS_target=FS)
    print(f"  Referencia D+agua: sigma={base['sigma']/1e6:.2f} MPa  lam={base['lam']:.3f}  "
          f"U={h1_base['U']:.3f}")
    print(f"\n  {'zona':>5} {'perfil':>7} {'R':>3} {'k=ZUCS/R':>9} | {'sigma':>7} "
          f"{'FS_sig':>7} {'lam':>7} {'U(H1)':>7} {'gobierna?':>10}")
    filas = []
    for zona in ['Z2', 'Z3', 'Z4']:
        for perfil in ['S1', 'S2']:
            C = factor_C(T, perfil)
            for R in [3.0, 4.0]:
                k = Z_TABLE[zona] * U_CATEGORIA_C * C * S_TABLE[(zona, perfil)] / R
                r = analizar(CIERRE, water=0.0, kx=k)
                h1 = h1_interaction(r['N'], r['M'], r['lam'], ltb['Mn'], FS_target=FS)
                gobierna = r['sigma'] > base['sigma'] or h1['U'] > h1_base['U']
                print(f"  {zona:>5} {perfil:>7} {R:>3.0f} {k:>9.4f} | "
                      f"{r['sigma']/1e6:>7.2f} {SY/r['sigma']:>7.2f} {r['lam']:>7.3f} "
                      f"{h1['U']:>7.3f} {'SI' if gobierna else 'no':>10}")
                filas.append(dict(zona=zona, perfil=perfil, R=R, C=round(C, 3),
                                  k=round(k, 4), sigma_MPa=round(r['sigma']/1e6, 2),
                                  FS_sigma=round(SY/r['sigma'], 3),
                                  lam=round(r['lam'], 3), U_h1=round(h1['U'], 4),
                                  gobierna=int(gobierna)))
    n_gob = sum(f['gobierna'] for f in filas)
    print(f"\n  El sismo gobierna (en sigma o en U) en {n_gob}/12 combinaciones "
          f"sobre la config. de cierre.")
    path = os.path.join(RES, 'p32_sismo_cierre.csv')
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(filas[0].keys()))
        w.writeheader(); w.writerows(filas)
    print(f"  CSV: {os.path.abspath(path)}")


# ================================================================
def p33():
    print("=" * 74)
    print("P3.3 -- SENSIBILIDAD A LA SEPARACION DE CORREAS Lb (regimen F11 + U)")
    print("=" * 74)
    r_agua = analizar(CIERRE, water=D_WATER)
    r_sismo = analizar(CIERRE, water=0.0, kx=0.3938)
    print(f"  {'Lb(m)':>6} {'Lb*d/t^2':>9} {'regimen F11':>34} {'Mn/Mp':>7} "
          f"{'U_agua':>7} {'U_sismo':>8}")
    filas = []
    for Lb in [1.5, 3.0, 4.5, 6.0]:
        ltb = ltb_F11(CIERRE['b'], CIERRE['h'], Lb=Lb)
        hA = h1_interaction(r_agua['N'], r_agua['M'], r_agua['lam'], ltb['Mn'], FS_target=FS)
        hS = h1_interaction(r_sismo['N'], r_sismo['M'], r_sismo['lam'], ltb['Mn'], FS_target=FS)
        reg = ltb['caso'].split(':')[0].split('(')[0].strip()
        print(f"  {Lb:>6.1f} {ltb['param']:>9.1f} {ltb['caso'][:34]:>34} "
              f"{ltb['Mn']/ltb['Mp']:>7.3f} {hA['U']:>7.3f} {hS['U']:>8.3f}")
        filas.append(dict(Lb_m=Lb, param=round(ltb['param'], 2), regimen=ltb['caso'],
                          Mn_kNm=round(ltb['Mn']/1e3, 2),
                          Mn_sobre_Mp=round(ltb['Mn']/ltb['Mp'], 4),
                          U_agua=round(hA['U'], 4), U_sismo=round(hS['U'], 4)))
    print(f"\n  (limites F11 para esta seccion: 0.08E/Fy={0.08*200e9/SY:.0f}, "
          f"1.9E/Fy={1.9*200e9/SY:.0f})")
    umax = max(max(f['U_agua'], f['U_sismo']) for f in filas)
    print(f"  U maximo en todo el rango de Lb ensayado: {umax:.3f} "
          f"({'sigue <=1: el supuesto Lb no es critico' if umax <= 1.0 else 'supera 1.0 con Lb grande: reportar'})")
    path = os.path.join(RES, 'p33_sensibilidad_Lb.csv')
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(filas[0].keys()))
        w.writeheader(); w.writerows(filas)
    print(f"  CSV: {os.path.abspath(path)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="P3: paquete de explotacion (31, 32, 33)")
    ap.add_argument('--solo', nargs='+', choices=['31', '32', '33'],
                    help="correr solo estas partes")
    args = ap.parse_args()
    partes = args.solo or ['31', '32', '33']
    os.makedirs(RES, exist_ok=True)
    os.makedirs(FIGDIR, exist_ok=True)
    if '31' in partes:
        p31()
    if '32' in partes:
        p32()
    if '33' in partes:
        p33()
    print("\nFIN.")
