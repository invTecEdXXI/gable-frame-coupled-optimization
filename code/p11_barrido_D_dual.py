# -*- coding: utf-8 -*-
r"""
p11_barrido_D_dual.py
===================================================================
P1.1 -- BARRIDO DE OPTIMIZACION DUAL SOBRE LA LUZ OBJETIVO D
(plan de mejoras para Structures: documento/07_plan_mejoras_structures.md)
-------------------------------------------------------------------
Para cada D en {30, 40, 50, 60, 70} m ejecuta DOS optimizaciones de
minimo peso con la MISMA receta de optimizador (evolucion diferencial
+ refinamiento SLSQP con restricciones explicitas, ne=16 consistente
entre busqueda y refinamiento, verificacion final ne=20):

  [DESACOPLADA]  restricciones INDEPENDIENTES, como `diseno_FS3.py`:
      sigma <= sigma_adm ; lambda_cr(lineal) >= FS ; Cp <= 1/FS ;
      flecha <= D/400.   (Solo D+agua; sin sismo, sin H1, sin knockdown.)

  [ACOPLADA]     restricciones simultaneas, como `reoptimizacion_cierre.py`:
      sigma <= sigma_adm ; lambda_lineal >= FS/0.95 (factor de
      conocimiento A3) ; Cp <= 1/FS ; flecha <= D/400 ;
      interaccion AISC H1 (con F11, Lb=1.5 m) U <= 1.0, verificada en
      D+agua Y en D+E (peor sismo A2, k=0.3938) ; sigma_sismo <= sigma_adm.

  [AUDITORIA]    el optimo DESACOPLADO se evalua a posteriori contra las
      restricciones acopladas (U en D+agua y D+E, sigma_sismo): cuantifica
      en que magnitud viola la interaccion un diseno que "aprueba" todas
      las verificaciones independientes.

  [NO LINEAL]    el optimo ACOPLADO de cada D se verifica con el solver
      corrotacional real (A3): lambda de bifurcacion vs lambda lineal.

Diferencias declaradas respecto de los scripts historicos (motivo:
comparacion limpia entre formulaciones, no reproduccion bit a bit):
  - misma semilla DE, mismos maxiter/popsize y mismo ne=16 en AMBAS
    formulaciones (diseno_FS3.py usaba ne=10 y seed=3; la sensibilidad
    de malla ne=8 vs ne=20 ya detectada en el proyecto obliga a ne>=16);
  - refinamiento SLSQP con restricciones explicitas tambien para la
    formulacion desacoplada (diseno_FS3.py solo usaba DE+polish);
  - mismos bounds de seccion (h hasta 1.20 m) en ambas formulaciones.
El caso D=50 sirve de control de consistencia frente a los resultados
historicos (log_diseno_FS3_D50.txt y log_reoptimizacion_cierre.txt).

Supuestos mantenidos del proyecto (declarados, no re-derivados aqui):
lamina de agua de diseno 5 cm sobre el tramo central; cobertura 12
kg/m2; k sismico = 0.3938 (Z4/S2/R=3, meseta C=2.5 -- valido mientras
T<Tp, cierto en toda la familia por la alta rigidez lateral; se
reporta T de Rayleigh del optimo acoplado como control); Lb=1.5 m.

Salidas:
  resultados/p11_barrido_D_dual.csv       (una fila por D y formulacion)
  resultados/log_p11_barrido_D_dual.txt   (via redireccion de consola)

Uso:
  python p11_barrido_D_dual.py                      # barrido completo
  python p11_barrido_D_dual.py --D 50               # un solo D (control)
  python p11_barrido_D_dual.py --smoke              # ajustes reducidos (test)
===================================================================
"""
import argparse
import csv
import os
import numpy as np
from scipy.optimize import differential_evolution, minimize

from frame_solver import build_gable, RHO_STEEL
from herramienta_parametrica import ponding_Cp, COVER_DEF
from aisc_h1_ltb import ltb_F11, h1_interaction, LB_CORREA
from nolineal_snap_through import precompute_elements, solve_nonlinear_path, refine_bifurcation

# ---------------- parametros de diseno (identicos al cierre) ----------------
SY             = 250e6
FS             = 3.0
SIGMA_ADM      = SY / FS
CP_MAX         = 1.0 / FS
DEFL_RATIO     = 400.0
COVER          = COVER_DEF          # 12 kg/m2
D_WATER        = 0.05               # lamina de agua de diseno (5 cm)
LAM_KNOCKDOWN  = 0.95               # factor de conocimiento no lineal (A3)
LAM_MIN_LINEAL = FS / LAM_KNOCKDOWN
K_SISMO_PEOR   = 0.3938             # Z4/S2/R=3 (A2)

D_LIST_DEF   = [30.0, 40.0, 50.0, 60.0, 70.0]
NE_OPT       = 16                   # malla en busqueda Y refinamiento (consistente)
NE_VERIF     = 20                   # malla de la verificacion final
SEED_DE      = 7
DE_MAXITER   = 120
DE_POPSIZE   = 22
BOUNDS       = [(8, 40), (5, 28), (2.0, 12.0), (0.10, 0.60), (0.15, 1.20)]
L1_MIN, L1_MAX = 1.0, 26.0
TOL_ACTIVA   = 0.02                 # margen relativo bajo el cual una restriccion se reporta ACTIVA

RESULT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'resultados')


def peso_total(D, alpha, L, L1, b, h, s):
    n_vigas = np.pi * D / s
    return n_vigas * RHO_STEEL * (b * h) * (2 * L + L1)


def evaluar_combinacion(alpha, L, L1, b, h, s, water_d=0.0, seismic_kx=0.0, ne=NE_OPT):
    """sigma, lambda_cr, N y M del miembro critico bajo una combinacion
    (misma implementacion que reoptimizacion_cierre.evaluar_combinacion)."""
    fr, geom = build_gable(alpha, L, L1, b, h, q_kgm=0.0, covering_kgm2=COVER,
                           s_trib=s, water_depth_m=water_d, wind_uplift_kgm2=0.0,
                           seismic_kx=seismic_kx, ne_incl=ne, ne_cent=ne, support='pinned')
    D = geom['D']
    defl = fr.max_vertical_deflection()
    mf = fr.member_forces()
    crit = max(mf, key=lambda m: m['sigma'])
    lam, _ = fr.buckling_analysis()
    Cp = ponding_Cp(geom['I'], L1, s)
    return dict(D=D, defl=defl, defl_lim=D / DEFL_RATIO, sigma=crit['sigma'],
                N=crit['N'], M=crit['Mmax'], lam=lam, Cp=Cp)


def diagnostico_completo(D, alpha, L, L1, b, h, s, ne=NE_OPT):
    """Evalua TODO (D+agua, D+E, H1 en ambas) para cualquier configuracion.
    Se usa tanto dentro de la optimizacion acoplada como en la auditoria
    a posteriori del optimo desacoplado."""
    ltb = ltb_F11(b, h, Lb=LB_CORREA)
    r_agua = evaluar_combinacion(alpha, L, L1, b, h, s, water_d=D_WATER, ne=ne)
    h1_agua = h1_interaction(r_agua['N'], r_agua['M'], r_agua['lam'], ltb['Mn'], FS_target=FS)
    r_sismo = evaluar_combinacion(alpha, L, L1, b, h, s, seismic_kx=K_SISMO_PEOR, ne=ne)
    h1_sismo = h1_interaction(r_sismo['N'], r_sismo['M'], r_sismo['lam'], ltb['Mn'], FS_target=FS)
    return dict(r_agua=r_agua, h1_agua=h1_agua, r_sismo=r_sismo, h1_sismo=h1_sismo, ltb=ltb)


# ---------------- vectores de restriccion (>=0 factible) ----------------

def margenes_desacoplada(diag):
    r = diag['r_agua']
    return np.array([
        1 - r['sigma'] / SIGMA_ADM,
        r['lam'] / FS - 1,                     # lambda lineal >= FS (sin knockdown)
        1 - r['Cp'] / CP_MAX,
        1 - r['defl'] / r['defl_lim'],
    ])

NOMBRES_DESACOPLADA = ['sigma', 'lambda', 'Cp', 'flecha']


def margenes_acoplada(diag):
    r, h1 = diag['r_agua'], diag['h1_agua']
    rS, h1S = diag['r_sismo'], diag['h1_sismo']
    return np.array([
        1 - r['sigma'] / SIGMA_ADM,
        r['lam'] / LAM_MIN_LINEAL - 1,         # lambda lineal >= FS/0.95
        1 - r['Cp'] / CP_MAX,
        1 - r['defl'] / r['defl_lim'],
        1 - h1['U'],
        1 - rS['sigma'] / SIGMA_ADM,
        1 - h1S['U'],
    ])

NOMBRES_ACOPLADA = ['sigma', 'lambda', 'Cp', 'flecha', 'H1_agua', 'sigma_sismo', 'H1_sismo']


# ---------------- optimizacion generica (DE + SLSQP) ----------------

def optimizar(D, margenes_fn, de_maxiter=DE_MAXITER, de_popsize=DE_POPSIZE):
    """Minimiza peso sujeto a margenes_fn(diag)>=0. Devuelve (x, converged_info)."""

    def desglose(z):
        alpha, L, s, b, h = z
        L1 = D - 2 * L * np.cos(np.radians(alpha))
        return alpha, L, L1, b, h, s

    def factible_geom(alpha, L, L1, b, h, s):
        return not (L1 < L1_MIN or L1 > L1_MAX or h < b)

    def obj(z):
        alpha, L, L1, b, h, s = desglose(z)
        if not factible_geom(alpha, L, L1, b, h, s):
            return 1e12
        try:
            diag = diagnostico_completo(D, alpha, L, L1, b, h, s, ne=NE_OPT)
        except Exception:
            return 1e12
        m = margenes_fn(diag)
        pen = float(np.sum(np.maximum(0.0, -m)))
        W = peso_total(D, alpha, L, L1, b, h, s)
        return W * (1 + 50 * pen) + 1e6 * pen

    res = differential_evolution(obj, BOUNDS, maxiter=de_maxiter, popsize=de_popsize,
                                 tol=1e-9, seed=SEED_DE, polish=True, disp=False)

    def constraint_vec(z):
        alpha, L, L1, b, h, s = desglose(z)
        if not factible_geom(alpha, L, L1, b, h, s):
            return -1e3 * np.ones(len(margenes_fn(diagnostico_dummy())))
        try:
            diag = diagnostico_completo(D, alpha, L, L1, b, h, s, ne=NE_OPT)
        except Exception:
            return -1e3 * np.ones(len(margenes_fn(diagnostico_dummy())))
        return margenes_fn(diag)

    def obj_smooth(z):
        alpha, L, L1, b, h, s = desglose(z)
        return peso_total(D, alpha, L, L1, b, h, s)

    res_local = minimize(obj_smooth, res.x, method='SLSQP', bounds=BOUNDS,
                         constraints=[{'type': 'ineq', 'fun': constraint_vec}],
                         options={'maxiter': 100, 'ftol': 1e-8})
    m_local = constraint_vec(res_local.x)
    usa_slsqp = (res_local.success and np.all(m_local > -1e-4)
                 and obj_smooth(res_local.x) <= obj_smooth(res.x) * 1.02)
    x = res_local.x if usa_slsqp else res.x
    return desglose(x), usa_slsqp


_DIAG_DUMMY = None

def diagnostico_dummy():
    """Diagnostico de una config trivial, solo para dimensionar el vector
    de restricciones en ramas de fallo (se computa una unica vez)."""
    global _DIAG_DUMMY
    if _DIAG_DUMMY is None:
        _DIAG_DUMMY = diagnostico_completo(30.0, 20.0, 12.0, 8.0, 0.15, 0.40, 6.0, ne=4)
    return _DIAG_DUMMY


# ---------------- verificacion no lineal (A3) ----------------

def verificar_no_lineal(alpha, L, L1, b, h, s):
    fr, _ = build_gable(alpha, L, L1, b, h, q_kgm=0.0, covering_kgm2=COVER,
                        s_trib=s, water_depth_m=D_WATER, wind_uplift_kgm2=0.0,
                        ne_incl=10, ne_cent=10, support='pinned')
    ndof = 3 * len(fr.nodes)
    X0, elems = precompute_elements(fr)
    lam_lineal, _ = fr.buckling_analysis()
    history, _ = solve_nonlinear_path(X0, elems, fr.F.copy(), fr.free, ndof,
                                      lambda_target=1.25 * lam_lineal,
                                      n_steps=70, verbose=False)
    lam_bif = None
    for (l0, d0, e0), (l1, d1, e1) in zip(history[:-1], history[1:]):
        if e0 > 0 and e1 <= 0:
            lam_bif = refine_bifurcation(X0, elems, fr.F.copy(), fr.free, ndof, l0, d0, l1, d1)
            break
    return lam_lineal, lam_bif


def periodo_rayleigh(alpha, L, L1, b, h, s):
    """Periodo fundamental lateral por Rayleigh (control de la meseta C=2.5),
    reutilizando estimate_period() de sismo_E030.py."""
    try:
        from sismo_E030 import estimate_period
        T, _, _ = estimate_period(alpha, L, L1, b, h, COVER, s, ne=20)
        return T
    except Exception:
        return None


# ---------------- reporte ----------------

def restricciones_activas(m, nombres):
    return ','.join(n for n, v in zip(nombres, m) if v < TOL_ACTIVA) or '(ninguna)'


def fila_csv(D, formulacion, alpha, L, L1, b, h, s, W, diag, extras=None):
    r, h1 = diag['r_agua'], diag['h1_agua']
    rS, h1S = diag['r_sismo'], diag['h1_sismo']
    row = dict(D_m=D, formulacion=formulacion,
               alpha_deg=round(alpha, 2), rise_m=round(L * np.sin(np.radians(alpha)), 3),
               L_m=round(L, 3), L1_m=round(L1, 3),
               b_mm=round(b * 1000, 1), h_mm=round(h * 1000, 1), s_m=round(s, 3),
               n_vigas=round(np.pi * D / s, 1),
               W_kg=round(W, 0), W_kgm2=round(W / (np.pi * (D / 2) ** 2), 2),
               sigma_MPa=round(r['sigma'] / 1e6, 2), FS_sigma=round(SY / r['sigma'], 3),
               lam_lineal=round(r['lam'], 3), Cp=round(r['Cp'], 4),
               defl_mm=round(r['defl'] * 1000, 2), defl_lim_mm=round(r['defl_lim'] * 1000, 1),
               U_h1_agua=round(h1['U'], 4), PrPc_agua=round(h1['Pr_Pc'], 4),
               MrMc_agua=round(h1['Mr_Mc'], 4),
               sigma_sismo_MPa=round(rS['sigma'] / 1e6, 2), U_h1_sismo=round(h1S['U'], 4))
    if extras:
        row.update(extras)
    return row


def imprimir_config(tag, D, alpha, L, L1, b, h, s, W, diag, nombres, margenes):
    r, h1 = diag['r_agua'], diag['h1_agua']
    rS, h1S = diag['r_sismo'], diag['h1_sismo']
    print(f"\n  [{tag}] D={D:.0f} m:")
    print(f"    alpha={alpha:.2f} deg (rise={L*np.sin(np.radians(alpha)):.2f} m)  "
          f"L={L:.2f}  L1={L1:.2f}  seccion {b*1000:.0f}x{h*1000:.0f} mm  s={s:.2f} m")
    print(f"    peso = {W:,.0f} kg  ({W/(np.pi*(D/2)**2):.1f} kg/m2 de planta)")
    print(f"    D+agua : sigma={r['sigma']/1e6:6.2f} MPa  lam={r['lam']:6.3f}  "
          f"Cp={r['Cp']:.3f}  flecha={r['defl']*1000:6.1f} mm (lim {r['defl_lim']*1000:.0f})")
    print(f"             H1: Pr/Pc={h1['Pr_Pc']:.3f} Mr/Mc={h1['Mr_Mc']:.3f} U={h1['U']:.3f}")
    print(f"    D+E    : sigma={rS['sigma']/1e6:6.2f} MPa  U={h1S['U']:.3f}")
    print(f"    restricciones activas (margen<{TOL_ACTIVA:.0%}): "
          f"{restricciones_activas(margenes, nombres)}")


def correr_barrido(d_list, de_maxiter, de_popsize):
    print("=" * 78)
    print("P1.1 -- BARRIDO DE OPTIMIZACION DUAL SOBRE LA LUZ D (desacoplada vs acoplada)")
    print("=" * 78)
    print(f"D objetivo: {[f'{d:.0f}' for d in d_list]} m | receta comun: DE(seed={SEED_DE}, "
          f"maxiter={de_maxiter}, popsize={de_popsize}, ne={NE_OPT}) + SLSQP + verif ne={NE_VERIF}")
    print(f"Criterios comunes: sigma_adm={SIGMA_ADM/1e6:.1f} MPa, Cp<={CP_MAX:.3f}, "
          f"flecha<=D/{DEFL_RATIO:.0f}, agua={D_WATER*100:.0f} cm, cobertura={COVER} kg/m2")
    print(f"Solo acoplada: lambda>= {LAM_MIN_LINEAL:.3f} (FS/{LAM_KNOCKDOWN}), H1<=1 en D+agua "
          f"y D+E (k={K_SISMO_PEOR}), sigma_sismo<=adm. Desacoplada: lambda>= {FS:.1f}, sin H1/sismo.")

    filas = []
    resumen = []
    for D in d_list:
        print("\n" + "-" * 78)
        print(f"D = {D:.0f} m")
        print("-" * 78)

        # ---------- formulacion desacoplada ----------
        (alpha, L, L1, b, h, s), slsqp_ok = optimizar(D, margenes_desacoplada,
                                                      de_maxiter, de_popsize)
        diag_d = diagnostico_completo(D, alpha, L, L1, b, h, s, ne=NE_VERIF)
        m_d = margenes_desacoplada(diag_d)
        W_d = peso_total(D, alpha, L, L1, b, h, s)
        print(f"  [SLSQP {'aplicado' if slsqp_ok else 'descartado (se usa DE)'}; "
              f"margen minimo restricciones propias = {m_d.min():+.4f}]")
        imprimir_config("DESACOPLADA", D, alpha, L, L1, b, h, s, W_d, diag_d,
                        NOMBRES_DESACOPLADA, m_d)
        # auditoria a posteriori contra las restricciones acopladas
        h1a, h1s = diag_d['h1_agua']['U'], diag_d['h1_sismo']['U']
        sS = diag_d['r_sismo']['sigma'] / SIGMA_ADM
        print(f"    AUDITORIA acoplada del optimo desacoplado: U_agua={h1a:.3f}  "
              f"U_sismo={h1s:.3f}  sigma_sismo/adm={sS:.3f}  "
              f"-> {'VIOLA la interaccion' if max(h1a, h1s) > 1.0 else 'cumple tambien lo acoplado'}")
        filas.append(fila_csv(D, 'desacoplada', alpha, L, L1, b, h, s, W_d, diag_d,
                              extras=dict(activas=restricciones_activas(m_d, NOMBRES_DESACOPLADA),
                                          lam_bif='', T_rayleigh_s='')))
        cfg_d = dict(alpha=alpha, W=W_d, h=h, U_audit=max(h1a, h1s))

        # ---------- formulacion acoplada ----------
        (alpha, L, L1, b, h, s), slsqp_ok = optimizar(D, margenes_acoplada,
                                                      de_maxiter, de_popsize)
        diag_a = diagnostico_completo(D, alpha, L, L1, b, h, s, ne=NE_VERIF)
        m_a = margenes_acoplada(diag_a)
        W_a = peso_total(D, alpha, L, L1, b, h, s)
        print(f"  [SLSQP {'aplicado' if slsqp_ok else 'descartado (se usa DE)'}; "
              f"margen minimo = {m_a.min():+.4f}]")
        imprimir_config("ACOPLADA", D, alpha, L, L1, b, h, s, W_a, diag_a,
                        NOMBRES_ACOPLADA, m_a)
        if any(abs(h - bb[1]) < 1e-3 or abs(h - bb[0]) < 1e-3 for bb in [BOUNDS[4]]):
            print("    AVISO: el canto h esta en el borde de sus bounds -- ampliar BOUNDS y repetir este D.")

        lam_lin, lam_bif = verificar_no_lineal(alpha, L, L1, b, h, s)
        if lam_bif is not None:
            print(f"    no lineal (A3): lam_bif={lam_bif:.3f} vs lineal={lam_lin:.3f} "
                  f"({(lam_bif/lam_lin-1)*100:+.1f}%)  "
                  f"{'OK >=FS' if lam_bif >= FS*0.99 else 'NO CUMPLE FS no lineal'}")
        else:
            print(f"    no lineal (A3): sin bifurcacion hasta 1.25x lineal ({1.25*lam_lin:.2f}) -- margen amplio")
        T = periodo_rayleigh(alpha, L, L1, b, h, s)
        if T is not None:
            print(f"    periodo Rayleigh T={T:.3f} s ({'meseta C=2.5 valida (T<Tp)' if T < 0.6 else 'REVISAR: T fuera de la meseta S1'})")
        filas.append(fila_csv(D, 'acoplada', alpha, L, L1, b, h, s, W_a, diag_a,
                              extras=dict(activas=restricciones_activas(m_a, NOMBRES_ACOPLADA),
                                          lam_bif=(round(lam_bif, 3) if lam_bif is not None else f'>{1.25*lam_lin:.2f}'),
                                          T_rayleigh_s=(round(T, 3) if T is not None else ''))))

        # ---------- penalizacion del acoplamiento ----------
        dW = (W_a / cfg_d['W'] - 1) * 100
        resumen.append(dict(D=D, W_d=cfg_d['W'], W_a=W_a, dW=dW,
                            alpha_d=cfg_d['alpha'], alpha_a=alpha,
                            h_d=cfg_d['h'], h_a=h, U_audit=cfg_d['U_audit']))
        print(f"\n  >> PENALIZACION DEL ACOPLAMIENTO en D={D:.0f}: peso {cfg_d['W']:,.0f} -> "
              f"{W_a:,.0f} kg ({dW:+.1f}%) | alpha {cfg_d['alpha']:.1f} -> {alpha:.1f} deg | "
              f"canto {cfg_d['h']*1000:.0f} -> {h*1000:.0f} mm | U del desacoplado = {cfg_d['U_audit']:.2f}")

    # ---------------- tabla resumen y CSV ----------------
    print("\n" + "=" * 78)
    print("RESUMEN -- penalizacion de la interaccion acoplada vs la luz D")
    print("=" * 78)
    print(f"{'D(m)':>5} {'W_desac(kg)':>12} {'W_acop(kg)':>12} {'dW(%)':>7} "
          f"{'a_des':>6} {'a_aco':>6} {'h_des':>6} {'h_aco':>6} {'U_audit':>8}")
    for r in resumen:
        print(f"{r['D']:5.0f} {r['W_d']:12,.0f} {r['W_a']:12,.0f} {r['dW']:7.1f} "
              f"{r['alpha_d']:6.1f} {r['alpha_a']:6.1f} {r['h_d']*1000:6.0f} {r['h_a']*1000:6.0f} "
              f"{r['U_audit']:8.2f}")

    os.makedirs(RESULT_DIR, exist_ok=True)
    csv_path = os.path.join(RESULT_DIR, 'p11_barrido_D_dual.csv')
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(filas[0].keys()))
        w.writeheader()
        w.writerows(filas)
    print(f"\nCSV escrito: {os.path.abspath(csv_path)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="P1.1 barrido de optimizacion dual sobre D")
    ap.add_argument('--D', type=float, nargs='+', default=D_LIST_DEF,
                    help="luces objetivo en m (default: 30 40 50 60 70)")
    ap.add_argument('--smoke', action='store_true',
                    help="ajustes reducidos de DE para prueba rapida (NO usar para resultados)")
    args = ap.parse_args()
    if args.smoke:
        correr_barrido(args.D, de_maxiter=15, de_popsize=8)
    else:
        correr_barrido(args.D, de_maxiter=DE_MAXITER, de_popsize=DE_POPSIZE)
