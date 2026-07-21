# -*- coding: utf-8 -*-
r"""
p21_asd_lrfd.py
===================================================================
P2.1 -- SENSIBILIDAD ASD/LRFD DEL CRITERIO DE INTERACCION H1
(plan de mejoras para Structures: documento/07_plan_mejoras_structures.md)
-------------------------------------------------------------------
La tesis adapta AISC H1 a un FS=3 global (Pr/Pc=FS/lambda, Mr/Mc=
M*FS/Mn) -- una sustitucion metodologica declarada, pero el flanco
mas atacable por un revisor.  Este script responde en dos partes:

(1) RE-EVALUACION NORMATIVA de los 10 optimos de P1.1 con los marcos
    reales de AISC 360-16, sin el FS global:
      ASD : combinaciones D+R (agua) y D+0.7E;  Pc=Pn/1.67, Mc=Mn/1.67
      LRFD: combinaciones 1.2D+1.6R y 1.2D+1.0E; Pc=0.90*Pn, Mc=0.90*Mn
    Pn por AISC E3 (INCLUIDA la transicion inelastica 0.658^(Fy/Fe)),
    con Fe tomado del analisis de autovalores del sistema completo
    bajo la MISMA combinacion factorada (Fe = lambda_cr*|N|/A) -- la
    misma sustitucion sistema-por-miembro que la tesis ya declara,
    ahora con la resistencia nominal del Capitulo E en lugar del
    multiplicador elastico puro.  Mn por F11 (Cb=1, conservador).
    Cargas factoradas construidas EXACTAMENTE en el solver (lineales):
      1.2D  -> q_kgm extra = 0.2*rho*A (peso propio) + 1.2*cobertura
      1.6R  -> lamina de agua * 1.6 (carga lineal en la profundidad)
      1.0E  -> kx = k/1.2 sobre el peso permanente ya factorado 1.2
      0.7E  -> kx = 0.7*k sobre el peso permanente sin factorar
    Sismo horizontal unicamente (consistente con A2; sin componente
    vertical), k=0.3938 (Z4/S2/R=3).

(2) INVARIANCIA DE NIVEL: el hallazgo central no depende del nivel de
    seguridad elegido.  Algebraicamente: si el optimizador desacoplado
    lleva la restriccion de estabilidad a su limite (lambda=FS_t) y el
    miembro critico carga momento, entonces
        U = FS_t/lambda + (8/9)*Mr/Mc = 1 + (8/9)*Mr/Mc > 1
    POR CONSTRUCCION, cualquiera sea FS_t.  Se demuestra numericamente
    repitiendo la optimizacion dual de P1.1 en D=50 con FS_t=1.67
    (nivel ASD): el optimo desacoplado a ese nivel vuelve a violar la
    interaccion evaluada AL MISMO NIVEL.

Salidas:
  resultados/p21_asd_lrfd.csv           (parte 1, todas las combinaciones)
  resultados/log_p21_asd_lrfd.txt      (via tee)

Uso:
  python -u p21_asd_lrfd.py             # partes 1 y 2 (~25-30 min por la parte 2)
  python -u p21_asd_lrfd.py --solo-tabla  # solo parte 1 (~2 min)
===================================================================
"""
import argparse
import csv
import os
import numpy as np

from frame_solver import build_gable, RHO_STEEL
from aisc_h1_ltb import ltb_F11, LB_CORREA

SY           = 250e6
FS_TESIS     = 3.0
COVER        = 12.0
D_WATER      = 0.05
K_SISMO_PEOR = 0.3938

OMEGA_C = 1.67
OMEGA_B = 1.67
PHI_C   = 0.90
PHI_B   = 0.90

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, '..', 'resultados')
CSV_P11 = os.path.join(RES, 'p11_barrido_D_dual.csv')


# ---------------- resistencia nominal E3 ----------------

def pn_E3(Fe, A, Fy=SY):
    """Pn de AISC 360-16 E3 con Fe dado (aqui: del autovalor del sistema)."""
    if Fe <= 0:
        return 0.0
    if Fy / Fe <= 2.25:
        Fcr = 0.658 ** (Fy / Fe) * Fy      # E3-2 (transicion inelastica)
    else:
        Fcr = 0.877 * Fe                   # E3-3 (elastico)
    return Fcr * A


def h1_u(Pr, Pc, Mr, Mc):
    """AISC H1.1 con demandas y capacidades ya en el mismo marco."""
    rp, rm = Pr / Pc, Mr / Mc
    if rp >= 0.2:
        return rp + (8.0 / 9.0) * rm, 'H1-1a'
    return rp / 2.0 + rm, 'H1-1b'


# ---------------- modelos con combinaciones exactas ----------------

def modelo(alpha, L, L1, b, h, s, fD=1.0, fR=0.0, fE=0.0, ne=20):
    """Construye el portico con la combinacion fD*D + fR*R(agua) + fE*E.
    D = peso propio + cobertura; R = agua (lineal en la profundidad);
    E = sismo horizontal k*W_D (kx interno = fE*k/fD porque el solver
    aplica kx sobre el peso permanente YA factorado por fD)."""
    A = b * h
    q_extra = (fD - 1.0) * RHO_STEEL * A          # kg/m (resto del peso propio)
    kx = (fE * K_SISMO_PEOR / fD) if fE else 0.0
    fr, geom = build_gable(alpha, L, L1, b, h, q_kgm=q_extra,
                           covering_kgm2=fD * COVER, s_trib=s,
                           water_depth_m=fR * D_WATER, wind_uplift_kgm2=0.0,
                           seismic_kx=kx, ne_incl=ne, ne_cent=ne,
                           support='pinned')
    mf = fr.member_forces()
    crit = max(mf, key=lambda m: m['sigma'])
    lam, _ = fr.buckling_analysis()
    return dict(N=abs(crit['N']), M=abs(crit['Mmax']), sigma=crit['sigma'], lam=lam)


def evaluar_marcos(alpha, L, L1, b, h, s):
    """U bajo el metodo de la tesis (FS=3), ASD y LRFD, peor combinacion."""
    A = b * h
    ltb = ltb_F11(b, h, Lb=LB_CORREA)
    Mn = ltb['Mn']
    out = {}

    # --- referencia tesis (FS=3): D+R y D+E de servicio ---
    for tag, (fD, fR, fE) in dict(R=(1, 1, 0), E=(1, 0, 1)).items():
        r = modelo(alpha, L, L1, b, h, s, fD, fR, fE)
        U, eq = h1_u(FS_TESIS / r['lam'] * 1.0, 1.0, abs(r['M']) * FS_TESIS / Mn, 1.0)
        out[f'U_fs3_{tag}'] = U
    # --- ASD: D+R, D+0.7E ---
    for tag, (fD, fR, fE) in dict(R=(1, 1, 0), E=(1, 0, 0.7)).items():
        r = modelo(alpha, L, L1, b, h, s, fD, fR, fE)
        Fe = r['lam'] * r['N'] / A
        Pn = pn_E3(Fe, A)
        U, eq = h1_u(r['N'], Pn / OMEGA_C, r['M'], Mn / OMEGA_B)
        out[f'U_asd_{tag}'] = U
    # --- LRFD: 1.2D+1.6R, 1.2D+1.0E ---
    for tag, (fD, fR, fE) in dict(R=(1.2, 1.6, 0), E=(1.2, 0, 1.0)).items():
        r = modelo(alpha, L, L1, b, h, s, fD, fR, fE)
        Fe = r['lam'] * r['N'] / A
        Pn = pn_E3(Fe, A)
        U, eq = h1_u(r['N'], PHI_C * Pn, r['M'], PHI_B * Mn)
        out[f'U_lrfd_{tag}'] = U

    out['U_fs3'] = max(out['U_fs3_R'], out['U_fs3_E'])
    out['U_asd'] = max(out['U_asd_R'], out['U_asd_E'])
    out['U_lrfd'] = max(out['U_lrfd_R'], out['U_lrfd_E'])
    return out


# ---------------- parte 1: tabla sobre los optimos de P1.1 ----------------

def parte1():
    print("=" * 78)
    print("(1) RE-EVALUACION ASD/LRFD DE LOS 10 OPTIMOS DE P1.1")
    print("=" * 78)
    print("Pn por AISC E3 (Fe del autovalor del sistema, transicion inelastica incluida);")
    print("Mn por F11 (Cb=1). ASD: D+R, D+0.7E, Omega=1.67. LRFD: 1.2D+1.6R, 1.2D+1.0E, phi=0.90.")
    print(f"\n{'D':>4} {'formulacion':>12} | {'U_FS3':>6} | {'U_ASD':>6} {'ok?':>4} | "
          f"{'U_LRFD':>6} {'ok?':>4}")
    print("-" * 60)
    filas = []
    with open(CSV_P11, encoding='utf-8') as f:
        for row in csv.DictReader(f):
            alpha, L, L1 = float(row['alpha_deg']), float(row['L_m']), float(row['L1_m'])
            b, h, s = float(row['b_mm']) / 1000, float(row['h_mm']) / 1000, float(row['s_m'])
            D, form = float(row['D_m']), row['formulacion']
            u = evaluar_marcos(alpha, L, L1, b, h, s)
            print(f"{D:4.0f} {form:>12} | {u['U_fs3']:6.3f} | {u['U_asd']:6.3f} "
                  f"{'si' if u['U_asd'] <= 1 else 'NO':>4} | {u['U_lrfd']:6.3f} "
                  f"{'si' if u['U_lrfd'] <= 1 else 'NO':>4}")
            filas.append(dict(D_m=D, formulacion=form,
                              **{k: round(v, 4) for k, v in u.items()}))
    path = os.path.join(RES, 'p21_asd_lrfd.csv')
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(filas[0].keys()))
        w.writeheader(); w.writerows(filas)
    print(f"\nCSV: {os.path.abspath(path)}")


# ---------------- parte 2: invariancia de nivel (FS=1.67, D=50) ----------------

def parte2():
    import p11_barrido_D_dual as p11

    FS_T = 1.67
    print("\n" + "=" * 78)
    print(f"(2) INVARIANCIA DE NIVEL: optimizacion dual en D=50 m con FS_t={FS_T} (nivel ASD)")
    print("=" * 78)
    print("Argumento algebraico: si el optimo desacoplado activa lambda=FS_t y el miembro")
    print("critico carga momento, U = FS_t/lambda + (8/9)Mr/Mc = 1 + (8/9)Mr/Mc > 1")
    print("POR CONSTRUCCION, independiente del nivel FS_t. Verificacion numerica:")

    # reconfigurar el modulo P1.1 al nivel FS_t (funciones leen globals en runtime)
    p11.FS = FS_T
    p11.SIGMA_ADM = SY / FS_T
    p11.CP_MAX = 1.0 / FS_T
    p11.LAM_MIN_LINEAL = FS_T / p11.LAM_KNOCKDOWN

    D = 50.0
    for nombre, margenes in [('DESACOPLADA', p11.margenes_desacoplada),
                             ('ACOPLADA', p11.margenes_acoplada)]:
        (alpha, L, L1, b, h, s), _ = p11.optimizar(D, margenes)
        diag = p11.diagnostico_completo(D, alpha, L, L1, b, h, s, ne=20)
        W = p11.peso_total(D, alpha, L, L1, b, h, s)
        r, h1 = diag['r_agua'], diag['h1_agua']
        h1S = diag['h1_sismo']
        # OJO: diagnostico_completo llama h1_interaction con FS_target=p11.FS (=1.67)
        print(f"\n  [{nombre} @ FS_t={FS_T}] alpha={alpha:.2f} deg  seccion "
              f"{b*1000:.0f}x{h*1000:.0f} mm  s={s:.2f}  peso={W:,.0f} kg")
        print(f"    sigma={r['sigma']/1e6:.2f} MPa (adm {SY/FS_T/1e6:.1f})  "
              f"lam={r['lam']:.3f} (min {FS_T})  "
              f"U@FS_t: agua={h1['U']:.3f} sismo={h1S['U']:.3f}")
        # y ademas la evaluacion ASD normativa completa del mismo optimo
        u = evaluar_marcos(alpha, L, L1, b, h, s)
        print(f"    evaluacion ASD normativa (E3+Omega): U_ASD={u['U_asd']:.3f} "
              f"{'<=1 OK' if u['U_asd'] <= 1 else '>1 VIOLA'}")

    # restaurar (por si el modulo se reusa en el mismo proceso)
    p11.FS = 3.0
    p11.SIGMA_ADM = SY / 3.0
    p11.CP_MAX = 1.0 / 3.0
    p11.LAM_MIN_LINEAL = 3.0 / p11.LAM_KNOCKDOWN


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument('--solo-tabla', action='store_true', help='solo la parte 1')
    args = ap.parse_args()
    parte1()
    if not args.solo_tabla:
        parte2()
    print("\nFIN.")
