# -*- coding: utf-8 -*-
r"""
p12_mapa_dominio.py
===================================================================
P1.2 -- MAPA DEL DOMINIO FACTIBLE EN EL PLANO (alpha, h) PARA D=50 m
(plan de mejoras para Structures: documento/07_plan_mejoras_structures.md)
-------------------------------------------------------------------
Corte bidimensional del espacio de diseno: b=100 mm, s=12 m y
L1=10.5 m fijos (ambos optimos de P1.1 tienen L1=10.4-10.9 m);
L = (D - L1) / (2 cos alpha) para mantener D=50 m exacto.

En cada punto de la grilla alpha x h se evaluan las restricciones:
  D+agua : sigma<=sigma_adm ; lambda_cr>=FS ; Cp<=1/FS ; flecha<=D/400 ;
           U(H1, AISC F11 Lb=1.5 m) <= 1
  D+E    : sigma_sismo<=sigma_adm ; U_sismo <= 1     (k=0.3938, A2)

El mapa muestra:
  - region INFACTIBLE segun los propios criterios desacoplados (blanco);
  - region factible SEGUN AMBAS formulaciones (azul claro);
  - la "ZONA TRAMPA": factible segun los chequeos desacoplados pero
    PROHIBIDA por la interaccion acoplada (naranja) -- alli cae el
    optimo desacoplado de P1.1;
  - fronteras de cada restriccion + isolineas de peso + ambos optimos.

Salidas:
  resultados/p12_mapa_dominio.npz  (grillas completas, reutilizables)
  figuras/12_design_domain_map.png (figura del manuscrito, en ingles)

Uso:
  python p12_mapa_dominio.py            # grilla completa 41x36 (~min)
  python p12_mapa_dominio.py --coarse   # grilla 11x10 (prueba rapida)
===================================================================
"""
import argparse
import os
import numpy as np

from frame_solver import build_gable, RHO_STEEL
from herramienta_parametrica import ponding_Cp, COVER_DEF
from aisc_h1_ltb import ltb_F11, h1_interaction, LB_CORREA

# ---------------- parametros (identicos a P1.1) ----------------
SY           = 250e6
FS           = 3.0
SIGMA_ADM    = SY / FS
CP_MAX       = 1.0 / FS
DEFL_RATIO   = 400.0
COVER        = COVER_DEF
D_WATER      = 0.05
K_SISMO_PEOR = 0.3938

D_TARGET = 50.0
B_FIJO   = 0.100          # m
S_FIJO   = 12.0           # m
L1_FIJO  = 10.5           # m (corte representativo; optimos P1.1: 10.4-10.9)
NE       = 16

ALPHA_RANGE = (10.0, 30.0)
H_RANGE     = (0.25, 0.60)

HERE = os.path.dirname(os.path.abspath(__file__))
NPZ = os.path.join(HERE, '..', 'resultados', 'p12_mapa_dominio.npz')
FIG = os.path.join(HERE, '..', 'figuras', '12_design_domain_map.png')

# optimos de P1.1 en D=50 (log_p11_barrido_D_dual.txt) para superponer
OPT_DESAC = dict(alpha=15.58, h=0.361, W=191.0)   # t
OPT_ACOP  = dict(alpha=21.06, h=0.413, W=224.3)


def evaluar_punto(alpha, h):
    """Evalua todas las restricciones en un punto (alpha, h) del corte."""
    L = (D_TARGET - L1_FIJO) / (2.0 * np.cos(np.radians(alpha)))
    b = B_FIJO
    ltb = ltb_F11(b, h, Lb=LB_CORREA)

    out = {}
    for tag, (wd, kx) in dict(agua=(D_WATER, 0.0), sismo=(0.0, K_SISMO_PEOR)).items():
        fr, geom = build_gable(alpha, L, L1_FIJO, b, h, q_kgm=0.0,
                               covering_kgm2=COVER, s_trib=S_FIJO,
                               water_depth_m=wd, wind_uplift_kgm2=0.0,
                               seismic_kx=kx, ne_incl=NE, ne_cent=NE,
                               support='pinned')
        mf = fr.member_forces()
        crit = max(mf, key=lambda m: m['sigma'])
        lam, _ = fr.buckling_analysis()
        h1 = h1_interaction(crit['N'], crit['Mmax'], lam, ltb['Mn'], FS_target=FS)
        out[tag] = dict(sigma=crit['sigma'], lam=lam, U=h1['U'],
                        defl=fr.max_vertical_deflection())
        if tag == 'agua':
            out['Cp'] = ponding_Cp(geom['I'], L1_FIJO, S_FIJO)
    W = np.pi * D_TARGET / S_FIJO * RHO_STEEL * (b * h) * (2 * L + L1_FIJO)
    return dict(sigma=out['agua']['sigma'], lam=out['agua']['lam'],
                U_agua=out['agua']['U'], defl=out['agua']['defl'],
                Cp=out['Cp'], sigma_sismo=out['sismo']['sigma'],
                U_sismo=out['sismo']['U'], W=W)


def calcular_grilla(n_alpha, n_h):
    alphas = np.linspace(*ALPHA_RANGE, n_alpha)
    hs = np.linspace(*H_RANGE, n_h)
    campos = ['sigma', 'lam', 'U_agua', 'defl', 'Cp', 'sigma_sismo', 'U_sismo', 'W']
    G = {c: np.full((n_h, n_alpha), np.nan) for c in campos}
    total = n_alpha * n_h
    hecho = 0
    for j, h in enumerate(hs):
        for i, a in enumerate(alphas):
            try:
                r = evaluar_punto(a, h)
                for c in campos:
                    G[c][j, i] = r[c]
            except Exception:
                pass
            hecho += 1
        print(f"  fila h={h*1000:.0f} mm lista ({hecho}/{total})", flush=True)
    return alphas, hs, G


def graficar(alphas, hs, G):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    A, H = np.meshgrid(alphas, hs * 1000)      # h en mm para los ejes
    defl_lim = D_TARGET / DEFL_RATIO

    ok_sigma = G['sigma'] <= SIGMA_ADM
    ok_lam = G['lam'] >= FS
    ok_cp = G['Cp'] <= CP_MAX
    ok_defl = G['defl'] <= defl_lim
    U_max = np.fmax(G['U_agua'], G['U_sismo'])
    ok_h1 = U_max <= 1.0
    ok_sismo = G['sigma_sismo'] <= SIGMA_ADM

    feas_dec = ok_sigma & ok_lam & ok_cp & ok_defl                 # desacoplada
    feas_aco = feas_dec & ok_h1 & ok_sismo                          # acoplada (sin knockdown, frontera λ=3)
    trampa = feas_dec & ~(ok_h1 & ok_sismo)                         # la zona critica

    fig, ax = plt.subplots(figsize=(9.0, 6.6))

    # regiones
    ax.contourf(A, H, feas_aco.astype(float), levels=[0.5, 1.5],
                colors=['#aed6f1'], alpha=0.85)
    cs_tr = ax.contourf(A, H, trampa.astype(float), levels=[0.5, 1.5],
                        colors=['#f5b041'], alpha=0.85)
    if trampa.any():
        ax.contourf(A, H, trampa.astype(float), levels=[0.5, 1.5],
                    colors='none', hatches=['//'])

    # fronteras de restricciones individuales (posiciones de etiqueta manuales
    # para evitar colisiones con los marcadores de los optimos)
    def frontera(Z, nivel, color, estilo, etiqueta, lw=1.8, xy_label=None):
        cs = ax.contour(A, H, Z, levels=[nivel], colors=[color],
                        linestyles=[estilo], linewidths=[lw])
        try:
            if xy_label is not None:
                ax.clabel(cs, fmt={nivel: etiqueta}, fontsize=8, inline=True,
                          manual=[xy_label])
            else:
                ax.clabel(cs, fmt={nivel: etiqueta}, fontsize=8, inline=True)
        except Exception:
            pass

    frontera(G['sigma'] / 1e6, SIGMA_ADM / 1e6, '#c0392b', '-', r'$\sigma=\sigma_{adm}$',
             xy_label=(27.5, 368))
    frontera(G['lam'], FS, '#1e8449', '--', r'$\lambda_{cr}=3$', xy_label=(11.5, 415))
    frontera(G['defl'] * 1000, defl_lim * 1000, '#7d6608', ':', r'$\delta=D/400$',
             xy_label=(16.0, 273))
    frontera(G['Cp'], CP_MAX, '#616a6b', ':', r'$C_p=1/3$', lw=1.2, xy_label=(26.0, 298))
    frontera(U_max, 1.0, '#154360', '-', r'$U_{H1}=1$', lw=2.6, xy_label=(13.0, 468))
    frontera(G['sigma_sismo'] / 1e6, SIGMA_ADM / 1e6, '#884ea0', '-.',
             r'$\sigma_{E}=\sigma_{adm}$', xy_label=(27.5, 455))

    # isolineas de peso (t)
    csW = ax.contour(A, H, G['W'] / 1000, levels=[160, 180, 200, 220, 240, 260, 280],
                     colors='gray', linewidths=0.6, alpha=0.7)
    ax.clabel(csW, fmt='%d t', fontsize=7, inline=True)

    # optimos de P1.1
    ax.plot(OPT_DESAC['alpha'], OPT_DESAC['h'] * 1000, 'o', ms=11, mfc='#c0392b',
            mec='k', zorder=6)
    ax.annotate(f"decoupled optimum\n({OPT_DESAC['W']:.0f} t, $U$=1.52)",
                (OPT_DESAC['alpha'], OPT_DESAC['h'] * 1000),
                textcoords='offset points', xytext=(12, -28), fontsize=9)
    ax.plot(OPT_ACOP['alpha'], OPT_ACOP['h'] * 1000, '*', ms=18, mfc='#1a5276',
            mec='k', zorder=6)
    ax.annotate(f"coupled optimum\n({OPT_ACOP['W']:.0f} t, $U$=1.00)",
                (OPT_ACOP['alpha'], OPT_ACOP['h'] * 1000),
                textcoords='offset points', xytext=(12, 8), fontsize=9)

    # leyenda de regiones
    import matplotlib.patches as mpatches
    ax.legend(handles=[
        mpatches.Patch(fc='#aed6f1', label='Feasible: separate checks AND coupled interaction'),
        mpatches.Patch(fc='#f5b041', hatch='//',
                       label='Deemed safe by separate checks, FORBIDDEN by H1/seismic'),
        mpatches.Patch(fc='white', ec='0.7', label='Infeasible (separate checks)'),
    ], loc='upper left', fontsize=8.5, framealpha=0.95)

    ax.set_xlabel(r'Roof angle $\alpha$ (deg)')
    ax.set_ylabel(r'Section depth $h$ (mm)')
    ax.set_title(f'Design domain for the $D$={D_TARGET:.0f} m gable frame '
                 f'($b$=100 mm, $s$=12 m, $L_1$=10.5 m slice)\n'
                 'Separate strength/stability checks vs coupled axial-flexural interaction',
                 fontsize=10.5)
    fig.tight_layout()
    os.makedirs(os.path.dirname(FIG), exist_ok=True)
    fig.savefig(FIG, dpi=300)
    print(f'Figura escrita: {os.path.abspath(FIG)}')


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument('--coarse', action='store_true', help='grilla reducida (prueba)')
    ap.add_argument('--replot', action='store_true', help='solo regraficar desde el NPZ')
    args = ap.parse_args()

    if args.replot and os.path.exists(NPZ):
        dat = np.load(NPZ)
        alphas, hs = dat['alphas'], dat['hs']
        G = {k: dat[k] for k in dat.files if k not in ('alphas', 'hs')}
    else:
        n_alpha, n_h = (11, 10) if args.coarse else (41, 36)
        print(f"Grilla {n_alpha}x{n_h} en alpha={ALPHA_RANGE}, h={H_RANGE} "
              f"(D={D_TARGET}, b={B_FIJO*1000:.0f} mm, s={S_FIJO}, L1={L1_FIJO})")
        alphas, hs, G = calcular_grilla(n_alpha, n_h)
        os.makedirs(os.path.dirname(NPZ), exist_ok=True)
        np.savez(NPZ, alphas=alphas, hs=hs, **G)
        print(f'NPZ escrito: {os.path.abspath(NPZ)}')
    graficar(alphas, hs, G)
