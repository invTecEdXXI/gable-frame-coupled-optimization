# -*- coding: utf-8 -*-
r"""
p13_barrido_peralte_U.py
===================================================================
P1.3 -- INDICE DE INTERACCION U COMO FUNCION CONTINUA DEL PERALTE
(plan de mejoras para Structures: documento/07_plan_mejoras_structures.md)
-------------------------------------------------------------------
Dos entregables:

(1) TABLA FORENSE EXTENDIDA: el barrido de estabilidad de
    `forense_trujillo.py` (D=50, L1=8, seccion 120x200, cobertura sola,
    16 vs 11 apoyos, f=2..10 m) ampliado con sigma y U(H1) -- las
    columnas que el log historico no tenia.  CSV: p13_forense_U.csv.

(2) FIGURA CONTINUA U vs PERALTE para las dos secciones optimas de
    P1.1 en D=50 m (corte b=100 mm, s=12 m, L1=10.5 m, como P1.2),
    combinacion de diseno D+agua y auditoria D+E:

      h=361 mm (optimo DESACOPLADO): para todo peralte que aprueba
        sigma y lambda por separado, U>1 -- subir el peralte NO
        rescata a la seccion desacoplada; hay que crecer el canto.
      h=413 mm (optimo ACOPLADO): U<=1 recien a partir de f~7.5 m
        (f/D~0.15) -- el peralte minimo del cumplimiento acoplado.

    Version continua y 1D del hallazgo A4.  Figura:
    figuras/13_interaction_vs_rise.png  |  CSV: p13_interaccion_vs_f.csv

Uso:  python p13_barrido_peralte_U.py
===================================================================
"""
import csv
import os
import numpy as np

from frame_solver import build_gable
from herramienta_parametrica import ponding_Cp, COVER_DEF
from aisc_h1_ltb import ltb_F11, h1_interaction, LB_CORREA

SY           = 250e6
FS           = 3.0
SIGMA_ADM    = SY / FS
DEFL_RATIO   = 400.0
COVER        = COVER_DEF
D_WATER      = 0.05
K_SISMO_PEOR = 0.3938
D_TARGET     = 50.0

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, '..', 'resultados')
FIGDIR = os.path.join(HERE, '..', 'figuras')


def analizar(alpha, L, L1, b, h, s, water_d=0.0, kx=0.0, ne=16):
    """sigma, lambda, N, M, U(H1) de una configuracion bajo una combinacion."""
    fr, geom = build_gable(alpha, L, L1, b, h, q_kgm=0.0, covering_kgm2=COVER,
                           s_trib=s, water_depth_m=water_d, wind_uplift_kgm2=0.0,
                           seismic_kx=kx, ne_incl=ne, ne_cent=ne, support='pinned')
    mf = fr.member_forces()
    crit = max(mf, key=lambda m: m['sigma'])
    lam, _ = fr.buckling_analysis()
    ltb = ltb_F11(b, h, Lb=LB_CORREA)
    h1 = h1_interaction(crit['N'], crit['Mmax'], lam, ltb['Mn'], FS_target=FS)
    return dict(sigma=crit['sigma'], lam=lam, N=crit['N'], M=crit['Mmax'],
                U=h1['U'], defl=fr.max_vertical_deflection())


# ================================================================
# (1) tabla forense extendida (config de forense_trujillo.py)
# ================================================================

def tabla_forense():
    L1, B, H = 8.0, 0.12, 0.20
    s16 = np.pi * D_TARGET / 16
    s11 = np.pi * D_TARGET / 11

    def geom_f(f):
        proj = (D_TARGET - L1) / 2.0
        return np.degrees(np.arctan2(f, proj)), float(np.hypot(proj, f))

    print("=" * 74)
    print("(1) BARRIDO FORENSE EXTENDIDO -- D=50, L1=8, 120x200, cobertura sola")
    print("    (mismas corridas que log_forense_estabilidad.txt + sigma y U nuevos)")
    print("=" * 74)
    print(f"  {'f(m)':>4} {'alpha':>6} | {'lam16':>6} {'sig16':>7} {'U16':>6} "
          f"| {'lam11':>6} {'sig11':>7} {'U11':>6}")
    filas = []
    for f in [2, 3, 4, 5, 6, 8, 10]:
        a, L = geom_f(f)
        r16 = analizar(a, L, L1, B, H, s16, ne=14)
        r11 = analizar(a, L, L1, B, H, s11, ne=14)
        print(f"  {f:>4} {a:>6.1f} | {r16['lam']:>6.2f} {r16['sigma']/1e6:>7.1f} "
              f"{r16['U']:>6.2f} | {r11['lam']:>6.2f} {r11['sigma']/1e6:>7.1f} {r11['U']:>6.2f}")
        filas.append(dict(f_m=f, alpha_deg=round(a, 2),
                          lam_16=round(r16['lam'], 3), sigma_16_MPa=round(r16['sigma']/1e6, 2),
                          U_16=round(r16['U'], 3),
                          lam_11=round(r11['lam'], 3), sigma_11_MPa=round(r11['sigma']/1e6, 2),
                          U_11=round(r11['U'], 3)))
    path = os.path.join(RES, 'p13_forense_U.csv')
    with open(path, 'w', newline='', encoding='utf-8') as fcsv:
        w = csv.DictWriter(fcsv, fieldnames=list(filas[0].keys()))
        w.writeheader(); w.writerows(filas)
    print(f"  CSV: {os.path.abspath(path)}")


# ================================================================
# (2) U vs peralte continuo para las secciones optimas de P1.1
# ================================================================

B_FIJO, S_FIJO, L1_FIJO = 0.100, 12.0, 10.5
SECCIONES = [
    dict(h=0.361, tag='decoupled-optimal section (h=361 mm)', color='#c0392b',
         f_dis=5.45, nota='decoupled design rise'),
    dict(h=0.413, tag='coupled-optimal section (h=413 mm)', color='#1a5276',
         f_dis=7.59, nota='coupled design rise'),
]


def barrido_continuo():
    print("\n" + "=" * 74)
    print("(2) U(H1), sigma y lambda vs PERALTE -- secciones optimas P1.1 "
          f"(b=100, s=12, L1={L1_FIJO}, D+agua y D+E)")
    print("=" * 74)
    fs = np.linspace(2.0, 12.0, 41)
    proj = (D_TARGET - L1_FIJO) / 2.0
    datos = {}
    filas = []
    for sec in SECCIONES:
        h = sec['h']
        lam_v, sig_v, U_agua_v, U_sismo_v = [], [], [], []
        for f in fs:
            a = np.degrees(np.arctan2(f, proj))
            L = float(np.hypot(proj, f))
            ra = analizar(a, L, L1_FIJO, B_FIJO, h, S_FIJO, water_d=D_WATER)
            rs = analizar(a, L, L1_FIJO, B_FIJO, h, S_FIJO, kx=K_SISMO_PEOR)
            lam_v.append(ra['lam']); sig_v.append(ra['sigma'])
            U_agua_v.append(ra['U']); U_sismo_v.append(rs['U'])
            filas.append(dict(h_mm=round(h*1000), f_m=round(f, 3),
                              alpha_deg=round(a, 2), lam=round(ra['lam'], 3),
                              sigma_MPa=round(ra['sigma']/1e6, 2),
                              U_agua=round(ra['U'], 4), U_sismo=round(rs['U'], 4),
                              sigma_sismo_MPa=round(rs['sigma']/1e6, 2)))
        datos[h] = dict(lam=np.array(lam_v), sig=np.array(sig_v),
                        U_agua=np.array(U_agua_v), U_sismo=np.array(U_sismo_v))
        Umax = np.maximum(datos[h]['U_agua'], datos[h]['U_sismo'])
        cruces = fs[Umax <= 1.0]
        print(f"  h={h*1000:.0f} mm: U_max minimo={Umax.min():.3f} en f={fs[Umax.argmin()]:.1f} m; "
              + (f"U<=1 desde f={cruces.min():.2f} m (f/D={cruces.min()/D_TARGET:.3f})"
                 if len(cruces) else "U>1 EN TODO el rango de peralte"))

    path = os.path.join(RES, 'p13_interaccion_vs_f.csv')
    with open(path, 'w', newline='', encoding='utf-8') as fcsv:
        w = csv.DictWriter(fcsv, fieldnames=list(filas[0].keys()))
        w.writeheader(); w.writerows(filas)
    print(f"  CSV: {os.path.abspath(path)}")
    return fs, datos


def graficar(fs, datos):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axs = plt.subplots(1, 2, figsize=(11.5, 5.0), sharex=True)

    # (a) lambda vs f
    ax = axs[0]
    for sec in SECCIONES:
        d = datos[sec['h']]
        ax.plot(fs, d['lam'], '-', color=sec['color'], lw=2, label=sec['tag'])
    ax.axhline(FS, color='k', ls='--', lw=1.2)
    ax.text(2.2, FS*1.05, f'required $\\lambda_{{cr}}\\geq{FS:.0f}$', fontsize=8.5)
    ax.set_xlabel('Rise $f$ (m)')
    ax.set_ylabel('Linear buckling factor $\\lambda_{cr}$')
    ax.set_title('(a) Eigenvalue buckling check passes early', fontsize=10)
    ax.legend(fontsize=8.5); ax.grid(alpha=0.3)

    # (b) demand/capacity: sigma ratio (fina) y U_max (gruesa)
    ax = axs[1]
    for sec in SECCIONES:
        d = datos[sec['h']]
        Umax = np.maximum(d['U_agua'], d['U_sismo'])
        ax.plot(fs, d['sig'] / SIGMA_ADM, ':', color=sec['color'], lw=1.4,
                label=f"$\\sigma/\\sigma_{{adm}}$  ({sec['h']*1000:.0f} mm)")
        ax.plot(fs, Umax, '-', color=sec['color'], lw=2.4,
                label=f"$U_{{H1}}$ (worst case)  ({sec['h']*1000:.0f} mm)")
        ax.plot(sec['f_dis'], np.interp(sec['f_dis'], fs, Umax), 'o' if sec['h'] < 0.4 else '*',
                ms=11 if sec['h'] < 0.4 else 16, mfc=sec['color'], mec='k', zorder=6)
    ax.axhline(1.0, color='k', ls='--', lw=1.2)
    ax.text(2.2, 1.03, 'limit = 1.0', fontsize=8.5)
    ax.set_xlabel('Rise $f$ (m)')
    ax.set_ylabel('Demand-to-capacity ratio')
    ax.set_ylim(0.3, 2.6)
    ax.set_title('(b) No rise rescues the decoupled section from H1', fontsize=10)
    ax.legend(fontsize=8, ncol=1)
    ax.grid(alpha=0.3)

    fig.suptitle(f'Interaction index vs rise, $D$={D_TARGET:.0f} m '
                 f'($b$=100 mm, $s$=12 m, $L_1$={L1_FIJO} m; markers = design rises from the dual sweep)',
                 fontsize=10.5)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = os.path.join(FIGDIR, '13_interaction_vs_rise.png')
    fig.savefig(out, dpi=300)
    print(f'  Figura: {os.path.abspath(out)}')


if __name__ == "__main__":
    os.makedirs(RES, exist_ok=True)
    os.makedirs(FIGDIR, exist_ok=True)
    tabla_forense()
    fs, datos = barrido_continuo()
    graficar(fs, datos)
