# -*- coding: utf-8 -*-
r"""
sismo_E030.py
===================================================================
FRENTE A2 - CARGA SISMICA PSEUDO-ESTATICA (NORMA E.030, PERU)
-------------------------------------------------------------------
Anade al modelo verificado del portico a dos aguas una fuerza sismica
horizontal pseudo-estatica, mediante el metodo estatico de E.030:

    V = (Z * U * C * S / R) * P

y evalua la combinacion D+E (permanente + sismo, SIN agua ni viento:
son eventos extremos que no se superponen) frente a los mismos
estados limite ya usados en el resto del estudio (sigma<=sigma_adm,
lambda_cr>=FS), para determinar si el sismo GOBIERNA frente a la
combinacion gravitatoria+agua ya optimizada en diseno_FS3.py.

Coeficiente sismico k = Z*U*C*S/R.  Se aplica como carga distribuida
horizontal proporcional al peso PERMANENTE de cada miembro (ver
frame_solver.build_gable, parametro seismic_kx), es decir, PROPORCIONAL
A LA MASA -equivalente a un patron de fuerzas laterales consistente
con un techo de masa uniformemente distribuida.

Periodo fundamental T: en vez de una formula empirica de edificios
(T=hn/Ct, pensada para edificaciones aporticadas de varios niveles,
no aplicable a una cubierta de un solo tramo), se estima con el
METODO DE RAYLEIGH usando la propia rigidez lateral verificada del
modelo: se aplica un patron de fuerzas horizontales proporcional al
peso de cada nodo (F_i = w_i) y se mide el desplazamiento horizontal
resultante delta_i, con

    T = 2*pi* sqrt( sum(w_i * delta_i^2) / (g * sum(w_i * delta_i)) )

ALCANCE Y ADVERTENCIA: el estudio es GENERICO/ANONIMO (no se fija una
ubicacion real); por eso Z, S y R se PARAMETRIZAN y se reporta un
rango en vez de un unico valor (ver plan maestro, frente A2). Los
valores de Z, S, Tp, TL y R0 se toman de la tabla de E.030-2018 tal
como se recuerdan en esta sesion de trabajo; ANTES DE USARSE EN UN
PROYECTO REAL deben verificarse contra el texto vigente de la norma.
La clasificacion del sistema estructural (R0) de un portico a dos
aguas de tres tramos con apoyos articulados y nudos de cumbrera
rigidos NO corresponde a ninguna categoria tabulada explicitamente
en E.030 (no es un portico a momento diseniado para ductilidad ni un
arriostre); se adopta un valor conservador R0=3 ("sistema no
clasificado explicitamente") como caso base, con R0=4 como
sensibilidad optimista, y se deja constancia de que en un proyecto
real esta clasificacion la debe justificar el ingeniero responsable.
===================================================================
"""
import numpy as np

from frame_solver import build_gable, RHO_STEEL, G_ACC
from herramienta_parametrica import COVER_DEF

# ---------------- Tabla N1 E.030-2018: factor de zona Z ------------
Z_TABLE = {'Z1': 0.10, 'Z2': 0.25, 'Z3': 0.35, 'Z4': 0.45}

# ---------------- Tabla N3 E.030-2018: factor de suelo S ------------
# (zona, perfil) -> S.  S0=roca dura, S1=roca/suelo muy rigido,
# S2=suelo intermedio, S3=suelo blando.
S_TABLE = {
    ('Z4', 'S0'): 0.80, ('Z4', 'S1'): 1.00, ('Z4', 'S2'): 1.05, ('Z4', 'S3'): 1.10,
    ('Z3', 'S0'): 0.80, ('Z3', 'S1'): 1.00, ('Z3', 'S2'): 1.15, ('Z3', 'S3'): 1.20,
    ('Z2', 'S0'): 0.80, ('Z2', 'S1'): 1.00, ('Z2', 'S2'): 1.20, ('Z2', 'S3'): 1.40,
    ('Z1', 'S0'): 0.80, ('Z1', 'S1'): 1.00, ('Z1', 'S2'): 1.60, ('Z1', 'S3'): 2.00,
}

# ---------------- Tabla N4 E.030-2018: periodos Tp, TL por perfil ---
TP_TL = {'S0': (0.3, 3.0), 'S1': (0.4, 2.5), 'S2': (0.6, 2.0), 'S3': (1.0, 1.6)}

U_CATEGORIA_C = 1.0     # Tabla N5: edificacion comun (categoria C)


def factor_C(T, perfil):
    """Factor de amplificacion sismica C (E.030, art. 2.5)."""
    Tp, TL = TP_TL[perfil]
    if T <= Tp:
        return 2.5
    elif T <= TL:
        return 2.5 * Tp / T
    else:
        return 2.5 * Tp * TL / T ** 2


# ------------------------------------------------------------------
def estimate_period(alpha, L, L1, b, h, cover, s, ne=20):
    """Periodo fundamental por el metodo de Rayleigh, usando la rigidez
    lateral del propio modelo verificado (sin formula empirica de
    edificios)."""
    # (a) modelo con la carga permanente real -> pesos nodales lumped
    fr, geom = build_gable(alpha, L, L1, b, h, q_kgm=0.0, covering_kgm2=cover,
                           s_trib=s, water_depth_m=0.0, wind_uplift_kgm2=0.0,
                           ne_incl=ne, ne_cent=ne, support='pinned')
    nn = len(fr.nodes)
    w = np.zeros(nn)
    for cache in fr._elem_cache:
        qy = cache['el']['q'][1]          # N/m (negativo, hacia abajo)
        Le = cache['Le']
        wt = abs(qy) * Le / 2.0            # lumping consistente en los 2 nodos
        n1, n2 = cache['el']['n1'], cache['el']['n2']
        w[n1] += wt
        w[n2] += wt
    W_total = w.sum()

    # (b) modelo "limpio" (sin carga distribuida) con el patron lateral F_i=w_i
    fr2, _ = build_gable(alpha, L, L1, b, h, q_kgm=0.0, covering_kgm2=0.0,
                         s_trib=s, water_depth_m=0.0, wind_uplift_kgm2=0.0,
                         self_weight=False, ne_incl=ne, ne_cent=ne, support='pinned')
    fr2.nodal_loads = {i: (float(w[i]), 0.0, 0.0) for i in range(nn)}
    fr2.solve()
    delta = fr2.d[0::3]                   # desplazamiento horizontal (ux) por nodo

    num = np.sum(w * delta ** 2)
    den = G_ACC * np.sum(w * delta)
    T = 2 * np.pi * np.sqrt(num / den)
    return T, W_total, delta


# ------------------------------------------------------------------
def evaluar_sismo(alpha, L, L1, b, h, cover, s, k_seismic, ne=20):
    """Evalua la combinacion D+E (permanente + sismo horizontal
    pseudo-estatico, sin agua ni viento) con el coeficiente sismico
    k = Z*U*C*S/R."""
    fr, geom = build_gable(alpha, L, L1, b, h, q_kgm=0.0, covering_kgm2=cover,
                           s_trib=s, water_depth_m=0.0, wind_uplift_kgm2=0.0,
                           seismic_kx=k_seismic, ne_incl=ne, ne_cent=ne,
                           support='pinned')
    defl = fr.max_vertical_deflection()
    sigma = max(m['sigma'] for m in fr.member_forces())
    lam, _ = fr.buckling_analysis()
    return dict(defl=defl, sigma=sigma, lam=lam)


# ------------------------------------------------------------------
if __name__ == "__main__":
    # Configuracion segura FS>=3 de OE4 (D=50 m; ver log_diseno_FS3_D50.txt)
    alpha, L, L1 = 15.5, 20.35, 10.78
    b, h = 0.100, 0.361
    s = 12.0
    cover = COVER_DEF
    SY = 250e6
    FS = 3.0
    SIGMA_ADM = SY / FS

    print("=" * 74)
    print("FRENTE A2 - CARGA SISMICA E.030 SOBRE LA CONFIGURACION SEGURA (D=50 m)")
    print("=" * 74)

    T, W_total, delta = estimate_period(alpha, L, L1, b, h, cover, s)
    print(f"\nPeso permanente participante (autopeso+cobertura) W = {W_total/1000:.1f} kN")
    print(f"Periodo fundamental (Rayleigh, rigidez lateral propia) T = {T:.3f} s")

    print("\nReferencia (gravitatoria+agua, ya reportada en OE4):")
    print(f"    sigma = 83.36 MPa (FS=3.00)   lambda_cr = 3.002   (log_diseno_FS3_D50.txt)")

    print("\n" + "-" * 74)
    print(f"{'Zona':>5} {'Z':>5} {'Perfil':>7} {'S':>5} {'C':>6} {'R':>4} "
          f"{'k=ZUCS/R':>9} {'sigma(MPa)':>11} {'FS_sigma':>9} {'lambda_cr':>10} {'GOBIERNA?':>10}")
    print("-" * 74)

    resultados = []
    for zona in ('Z2', 'Z3', 'Z4'):
        Z = Z_TABLE[zona]
        for perfil in ('S1', 'S2'):
            S = S_TABLE[(zona, perfil)]
            C = factor_C(T, perfil)
            for R in (3.0, 4.0):
                k = Z * U_CATEGORIA_C * C * S / R
                r = evaluar_sismo(alpha, L, L1, b, h, cover, s, k)
                fs_sigma = SY / r['sigma']
                gobierna = (r['sigma'] > SIGMA_ADM * 1.001) or (r['lam'] < FS * 0.999)
                resultados.append(dict(zona=zona, perfil=perfil, R=R, k=k, **r,
                                       fs_sigma=fs_sigma, gobierna=gobierna))
                print(f"{zona:>5} {Z:>5.2f} {perfil:>7} {S:>5.2f} {C:>6.3f} {R:>4.0f} "
                      f"{k:>9.4f} {r['sigma']/1e6:>11.2f} {fs_sigma:>9.2f} {r['lam']:>10.3f} "
                      f"{'SI' if gobierna else 'no':>10}")

    n_gob = sum(1 for r in resultados if r['gobierna'])
    print("-" * 74)
    print(f"\nCasos evaluados: {len(resultados)}.  Casos donde el sismo GOBIERNA "
          f"(supera la combinacion gravitatoria+agua): {n_gob}.")
    if n_gob == 0:
        print("-> El sismo NO gobierna en ninguna de las combinaciones Z/S/R evaluadas:")
        print("   la combinacion gravitatoria+agua (OE4) sigue siendo la mas exigente")
        print("   para esta configuracion generica de D=50 m.")
    else:
        peor = max(resultados, key=lambda r: r['sigma'] if r['gobierna'] else -1)
        print(f"-> Peor caso: zona {peor['zona']}, perfil {peor['perfil']}, R={peor['R']:.0f}, "
              f"k={peor['k']:.4f}: sigma={peor['sigma']/1e6:.2f} MPa, lambda_cr={peor['lam']:.3f}")

    print("\nFIN.")
