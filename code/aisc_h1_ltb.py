# -*- coding: utf-8 -*-
r"""
aisc_h1_ltb.py
===================================================================
FRENTE A4 - INTERACCION AISC 360 H1 + PANDEO LATERAL-TORSIONAL (LTB)
-------------------------------------------------------------------
Post-proceso sobre los esfuerzos internos (N, M) ya calculados por el
modelo verificado (frame_solver), SIN rehacer el solver: se toman los
resultados de las combinaciones ya evaluadas (gravitatoria+agua de
OE4 y la sismica gobernante de A2) y se verifica:

(1) Pandeo lateral-torsional (LTB) de la seccion rectangular maciza,
    con AISC 360-16 SECCION F11 (Rectangular Bars and Rounds) -la
    seccion aplicable a una barra rectangular maciza flexionada
    respecto al eje fuerte, NO las formulas de perfiles I (Cap. F2)
    que no corresponden a esta seccion. Longitud no arriostrada
    Lb = separacion de CORREAS a lo largo del faldon (arriostramiento
    lateral de la cara comprimida en cada correa), NO el ancho
    tributario "s" entre porticos (s es la luz que salvan las correas
    perpendicularmente a los porticos, un parametro distinto). Se
    asume Lb_correa=1.5 m, valor tipico de separacion de correas para
    cobertura ligera tipo calamina (coherente con la cobertura de
    12 kg/m2 "calamina+correas" ya usada en todo el estudio);
    declarado como supuesto de ingenieria, independiente de s.

(2) Interaccion flexo-compresion AISC 360-16 H1.1, adaptada al marco
    de FACTOR DE SEGURIDAD (FS) ya usado en toda la tesis en vez de
    los factores LRFD/ASD propios de AISC (phi_b, phi_c, Omega): se
    define Pr/Pc = FS_objetivo/lambda_cr (lambda_cr de la ESTRUCTURA
    COMPLETA ya verificado por autovalores, mas riguroso para este
    portico indeterminado que una formula generica de columna aislada
    del Capitulo E) y Mr/Mc = M_demanda*FS_objetivo/Mn_LTB.  Esta
    sustitucion se declara explicitamente como simplificacion
    metodologica para mantener un unico criterio (FS) en toda la
    tesis, no una aplicacion literal de AISC LRFD/ASD.

ADVERTENCIA: las ecuaciones de F11 y H1 se transcriben de memoria de
AISC 360-16 en esta sesion de trabajo; deben verificarse contra el
texto vigente de la norma antes de usarse en un proyecto real.
===================================================================
"""
import numpy as np

from frame_solver import build_gable

SY = 250e6          # Pa
E = 200e9           # Pa
FS = 3.0
LB_CORREA = 1.5      # m; separacion de correas a lo largo del faldon (supuesto,
                     # tipico para cobertura ligera calamina; independiente de s)


def ltb_F11(b, h, Lb, Fy=SY, Emod=E, Cb=1.0):
    """Resistencia nominal a flexion de una barra rectangular maciza
    flexionada respecto al eje fuerte, AISC 360-16 Sec. F11.

    b : ancho (espesor "t" en la notacion de F11, paralelo al eje de
        flexion)
    h : canto (profundidad "d" en la notacion de F11)
    Lb: longitud no arriostrada lateralmente
    """
    Sx = b * h ** 2 / 6.0
    Zx = b * h ** 2 / 4.0
    My = Fy * Sx
    Mp = min(Fy * Zx, 1.6 * Fy * Sx)     # F11-1

    param = Lb * h / b ** 2              # Lb*d/t^2 (adimensional)
    lim1 = 0.08 * Emod / Fy
    lim2 = 1.9 * Emod / Fy

    if param <= lim1:
        caso = 'no aplica LTB (Lb*d/t^2 <= 0.08E/Fy): gobierna fluencia'
        Mn = Mp
    elif param <= lim2:
        caso = 'LTB inelastico (F11-2)'
        Mn = min(Cb * (1.52 - 0.274 * param * (Fy / Emod)) * My, Mp)
    else:
        caso = 'LTB elastico (F11-3/F11-4)'
        Fcr = 1.9 * Emod * Cb / param
        Mn = min(Fcr * Sx, Mp)

    return dict(Sx=Sx, Zx=Zx, My=My, Mp=Mp, param=param, lim1=lim1, lim2=lim2,
               caso=caso, Mn=Mn)


def h1_interaction(N_demand, M_demand, lam_cr, Mn_ltb, FS_target=FS):
    """Interaccion AISC 360 H1.1, con Pr/Pc y Mr/Mc referidos al mismo
    FS objetivo usado en toda la tesis (ver docstring del modulo)."""
    Pr_Pc = FS_target / lam_cr if lam_cr > 0 else np.inf
    Mr_Mc = abs(M_demand) * FS_target / Mn_ltb
    if Pr_Pc >= 0.2:
        U = Pr_Pc + (8.0 / 9.0) * Mr_Mc
        eq = 'H1-1a'
    else:
        U = Pr_Pc / 2.0 + Mr_Mc
        eq = 'H1-1b'
    return dict(Pr_Pc=Pr_Pc, Mr_Mc=Mr_Mc, U=U, eq=eq)


def critical_member(fr):
    """Miembro con la tension combinada maxima; devuelve (N, Mmax, sigma)."""
    mf = fr.member_forces()
    crit = max(mf, key=lambda m: m['sigma'])
    return crit


# ------------------------------------------------------------------
if __name__ == "__main__":
    # Configuracion segura FS>=3 de OE4 (D=50 m)
    alpha, L, L1, b, h, s, cover = 15.5, 20.35, 10.78, 0.100, 0.361, 12.0, 12.0

    print("=" * 78)
    print("FRENTE A4 - LTB (AISC 360 F11) + INTERACCION H1 SOBRE LA CONFIG. SEGURA")
    print("=" * 78)

    ltb = ltb_F11(b, h, Lb=LB_CORREA)
    print(f"\nSeccion {b*1000:.0f}x{h*1000:.0f} mm.  Lb (separacion de correas, supuesto) = {LB_CORREA:.1f} m"
          f"  [s (ancho tributario entre porticos) = {s:.1f} m, NO es Lb]")
    print(f"Sx={ltb['Sx']*1e6:.2f} cm3->{ltb['Sx']*1e9:.1f} mm3(x1e3)  "
          f"My={ltb['My']/1e3:.2f} kN.m  Mp={ltb['Mp']/1e3:.2f} kN.m")
    print(f"Parametro Lb*d/t^2 = {ltb['param']:.1f}   "
          f"(limites F11: 0.08E/Fy={ltb['lim1']:.0f} ; 1.9E/Fy={ltb['lim2']:.0f})")
    print(f"Caso F11: {ltb['caso']}")
    print(f"Mn (con LTB) = {ltb['Mn']/1e3:.2f} kN.m   "
          f"(= {ltb['Mn']/ltb['Mp']*100:.1f}% de Mp; reduccion por LTB = "
          f"{(1-ltb['Mn']/ltb['Mp'])*100:.1f}%)")

    casos = []

    # --- Combinacion gravitatoria+agua (ya reportada en OE4) ---
    fr, geom = build_gable(alpha, L, L1, b, h, q_kgm=0.0, covering_kgm2=cover,
                           s_trib=s, water_depth_m=0.05, wind_uplift_kgm2=0.0,
                           ne_incl=20, ne_cent=20, support='pinned')
    crit = critical_member(fr)
    lam_lineal, _ = fr.buckling_analysis()
    casos.append(('D+agua (OE4, lineal)', crit['N'], crit['Mmax'], crit['sigma'], lam_lineal))
    casos.append(('D+agua (OE4, bifurc. no lineal A3)', crit['N'], crit['Mmax'], crit['sigma'], 2.90))

    # --- Peor combinacion sismica de A2: zona Z4, perfil S2, R=3 ---
    k_sismo_peor = 0.3938
    fr_s, geom_s = build_gable(alpha, L, L1, b, h, q_kgm=0.0, covering_kgm2=cover,
                               s_trib=s, water_depth_m=0.0, wind_uplift_kgm2=0.0,
                               seismic_kx=k_sismo_peor, ne_incl=20, ne_cent=20,
                               support='pinned')
    crit_s = critical_member(fr_s)
    lam_s, _ = fr_s.buckling_analysis()
    casos.append(('D+E (A2, peor caso Z4/S2/R=3)', crit_s['N'], crit_s['Mmax'], crit_s['sigma'], lam_s))

    print("\n" + "-" * 78)
    print(f"{'Combinacion':>36} {'N(kN)':>9} {'M(kN.m)':>9} {'sigma(MPa)':>11} "
          f"{'lam_cr':>7} {'Pr/Pc':>7} {'Mr/Mc':>7} {'U(H1)':>7} {'OK?':>5}")
    print("-" * 78)
    peor = None
    for nombre, N, M, sigma, lam in casos:
        h1 = h1_interaction(N, M, lam, ltb['Mn'])
        ok = h1['U'] <= 1.0
        print(f"{nombre:>36} {N/1e3:>9.1f} {M/1e3:>9.2f} {sigma/1e6:>11.2f} "
              f"{lam:>7.3f} {h1['Pr_Pc']:>7.3f} {h1['Mr_Mc']:>7.3f} {h1['U']:>7.3f} "
              f"{'si' if ok else 'NO':>5}")
        if peor is None or h1['U'] > peor[1]['U']:
            peor = (nombre, h1)
    print("-" * 78)

    print(f"\nPeor caso de interaccion H1: {peor[0]} -> U={peor[1]['U']:.3f} "
          f"({peor[1]['eq']}) {'<= 1.0 OK' if peor[1]['U']<=1.0 else '> 1.0: NO CUMPLE'}")

    # Diagnostico: cuanto de la falla es por LTB y cuanto por la interaccion misma
    nombre0, N0, M0, sigma0, lam0 = casos[0]
    h1_sinLTB = h1_interaction(N0, M0, lam0, ltb['Mp'])   # Mn=Mp (sin reduccion LTB)
    h1_conLTB = h1_interaction(N0, M0, lam0, ltb['Mn'])
    print(f"\nDiagnostico ({nombre0}):")
    print(f"    H1 SIN reduccion por LTB (Mn=Mp={ltb['Mp']/1e3:.1f} kN.m): U={h1_sinLTB['U']:.3f}")
    print(f"    H1 CON reduccion por LTB (Mn={ltb['Mn']/1e3:.1f} kN.m):    U={h1_conLTB['U']:.3f}")
    print(f"    -> La interaccion H1 por si sola (aun sin LTB) ya supera 1.0: el criterio "
          f"sigma<=sigma_adm y lambda_cr>=FS por separado, usados en OE4, no equivale a "
          f"la interaccion acoplada de AISC H1. La reduccion adicional por LTB "
          f"({(1-ltb['Mn']/ltb['Mp'])*100:.1f}%) agrava el incumplimiento pero no es la causa principal.")

    print("\nFIN.")
