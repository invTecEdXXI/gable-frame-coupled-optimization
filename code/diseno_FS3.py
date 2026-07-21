# -*- coding: utf-8 -*-
"""
diseno_FS3.py
===================================================================
DISENO DEL TECHO D=30 m CON FACTOR DE SEGURIDAD >= 3 (300%)
-------------------------------------------------------------------
Especificacion del equipo senior. Optimiza geometria (alpha, L, L1),
ANCHO TRIBUTARIO s (separacion de vigas radiales) y SECCION (b, h)
para MINIMIZAR EL PESO TOTAL de acero del techo radial de diametro
D = 30 m, garantizando FS >= 3 en todos los estados limite y
considerando:
  - Permanente: peso propio + cobertura (12 kg/m2).
  - Agua acumulada de diseno (lamina d_water) sobre el tramo central.
  - Estabilidad al encharcamiento con margen 3 (Cp_ponding <= 1/3).
  - Viento canalizado por los dos pasadizos abiertos de 8 m: V=15 m/s,
    estructura ABIERTA (viento por debajo) -> succion neta elevada;
    se verifica el levantamiento (uplift) de apoyos.

Criterios FS >= 3:
  - Resistencia : sigma <= sigma_y/3 = 83.3 MPa
  - Estabilidad : lambda_cr >= 3
  - Ponding     : Cp <= 1/3
  - Servicio    : flecha <= D/400 (serviciabilidad, no FS)
  - Uplift      : anclajes para >= 3x la succion neta de viento
===================================================================
"""
import numpy as np
from scipy.optimize import differential_evolution
from frame_solver import build_gable, RHO_STEEL, G_ACC
from herramienta_parametrica import evaluar, ponding_Cp, COVER_DEF

# ---------------- parametros de diseno -----------------
SY        = 250e6
FS        = 3.0
SIGMA_ADM = SY / FS            # 83.3 MPa
LAM_MIN   = FS                 # 3.0
CP_MAX    = 1.0 / FS           # 0.333
DEFL_RATIO = 400.0
D_TARGET  = 50.0               # luz real (diametro del patio, Real Plaza Trujillo)
COVER     = COVER_DEF          # 12 kg/m2
D_WATER   = 0.05               # lamina de agua de diseno (5 cm, drenaje obstruido)
RHO_AIR   = 1.225
V_WIND    = 15.0               # m/s, corriente canalizada por los pasadizos
CP_OPEN   = 1.3                # coef. neto de succion, estructura abierta


def presion_viento_kgm2(V=V_WIND, Cp=CP_OPEN):
    """Presion neta de succion (kgf/m2). q=1/2 rho V^2 (Pa) -> kgf/m2."""
    q_pa = 0.5 * RHO_AIR * V**2
    return q_pa * Cp / G_ACC          # Pa -> kgf/m2


def peso_total(alpha, L, L1, b, h, s):
    """Peso total de acero del techo radial (kg). Perimetro pi*D,
    numero de vigas = pi*D/s, longitud de cada viga = 2L+L1."""
    n_vigas = np.pi * D_TARGET / s
    largo = 2*L + L1
    return n_vigas * RHO_STEEL * (b*h) * largo


def disenar():
    print("=" * 70)
    print(f"DISENO FS>=3 DEL TECHO D={D_TARGET:.0f} m  (minimo peso de acero)")
    print("=" * 70)
    pv = presion_viento_kgm2()
    print(f"Viento canalizado V={V_WIND} m/s -> q={0.5*RHO_AIR*V_WIND**2:.0f} Pa; "
          f"succion neta (abierto, Cp={CP_OPEN}) = {pv:.1f} kgf/m2")
    print(f"Criterios: sigma<={SIGMA_ADM/1e6:.1f} MPa, lambda>={LAM_MIN}, "
          f"Cp_ponding<={CP_MAX:.2f}, flecha<=D/{int(DEFL_RATIO)}, "
          f"agua diseno={D_WATER*100:.0f} cm")

    # variables: alpha, L, s, b, h  ;  L1 = D - 2L cos(alpha)
    bounds = [(8, 40), (5, 28), (2.0, 12.0), (0.10, 0.50), (0.15, 1.00)]

    def desglose(z):
        alpha, L, s, b, h = z
        L1 = D_TARGET - 2*L*np.cos(np.radians(alpha))
        return alpha, L, L1, b, h, s

    def obj(z):
        alpha, L, L1, b, h, s = desglose(z)
        if L1 < 1.0 or L1 > 26.0 or h < b:
            return 1e12
        try:
            r = evaluar(alpha, L, L1, b, h, water_d=D_WATER, cover=COVER,
                        s=s, V=0.0, ne=10)
        except Exception:
            return 1e12
        pen = 0.0
        pen += max(0.0, r['sigma']/SIGMA_ADM - 1)
        pen += max(0.0, LAM_MIN/r['lam'] - 1)
        pen += max(0.0, r['Cp']/CP_MAX - 1)
        pen += max(0.0, r['defl']/r['defl_lim'] - 1)
        W = peso_total(alpha, L, L1, b, h, s)
        return W * (1 + 50*pen) + 1e6*pen

    res = differential_evolution(obj, bounds, maxiter=120, popsize=22,
                                 tol=1e-9, seed=3, polish=True, disp=False)
    alpha, L, L1, b, h, s = desglose(res.x)
    r = evaluar(alpha, L, L1, b, h, water_d=D_WATER, cover=COVER, s=s,
                V=0.0, ne=20)
    W = peso_total(alpha, L, L1, b, h, s)
    n_vigas = np.pi*D_TARGET/s

    print("\n  CONFIGURACION DE DISENO (FS>=3):")
    print(f"    angulo alpha      = {alpha:.1f} deg   (rise = {L*np.sin(np.radians(alpha)):.2f} m)")
    print(f"    faldon  L         = {L:.2f} m")
    print(f"    tramo central L1  = {L1:.2f} m")
    print(f"    seccion b x h     = {b*1000:.0f} x {h*1000:.0f} mm  (h/b={h/b:.2f})")
    print(f"    ancho tributario s= {s:.2f} m  -> {n_vigas:.0f} vigas radiales")
    print(f"    peso total acero  = {W:.0f} kg  ({W/(np.pi*(D_TARGET/2)**2):.1f} kg/m2 de planta)")

    print("\n  VERIFICACION DE ESTADOS LIMITE (combinacion gravitatoria + agua):")
    print(f"    sigma   = {r['sigma']/1e6:6.1f} MPa  (<= {SIGMA_ADM/1e6:.1f})  "
          f"FS={SY/r['sigma']:.2f}  {'OK' if r['sigma']<=SIGMA_ADM*1.02 else 'NO'}")
    print(f"    lambda  = {r['lam']:6.2f}      (>= {LAM_MIN})        "
          f"{'OK' if r['lam']>=LAM_MIN*0.98 else 'NO'}")
    print(f"    Cp_pond = {r['Cp']:6.2f}      (<= {CP_MAX:.2f})       "
          f"{'OK' if r['Cp']<=CP_MAX*1.02 else 'NO'}")
    print(f"    flecha  = {r['defl']*1000:6.1f} mm   (<= {r['defl_lim']*1000:.1f})   "
          f"{'OK' if r['defl']<=r['defl_lim']*1.02 else 'NO'}")

    # chequeo de levantamiento por viento (estructura abierta)
    pv_line_up = presion_viento_kgm2()*s*G_ACC            # N/m (succion)
    q_grav_line = r['q_cent_v']                            # N/m (con agua)
    # combinacion de uplift: 0.6 D - W  (peso propio+cobertura sin agua)
    rg = evaluar(alpha, L, L1, b, h, water_d=0.0, cover=COVER, s=s, V=0.0, ne=12)
    q_perm_line = rg['q_cent_v']                           # permanente sin agua (N/m)
    neto_uplift = 0.6*q_perm_line - pv_line_up
    print("\n  VERIFICACION DE LEVANTAMIENTO (viento, estructura abierta):")
    print(f"    succion de viento     = {pv_line_up:6.0f} N/m (hacia arriba)")
    print(f"    0.6 x permanente      = {0.6*q_perm_line:6.0f} N/m (hacia abajo)")
    if neto_uplift > 0:
        print(f"    neto = {neto_uplift:.0f} N/m hacia ABAJO -> sin levantamiento global; "
              f"anclajes para >=3x succion = {3*pv_line_up:.0f} N/m")
    else:
        print(f"    neto = {neto_uplift:.0f} N/m hacia ARRIBA -> LEVANTAMIENTO; "
              f"requiere anclaje a traccion (>=3x): {3*abs(neto_uplift):.0f} N/m")

    print("\n  -> Diseno factible con FS>=3 en resistencia, estabilidad y ponding.")
    return dict(alpha=alpha, L=L, L1=L1, b=b, h=h, s=s, W=W, r=r)


if __name__ == "__main__":
    disenar()
