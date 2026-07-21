# -*- coding: utf-8 -*-
"""
herramienta_parametrica.py
===================================================================
HERRAMIENTA DE CAPACIDAD DEL TECHO A DOS AGUAS DE TRES TRAMOS
-------------------------------------------------------------------
Motor: solver de portico verificado (frame_solver). Anade las cargas
reales de una cubierta ligera y permite dos modos de uso:

  MODO DISENO   : luz maxima D admisible para unas condiciones dadas
                  (peso de cobertura, ancho tributario, lamina de agua,
                  viento), con la seccion como dato.
  MODO FORENSE  : para una luz fija (caso real, D=30 m), determina la
                  profundidad de agua y la velocidad de viento que
                  llevan al fallo, e identifica el estado limite que
                  gobierna.  Incluye el criterio de estabilidad al
                  ENCHARCAMIENTO (ponding).

Cargas (cargas de area -> lineales mediante ancho tributario s):
  - Muerta: peso propio del acero (modelo) + cobertura (calamina/panel).
  - Agua acumulada sobre el tramo central horizontal: gamma_w * d * s.
  - Viento (succion/uplift): q = 0.005 V^2 (kgf/m2, E.020) * Cp.

Estabilidad al ponding (tramo central, criterio tipo AISC Ap.2):
  Cp_pond = gamma_w * s * L1^4 / (pi^4 * E * I).  Si Cp_pond >= 1 el
  encharcamiento es inestable (colapso progresivo) independientemente
  de la lamina inicial.

NOTA DE ALCANCE: es la rebanada radial 2D (primera aproximacion de la
cubierta con aro). El viento se modela como succion vertical
equivalente y el ponding con el criterio de amplificacion estandar;
no es una reconstruccion del accidente real (faltarian planos as-built).
===================================================================
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import differential_evolution
from frame_solver import build_gable

# ---------------- material y criterios -----------------
E        = 200e9
SIGMA_ADM = 150e6           # sigma_y/1.67
FS_BUCK  = 2.5
DEFL_RATIO = 400.0          # cubierta
GW       = 1000.0           # densidad del agua (kg/m3)
G        = 9.81

# ---------------- condiciones por defecto --------------
COVER_DEF = 12.0            # cobertura (kg/m2): calamina + correas
S_DEF     = 5.0             # ancho tributario (m): separacion entre vigas radiales
V_DEF     = 75.0            # velocidad de viento (km/h)
CP_WIND   = 0.5             # coef. de succion neta (uplift) sobre cubierta


def wind_uplift_kgm2(V, Cp=CP_WIND):
    """Succion de viento como presion de area (kgf/m2).  E.020: q=0.005 V^2."""
    return 0.005 * V**2 * Cp


def ponding_Cp(I, L1, s):
    """Parametro de estabilidad al encharcamiento del tramo central."""
    gamma_w = GW * G                       # N/m3
    return gamma_w * s * L1**4 / (np.pi**4 * E * I)


# ------------------------------------------------------------------
def evaluar(alpha, L, L1, b, h, water_d=0.0, cover=COVER_DEF, s=S_DEF,
            V=0.0, Cp_wind=CP_WIND, ne=16):
    """Evalua una configuracion bajo unas condiciones y devuelve los
    estados limite. La succion de viento se aplica como uplift (alivia
    la gravedad); su efecto critico es el levantamiento de apoyos."""
    wup = wind_uplift_kgm2(V, Cp_wind) if V > 0 else 0.0
    fr, geom = build_gable(alpha, L, L1, b, h, q_kgm=0.0,
                           covering_kgm2=cover, s_trib=s,
                           water_depth_m=water_d, wind_uplift_kgm2=wup,
                           ne_incl=ne, ne_cent=ne, support='pinned')
    D = geom['D']
    defl = fr.max_vertical_deflection()
    sigma = max(m['sigma'] for m in fr.member_forces())
    lam, _ = fr.buckling_analysis()
    Cp = ponding_Cp(geom['I'], L1, s)
    defl_lim = D / DEFL_RATIO
    uplift = geom['q_incl_v'] < 0.0        # carga neta hacia arriba en faldones
    ratios = {
        'flecha':  defl / defl_lim,
        'tension': sigma / SIGMA_ADM,
        'pandeo':  FS_BUCK / lam if lam > 0 else 9.9,
        'ponding': Cp,
    }
    gov = max(ratios, key=ratios.get)
    ok = (max(ratios.values()) <= 1.0) and (not uplift)
    return dict(D=D, defl=defl, defl_lim=defl_lim, sigma=sigma, lam=lam,
                Cp=Cp, uplift=uplift, ratios=ratios, gov=gov, ok=ok,
                q_cent_v=geom['q_cent_v'])


# ------------------------------------------------------------------
# MODO DISENO: luz maxima admisible para una condicion dada
# ------------------------------------------------------------------
def max_luz(b, h, water_d=0.0, cover=COVER_DEF, s=S_DEF, V=0.0):
    def obj(z):
        alpha, L, L1 = z
        try:
            r = evaluar(alpha, L, L1, b, h, water_d, cover, s, V, ne=10)
        except Exception:
            return 1e6
        pen = 1e3 * sum(max(0.0, v - (0.99 if k == 'flecha' else 1.0))
                        for k, v in r['ratios'].items())
        pen += 1e4 if r['uplift'] else 0.0
        return -r['D'] + pen
    res = differential_evolution(obj, [(5, 55), (3, 30), (2, 30)],
                                 maxiter=60, popsize=15, tol=1e-7,
                                 seed=1, polish=True)
    alpha, L, L1 = res.x
    r = evaluar(alpha, L, L1, b, h, water_d, cover, s, V, ne=16)
    return r['D'], (alpha, L, L1), r


# ------------------------------------------------------------------
# MODO FORENSE: para D fija, profundidad de agua critica
# ------------------------------------------------------------------
def seccion_minima_peso_propio(alpha, L, L1, b, cover, s, hgrid=None):
    """Menor canto h (con ancho b dado) que resiste solo peso propio +
    cobertura (sin agua ni viento). Representa un techo dimensionado
    unicamente para su peso."""
    if hgrid is None:
        hgrid = np.arange(0.10, 0.81, 0.01)
    for h in hgrid:
        r = evaluar(alpha, L, L1, b, h, water_d=0.0, cover=cover, s=s,
                    V=0.0, ne=12)
        if r['ok']:
            return float(h), r
    return None, None


def profundidad_critica(alpha, L, L1, b, h, cover, s, V=0.0,
                        dmax=0.30, paso=0.005):
    """Lamina de agua que lleva al primer fallo (y estado que gobierna)."""
    prev = None
    for d in np.arange(0.0, dmax + 1e-9, paso):
        r = evaluar(alpha, L, L1, b, h, water_d=d, cover=cover, s=s, V=V,
                    ne=12)
        if not r['ok']:
            return float(d), r['gov'], r
        prev = r
    return None, None, prev


# ------------------------------------------------------------------
def fig_diseno():
    """Curva: luz maxima admisible vs lamina de agua (dos secciones)."""
    aguas = [0.0, 0.02, 0.05, 0.08, 0.12]
    fig, ax = plt.subplots(figsize=(8, 5.5))
    for (b, h), mk in [((0.15, 0.30), 'o-'), ((0.20, 0.45), 's-')]:
        Ds = []
        for d in aguas:
            D, _, _ = max_luz(b, h, water_d=d)
            Ds.append(D)
        ax.plot(np.array(aguas)*100, Ds, mk, lw=1.8, ms=7,
                label=f'seccion {int(b*1000)}x{int(h*1000)} mm')
    ax.set_xlabel('lamina de agua acumulada sobre el tramo central (cm)')
    ax.set_ylabel('luz maxima admisible D (m)')
    ax.set_title('Modo diseno: luz maxima vs agua acumulada\n'
                 f'(cobertura {COVER_DEF:.0f} kg/m2, s={S_DEF:.0f} m, sin viento)')
    ax.legend(); ax.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig('../figuras/05_diseno_luz_vs_agua.png', dpi=140)
    print("  [05_diseno_luz_vs_agua.png]")


def fig_forense(alpha, L, L1, b, h, cover, s):
    """Estados limite vs lamina de agua para la geometria fija (D=30)."""
    ds = np.arange(0.0, 0.205, 0.005)
    fl, si, pa = [], [], []
    for d in ds:
        r = evaluar(alpha, L, L1, b, h, water_d=d, cover=cover, s=s, ne=12)
        fl.append(r['ratios']['flecha'])
        si.append(r['ratios']['tension'])
        pa.append(r['ratios']['pandeo'])
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    ax.plot(ds*100, fl, 'o-', label='flecha / limite', color='C0', ms=4)
    ax.plot(ds*100, si, 's-', label='tension / admisible', color='C3', ms=4)
    ax.plot(ds*100, pa, '^-', label='pandeo (req/lam)', color='C2', ms=4)
    ax.axhline(1.0, color='k', ls='--', lw=1, label='limite (=1)')
    ax.set_xlabel('lamina de agua acumulada (cm)')
    ax.set_ylabel('utilizacion (valor/limite)')
    ax.set_title(f'Modo forense D={2*L*np.cos(np.radians(alpha))+L1:.0f} m: '
                 f'estados limite vs agua\n'
                 f'(seccion {int(b*1000)}x{int(h*1000)} mm, cobertura {cover:.0f} kg/m2, s={s:.0f} m)')
    ax.legend(); ax.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig('../figuras/06_forense_D30_vs_agua.png', dpi=140)
    print("  [06_forense_D30_vs_agua.png]")


# ------------------------------------------------------------------
if __name__ == "__main__":
    print("=" * 68)
    print("HERRAMIENTA PARAMETRICA DE CAPACIDAD DEL TECHO (cubierta a dos aguas)")
    print("=" * 68)
    print(f"Defaults: cobertura={COVER_DEF} kg/m2, s={S_DEF} m, "
          f"V={V_DEF} km/h, Cp_viento={CP_WIND}")
    print(f"  presion de viento q=0.005*{V_DEF:.0f}^2*{CP_WIND} = "
          f"{wind_uplift_kgm2(V_DEF):.1f} kgf/m2 (succion)")

    # ---------- MODO DISENO ----------
    print("\n" + "-" * 68)
    print("MODO DISENO: luz maxima admisible (seccion 150x300 mm, s=5 m)")
    print("-" * 68)
    print(f"  {'agua(cm)':>9} {'D_max(m)':>9} {'alpha':>7} {'gobierna':>10}")
    for d in (0.0, 0.02, 0.05, 0.10):
        D, (a, L, L1), r = max_luz(0.15, 0.30, water_d=d)
        print(f"  {d*100:>9.0f} {D:>9.2f} {a:>7.1f} {r['gov']:>10}")

    # ---------- MODO FORENSE (D=30 m) ----------
    print("\n" + "-" * 68)
    print("MODO FORENSE: techo real D=30 m (rebanada radial 2D)")
    print("-" * 68)
    # geometria representativa de cubierta poco peraltada con aro central
    alpha_r, L1_r = 12.0, 12.0
    L_r = (30.0 - L1_r) / (2*np.cos(np.radians(alpha_r)))
    s_r, cover_r = S_DEF, COVER_DEF
    print(f"  Geometria: alpha={alpha_r}deg, L={L_r:.2f} m, L1={L1_r} m, "
          f"rise={L_r*np.sin(np.radians(alpha_r)):.2f} m, D=30 m")

    # seccion dimensionada SOLO para peso propio + cobertura
    h_min, r0 = seccion_minima_peso_propio(alpha_r, L_r, L1_r, 0.15,
                                           cover_r, s_r)
    print(f"  Seccion minima para peso propio+cobertura (b=150 mm): "
          f"h={h_min*1000:.0f} mm")
    print(f"    -> flecha={r0['defl']*1000:.1f} mm (lim {r0['defl_lim']*1000:.1f}), "
          f"sigma={r0['sigma']/1e6:.1f} MPa, lambda={r0['lam']:.2f}, "
          f"Cp_ponding={r0['Cp']:.2f}")

    # estabilidad al ponding de esa seccion
    print(f"  Estabilidad al encharcamiento: Cp_ponding={r0['Cp']:.2f} "
          f"({'INESTABLE (>=1)' if r0['Cp']>=1 else 'estable (<1)'})")

    # profundidad de agua critica
    dcrit, gov, rc = profundidad_critica(alpha_r, L_r, L1_r, 0.15, h_min,
                                         cover_r, s_r, V=0.0)
    if dcrit is not None:
        print(f"  Lamina de agua CRITICA = {dcrit*100:.1f} cm "
              f"-> primer fallo por: {gov}")
        print(f"    (equivale a {dcrit*1000*1.0:.0f} kg/m2 de agua sobre el central)")
    else:
        print("  No falla hasta 30 cm de agua (seccion holgada).")

    # chequeo de levantamiento por viento
    rV = evaluar(alpha_r, L_r, L1_r, 0.15, h_min, water_d=0.0,
                 cover=cover_r, s=s_r, V=V_DEF)
    print(f"  Viento V={V_DEF} km/h: carga neta central "
          f"{rV['q_cent_v']:.0f} N/m, "
          f"{'LEVANTA apoyos (uplift)' if rV['uplift'] else 'sin levantamiento'}")

    print("\nGenerando figuras...")
    fig_diseno()
    fig_forense(alpha_r, L_r, L1_r, 0.15, h_min, cover_r, s_r)
    print("\nFIN.")
