# -*- coding: utf-8 -*-
r"""
verificacion_cruzada.py
===================================================================
VALIDACION CRUZADA (A1) CON UN SOLVER DE ELEMENTOS FINITOS
INDEPENDIENTE (Pynite / PyNiteFEA)
-------------------------------------------------------------------
Objetivo: reconstruir, en una libreria de codigo abierto de calculo
de porticos (Pynite, formulacion propia de rigidez directa 3D, sin
relacion con frame_solver.py), los mismos casos ya verificados
analiticamente en OE1 y la configuracion segura FS>=3 (D=50 m) de
OE4, y comparar desplazamientos, esfuerzos y factor de pandeo.

El modelo se restringe a comportamiento PLANO (2D) fijando en TODOS
los nodos los GDL fuera del plano (DZ, RX, RY), de modo que solo
quedan libres (DX, DY, RZ), equivalentes a los 3 GDL/nodo de
frame_solver.py.  La torsion (rotacion sobre el eje local del
miembro) queda bloqueada en todo el modelo porque el eje de los
miembros esta contenido en el plano X-Y (su vector de rotacion solo
tiene componentes RX/RY, ambas restringidas); por eso el valor de J
no es relevante y se fija igual a I.

Requiere:  pip install PyNiteFEA
===================================================================
"""
import numpy as np
from scipy.linalg import eig

from Pynite import FEModel3D

from frame_solver import build_gable
from herramienta_parametrica import evaluar, COVER_DEF, S_DEF

E = 200e9
NU = 0.3
G_MOD = E / (2 * (1 + NU))
RHO_STEEL = 7850.0
GRAV = 9.81


# ------------------------------------------------------------------
def build_gable_pynite(alpha_deg, L, L1, b, h, q_incl_v, q_cent_v,
                       ne_incl=10, ne_cent=10):
    """Construye el mismo portico a dos aguas de tres tramos en Pynite,
    con las MISMAS cargas lineales verticales (q_incl_v, q_cent_v, en
    N/m, ya calculadas por frame_solver.build_gable) que el modelo
    propio, para aislar la comparacion al solver/ensamblaje.
    """
    model = FEModel3D()
    model.add_material('acero', E, G_MOD, NU, RHO_STEEL)
    A = b * h
    I = b * h ** 3 / 12.0
    model.add_section('sec', A, I, I, I)  # J=I: la torsion esta bloqueada (ver docstring)

    alpha = np.radians(alpha_deg)
    ca, sa = np.cos(alpha), np.sin(alpha)
    SL = np.array([0.0, 0.0])
    P1 = np.array([L * ca, L * sa])
    P2 = np.array([L * ca + L1, L * sa])
    SR = np.array([2 * L * ca + L1, 0.0])

    def seg(pA, pB, ne):
        return [pA + (pB - pA) * t for t in np.linspace(0.0, 1.0, ne + 1)]

    left = seg(SL, P1, ne_incl)          # ne_incl+1 puntos, indices 0..ne_incl
    cent = seg(P1, P2, ne_cent)[1:]      # ne_cent puntos (sin repetir P1)
    right = seg(P2, SR, ne_incl)[1:]     # ne_incl puntos (sin repetir P2)
    pts = left + cent + right
    n_nodes = len(pts)
    idx_P1 = ne_incl
    idx_P2 = ne_incl + ne_cent
    idx_SR = n_nodes - 1

    names = []
    for i, p in enumerate(pts):
        nm = f'N{i}'
        model.add_node(nm, float(p[0]), float(p[1]), 0.0)
        # plano XY: bloquear DZ, RX, RY en TODOS los nodos
        model.def_support(nm, False, False, True, True, True, False)
        names.append(nm)

    # apoyos articulados (empuje horizontal real, igual que support='pinned')
    model.def_support(names[0], True, True, True, True, True, False)
    model.def_support(names[idx_SR], True, True, True, True, True, False)

    for k in range(ne_incl):
        model.add_member(f'ML{k}', names[k], names[k + 1], 'acero', 'sec')
    for k in range(ne_cent):
        model.add_member(f'MC{k}', names[idx_P1 + k], names[idx_P1 + k + 1], 'acero', 'sec')
    for k in range(ne_incl):
        model.add_member(f'MR{k}', names[idx_P2 + k], names[idx_P2 + k + 1], 'acero', 'sec')

    model.add_load_combo('Combo 1', {'Case 1': 1.0})
    for k in range(ne_incl):
        model.add_member_dist_load(f'ML{k}', 'FY', -q_incl_v, -q_incl_v, case='Case 1')
        model.add_member_dist_load(f'MR{k}', 'FY', -q_incl_v, -q_incl_v, case='Case 1')
    for k in range(ne_cent):
        model.add_member_dist_load(f'MC{k}', 'FY', -q_cent_v, -q_cent_v, case='Case 1')

    return model, names, idx_SR, A, I


def max_deflection_and_stress(model, A, I, h, n_stations=13):
    """Maxima flecha vertical |DY| en nodos y tension maxima (N/A + M c/I)
    muestreada a lo largo de cada miembro."""
    dy_max = max(abs(node.DY['Combo 1']) for node in model.nodes.values())
    c_fib = h / 2.0
    sigma_max = 0.0
    for m in model.members.values():
        Lm = m.L()
        for x in np.linspace(0.0, Lm, n_stations):
            N = m.axial(x, 'Combo 1')
            Mz = m.moment('Mz', x, 'Combo 1')
            sigma = abs(N) / A + abs(Mz) * c_fib / I
            sigma_max = max(sigma_max, sigma)
    return dy_max, sigma_max


def free_dof_mask(model):
    n = len(model.nodes)
    restrained = np.zeros(6 * n, dtype=bool)
    for node in model.nodes.values():
        i = node.ID * 6
        restrained[i + 0] = node.support_DX
        restrained[i + 1] = node.support_DY
        restrained[i + 2] = node.support_DZ
        restrained[i + 3] = node.support_RX
        restrained[i + 4] = node.support_RY
        restrained[i + 5] = node.support_RZ
    return ~restrained


def buckling_lambda(model, combo_name='Combo 1'):
    """Resuelve (Ke + lambda Kg) phi = 0 con las matrices de Pynite
    (ensamblaje propio de Pynite, formulacion 3D de 12 GDL/miembro),
    restringidas a los GDL libres del modelo plano."""
    Ke = model.Ke(combo_name=combo_name, sparse=False)
    Kg = model.Kg(combo_name=combo_name, sparse=False, first_step=False)
    free = free_dof_mask(model)
    Kff = Ke[np.ix_(free, free)]
    Kgff = Kg[np.ix_(free, free)]
    vals = eig(Kff, -Kgff, right=False)
    vals = vals[np.isfinite(vals)]
    real = vals[np.abs(vals.imag) < 1e-6 * (np.abs(vals.real) + 1)].real
    pos = real[real > 1e-8]
    return float(np.min(pos)) if len(pos) else np.inf


# ------------------------------------------------------------------
# CASO 1: viga biapoyada (flexion) - referencia analitica y frame_solver
# ------------------------------------------------------------------
def caso_viga_biapoyada():
    Lb, b, h = 10.0, 0.20, 0.05
    q_kgm = 30.0
    q = q_kgm * GRAV
    A = b * h
    I = b * h ** 3 / 12.0

    model = FEModel3D()
    model.add_material('acero', E, G_MOD, NU, RHO_STEEL)
    model.add_section('sec', A, I, I, I)
    ne = 40
    for i, x in enumerate(np.linspace(0, Lb, ne + 1)):
        model.add_node(f'N{i}', float(x), 0.0, 0.0)
        model.def_support(f'N{i}', False, False, True, True, True, False)
    model.def_support('N0', True, True, True, True, True, False)
    model.def_support(f'N{ne}', False, True, True, True, True, False)
    model.add_load_combo('Combo 1', {'Case 1': 1.0})
    for k in range(ne):
        model.add_member(f'M{k}', f'N{k}', f'N{k+1}', 'acero', 'sec')
        model.add_member_dist_load(f'M{k}', 'FY', -q, -q, case='Case 1')
    model.analyze_linear(check_stability=True)

    w_num, sigma_num = max_deflection_and_stress(model, A, I, h)
    w_exact = 5 * q * Lb ** 4 / (384 * E * I)
    M_exact = q * Lb ** 2 / 8
    # nota: el metodo de conveniencia max_moment() de Pynite muestrea el
    # miembro con una resolucion interna que no coincide exactamente con
    # el punto de momento maximo; se escanea manualmente via moment(x),
    # igual que en max_deflection_and_stress, para obtener el valor nodal
    # consistente con la solucion de rigidez (y comparable a frame_solver).
    M_num = 0.0
    for k in range(ne):
        m = model.members[f'M{k}']
        for x in np.linspace(0.0, m.L(), 5):
            M_num = max(M_num, abs(m.moment('Mz', x, 'Combo 1')))
    return dict(w_num=w_num, w_exact=w_exact, M_num=M_num, M_exact=M_exact)


# ------------------------------------------------------------------
# CASO 2: pandeo de Euler (columna biarticulada)
# ------------------------------------------------------------------
def caso_euler_columna():
    Lc, bc, hc = 5.0, 0.10, 0.10
    Ac, Ic = bc * hc, bc * hc ** 3 / 12.0
    Pref = 1000.0

    model = FEModel3D()
    model.add_material('acero', E, G_MOD, NU, RHO_STEEL)
    model.add_section('sec', Ac, Ic, Ic, Ic)
    ne = 20
    for i, y in enumerate(np.linspace(0, Lc, ne + 1)):
        model.add_node(f'N{i}', 0.0, float(y), 0.0)
        model.def_support(f'N{i}', False, False, True, True, True, False)
    model.def_support('N0', True, True, True, True, True, False)
    model.def_support(f'N{ne}', True, False, True, True, True, False)
    model.add_load_combo('Combo 1', {'Case 1': 1.0})
    for k in range(ne):
        model.add_member(f'M{k}', f'N{k}', f'N{k+1}', 'acero', 'sec')
    model.add_node_load(f'N{ne}', 'FY', -Pref, case='Case 1')
    model.analyze_linear(check_stability=True)

    lam = buckling_lambda(model)
    Pcr_num = lam * Pref
    Pcr_euler = np.pi ** 2 * E * Ic / Lc ** 2
    return dict(Pcr_num=Pcr_num, Pcr_euler=Pcr_euler)


# ------------------------------------------------------------------
# CASO 3: configuracion segura FS>=3, D=50 m (OE4)
# ------------------------------------------------------------------
def caso_gable_fs3():
    alpha, L, L1 = 15.5, 20.35, 10.78
    b, h = 0.100, 0.361
    s = 12.0
    water_d = 0.05
    cover = COVER_DEF

    # cargas identicas a las usadas por frame_solver.build_gable (misma
    # combinacion gravitatoria+agua que en diseno_FS3/log_diseno_FS3_D50)
    fr, geom = build_gable(alpha, L, L1, b, h, q_kgm=0.0,
                           covering_kgm2=cover, s_trib=s,
                           water_depth_m=water_d, wind_uplift_kgm2=0.0,
                           ne_incl=20, ne_cent=20, support='pinned')
    q_incl_v, q_cent_v = geom['q_incl_v'], geom['q_cent_v']

    d_own = fr.max_vertical_deflection()
    sigma_own = max(m['sigma'] for m in fr.member_forces())
    lam_own, _ = fr.buckling_analysis()

    model, names, idx_SR, A, I = build_gable_pynite(
        alpha, L, L1, b, h, q_incl_v, q_cent_v, ne_incl=20, ne_cent=20)
    model.analyze_linear(check_stability=True)
    d_py, sigma_py = max_deflection_and_stress(model, A, I, h)
    lam_py = buckling_lambda(model)

    return dict(q_incl_v=q_incl_v, q_cent_v=q_cent_v,
               d_own=d_own, sigma_own=sigma_own, lam_own=lam_own,
               d_py=d_py, sigma_py=sigma_py, lam_py=lam_py)


# ------------------------------------------------------------------
if __name__ == "__main__":
    print("=" * 72)
    print("VALIDACION CRUZADA CON SOLVER FE INDEPENDIENTE (Pynite)  -  A1")
    print("=" * 72)

    print("\n[1] Viga biapoyada L=10 m, seccion 0.20x0.05 (Pynite vs analitico):")
    r1 = caso_viga_biapoyada()
    err_w = abs(r1['w_num'] - r1['w_exact']) / r1['w_exact']
    err_M = abs(r1['M_num'] - r1['M_exact']) / r1['M_exact']
    print(f"    flecha : Pynite={r1['w_num']*1000:.5f} mm  exacta={r1['w_exact']*1000:.5f} mm  err={err_w:.2e}")
    print(f"    M_max  : Pynite={r1['M_num']:.3f} N.m      exacta={r1['M_exact']:.3f} N.m      err={err_M:.2e}")

    print("\n[2] Pandeo de Euler (columna biarticulada L=5 m, 0.10x0.10):")
    r2 = caso_euler_columna()
    err_P = abs(r2['Pcr_num'] - r2['Pcr_euler']) / r2['Pcr_euler']
    print(f"    Pcr Pynite = {r2['Pcr_num']:.1f} N   Euler = {r2['Pcr_euler']:.1f} N   err={err_P:.2e}")

    print("\n[3] Configuracion segura FS>=3, D=50 m (OE4): propio vs Pynite")
    r3 = caso_gable_fs3()
    print(f"    cargas   : q_incl_v={r3['q_incl_v']:.1f} N/m   q_cent_v={r3['q_cent_v']:.1f} N/m")
    print(f"    flecha   : propio={r3['d_own']*1000:.2f} mm    Pynite={r3['d_py']*1000:.2f} mm"
          f"   diff={abs(r3['d_own']-r3['d_py'])/r3['d_own']*100:.2f}%")
    print(f"    sigma_max: propio={r3['sigma_own']/1e6:.2f} MPa  Pynite={r3['sigma_py']/1e6:.2f} MPa"
          f"   diff={abs(r3['sigma_own']-r3['sigma_py'])/r3['sigma_own']*100:.2f}%")
    print(f"    lambda_cr: propio={r3['lam_own']:.3f}         Pynite={r3['lam_py']:.3f}"
          f"          diff={abs(r3['lam_own']-r3['lam_py'])/r3['lam_own']*100:.2f}%")

    print("\nFIN.")
