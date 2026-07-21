# -*- coding: utf-8 -*-
r"""
nolineal_snap_through.py
===================================================================
FRENTE A3 - PANDEO NO LINEAL (SNAP-THROUGH) DE ARCOS REBAJADOS
-------------------------------------------------------------------
El analisis de pandeo de frame_solver.buckling_analysis() es un
analisis de AUTOVALORES LINEAL: evalua la matriz de rigidez geometrica
en la configuracion NO deformada.  En arcos rebajados, el mecanismo de
falla real puede ser un SNAP-THROUGH no lineal (un punto limite en la
trayectoria de equilibrio, donde la rigidez tangente se anula), cuya
carga limite puede ser MENOR que la de bifurcacion lineal.

Este modulo traza la trayectoria de equilibrio no lineal (control de
carga, Newton-Raphson) con un ELEMENTO VIGA-COLUMNA COROTACIONAL
PLANO de 2 nodos: fuerzas internas EXACTAS en la configuracion
corrotada (elongacion axial Ln-L0 y rotaciones de extremo relativas a
la cuerda actual, sin limitarse a pequenias rotaciones), con relacion
momento-curvatura linealelastica en el marco corrotado (deformaciones
LOCALES pequenias, giro GLOBAL arbitrariamente grande: la hipotesis
estandar de las formulaciones corrotacionales, apropiada para un
portico esbelto que se aplana bajo carga sin fluir el material).

La rigidez tangente se obtiene por DIFERENCIACION NUMERICA del vector
de fuerzas internas (en vez de derivar analiticamente la rigidez
geometrica corrotacional, mas propensa a errores de signo): el vector
de fuerzas internas si tiene una expresion cerrada y verificable.

Metodo: control de carga (lambda creciente) con paso adaptativo
(se reduce a la mitad si Newton-Raphson no converge); se registra el
menor autovalor de la rigidez tangente en cada paso convergido como
indicador de proximidad a un punto limite (fuerza cuando ese
autovalor se aproxima a cero).  No se traza mas alla del punto
limite (no hace falta continuacion por longitud de arco para
responder la pregunta de A3: si el limite no lineal esta por debajo
o por encima del lambda_cr lineal ya reportado).
===================================================================
"""
import numpy as np

from frame_solver import build_gable


# ------------------------------------------------------------------
def precompute_elements(fr):
    """Extrae de un Frame2D ya resuelto (geometria de referencia, sin
    deformar) la longitud y el angulo de cuerda originales (L0, beta0)
    de cada elemento, para el calculo corrotacional."""
    X0 = np.array(fr.nodes, dtype=float)
    elems = []
    for el in fr.elements:
        n1, n2 = el['n1'], el['n2']
        x1, y1 = X0[n1]
        x2, y2 = X0[n2]
        L0 = float(np.hypot(x2 - x1, y2 - y1))
        beta0 = float(np.arctan2(y2 - y1, x2 - x1))
        elems.append(dict(n1=n1, n2=n2, EA=el['E'] * el['A'], EI=el['E'] * el['I'],
                          L0=L0, beta0=beta0))
    return X0, elems


def corot_internal_forces(X0, elems, d, ndof):
    """Vector de fuerzas internas globales (exacto, corrotacional) para
    el estado de desplazamiento total acumulado d."""
    Fint = np.zeros(ndof)
    for el in elems:
        n1, n2 = el['n1'], el['n2']
        x1 = X0[n1, 0] + d[3 * n1];     y1 = X0[n1, 1] + d[3 * n1 + 1];  th1 = d[3 * n1 + 2]
        x2 = X0[n2, 0] + d[3 * n2];     y2 = X0[n2, 1] + d[3 * n2 + 1];  th2 = d[3 * n2 + 2]
        dx, dy = x2 - x1, y2 - y1
        Ln = np.hypot(dx, dy)
        c, s = dx / Ln, dy / Ln
        beta = np.arctan2(dy, dx)
        psi = beta - el['beta0']              # rotacion de cuerpo rigido de la cuerda
        th1b = th1 - psi
        th2b = th2 - psi
        ubar = Ln - el['L0']
        N = el['EA'] / el['L0'] * ubar
        M1 = el['EI'] / el['L0'] * (4 * th1b + 2 * th2b)
        M2 = el['EI'] / el['L0'] * (2 * th1b + 4 * th2b)
        B = np.array([
            [-c,       -s,      0.0,  c,      s,     0.0],
            [-s / Ln,  c / Ln,  1.0,  s / Ln, -c / Ln, 0.0],
            [-s / Ln,  c / Ln,  0.0,  s / Ln, -c / Ln, 1.0],
        ])
        f6 = B.T @ np.array([N, M1, M2])
        dofs = (3 * n1, 3 * n1 + 1, 3 * n1 + 2, 3 * n2, 3 * n2 + 1, 3 * n2 + 2)
        for a in range(6):
            Fint[dofs[a]] += f6[a]
    return Fint


def tangent_free_numerical(X0, elems, d, free, ndof, eps=1e-6):
    """Rigidez tangente (solo GDL libres) por diferencias centrales del
    vector de fuerzas internas corrotacional."""
    nfree = len(free)
    Kt = np.zeros((nfree, nfree))
    for j, dof in enumerate(free):
        dp = d.copy(); dp[dof] += eps
        dm = d.copy(); dm[dof] -= eps
        Fp = corot_internal_forces(X0, elems, dp, ndof)[free]
        Fm = corot_internal_forces(X0, elems, dm, ndof)[free]
        Kt[:, j] = (Fp - Fm) / (2 * eps)
    return Kt


# ------------------------------------------------------------------
def solve_nonlinear_path(X0, elems, F_ref, free, ndof, lambda_target,
                         n_steps=60, max_iter=25, tol=1e-6, eps=1e-6,
                         min_dlam=1e-4, verbose=False):
    """Traza la trayectoria de equilibrio con control de carga y paso
    adaptativo (se reduce a la mitad si no converge).  Devuelve el
    historial de pasos convergidos [(lambda, d, eigmin_Kt)] y si se
    alcanzo lambda_target sin encontrar un punto limite."""
    history = []
    d = np.zeros(ndof)
    lam = 0.0
    dlam = lambda_target / n_steps
    reached_target = False
    reftol_scale = max(1.0, np.linalg.norm(F_ref[free]))  # escala fija (no se anula a lambda chico)

    while lam < lambda_target - 1e-12:
        lam_try = min(lam + dlam, lambda_target)
        d_trial = d.copy()
        converged = False
        resnorm = np.inf
        for it in range(max_iter):
            Fi = corot_internal_forces(X0, elems, d_trial, ndof)
            R = Fi - lam_try * F_ref
            Rf = R[free]
            resnorm = np.linalg.norm(Rf)
            if resnorm < tol * reftol_scale:
                converged = True
                break
            Kt = tangent_free_numerical(X0, elems, d_trial, free, ndof, eps)
            try:
                ddelta = np.linalg.solve(Kt, -Rf)
            except np.linalg.LinAlgError:
                break
            for k, dof in enumerate(free):
                d_trial[dof] += ddelta[k]

        if converged:
            d = d_trial
            lam = lam_try
            Kt_conv = tangent_free_numerical(X0, elems, d, free, ndof, eps)
            eigmin = float(np.min(np.linalg.eigvalsh(Kt_conv)))
            history.append((lam, d.copy(), eigmin))
            if verbose:
                print(f"    lambda={lam:7.4f}  iter={it+1:2d}  eigmin(Kt)={eigmin: .4e}")
            if abs(lam - lambda_target) < 1e-9:
                reached_target = True
            dlam = min(dlam * 1.3, lambda_target / 10)   # recupera paso tras converger
        else:
            dlam /= 2.0
            if dlam < min_dlam:
                if verbose:
                    print(f"    [PUNTO LIMITE] no converge para lambda>{lam:.4f} "
                          f"(paso minimo alcanzado, residual={resnorm:.2e})")
                break

    return history, reached_target


# ------------------------------------------------------------------
def refine_bifurcation(X0, elems, F_ref, free, ndof, l0, d0, l1, d1,
                       n_bisect=8, max_iter=25, tol=1e-6, eps=1e-6):
    """Refina por biseccion el cruce eigmin(Kt)=0 dentro de [l0,l1]
    (e(l0)>0, e(l1)<0), resolviendo el equilibrio en cada punto medio
    con Newton-Raphson (prediccion = solucion convergida mas cercana)."""
    reftol_scale = max(1.0, np.linalg.norm(F_ref[free]))

    def solve_at(lam, d_guess):
        d = d_guess.copy()
        for _ in range(max_iter):
            R = corot_internal_forces(X0, elems, d, ndof) - lam * F_ref
            Rf = R[free]
            if np.linalg.norm(Rf) < tol * reftol_scale:
                break
            Kt = tangent_free_numerical(X0, elems, d, free, ndof, eps)
            ddelta = np.linalg.solve(Kt, -Rf)
            for k, dof in enumerate(free):
                d[dof] += ddelta[k]
        eigmin = float(np.min(np.linalg.eigvalsh(
            tangent_free_numerical(X0, elems, d, free, ndof, eps))))
        return d, eigmin

    for _ in range(n_bisect):
        lm = 0.5 * (l0 + l1)
        dm, em = solve_at(lm, 0.5 * (d0 + d1))
        if em > 0:
            l0, d0 = lm, dm
        else:
            l1, d1 = lm, dm
    return 0.5 * (l0 + l1)


def run_case(nombre, alpha, L, L1, b, h, cover, s, water_d, lambda_cr_lineal,
            ne=10, margen=1.3, n_steps=60):
    fr, geom = build_gable(alpha, L, L1, b, h, q_kgm=0.0, covering_kgm2=cover,
                           s_trib=s, water_depth_m=water_d, wind_uplift_kgm2=0.0,
                           ne_incl=ne, ne_cent=ne, support='pinned')
    ndof = 3 * len(fr.nodes)
    X0, elems = precompute_elements(fr)
    F_ref = fr.F.copy()
    free = fr.free

    lambda_target = margen * lambda_cr_lineal
    print(f"\n[{nombre}] D={geom['D']:.1f} m, alpha={alpha:.1f} deg, "
          f"lambda_cr(lineal)={lambda_cr_lineal:.3f}, objetivo no lineal={lambda_target:.3f}")
    history, reached = solve_nonlinear_path(X0, elems, F_ref, free, ndof,
                                            lambda_target, n_steps=n_steps, verbose=True)
    if not history:
        print("    No se logro convergencia ni siquiera para el primer paso de carga.")
        return None

    lam_max = history[-1][0]
    # comprobacion de consistencia con el modelo lineal para carga pequenia
    lam_small = history[0][0]
    d_small = history[0][1]
    defl_nl_small = np.max(np.abs(d_small[1::3]))
    defl_lin_small = lam_small * np.max(np.abs(fr.d[1::3]))
    diff_pct = abs(defl_nl_small - defl_lin_small) / defl_lin_small * 100
    print(f"    Chequeo a carga pequenia (lambda={lam_small:.4f}): "
          f"flecha no lineal={defl_nl_small*1000:.4f} mm vs. lineal escalada="
          f"{defl_lin_small*1000:.4f} mm (diff {diff_pct:.2f}%)")

    # localizar por interpolacion el primer cruce por cero de eigmin(Kt):
    # es la bifurcacion/punto critico NO LINEAL sobre la rama primaria de
    # equilibrio (mas alla de ese punto, la rama simetrica sigue existiendo
    # como solucion matematica pero es INESTABLE: eigmin<0).
    lam_bif = None
    for (l0, d0, e0), (l1, d1, e1) in zip(history[:-1], history[1:]):
        if e0 > 0 and e1 <= 0:
            lam_bif = refine_bifurcation(X0, elems, F_ref, free, ndof, l0, d0, l1, d1)
            break

    if not reached and lam_bif is None:
        print(f"    -> PUNTO LIMITE (snap-through, sin bifurcacion previa) en lambda ~= {lam_max:.3f} "
              f"(lambda_cr lineal={lambda_cr_lineal:.3f}).")
    elif lam_bif is not None:
        diff_bif_pct = (lam_bif - lambda_cr_lineal) / lambda_cr_lineal * 100
        print(f"    -> BIFURCACION no lineal (cruce eigmin(Kt)=0, interpolado) en "
              f"lambda_bif={lam_bif:.3f}  vs. lambda_cr LINEAL={lambda_cr_lineal:.3f} "
              f"({diff_bif_pct:+.1f}%).")
        if lam_bif < lambda_cr_lineal:
            print(f"       El pandeo LINEAL es ligeramente OPTIMISTA (bifurcacion no lineal antes); "
                  f"la diferencia debe absorberla el margen de FS.")
        else:
            print(f"       El pandeo LINEAL sigue siendo conservador respecto a la bifurcacion no lineal.")
        print(f"       Mas alla de lambda_bif, la rama simetrica persiste como solucion matematica "
              f"pero INESTABLE (eigmin(Kt)<0): es bifurcacion, no snap-through/punto limite.")
    else:
        print(f"    -> Trayectoria alcanzo lambda={lam_max:.3f} (>= {margen:.2f}x lambda_cr lineal) "
              f"SIN bifurcacion ni punto limite detectado (eigmin(Kt) siempre positivo).")
    return dict(history=history, reached=reached, lam_max=lam_max, lam_bif=lam_bif)


# ------------------------------------------------------------------
if __name__ == "__main__":
    print("=" * 78)
    print("FRENTE A3 - TRAYECTORIA DE EQUILIBRIO NO LINEAL (SNAP-THROUGH)")
    print("=" * 78)

    # Caso 1: configuracion segura FS>=3 de OE4 (D=50 m) bajo la combinacion
    # gravitatoria+agua ya reportada (lambda_cr lineal = 3.002)
    r1 = run_case("Config. segura FS>=3, D=50 m (OE4)",
                 alpha=15.5, L=20.35, L1=10.78, b=0.100, h=0.361,
                 cover=12.0, s=12.0, water_d=0.05, lambda_cr_lineal=3.002,
                 ne=10, margen=1.3, n_steps=80)

    # Caso 2 (control cualitativo): mismo D=50, mismas 16 apoyos/seccion
    # 120x200 mm, peralte BAJO f=2 m -> ya sabiamos (Tabla oe2_peralte,
    # lineal) que lambda_cr=0.49 (inestable).  Se espera que el analisis
    # no lineal tambien falle a una carga baja, de forma consistente.
    import numpy as _np
    f_bajo = 2.0
    alpha_bajo = _np.degrees(_np.arcsin(f_bajo / 20.5))   # L~20.5 m con D=50, 16 apoyos s=9.8
    r2 = run_case("Control cualitativo: peralte bajo f=2 m (ya inestable en lineal)",
                 alpha=alpha_bajo, L=20.5, L1=50.0 - 2*20.5*_np.cos(_np.radians(alpha_bajo)),
                 b=0.120, h=0.200, cover=12.0, s=9.8, water_d=0.0, lambda_cr_lineal=0.49,
                 ne=10, margen=1.3, n_steps=80)

    print("\nFIN.")
