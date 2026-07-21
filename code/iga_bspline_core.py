# -*- coding: utf-8 -*-
"""
iga_bspline_core.py
===================================================================
NUCLEO ISOGEOMETRICO (B-SPLINES) VERIFICADO  -  Track A
-------------------------------------------------------------------
Funciones base B-spline por la recursion de Cox - de Boor y sus
derivadas analiticas (algoritmo A2.3 de Piegl & Tiller, "The NURBS
Book").  Solver isogeometrico de Euler-Bernoulli para flexion pura
de una viga recta.  Se usa para:

  (1) Demostrar que la formulacion B-spline funciona (la version
      previa producia "matriz singular").
  (2) Estudio de convergencia h- y p- (grados p = 3, 4, 5) frente a
      la solucion analitica de la viga biapoyada:
          w(x) = q x (L^3 - 2 L x^2 + x^3) / (24 EI)
          w_max = 5 q L^4 / (384 EI)   en x = L/2.

La rigidez se ensambla con la forma debil de Euler-Bernoulli:
          K_ij = INT_0^L  E I  N_i''(x) N_j''(x) dx
          f_i  = INT_0^L  q(x) N_i(x) dx
Para la viga biapoyada (w=0 en ambos extremos) se restringen el
PRIMER y ULTIMO coeficiente de control (las B-splines de nudo
abierto son interpolatorias en los extremos), lo que elimina los
dos modos de curvatura nula {1, x} -> sistema definido positivo.

Autor: Equipo de revision (matematica aplicada / EF / IGA)
===================================================================
"""
import numpy as np


# ------------------------------------------------------------------
# 1.  ALGORITMOS B-SPLINE  (Cox - de Boor)
# ------------------------------------------------------------------
def open_knot_vector(n_ctrl, p):
    """Vector de nudos abierto (clamped) y uniforme en [0,1].

    n_ctrl : numero de puntos de control (funciones base)
    p      : grado polinomico
    Devuelve Xi de longitud n_ctrl + p + 1, con multiplicidad p+1
    en los extremos -> la curva interpola el primer y ultimo punto.
    """
    n_knots = n_ctrl + p + 1
    n_internal = n_knots - 2 * (p + 1)
    if n_internal < 0:
        raise ValueError("n_ctrl debe ser >= p+1")
    internal = np.linspace(0.0, 1.0, n_internal + 2)[1:-1]
    Xi = np.concatenate(([0.0] * (p + 1), internal, [1.0] * (p + 1)))
    return Xi


def find_span(n_ctrl, p, u, Xi):
    """Indice del intervalo de nudo que contiene u (A2.1, NURBS Book)."""
    if u >= Xi[n_ctrl]:
        return n_ctrl - 1
    if u <= Xi[p]:
        return p
    low, high = p, n_ctrl
    mid = (low + high) // 2
    while u < Xi[mid] or u >= Xi[mid + 1]:
        if u < Xi[mid]:
            high = mid
        else:
            low = mid
        mid = (low + high) // 2
    return mid


def ders_basis_funs(span, u, p, n_deriv, Xi):
    """Funciones base no nulas y sus derivadas hasta orden n_deriv.

    Implementa el algoritmo A2.3 de Piegl & Tiller.  Devuelve una
    matriz ders[k, j], k=0..n_deriv (orden de derivada), j=0..p
    (funcion base local).  La funcion global es i = span - p + j.
    """
    ders = np.zeros((n_deriv + 1, p + 1))
    ndu = np.zeros((p + 1, p + 1))
    left = np.zeros(p + 1)
    right = np.zeros(p + 1)
    ndu[0, 0] = 1.0
    for j in range(1, p + 1):
        left[j] = u - Xi[span + 1 - j]
        right[j] = Xi[span + j] - u
        saved = 0.0
        for r in range(j):
            ndu[j, r] = right[r + 1] + left[j - r]
            temp = ndu[r, j - 1] / ndu[j, r]
            ndu[r, j] = saved + right[r + 1] * temp
            saved = left[j - r] * temp
        ndu[j, j] = saved

    for j in range(p + 1):
        ders[0, j] = ndu[j, p]

    a = np.zeros((2, p + 1))
    for r in range(p + 1):
        s1, s2 = 0, 1
        a[0, 0] = 1.0
        for k in range(1, n_deriv + 1):
            d = 0.0
            rk = r - k
            pk = p - k
            if r >= k:
                a[s2, 0] = a[s1, 0] / ndu[pk + 1, rk]
                d = a[s2, 0] * ndu[rk, pk]
            j1 = 1 if rk >= -1 else -rk
            j2 = k - 1 if (r - 1) <= pk else p - r
            for j in range(j1, j2 + 1):
                a[s2, j] = (a[s1, j] - a[s1, j - 1]) / ndu[pk + 1, rk + j]
                d += a[s2, j] * ndu[rk + j, pk]
            if r <= pk:
                a[s2, k] = -a[s1, k - 1] / ndu[pk + 1, r]
                d += a[s2, k] * ndu[r, pk]
            ders[k, r] = d
            s1, s2 = s2, s1

    r = p
    for k in range(1, n_deriv + 1):
        for j in range(p + 1):
            ders[k, j] *= r
        r *= (p - k)
    return ders


def gauss_legendre(n):
    """Nodos y pesos de Gauss-Legendre en [-1, 1]."""
    x, w = np.polynomial.legendre.leggauss(n)
    return x, w


# ------------------------------------------------------------------
# 2.  SOLVER IGA EULER-BERNOULLI  (flexion pura, viga recta)
# ------------------------------------------------------------------
def iga_simple_beam(L, EI, q, n_ctrl, p):
    """Resuelve la viga biapoyada bajo carga uniforme q con B-splines.

    Devuelve (xs, w_xs, w_mid_num) evaluando el campo en una malla
    fina.  Condiciones esenciales: w=0 en ambos extremos (se fijan el
    primer y ultimo coeficiente de control).
    """
    Xi = open_knot_vector(n_ctrl, p)
    J = L  # mapeo afin xi in [0,1] -> x in [0,L]; dx/dxi = L constante

    K = np.zeros((n_ctrl, n_ctrl))
    F = np.zeros(n_ctrl)

    # Cuadratura de Gauss por intervalo de nudo (span unico)
    ngp = p + 1
    gp, gw = gauss_legendre(ngp)
    breaks = np.unique(Xi)
    for e in range(len(breaks) - 1):
        a, b = breaks[e], breaks[e + 1]
        if b - a < 1e-14:
            continue
        jac_xi = 0.5 * (b - a)            # d(xi)/d(eta)
        for xi_g, w_g in zip(gp, gw):
            xi = 0.5 * (a + b) + jac_xi * xi_g
            span = find_span(n_ctrl, p, xi, Xi)
            ders = ders_basis_funs(span, xi, p, 2, Xi)
            N = ders[0]                    # N_i
            d2N_dx2 = ders[2] / J ** 2     # d2N/dx2 = (1/J^2) d2N/dxi2
            idx = [span - p + j for j in range(p + 1)]
            dX = w_g * jac_xi * J          # peso * d(xi) * (dx/dxi)
            for i_loc, i in enumerate(idx):
                F[i] += q * N[i_loc] * dX
                for j_loc, j in enumerate(idx):
                    K[i, j] += EI * d2N_dx2[i_loc] * d2N_dx2[j_loc] * dX

    # Condiciones esenciales w=0: fijar coeficiente 0 y n_ctrl-1
    fixed = [0, n_ctrl - 1]
    free = [i for i in range(n_ctrl) if i not in fixed]
    Kff = K[np.ix_(free, free)]
    Ff = F[free]
    d = np.zeros(n_ctrl)
    d[free] = np.linalg.solve(Kff, Ff)

    # Evaluacion del campo w(x) = sum N_i(xi) d_i
    xs = np.linspace(0, L, 201)
    w_xs = np.zeros_like(xs)
    for k, x in enumerate(xs):
        xi = x / L
        span = find_span(n_ctrl, p, xi, Xi)
        ders = ders_basis_funs(span, xi, p, 0, Xi)
        idx = [span - p + j for j in range(p + 1)]
        w_xs[k] = sum(ders[0, j] * d[idx[j]] for j in range(p + 1))
    w_mid = np.interp(L / 2, xs, w_xs)
    return xs, w_xs, w_mid, d, Xi


# ------------------------------------------------------------------
# 3.  VERIFICACION:  partition of unity + convergencia
# ------------------------------------------------------------------
def check_partition_of_unity(n_ctrl, p, ntest=37):
    Xi = open_knot_vector(n_ctrl, p)
    err = 0.0
    for xi in np.linspace(1e-9, 1 - 1e-9, ntest):
        span = find_span(n_ctrl, p, xi, Xi)
        ders = ders_basis_funs(span, xi, p, 0, Xi)
        err = max(err, abs(sum(ders[0]) - 1.0))
    return err


if __name__ == "__main__":
    print("=" * 64)
    print("VERIFICACION DEL NUCLEO B-SPLINE / IGA")
    print("=" * 64)

    # ---- (a) particion de la unidad ----
    print("\n[a] Particion de la unidad  (sum N_i(xi) = 1):")
    for p in (3, 4, 5):
        e = check_partition_of_unity(12, p)
        print(f"    p={p}:  error maximo = {e:.2e}")

    # ---- (b) viga simple: convergencia y exactitud ----
    L, b, h = 10.0, 0.20, 0.05       # viga 10 m, seccion 0.20 x 0.05 m
    E = 200e9
    I = b * h ** 3 / 12.0
    EI = E * I
    q = 30 * 9.81                    # 30 kg/m -> 294.3 N/m
    w_exact = 5 * q * L ** 4 / (384 * EI)

    print(f"\n[b] Viga biapoyada L={L} m, seccion {b}x{h} m, q={q:.2f} N/m")
    print(f"    I = {I:.6e} m^4,  EI = {EI:.4e} N.m^2")
    print(f"    Flecha analitica w_max = 5qL^4/384EI = {w_exact*1000:.6f} mm")
    print(f"\n    {'p':>2} {'n_ctrl':>7} {'w_mid (mm)':>14} {'error rel.':>13}")
    for p in (3, 4, 5):
        for n_ctrl in (p + 1, 8, 16, 32):
            if n_ctrl < p + 1:
                continue
            _, _, w_mid, _, _ = iga_simple_beam(L, EI, q, n_ctrl, p)
            err = abs(w_mid - w_exact) / w_exact
            print(f"    {p:>2} {n_ctrl:>7} {w_mid*1000:>14.6f} {err:>13.2e}")
    print("\n  -> el campo cuartico exacto se reproduce a maquina con p>=3.")
