# -*- coding: utf-8 -*-
r"""
frame_solver.py
===================================================================
SOLVER DE PORTICO PLANO 2D  (Euler-Bernoulli + axial)  -  Track B
-------------------------------------------------------------------
Resuelve el portico a dos aguas (gable) de TRES TRAMOS:

        P1 ____________ P2          (tramo central horizontal, L1)
          /            \
         / L           \ L          (faldones inclinados, angulo alpha)
        /               \
      S_L               S_R         (apoyos)

    D = 2 L cos(alpha) + L1   (luz entre apoyos)
    h = L sin(alpha)          (flecha geometrica / "rise")

A diferencia del modelo previo (flexion pura + factor empirico), este
solver SI captura la ACCION DE PORTICO/ARCO porque cada miembro tiene
rigidez AXIAL (EA) ademas de flexion (EI), las juntas son RIGIDAS
(rotacion continua) y los apoyos articulados desarrollan EMPUJE
HORIZONTAL real.  El elemento de viga-columna de 2 nodos y 6 GDL es
la extraccion de Bezier del elemento B-spline cubico C1 (p=3): para
miembros rectos bajo carga uniforme da el resultado nodal EXACTO de
Euler-Bernoulli (se verifica frente a 5qL^4/384EI y qL^2/8).

Convencion de GDL por nodo:  [u_x, u_y, theta]   (globales).
===================================================================
"""
import numpy as np


# ------------------------------------------------------------------
#  Elemento viga-columna 2D (axial + flexion Euler-Bernoulli)
# ------------------------------------------------------------------
def element_stiffness_local(EA, EI, Le):
    """Matriz de rigidez local 6x6.  GDL: [u1,v1,th1, u2,v2,th2]."""
    k = np.zeros((6, 6))
    # --- axial ---
    ca = EA / Le
    k[0, 0] = ca;  k[0, 3] = -ca
    k[3, 0] = -ca; k[3, 3] = ca
    # --- flexion (v, theta) ---
    c = EI / Le ** 3
    k[1, 1] = 12 * c;      k[1, 2] = 6 * Le * c;   k[1, 4] = -12 * c;     k[1, 5] = 6 * Le * c
    k[2, 1] = 6 * Le * c;  k[2, 2] = 4 * Le**2 * c; k[2, 4] = -6 * Le * c; k[2, 5] = 2 * Le**2 * c
    k[4, 1] = -12 * c;     k[4, 2] = -6 * Le * c;  k[4, 4] = 12 * c;      k[4, 5] = -6 * Le * c
    k[5, 1] = 6 * Le * c;  k[5, 2] = 2 * Le**2 * c; k[5, 4] = -6 * Le * c; k[5, 5] = 4 * Le**2 * c
    return k


def element_geometric_local(P, Le):
    """Matriz de rigidez geometrica local 6x6 (consistente).

    P = fuerza axial interna (traccion positiva).  Bajo compresion
    (P<0) reduce la rigidez transversal -> pandeo.  GDL [u1,v1,th1,u2,v2,th2].
    """
    kg = np.zeros((6, 6))
    f = P / (30.0 * Le)
    sub = np.array([
        [36,    3*Le,    -36,   3*Le],
        [3*Le,  4*Le**2, -3*Le, -Le**2],
        [-36,  -3*Le,     36,  -3*Le],
        [3*Le, -Le**2,   -3*Le, 4*Le**2],
    ]) * f
    idx = [1, 2, 4, 5]
    for a in range(4):
        for bb in range(4):
            kg[idx[a], idx[bb]] = sub[a, bb]
    return kg


def transformation_matrix(c, s):
    """Matriz de rotacion local<-global 6x6.  c=cos(phi), s=sin(phi)."""
    T = np.zeros((6, 6))
    R = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
    T[0:3, 0:3] = R
    T[3:6, 3:6] = R
    return T


def consistent_load_local(qx, qy, phi, Le):
    """Cargas nodales consistentes (locales) para carga distribuida
    global (qx, qy) por unidad de longitud del miembro.

    Proyecta (qx,qy) a ejes locales:  eje axial t=(cos,sin),
    eje transversal n=(-sin,cos).  Devuelve vector local de 6 GDL.
    """
    c, s = np.cos(phi), np.sin(phi)
    p_ax = qx * c + qy * s        # componente axial (a lo largo de t)
    p_tr = -qx * s + qy * c       # componente transversal (a lo largo de n)
    fe = np.array([
        p_ax * Le / 2,
        p_tr * Le / 2,
        p_tr * Le ** 2 / 12,
        p_ax * Le / 2,
        p_tr * Le / 2,
        -p_tr * Le ** 2 / 12,
    ])
    return fe


class Frame2D:
    """Ensamblador y solver de portico plano."""

    def __init__(self):
        self.nodes = []       # lista de (x, y)
        self.elements = []    # lista de dict: n1, n2, EA, EI, A, I, c_fib
        self.supports = {}    # nodo -> (bx, by, bth) True=restringido
        self.nodal_loads = {} # nodo -> (Fx, Fy, M)

    def add_node(self, x, y):
        self.nodes.append((x, y))
        return len(self.nodes) - 1

    def add_element(self, n1, n2, E, A, I, c_fib, q_global=(0.0, 0.0)):
        self.elements.append(dict(n1=n1, n2=n2, E=E, A=A, I=I,
                                  c_fib=c_fib, q=q_global))

    def add_support(self, node, bx, by, bth):
        self.supports[node] = (bx, by, bth)

    # --------------------------------------------------------------
    def solve(self):
        nn = len(self.nodes)
        ndof = 3 * nn
        K = np.zeros((ndof, ndof))
        F = np.zeros(ndof)

        self._elem_cache = []
        for el in self.elements:
            (x1, y1), (x2, y2) = self.nodes[el['n1']], self.nodes[el['n2']]
            dx, dy = x2 - x1, y2 - y1
            Le = np.hypot(dx, dy)
            c, s = dx / Le, dy / Le
            phi = np.arctan2(dy, dx)
            EA, EI = el['E'] * el['A'], el['E'] * el['I']

            kl = element_stiffness_local(EA, EI, Le)
            T = transformation_matrix(c, s)
            kg = T.T @ kl @ T

            qx, qy = el['q']
            fe_l = consistent_load_local(qx, qy, phi, Le)
            fe_g = T.T @ fe_l

            dofs = [3*el['n1'], 3*el['n1']+1, 3*el['n1']+2,
                    3*el['n2'], 3*el['n2']+1, 3*el['n2']+2]
            for a in range(6):
                F[dofs[a]] += fe_g[a]
                for bb in range(6):
                    K[dofs[a], dofs[bb]] += kg[a, bb]
            self._elem_cache.append(dict(el=el, Le=Le, c=c, s=s, phi=phi,
                                         kl=kl, T=T, fe_l=fe_l, dofs=dofs))

        # cargas nodales
        for nd, (Fx, Fy, M) in self.nodal_loads.items():
            F[3*nd] += Fx; F[3*nd+1] += Fy; F[3*nd+2] += M

        # condiciones de contorno
        fixed = []
        for nd, (bx, by, bth) in self.supports.items():
            if bx:  fixed.append(3*nd)
            if by:  fixed.append(3*nd+1)
            if bth: fixed.append(3*nd+2)
        free = [i for i in range(ndof) if i not in fixed]

        Kff = K[np.ix_(free, free)]
        d = np.zeros(ndof)
        d[free] = np.linalg.solve(Kff, F[free])

        # reacciones
        R = K @ d - F
        self.d, self.R, self.K, self.F, self.free, self.fixed = d, R, K, F, free, fixed
        return d

    # --------------------------------------------------------------
    def member_forces(self):
        """Esfuerzos en extremos de cada miembro (locales) y tension
        maxima por miembro.  Devuelve lista de dicts.
        """
        out = []
        for cache in self._elem_cache:
            el, T, kl, fe_l, dofs = (cache['el'], cache['T'], cache['kl'],
                                     cache['fe_l'], cache['dofs'])
            d_g = self.d[dofs]
            d_l = T @ d_g
            s = kl @ d_l - fe_l           # esfuerzos nodales locales
            # convencion: N>0 traccion. s[0] es fuerza en u1.
            N1, V1, M1 = s[0], s[1], s[2]
            N2, V2, M2 = s[3], s[4], s[5]
            N_axial = -N1                 # fuerza axial interna (traccion +)
            # momento maximo: en los extremos y, si el cortante cambia de
            # signo dentro, en el punto de cortante nulo.
            Le = cache['Le']
            qx, qy = el['q']
            phi = cache['phi']
            p_tr = -qx*np.sin(phi) + qy*np.cos(phi)
            Mmax_int = max(abs(M1), abs(M2))
            if abs(p_tr) > 1e-12:
                # M(x) = -M1 + V_shear1 * x - p_tr x^2/2 ; cortante nulo:
                xstar = (-V1) / p_tr if abs(p_tr) > 0 else -1
                # nota: V interno = -V1 + p_tr*x ; nulo en x = V1/p_tr
                xstar = (V1) / p_tr
                if 0 < xstar < Le:
                    Mx = -M1 + V1 * xstar - 0.5 * p_tr * xstar**2
                    Mmax_int = max(Mmax_int, abs(Mx))
            A, I, cfib = el['A'], el['I'], el['c_fib']
            sigma = abs(N_axial)/A + Mmax_int * cfib / I
            out.append(dict(N=N_axial, M1=M1, M2=M2, Mmax=Mmax_int,
                            sigma=sigma, Le=Le))
        return out

    # --------------------------------------------------------------
    def max_vertical_deflection(self):
        """Maximo |u_y| sobre todos los nodos (m)."""
        uy = self.d[1::3]
        return np.max(np.abs(uy))

    def support_reactions(self):
        """Reacciones (Fx, Fy, M) en cada nodo apoyado."""
        out = {}
        for nd in self.supports:
            out[nd] = (self.R[3*nd], self.R[3*nd+1], self.R[3*nd+2])
        return out

    # --------------------------------------------------------------
    def buckling_analysis(self):
        """Pandeo lineal (autovalores).  Resuelve  K phi = lambda (-Kg) phi
        con Kg ensamblada a partir de las fuerzas axiales del estado de
        carga resuelto.  Devuelve el factor critico lambda_cr (la carga
        aplicada se puede escalar por lambda_cr antes de pandear) y el
        modo.  lambda_cr > 1 => estable frente a la carga actual.
        """
        from scipy.linalg import eig
        ndof = 3 * len(self.nodes)
        Kg = np.zeros((ndof, ndof))
        mf = self.member_forces()
        for cache, forces in zip(self._elem_cache, mf):
            P = forces['N']                       # traccion +
            Le, T, dofs = cache['Le'], cache['T'], cache['dofs']
            kg_l = element_geometric_local(P, Le)
            kg_g = T.T @ kg_l @ T
            for a in range(6):
                for bb in range(6):
                    Kg[dofs[a], dofs[bb]] += kg_g[a, bb]

        free = self.free
        Kff = self.K[np.ix_(free, free)]
        Kgff = Kg[np.ix_(free, free)]
        # (K + lambda Kg) phi = 0  ->  K phi = -lambda Kg phi
        try:
            vals = eig(Kff, -Kgff, right=False)
        except Exception:
            return np.inf, None
        vals = vals[np.isfinite(vals)]
        real = vals[np.abs(vals.imag) < 1e-6 * (np.abs(vals.real) + 1)].real
        pos = real[real > 1e-8]
        if len(pos) == 0:
            return np.inf, None
        return float(np.min(pos)), None


# ------------------------------------------------------------------
#  Constructor del portico a dos aguas de tres tramos
# ------------------------------------------------------------------
RHO_STEEL = 7850.0   # densidad del acero (kg/m^3)
G_ACC = 9.81         # gravedad (m/s^2)


def build_gable(alpha_deg, L, L1, b, h, E=200e9, q_kgm=30.0,
                ne_incl=20, ne_cent=20, support='pinned',
                load_mode='along_member', self_weight=True,
                covering_kgm2=0.0, s_trib=1.0, water_depth_m=0.0,
                wind_uplift_kgm2=0.0, seismic_kx=0.0):
    """Construye y resuelve el gable.

    Parametros
    ----------
    alpha_deg : angulo de inclinacion de los faldones (grados)
    L         : longitud de cada faldon inclinado (m)
    L1        : longitud del tramo central horizontal (m)
    b, h      : ancho y canto (altura en el plano de flexion) de la
                seccion rectangular (m).  I = b h^3 / 12, c_fib = h/2.
    support   : 'pinned'  -> ambos apoyos articulados (ux,uy fijos)
                            => desarrolla empuje horizontal (arco)
                'roller'  -> izq. articulado, der. rodillo (solo uy)
                            => sin empuje (comportamiento de viga)
    load_mode : 'along_member' (q por m de eje) o 'projected'
                (q por m de proyeccion horizontal)
    seismic_kx : coeficiente sismico horizontal k=Z*U*C*S/R (E.030).  Se
                aplica como carga distribuida horizontal proporcional al
                peso PERMANENTE (peso propio+cobertura, sin agua ni
                viento) de cada miembro: qx = seismic_kx * q_grav,
                misma magnitud en faldones y tramo central porque la
                seccion es constante.  0.0 => sin sismo (caso por defecto).

    Devuelve el objeto Frame2D ya resuelto y un dict de geometria.
    """
    alpha = np.radians(alpha_deg)
    ca, sa = np.cos(alpha), np.sin(alpha)
    A = b * h
    I = b * h ** 3 / 12.0
    c_fib = h / 2.0
    q = q_kgm * G_ACC                     # carga lineal directa (N/m), legado
    sw = RHO_STEEL * A * G_ACC if self_weight else 0.0   # peso propio (N/m)
    # cargas de area -> lineales mediante ancho tributario s_trib
    dead_cover = covering_kgm2 * s_trib * G_ACC          # cobertura (N/m)
    water_line = water_depth_m * 1000.0 * s_trib * G_ACC # agua sobre el central (N/m)
    wind_up    = wind_uplift_kgm2 * s_trib * G_ACC       # succion de viento (N/m, hacia arriba)
    q_grav = sw + dead_cover + q          # gravitatoria por m de eje (sin agua)
    q_tot = q_grav                        # compat
    q_incl_v = q_grav - wind_up                   # faldones (drenan: sin agua)
    q_cent_v = q_grav + water_line - wind_up      # tramo central (acumula agua)
    qx_seismic = seismic_kx * q_grav              # sismo: prop. al peso permanente
    D = 2 * L * ca + L1
    H = L * sa

    fr = Frame2D()

    # vertices
    SL = (0.0, 0.0)
    P1 = (L * ca, L * sa)
    P2 = (L * ca + L1, L * sa)
    SR = (2 * L * ca + L1, 0.0)

    def add_member(pA, pB, ne, q_perp_axis):
        """Crea ne elementos entre pA y pB; devuelve indices nodales
        de los extremos.  q_perp_axis = carga global (qx,qy) por m de
        eje del miembro."""
        xs = np.linspace(pA[0], pB[0], ne + 1)
        ys = np.linspace(pA[1], pB[1], ne + 1)
        node_ids = [fr.add_node(x, y) for x, y in zip(xs, ys)]
        for k in range(ne):
            fr.add_element(node_ids[k], node_ids[k+1], E, A, I, c_fib,
                           q_global=q_perp_axis)
        return node_ids

    # cargas por m de EJE: vertical (agua solo en el tramo central) +
    # horizontal sismica (si seismic_kx != 0), misma en todos los miembros
    q_incl = (qx_seismic, -q_incl_v)
    q_cent = (qx_seismic, -q_cent_v)

    nL = add_member(SL, P1, ne_incl, q_incl)
    nC = add_member(P1, P2, ne_cent, q_cent)
    nR = add_member(P2, SR, ne_incl, q_incl)

    # unir nodos coincidentes en P1 y P2 (junta rigida): reutilizar
    # ultimo nodo de un tramo como primer nodo del siguiente.  Como
    # add_member crea nodos nuevos, fusionamos por proximidad:
    fr = _merge_coincident(fr)

    # apoyos (re-localizar indices de SL y SR tras la fusion)
    iSL = _find_node(fr, SL)
    iSR = _find_node(fr, SR)
    if support == 'pinned':
        fr.add_support(iSL, True, True, False)
        fr.add_support(iSR, True, True, False)
    elif support == 'roller':
        fr.add_support(iSL, True, True, False)
        fr.add_support(iSR, False, True, False)
    elif support == 'fixed':
        fr.add_support(iSL, True, True, True)
        fr.add_support(iSR, True, True, True)

    fr.solve()
    geom = dict(D=D, H_rise=H, A=A, I=I, c_fib=c_fib, q=q, sw=sw,
                q_tot=q_tot, q_incl_v=q_incl_v, q_cent_v=q_cent_v,
                q_grav=q_grav, seismic_kx=seismic_kx, qx_seismic=qx_seismic,
                s_trib=s_trib, covering_kgm2=covering_kgm2,
                water_depth_m=water_depth_m, iSL=iSL, iSR=iSR,
                alpha_deg=alpha_deg, L=L, L1=L1, b=b, h=h, E=E)
    return fr, geom


def _merge_coincident(fr, tol=1e-9):
    """Fusiona nodos coincidentes y reindexa elementos."""
    new = Frame2D()
    mapping = {}
    coords = []
    for i, (x, y) in enumerate(fr.nodes):
        found = None
        for j, (xx, yy) in enumerate(coords):
            if abs(x-xx) < tol and abs(y-yy) < tol:
                found = j; break
        if found is None:
            coords.append((x, y))
            mapping[i] = len(coords) - 1
        else:
            mapping[i] = found
    new.nodes = coords
    for el in fr.elements:
        new.add_element(mapping[el['n1']], mapping[el['n2']],
                        el['E'], el['A'], el['I'], el['c_fib'], el['q'])
    return new


def _find_node(fr, pt, tol=1e-6):
    for i, (x, y) in enumerate(fr.nodes):
        if abs(x-pt[0]) < tol and abs(y-pt[1]) < tol:
            return i
    raise ValueError("nodo no encontrado")


# ------------------------------------------------------------------
if __name__ == "__main__":
    print("=" * 64)
    print("VALIDACION DEL SOLVER DE PORTICO  (Track B)")
    print("=" * 64)

    E = 200e9
    q_kgm = 30.0
    q = q_kgm * 9.81

    # ---- Validacion 1: viga simple horizontal (alpha=0, L1=luz) -----
    # Un gable con alpha=0 degenera; en su lugar validamos un solo
    # tramo recto biapoyado construido directamente.
    print("\n[1] Viga biapoyada recta L=10 m, seccion 0.2x0.05 (rodillo):")
    Lb, b, h = 10.0, 0.20, 0.05
    I = b*h**3/12; A = b*h
    fr = Frame2D()
    ne = 40
    xs = np.linspace(0, Lb, ne+1)
    nid = [fr.add_node(x, 0.0) for x in xs]
    for k in range(ne):
        fr.add_element(nid[k], nid[k+1], E, A, I, h/2, q_global=(0.0, -q))
    fr.add_support(nid[0], True, True, False)
    fr.add_support(nid[-1], False, True, False)
    fr.solve()
    w_num = fr.max_vertical_deflection()
    w_exact = 5*q*Lb**4/(384*E*I)
    M_num = max(mf['Mmax'] for mf in fr.member_forces())
    M_exact = q*Lb**2/8
    print(f"    flecha:  num={w_num*1000:.5f} mm   exacta={w_exact*1000:.5f} mm"
          f"   err={abs(w_num-w_exact)/w_exact:.2e}")
    print(f"    M_max :  num={M_num:.3f} N.m      exacta={M_exact:.3f} N.m"
          f"   err={abs(M_num-M_exact)/M_exact:.2e}")

    # ---- Validacion 2: empuje horizontal de arco (gable articulado) --
    print("\n[2] Gable articulado-articulado: empuje horizontal H")
    print("    comparacion con arco triarticulado equivalente H~qD^2/(8 f)")
    alpha, L, L1, bb, hh = 30.0, 6.0, 4.0, 0.20, 0.20
    fr, geom = build_gable(alpha, L, L1, bb, hh, E=E, q_kgm=q_kgm,
                           support='pinned')
    reac = fr.support_reactions()
    Hx = abs(reac[geom['iSL']][0])
    Vtot = sum(reac[n][1] for n in reac)
    Wtot = geom['q_tot'] * (2*L + L1)    # incluye peso propio
    D, f = geom['D'], geom['H_rise']
    H_arch = geom['q_tot'] * D**2 / (8*f)   # arco parabolico triarticulado
    print(f"    D={D:.3f} m,  flecha geom f={f:.3f} m,  W_total={Wtot:.1f} N")
    print(f"    Reaccion vertical total = {Vtot:.1f} N  (debe ~= W={Wtot:.1f})")
    print(f"    Empuje horizontal FE  H = {Hx:.1f} N")
    print(f"    Arco parabolico (ref) H = {H_arch:.1f} N  (orden de magnitud)")

    # ---- Validacion 3: arco vs viga (efecto del empuje) --------------
    print("\n[3] Mismo gable: articulado (arco) vs rodillo (viga)")
    fr_p, g = build_gable(alpha, L, L1, bb, hh, support='pinned')
    fr_r, _ = build_gable(alpha, L, L1, bb, hh, support='roller')
    wp = fr_p.max_vertical_deflection()*1000
    wr = fr_r.max_vertical_deflection()*1000
    sp = max(m['sigma'] for m in fr_p.member_forces())/1e6
    sr = max(m['sigma'] for m in fr_r.member_forces())/1e6
    print(f"    articulado (arco): flecha={wp:.3f} mm,  sigma_max={sp:.2f} MPa")
    print(f"    rodillo (viga)   : flecha={wr:.3f} mm,  sigma_max={sr:.2f} MPa")
    print(f"    -> el empuje reduce flecha x{wr/wp:.1f} y tension x{sr/sp:.1f}")

    # ---- Validacion 4: pandeo de Euler (columna biarticulada) --------
    print("\n[4] Pandeo: columna vertical biarticulada bajo carga axial P")
    Lc = 5.0; bc, hc = 0.10, 0.10
    Ic = bc*hc**3/12; Ac = bc*hc
    Pref = 1000.0  # carga axial de referencia (N) en cabeza
    fr = Frame2D()
    nec = 20
    ys = np.linspace(0, Lc, nec+1)
    nid = [fr.add_node(0.0, y) for y in ys]
    for k in range(nec):
        fr.add_element(nid[k], nid[k+1], E, Ac, Ic, hc/2)
    fr.add_support(nid[0], True, True, False)     # base articulada
    fr.add_support(nid[-1], True, False, False)   # cabeza: guiada lateral
    fr.nodal_loads[nid[-1]] = (0.0, -Pref, 0.0)   # compresion
    fr.solve()
    lam, _ = fr.buckling_analysis()
    Pcr_num = lam * Pref
    Pcr_euler = np.pi**2 * E * Ic / Lc**2
    print(f"    P_cr numerico = {Pcr_num:.1f} N   Euler pi^2EI/L^2 = {Pcr_euler:.1f} N"
          f"   err={abs(Pcr_num-Pcr_euler)/Pcr_euler:.2e}")
