# Manifest

File-by-file inventory. "Manuscript element" refers to the tables/figures of `manuscript/main.pdf`.

## code/ — core solvers

| File | Description |
|---|---|
| `iga_bspline_core.py` | B-spline basis (Cox–de Boor recursion), beam benchmarks (deflection, moment, Euler buckling), convergence checks of the C1 engine |
| `frame_solver.py` | Planar three-segment gable frame solver: axial + bending stiffness, geometric stiffness assembly, generalized eigenvalue buckling, load model hooks (covering, water, wind, seismic `seismic_kx`) |
| `herramienta_parametrica.py` | Load-model helpers: covering/water/wind evaluation, ponding index Cp, design and sweep utilities |
| `aisc_h1_ltb.py` | AISC 360-16 Section F11 lateral–torsional buckling (solid rectangular bars) and H1.1 interaction index |
| `sismo_E030.py` | Pseudo-static seismic load model with E.030 spectral coefficients (Z, S, C, R) and Rayleigh period estimate |
| `nolineal_snap_through.py` | Corotational beam–column element, load-controlled Newton–Raphson equilibrium paths, tangent-eigenvalue monitoring, bifurcation refinement |
| `verificacion_cruzada.py` | Cross-validation of the in-house solver against Pynite (independent direct-stiffness library) |
| `diseno_FS3.py` | Baseline optimizer: independent (decoupled) constraint formulation (stress, buckling, ponding, deflection) |
| `reoptimizacion_cierre.py` | Optimizer with the coupled constraint set (adds H1 under gravity+water and seismic, seismic stress, knowledge factor 0.95) |

## code/ — study scripts (P-phases)

| File | Outputs | Manuscript element |
|---|---|---|
| `p11_barrido_D_dual.py` | `results/p11_barrido_D_dual.csv`, `results/log_p11_barrido_D_dual.txt` | Table 4 |
| `p11_figura_penalizacion.py` | `figures/11_penalty_vs_span.png` | Fig. 3 |
| `p12_mapa_dominio.py` | `results/p12_mapa_dominio.npz`, `figures/12_design_domain_map.png` (supports `--replot`) | Fig. 4 |
| `p13_barrido_peralte_U.py` | `results/p13_forense_U.csv`, `results/p13_interaccion_vs_f.csv`, `figures/13_interaction_vs_rise.png`, `results/log_p13_barrido_peralte_U.txt` | Table 3, Fig. 2 |
| `p21_asd_lrfd.py` | `results/p21_asd_lrfd.csv`, `results/log_p21_asd_lrfd.txt` | Table 7 |
| `p22_multiarranque.py` | `results/p22_multiarranque_*.csv`, `results/p22_convergencia_seed*.csv`, `figures/14_multistart_convergence.png` | Fig. 5 |
| `p23_p24_convergencia_modos.py` | `results/p23_convergencia_malla.csv`, `figures/15_buckling_modes.png`, `results/log_p23_p24.txt` | Table 2, Fig. 6 |
| `p25_imperfecciones.py` | `results/p25_imperfecciones.csv`, `results/p25_trayectorias.csv`, `results/log_p25_imperfecciones.txt` | Table 6 |
| `p25b_refina_L500.py` | refined L/500 limit point, `results/log_p25b_refina_L500.txt` | Table 6 (L/500 row) |
| `p25c_figura.py` | `figures/16_imperfection_sensitivity.png` | Fig. 8 |
| `p3_paquete.py` | `results/p31_trayectorias_A3.csv`, `results/p32_sismo_cierre.csv`, `results/p33_sensibilidad_Lb.csv`, `figures/17_equilibrium_paths.png`, `results/log_p3_paquete.txt` | Fig. 7, Tables 5 and 8 |

## results/

CSV/NPZ outputs and plain-text logs of every study script above, plus the verification
logs of the core chain: `log_validaciones.txt` (analytical benchmarks),
`log_validacion_cruzada.txt` (Pynite cross-validation, Table 1), `log_sismo_E030.txt`,
`log_snap_through_A3.txt` (nonlinear solver verification), `log_aisc_h1_ltb_A4.txt`
(interaction audit of the decoupled design), `log_reoptimizacion_cierre.txt`
(reference coupled design).

## figures/

Manuscript figures at 300 dpi, English labels: `01_geometria.png` (Fig. 1),
`11_penalty_vs_span.png` (Fig. 3), `12_design_domain_map.png` (Fig. 4),
`13_interaction_vs_rise.png` (Fig. 2), `14_multistart_convergence.png` (Fig. 5),
`15_buckling_modes.png` (Fig. 6), `16_imperfection_sensitivity.png` (Fig. 8),
`17_equilibrium_paths.png` (Fig. 7).

## manuscript/

`main.tex` (elsarticle), `references.bib` (self-contained, 32 entries),
`highlights.tex`, `figures/` (copies used by the LaTeX source), `main.pdf` (compiled).
