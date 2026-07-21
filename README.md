# Coupled axial–flexural interaction in span optimization of shallow steel gable frames

Code, data, figures, and manuscript source for a verified computational study of span
optimization of three-segment steel gable frames, comparing an optimization formulation
with independent strength/stability constraints against one that enforces the coupled
axial–flexural interaction limit (AISC 360 H1) for target spans of 30–70 m.

Main findings reproduced by this repository:

- Optima obtained from separate stress and buckling checks violate the interaction
  limit at every span studied (U = 1.36–1.54).
- Enforcing the coupled constraint costs 13–20 % additional steel, with the penalty
  decreasing as the span grows.
- A design-domain map reveals a wide band of configurations feasible by every
  independent check but prohibited by interaction.
- The coupled optimum is robust to optimizer initialization (10 seeds, 0.03 % weight
  spread), its 0.95 linear-to-nonlinear buckling knockdown is verified for mode-1
  imperfections up to the L/1000 erection tolerance, and the qualitative conclusion is
  invariant under ASD and LRFD re-evaluation.

## Repository layout

- `code/` — Python source: core solvers and the parametric/optimization study scripts.
- `results/` — CSV tables, NPZ data, and text logs produced by the scripts.
- `figures/` — Generated figures (300 dpi, English labels).
- `manuscript/` — LaTeX source of the manuscript (Elsevier-compatible `elsarticle`
  class), self-contained bibliography (`references.bib`), figures, and compiled PDF.

## Requirements

Python 3.10+ with the packages in `requirements.txt`:

```
pip install -r requirements.txt
```

On Windows consoles, run the scripts with `PYTHONIOENCODING=utf-8`.

## Reproducing the study

Core solvers (imported by the study scripts):

| Module | Role |
|---|---|
| `iga_bspline_core.py` | B-spline basis (Cox–de Boor), beam benchmarks, convergence checks |
| `frame_solver.py` | Planar frame solver (axial + bending), geometric stiffness, eigenvalue buckling, seismic load option |
| `herramienta_parametrica.py` | Load model (covering, water, wind), ponding index, evaluation helpers |
| `aisc_h1_ltb.py` | AISC 360 Section F11 (LTB, solid rectangular bars) and H1 interaction index |
| `sismo_E030.py` | Pseudo-static seismic model (E.030 coefficients) and Rayleigh period |
| `nolineal_snap_through.py` | Corotational beam–column element, nonlinear equilibrium paths, bifurcation refinement |
| `verificacion_cruzada.py` | Cross-validation against Pynite (independent direct-stiffness solver) |
| `diseno_FS3.py` | Baseline optimizer, independent-constraint (decoupled) formulation |
| `reoptimizacion_cierre.py` | Optimizer with the coupled constraint set (reference design) |

Study scripts, mapped to the manuscript elements they produce:

| Script | Output (in `results/`, `figures/`) | Manuscript element |
|---|---|---|
| `verificacion_cruzada.py` | `log_validacion_cruzada.txt` | Table 1 (cross-validation) |
| `p23_p24_convergencia_modos.py` | `p23_convergencia_malla.csv`, `15_buckling_modes.png` | Table 2, Fig. 6 |
| `p13_barrido_peralte_U.py` | `p13_forense_U.csv`, `p13_interaccion_vs_f.csv`, `13_interaction_vs_rise.png` | Table 3, Fig. 2 |
| `p11_barrido_D_dual.py` + `p11_figura_penalizacion.py` | `p11_barrido_D_dual.csv`, `11_penalty_vs_span.png` | Table 4, Fig. 3 |
| `p12_mapa_dominio.py` | `p12_mapa_dominio.npz`, `12_design_domain_map.png` | Fig. 4 |
| `p22_multiarranque.py` | `p22_multiarranque_*.csv`, `14_multistart_convergence.png` | Fig. 5 |
| `p3_paquete.py` | `p31_trayectorias_A3.csv`, `p32_sismo_cierre.csv`, `p33_sensibilidad_Lb.csv`, `17_equilibrium_paths.png` | Fig. 7, Tables 5 and 8 |
| `p25_imperfecciones.py` + `p25b_refina_L500.py` + `p25c_figura.py` | `p25_imperfecciones.csv`, `p25_trayectorias.csv`, `16_imperfection_sensitivity.png` | Table 6, Fig. 8 |
| `p21_asd_lrfd.py` | `p21_asd_lrfd.csv` | Table 7 (ASD/LRFD, level invariance) |

Notes:

- The optimization scripts (`p11_barrido_D_dual.py`, `p22_multiarranque.py`,
  `reoptimizacion_cierre.py`, `diseno_FS3.py`) use differential evolution and may take
  hours of unattended computation; all their outputs are already included in `results/`.
- Post-processing scripts accept `--replot`-style options where applicable (see each
  script's `--help`).

## Compiling the manuscript

From `manuscript/`:

```
pdflatex main.tex
biber main
pdflatex main.tex
pdflatex main.tex
```

## License

Code is released under the MIT License (see `LICENSE`). Data and figures are released
under CC BY 4.0.

## Citation

If you use this repository, please cite the associated manuscript (reference to be
added upon publication) or the archived release of this repository.
