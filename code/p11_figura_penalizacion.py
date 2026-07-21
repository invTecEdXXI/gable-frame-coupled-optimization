# -*- coding: utf-8 -*-
"""
p11_figura_penalizacion.py
===================================================================
P1.1 -- Figura de penalizacion del acoplamiento vs la luz D.
Lee resultados/p11_barrido_D_dual.csv y produce la figura (en ingles,
para el manuscrito de Structures):
  (a) peso optimo vs D para ambas formulaciones
  (b) penalizacion de peso dW% vs D
  (c) angulo optimo alpha vs D (el acoplado se estabiliza en ~20-22 deg)
  (d) indice de interaccion U del optimo desacoplado (auditoria) vs D
Salida: figuras/11_penalty_vs_span.png
===================================================================
"""
import csv
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
CSV = os.path.join(HERE, '..', 'resultados', 'p11_barrido_D_dual.csv')
OUT = os.path.join(HERE, '..', 'figuras', '11_penalty_vs_span.png')

rows = list(csv.DictReader(open(CSV, encoding='utf-8')))
dec = {float(r['D_m']): r for r in rows if r['formulacion'] == 'desacoplada'}
aco = {float(r['D_m']): r for r in rows if r['formulacion'] == 'acoplada'}
D = sorted(dec.keys())

W_d = np.array([float(dec[d]['W_kg']) for d in D]) / 1000.0   # t
W_a = np.array([float(aco[d]['W_kg']) for d in D]) / 1000.0
dW = (W_a / W_d - 1) * 100
al_d = np.array([float(dec[d]['alpha_deg']) for d in D])
al_a = np.array([float(aco[d]['alpha_deg']) for d in D])
U_aud = np.array([max(float(dec[d]['U_h1_agua']), float(dec[d]['U_h1_sismo'])) for d in D])

C_DEC = '#c0392b'   # decoupled: red
C_ACO = '#1f618d'   # coupled: blue

fig, axs = plt.subplots(2, 2, figsize=(10.5, 7.6))

ax = axs[0, 0]
ax.plot(D, W_d, 'o-', color=C_DEC, label='Decoupled checks ($\\sigma$, $\\lambda_{cr}$ separate)')
ax.plot(D, W_a, 's-', color=C_ACO, label='Coupled interaction (AISC H1 enforced)')
ax.set_xlabel('Target span $D$ (m)')
ax.set_ylabel('Optimized steel weight (t)')
ax.set_title('(a) Minimum-weight optimum vs span', fontsize=10)
ax.legend(fontsize=8)
ax.grid(alpha=0.3)

ax = axs[0, 1]
ax.plot(D, dW, 'd-', color='#7d3c98')
ax.set_xlabel('Target span $D$ (m)')
ax.set_ylabel('Weight penalty $\\Delta W$ (%)')
ax.set_title('(b) Weight penalty of enforcing the coupled constraint', fontsize=10)
ax.set_ylim(0, max(dW) * 1.25)
for x, y in zip(D, dW):
    ax.annotate(f'{y:.1f}%', (x, y), textcoords='offset points', xytext=(0, 7),
                ha='center', fontsize=8)
ax.grid(alpha=0.3)

ax = axs[1, 0]
ax.plot(D, al_d, 'o-', color=C_DEC, label='Decoupled optimum')
ax.plot(D, al_a, 's-', color=C_ACO, label='Coupled optimum')
ax.axhspan(20, 22, color=C_ACO, alpha=0.10, lw=0)
ax.set_xlabel('Target span $D$ (m)')
ax.set_ylabel('Optimal roof angle $\\alpha$ (deg)')
ax.set_title('(c) Optimal rise angle: coupling favors steeper roofs', fontsize=10)
ax.legend(fontsize=8)
ax.grid(alpha=0.3)

ax = axs[1, 1]
ax.plot(D, U_aud, '^-', color=C_DEC)
ax.axhline(1.0, color='k', lw=1.0, ls='--')
ax.text(D[0], 1.012, 'H1 limit $U=1.0$', fontsize=8)
ax.set_xlabel('Target span $D$ (m)')
ax.set_ylabel('Interaction index $U$ (audit)')
ax.set_title('(d) H1 audit of the decoupled optimum: infeasible at every span', fontsize=10)
ax.set_ylim(0.9, max(U_aud) * 1.1)
for x, y in zip(D, U_aud):
    ax.annotate(f'{y:.2f}', (x, y), textcoords='offset points', xytext=(0, 7),
                ha='center', fontsize=8)
ax.grid(alpha=0.3)

fig.suptitle('Span optimization of the three-segment gable frame: decoupled vs coupled '
             'strength-stability constraints', fontsize=11)
fig.tight_layout(rect=[0, 0, 1, 0.96])
os.makedirs(os.path.dirname(OUT), exist_ok=True)
fig.savefig(OUT, dpi=300)
print(f'Figura escrita: {os.path.abspath(OUT)}')
