#!/usr/bin/env python3
"""Figura 6.2 — Curva PR real de la Etapa 1 del predictor de escalamiento.

Dibuja la curva PR completa (precision_recall_curve sobre todos los umbrales)
y superpone los cuatro puntos de operación (theta = 0.25, 0.35, 0.50, 0.75).
El PR-AUC anotado corresponde al area bajo la curva dibujada.

Uso:
    PYTHONPATH=. python scripts/plot_fig_6_2_pr_curve.py
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # sin backend grafico (WSL)
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import auc

C = {"azul": "#1f4e79", "rojo": "#c0392b"}

# Puntos de operacion de la Tabla 6.5 (recall, precision)
PTS = {
    0.25: (0.981, 0.471),
    0.35: (0.947, 0.548),
    0.50: (0.859, 0.645),
    0.75: (0.519, 0.788),
}

CSV = Path("results/escalation_predictor/run_20260113_181623/pr_curve.csv")
OUT = Path("notebooks/fig_6_2_pr_curve.png")


def main():
    df = pd.read_csv(CSV)
    pr_auc = auc(df["recall"], df["precision"])
    prevalence = df["precision"].iloc[0]  # precision en recall=1

    fig, ax = plt.subplots(figsize=(5.6, 4.6))

    # Curva PR real (linea continua)
    ax.plot(df["recall"], df["precision"], "-", color=C["azul"],
            lw=1.8, label="Curva PR")

    # Linea base: clasificador aleatorio = prevalencia
    ax.axhline(prevalence, ls="--", color="0.6", lw=1,
               label=f"Base (prevalencia = {prevalence:.3f})")

    # Puntos de operacion
    for t, (r, p) in PTS.items():
        ax.scatter(r, p, color=C["rojo"], zorder=5, s=45)
        dx, dy = (7, 7) if t != 0.25 else (-8, -14)
        ha = "left" if t != 0.25 else "right"
        ax.annotate(f"θ={t:.2f}", (r, p), textcoords="offset points",
                    xytext=(dx, dy), fontsize=9, ha=ha)

    ax.set_xlabel("Recall")
    ax.set_ylabel("Precisión")
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.02)
    ax.text(0.04, 0.10, f"PR-AUC = {pr_auc:.4f}", transform=ax.transAxes,
            fontsize=11)
    ax.legend(loc="upper right", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT, dpi=150)
    print(f"PR-AUC = {pr_auc:.4f}  |  prevalencia = {prevalence:.4f}")
    print(f"guardado en {OUT}")


if __name__ == "__main__":
    main()
