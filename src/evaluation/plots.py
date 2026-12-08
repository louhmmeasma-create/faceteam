"""Graphiques d'évaluation (matrice de confusion, courbes FAR/FRR)."""
from pathlib import Path

import numpy as np


def _pyplot():
    import matplotlib
    matplotlib.use("Agg")   # pas de fenêtre : on enregistre directement des images
    import matplotlib.pyplot as plt
    return plt


def plot_confusion_matrix(confusion, labels, path):
    """Matrice de confusion : lignes = vraie identité, colonnes = prédiction."""
    plt = _pyplot()
    confusion = np.asarray(confusion)
    fig, ax = plt.subplots(figsize=(1.0 + 0.9 * len(labels), 1.0 + 0.8 * len(labels)))
    image = ax.imshow(confusion, cmap="Blues")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticklabels(labels)
    ax.set_xlabel("Prédit")
    ax.set_ylabel("Réel")
    ax.set_title("Matrice de confusion")
    threshold = confusion.max() / 2.0 if confusion.size else 0
    for i in range(confusion.shape[0]):
        for j in range(confusion.shape[1]):
            ax.text(j, i, int(confusion[i, j]), ha="center", va="center",
                    color="white" if confusion[i, j] > threshold else "black")
    fig.colorbar(image, ax=ax, fraction=0.046)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_far_frr(thresholds, far, frr, path, eer_threshold=None, operating_threshold=None):
    """Courbes FAR (inconnu accepté à tort) et FRR (membre rejeté à tort) selon le seuil."""
    plt = _pyplot()
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ax.plot(thresholds, np.asarray(far) * 100, label="FAR : inconnu accepté (%)")
    ax.plot(thresholds, np.asarray(frr) * 100, label="FRR : membre rejeté (%)")
    if eer_threshold is not None:
        ax.axvline(eer_threshold, color="gray", linestyle="--", label=f"EER (seuil {eer_threshold:.2f})")
    if operating_threshold is not None:
        ax.axvline(operating_threshold, color="red", linestyle=":", label=f"seuil utilisé ({operating_threshold:.2f})")
    ax.set_xlabel("Seuil de similarité cosinus")
    ax.set_ylabel("Taux d'erreur (%)")
    ax.set_title("Compromis FAR / FRR")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_roc(far, frr, path):
    """Courbe ROC : membres bien acceptés (1 - FRR) en fonction des inconnus acceptés (FAR)."""
    plt = _pyplot()
    far = np.asarray(far) * 100
    tar = (1 - np.asarray(frr)) * 100
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot(far, tar, label="notre système")
    ax.plot([0, 100], [0, 100], color="gray", linestyle="--", label="au hasard")
    ax.set_xlabel("FAR : inconnus acceptés (%)")
    ax.set_ylabel("Membres bien reconnus (%) = 100 - FRR")
    ax.set_title("Courbe ROC")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
