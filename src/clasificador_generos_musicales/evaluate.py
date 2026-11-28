"""Métricas y figuras comunes a los modelos clásicos y a la CNN."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # sin ventana: funciona en CLI, Colab y CI
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score  # noqa: E402

from . import config  # noqa: E402


def aggregate_tracks(
    proba: np.ndarray, track_ids: np.ndarray, y: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Promedia las probabilidades de los segmentos de cada pista.

    Devuelve ``(proba_pista, y_pista, ids_pista)``. Es lo mismo que hace la app con un audio
    largo: muchas ventanas de 3 s y una sola decisión.
    """
    df = pd.DataFrame(proba)
    df["track"] = track_ids
    df["y"] = y
    g = df.groupby("track", sort=True)
    p = g[list(range(proba.shape[1]))].mean().to_numpy()
    return p, g["y"].first().to_numpy(), np.asarray(list(g.groups))


def scores(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro")),
    }


def evaluate_proba(proba: np.ndarray, y: np.ndarray, track_ids: np.ndarray) -> dict:
    """Métricas por segmento y por pista a partir de probabilidades por segmento."""
    p_track, y_track, _ = aggregate_tracks(proba, track_ids, y)
    return {
        "segment": scores(y, proba.argmax(1)),
        "track": scores(y_track, p_track.argmax(1)),
        "y_track": y_track,
        "pred_track": p_track.argmax(1),
    }


def plot_confusion(
    y_true: np.ndarray, y_pred: np.ndarray, path: Path, title: str = ""
) -> plt.Figure:
    """Matriz de confusión normalizada por fila (recall por género)."""
    cm = confusion_matrix(y_true, y_pred, labels=range(len(config.GENRES)), normalize="true")
    fig, ax = plt.subplots(figsize=(4.2, 3.8), dpi=200)
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(config.GENRES)), config.GENRES, rotation=60, ha="right", fontsize=7)
    ax.set_yticks(range(len(config.GENRES)), config.GENRES, fontsize=7)
    ax.set_xlabel("Predicho", fontsize=8)
    ax.set_ylabel("Real", fontsize=8)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            if cm[i, j] >= 0.05:
                ax.text(
                    j,
                    i,
                    f"{cm[i, j]:.2f}".lstrip("0"),
                    ha="center",
                    va="center",
                    fontsize=5.5,
                    color="white" if cm[i, j] > 0.6 else "black",
                )
    if title:
        ax.set_title(title, fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04).ax.tick_params(labelsize=6)
    fig.tight_layout()
    _save(fig, path)
    return fig


def plot_feature_importance(
    importances: np.ndarray, names: list[str], path: Path, top: int = 15
) -> plt.Figure:
    order = np.argsort(importances)[::-1][:top][::-1]
    fig, ax = plt.subplots(figsize=(4.2, 3.4), dpi=200)
    ax.barh([names[i] for i in order], importances[order], color="#3b6ea5")
    ax.set_xlabel("Importancia (reducción media de Gini)", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    _save(fig, path)
    return fig


def plot_training_curves(history: list[dict], best_epoch: int, path: Path) -> plt.Figure:
    """Pérdida y accuracy por época en train y validación (cf. Fig. 6.7 del libro)."""
    h = pd.DataFrame(history)
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.0), dpi=200)
    for ax, metric, label in ((axes[0], "loss", "Cross-entropy"), (axes[1], "acc", "Accuracy")):
        ax.plot(h["epoch"], h[f"train_{metric}"], label="train", color="#3b6ea5")
        ax.plot(h["epoch"], h[f"val_{metric}"], label="validación", color="#d1603d")
        ax.axvline(best_epoch, color="gray", ls="--", lw=0.8)
        ax.set_xlabel("Época", fontsize=8)
        ax.set_ylabel(label, fontsize=8)
        ax.tick_params(labelsize=7)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    _save(fig, path)
    return fig


def plot_robustness(df: pd.DataFrame, path: Path) -> plt.Figure:
    """Barras horizontales: accuracy por pista de cada modelo bajo cada degradación."""
    conds = list(dict.fromkeys(df["condición"]))[::-1]
    models = list(dict.fromkeys(df["modelo"]))
    colors = ["#9aa5b1", "#3b6ea5", "#d1603d"]
    h = 0.8 / len(models)
    fig, ax = plt.subplots(figsize=(3.4, 2.9), dpi=200)
    for k, m in enumerate(models):
        vals = df[df["modelo"] == m].set_index("condición").loc[conds, "accuracy"]
        pos = np.arange(len(conds)) + (k - (len(models) - 1) / 2) * h
        ax.barh(pos, vals, height=h, label=m, color=colors[k % len(colors)])
        for p, v in zip(pos, vals, strict=True):
            ax.text(v + 0.01, p, f"{v:.2f}", va="center", fontsize=5.5)
    ax.set_yticks(range(len(conds)), conds, fontsize=7)
    ax.set_xlim(0, 1.08)
    ax.axvline(0.1, color="gray", ls=":", lw=0.8)  # azar con 10 clases
    ax.set_xlabel("Accuracy por pista (test)", fontsize=8)
    ax.tick_params(axis="x", labelsize=7)
    ax.spines[["top", "right"]].set_visible(False)
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(
        handles[::-1],
        labels[::-1],
        fontsize=6.5,
        frameon=False,
        ncol=len(models),
        loc="lower center",
        bbox_to_anchor=(0.4, 1.0),
    )
    fig.tight_layout()
    _save(fig, path)
    return fig


def _save(fig: plt.Figure, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
