"""Modelos clásicos del Cap. 5 sobre el vector de features diseñados.

Todos los modelos son ``Pipeline``s: el ``StandardScaler`` (y el PCA) se ajustan dentro de
cada fold, así que nunca ven datos de validación (diapositiva "data leakage" del Cap. 5).
La validación cruzada es ``StratifiedGroupKFold`` con la pista como grupo.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
from sklearn.base import BaseEstimator, clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedGroupKFold,
    StratifiedKFold,
    cross_val_score,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from . import config


def model_zoo(seed: int = config.SEED) -> dict[str, tuple[Pipeline, dict]]:
    """Modelos y rejillas de hiperparámetros (escala logarítmica, como sugiere el Cap. 5.7)."""
    return {
        "kNN": (
            Pipeline([("scaler", StandardScaler()), ("clf", KNeighborsClassifier())]),
            {"clf__n_neighbors": [1, 5, 11, 21], "clf__weights": ["uniform", "distance"]},
        ),
        "LDA": (
            Pipeline(
                [("scaler", StandardScaler()), ("clf", LinearDiscriminantAnalysis(solver="lsqr"))]
            ),
            {"clf__shrinkage": [None, "auto"]},
        ),
        "Random Forest": (
            Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("clf", RandomForestClassifier(n_estimators=500, n_jobs=-1, random_state=seed)),
                ]
            ),
            {"clf__max_features": ["sqrt", 0.3], "clf__min_samples_leaf": [1, 5]},
        ),
        "SVM-RBF": (
            Pipeline([("scaler", StandardScaler()), ("clf", SVC(kernel="rbf"))]),
            {"clf__C": [1, 10, 100], "clf__gamma": ["scale", 0.003, 0.03]},
        ),
        "PCA + SVM-RBF": (
            Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("pca", PCA(random_state=seed)),
                    ("clf", SVC(kernel="rbf")),
                ]
            ),
            {"pca__n_components": [10, 20, 40], "clf__C": [10], "clf__gamma": ["scale"]},
        ),
    }


def group_cv(seed: int = config.SEED) -> StratifiedGroupKFold:
    return StratifiedGroupKFold(n_splits=config.CV_FOLDS, shuffle=True, random_state=seed)


@dataclass
class TuningResult:
    name: str
    best_params: dict
    cv_mean: float
    cv_std: float
    fit_seconds: float
    estimator: BaseEstimator = field(repr=False)  # final, con predict_proba
    base_estimator: BaseEstimator = field(repr=False)  # mejor config. sin ajustar (para CV)
    cv_table: list[dict] = field(default_factory=list, repr=False)


def tune(
    name: str,
    pipeline: Pipeline,
    grid: dict,
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    seed: int = config.SEED,
) -> TuningResult:
    """Búsqueda en rejilla con CV agrupada por pista; reajusta el mejor sobre todo ``X``.

    El SVM no da probabilidades: en el modelo final se envuelve en ``CalibratedClassifierCV``
    (escalado de Platt sobre sus puntajes) para poder promediar probabilidades por pista y
    mostrarlas en la app. La calibración no cambia qué hiperparámetros se eligieron.
    """
    t0 = time.perf_counter()
    search = GridSearchCV(pipeline, grid, cv=group_cv(seed), scoring="accuracy", n_jobs=-1)
    search.fit(X, y, groups=groups)
    i = search.best_index_
    base = clone(search.best_estimator_)
    best = clone(base)
    if isinstance(best.steps[-1][1], SVC):
        calibrated = CalibratedClassifierCV(best.steps[-1][1], method="sigmoid", ensemble=False)
        best.steps[-1] = ("clf", calibrated)
    best.fit(X, y)
    cv = search.cv_results_
    table = [
        {"params": p, "mean": float(m), "std": float(s)}
        for p, m, s in zip(cv["params"], cv["mean_test_score"], cv["std_test_score"], strict=True)
    ]
    return TuningResult(
        name=name,
        best_params=search.best_params_,
        cv_mean=float(cv["mean_test_score"][i]),
        cv_std=float(cv["std_test_score"][i]),
        fit_seconds=time.perf_counter() - t0,
        estimator=best,
        base_estimator=base,
        cv_table=table,
    )


def leakage_experiment(
    estimator: BaseEstimator,
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    seed: int = config.SEED,
) -> dict[str, tuple[float, float]]:
    """Compara CV aleatoria por segmento (con fuga) frente a CV agrupada por pista."""
    out = {}
    naive = StratifiedKFold(n_splits=config.CV_FOLDS, shuffle=True, random_state=seed)
    for label, cv, kw in (
        ("aleatoria (por segmento)", naive, {}),
        ("agrupada (por pista)", group_cv(seed), {"groups": groups}),
    ):
        scores = cross_val_score(clone(estimator), X, y, cv=cv, n_jobs=-1, **kw)
        out[label] = (float(scores.mean()), float(scores.std()))
    return out
