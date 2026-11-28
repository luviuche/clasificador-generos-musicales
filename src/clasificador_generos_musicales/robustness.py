"""¿Qué tanto aguantan los modelos un audio "de micrófono"?

Se toman las pistas de test (las mismas 150 de siempre), se degradan de varias formas y se
clasifican con el mismo camino de inferencia que usa la app (``predict.select_segments``).
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import signal

from . import audio, config, evaluate, predict

SR = config.SAMPLE_RATE


def add_noise(y: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    """Ruido blanco gaussiano con la relación señal/ruido indicada."""
    p_signal = np.mean(y.astype(np.float64) ** 2)
    noise = rng.normal(scale=np.sqrt(p_signal / 10 ** (snr_db / 10)), size=y.shape)
    return (y + noise).astype(np.float32)


def bandpass(y: np.ndarray, low: float, high: float) -> np.ndarray:
    sos = signal.butter(4, [low, high], btype="bandpass", fs=SR, output="sos")
    return signal.sosfiltfilt(sos, y).astype(np.float32)


def center_crop(y: np.ndarray, seconds: float) -> np.ndarray:
    n = int(seconds * SR)
    start = max(0, (len(y) - n) // 2)
    return y[start : start + n]


def gain(y: np.ndarray, db: float) -> np.ndarray:
    return (y * 10 ** (db / 20)).astype(np.float32)


def simulated_mic(y: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """10 s de la canción, respuesta de micrófono barato, ruido de sala y volumen bajo."""
    y = center_crop(y, 10.0)
    y = bandpass(y, 200, 6000)
    y = add_noise(y, 15, rng)
    return gain(y, -12)


Perturbation = Callable[[np.ndarray, np.random.Generator], np.ndarray]

CONDITIONS: dict[str, Perturbation] = {
    "Original": lambda y, rng: y,
    "Ruido SNR 20 dB": lambda y, rng: add_noise(y, 20, rng),
    "Ruido SNR 10 dB": lambda y, rng: add_noise(y, 10, rng),
    "Ruido SNR 5 dB": lambda y, rng: add_noise(y, 5, rng),
    "Volumen −20 dB": lambda y, rng: gain(y, -20),
    "Banda telefónica": lambda y, rng: bandpass(y, 300, 3400),
    "Fragmento 3 s": lambda y, rng: center_crop(y, 3.0),
    "Micrófono simulado": simulated_mic,
}


def _track_features(path: str, track_idx: int, seed: int) -> dict[str, dict[str, np.ndarray]]:
    y = audio.load_audio(path, duration=config.CLIP_SECONDS)
    out = {}
    for c_idx, (name, fn) in enumerate(CONDITIONS.items()):
        rng = np.random.default_rng([seed, track_idx, c_idx])
        segs, _, _ = predict.select_segments(fn(y, rng))
        out[name] = {
            kind: predict.Predictor.features_for(kind, segs) for kind in ("classic", "cnn")
        }
    return out


def run(
    index: pd.DataFrame,
    predictors: dict[str, predict.Predictor],
    seed: int = config.SEED,
    n_jobs: int = -1,
) -> pd.DataFrame:
    """Accuracy por pista de cada modelo en cada condición.

    ``index``: pistas a evaluar (``path``, ``label``). ``predictors``: nombre → Predictor.
    """
    feats = Parallel(n_jobs=n_jobs)(
        delayed(_track_features)(p, i, seed) for i, p in enumerate(index["path"])
    )
    rows = []
    for cond in CONDITIONS:
        for model_name, pred in predictors.items():
            preds = [
                pred.proba_from_features(f[cond][pred.kind]).mean(axis=0).argmax() for f in feats
            ]
            s = evaluate.scores(index["label"].to_numpy(), np.array(preds))
            rows.append({"condición": cond, "modelo": model_name, **s})
    return pd.DataFrame(rows)
