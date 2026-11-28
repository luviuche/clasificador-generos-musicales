"""Inferencia sobre audio arbitrario (archivo subido, micrófono o pista de test).

Es el mismo camino que usa la app: cargar → remuestrear a 22 050 Hz → descartar silencio →
segmentar en ventanas de 3 s → probabilidades por segmento → promedio.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import audio, config, features

SILENCE_DBFS = -60.0  # ventanas más silenciosas que esto se ignoran (inicio del micrófono)


@dataclass
class Prediction:
    proba: np.ndarray  # (10,) promedio sobre segmentos válidos
    segment_proba: np.ndarray  # (n_segmentos, 10)
    segment_starts: np.ndarray  # inicio de cada segmento en segundos
    n_discarded: int  # segmentos descartados por silencio

    @property
    def genre(self) -> str:
        return config.GENRES[int(self.proba.argmax())]

    def ranking(self) -> list[tuple[str, float]]:
        order = np.argsort(self.proba)[::-1]
        return [(config.GENRES[i], float(self.proba[i])) for i in order]


def rms_dbfs(segs: np.ndarray) -> np.ndarray:
    return 20 * np.log10(np.sqrt((segs.astype(np.float64) ** 2).mean(axis=1)) + 1e-12)


def select_segments(
    y: np.ndarray,
    hop_seconds: float | None = None,
    max_seconds: float | None = None,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Ventanas de 3 s no silenciosas de una señal mono a ``config.SAMPLE_RATE`` Hz.

    ``max_seconds`` recorta una ventana centrada (canciones completas → latencia acotada).
    Devuelve ``(segmentos, inicios_en_segundos, n_descartados)``.
    """
    sr = config.SAMPLE_RATE
    if max_seconds and len(y) > max_seconds * sr:
        start = (len(y) - int(max_seconds * sr)) // 2
        y = y[start : start + int(max_seconds * sr)]
    hop = int(hop_seconds * sr) if hop_seconds else config.SEGMENT_SAMPLES
    segs = audio.segment(y, hop_samples=hop)
    if len(segs) == 0:
        raise ValueError("El audio está vacío.")
    starts = np.arange(len(segs)) * hop / sr
    keep = rms_dbfs(segs) > SILENCE_DBFS
    if not keep.any():
        raise ValueError("El audio es demasiado silencioso para clasificarlo.")
    return segs[keep], starts[keep], int((~keep).sum())


class Predictor:
    """Envuelve el modelo final (``cnn`` o ``classic``) con el pre-procesamiento común."""

    def __init__(self, kind: str = "cnn", models_dir: Path = config.MODELS_DIR, device=None):
        self.kind = kind
        if kind == "cnn":
            from . import cnn

            self._cnn = cnn
            self.model, self.norm = cnn.load(Path(models_dir) / "cnn_final.pt", device)
        elif kind == "classic":
            import joblib

            self.model = joblib.load(Path(models_dir) / "classic_final.joblib")
        else:
            raise ValueError(f"Modelo desconocido: {kind}")

    @staticmethod
    def features_for(kind: str, segs: np.ndarray) -> np.ndarray:
        """Representación que consume cada modelo (log-Mel o descriptores clásicos)."""
        if kind == "cnn":
            return np.stack([features.log_mel(s) for s in segs]).astype(np.float16)
        return np.stack([features.handcrafted_features(s) for s in segs])

    def proba_from_features(self, X: np.ndarray) -> np.ndarray:
        if self.kind == "cnn":
            return self._cnn.predict_proba(self.model, X, self.norm)
        return self.model.predict_proba(X)

    def predict_waveform(
        self,
        y: np.ndarray,
        hop_seconds: float | None = None,
        max_seconds: float | None = None,
    ) -> Prediction:
        """Clasifica una señal mono a ``config.SAMPLE_RATE`` Hz."""
        segs, starts, n_discarded = select_segments(y, hop_seconds, max_seconds)
        seg_p = self.proba_from_features(self.features_for(self.kind, segs))
        return Prediction(seg_p.mean(axis=0), seg_p, starts, n_discarded)

    def predict(self, source, **kw) -> Prediction:
        """``source``: ruta, bytes o archivo (WAV, MP3, FLAC, OGG)."""
        return self.predict_waveform(audio.load_audio(source), **kw)
