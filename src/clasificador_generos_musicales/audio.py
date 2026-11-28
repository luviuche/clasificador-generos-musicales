"""Carga y segmentación de audio.

La misma función de segmentación se usa en entrenamiento y en inferencia (archivo subido o
micrófono), de modo que el modelo siempre ve ventanas de igual duración y frecuencia.
"""

from __future__ import annotations

import io
from pathlib import Path

import librosa
import numpy as np

from . import config


def load_audio(
    source: str | Path | bytes | io.IOBase,
    sr: int = config.SAMPLE_RATE,
    offset: float = 0.0,
    duration: float | None = None,
) -> np.ndarray:
    """Carga audio mono a ``sr`` Hz como float32.

    ``source`` puede ser una ruta, los bytes de un archivo (p. ej. lo que entrega
    ``st.audio_input`` o ``st.file_uploader``) o un objeto tipo archivo.
    """
    if isinstance(source, (bytes, bytearray)):
        source = io.BytesIO(source)
    y, _ = librosa.load(source, sr=sr, mono=True, offset=offset, duration=duration)
    return y.astype(np.float32, copy=False)


def segment(
    y: np.ndarray,
    segment_samples: int = config.SEGMENT_SAMPLES,
    hop_samples: int | None = None,
    pad_short: bool = True,
) -> np.ndarray:
    """Parte una señal en ventanas de ``segment_samples`` muestras.

    - ``hop_samples=None`` → ventanas sin solapamiento (entrenamiento: 30 s → 10 × 3 s).
    - El resto final que no completa una ventana se descarta.
    - Si la señal es más corta que una ventana y ``pad_short`` es True, se rellena con
      ceros para devolver una sola ventana (grabaciones cortas de micrófono).

    Devuelve un arreglo de forma ``(n_segmentos, segment_samples)``.
    """
    hop = hop_samples or segment_samples
    if len(y) < segment_samples:
        if not pad_short or len(y) == 0:
            return np.empty((0, segment_samples), dtype=np.float32)
        y = np.pad(y, (0, segment_samples - len(y)))
    n = 1 + (len(y) - segment_samples) // hop
    idx = np.arange(segment_samples)[None, :] + hop * np.arange(n)[:, None]
    return y[idx].astype(np.float32, copy=False)
