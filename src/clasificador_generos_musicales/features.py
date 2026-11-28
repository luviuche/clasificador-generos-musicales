"""Construcción del *feature space* (Cap. 5.1).

Dos representaciones de cada segmento de 3 s:

1. ``handcrafted_features``: vector de descriptores clásicos de audio (MFCC, croma,
   centroide, contraste espectral…) resumidos por media y varianza en el tiempo. Es la
   entrada de los modelos del Cap. 5 (SVM, Random Forest, kNN, LDA).
2. ``log_mel``: espectrograma Mel en dB, una "imagen" de 128 × 130 que consume la CNN del
   Cap. 6. Aquí los features no se diseñan: la red los aprende.
"""

from __future__ import annotations

import librosa
import numpy as np

from . import config

_STAT_BLOCKS: list[tuple[str, int]] = [
    ("mfcc", config.N_MFCC),
    ("chroma", 12),
    ("contrast", 7),
    ("centroid", 1),
    ("bandwidth", 1),
    ("rolloff", 1),
    ("zcr", 1),
    ("rms", 1),
]


def feature_names() -> list[str]:
    """Nombres de las columnas de ``handcrafted_features`` (para importancia de variables)."""
    names: list[str] = []
    for stat in ("mean", "var"):
        for block, size in _STAT_BLOCKS:
            if size == 1:
                names.append(f"{block}_{stat}")
            else:
                names.extend(f"{block}{i + 1}_{stat}" for i in range(size))
    return names


def handcrafted_features(seg: np.ndarray, sr: int = config.SAMPLE_RATE) -> np.ndarray:
    """Vector de descriptores (media y varianza temporal) de un segmento."""
    kw = dict(n_fft=config.N_FFT, hop_length=config.HOP_LENGTH)
    stft = np.abs(librosa.stft(seg, **kw))
    power = stft**2
    mel = librosa.feature.melspectrogram(S=power, sr=sr, n_mels=config.N_MELS)
    frames = [
        librosa.feature.mfcc(S=librosa.power_to_db(mel), n_mfcc=config.N_MFCC),
        librosa.feature.chroma_stft(S=power, sr=sr),
        librosa.feature.spectral_contrast(S=stft, sr=sr),
        librosa.feature.spectral_centroid(S=stft, sr=sr),
        librosa.feature.spectral_bandwidth(S=stft, sr=sr),
        librosa.feature.spectral_rolloff(S=stft, sr=sr),
        librosa.feature.zero_crossing_rate(
            seg, frame_length=config.N_FFT, hop_length=config.HOP_LENGTH
        ),
        librosa.feature.rms(S=stft, frame_length=config.N_FFT),
    ]
    means = [f.mean(axis=1) for f in frames]
    variances = [f.var(axis=1) for f in frames]
    return np.concatenate(means + variances).astype(np.float32)


def log_mel(seg: np.ndarray, sr: int = config.SAMPLE_RATE) -> np.ndarray:
    """Espectrograma Mel en dB, forma ``(N_MELS, frames)``."""
    mel = librosa.feature.melspectrogram(
        y=seg, sr=sr, n_fft=config.N_FFT, hop_length=config.HOP_LENGTH, n_mels=config.N_MELS
    )
    return librosa.power_to_db(mel, ref=np.max).astype(np.float32)
