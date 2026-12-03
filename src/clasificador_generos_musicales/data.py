"""Descarga de GTZAN, índice de pistas, extracción de features y particiones.

Decisión metodológica clave (Cap. 5, *data leakage*): cada pista de 30 s se parte en 10
segmentos, pero **las particiones se hacen por pista**, nunca por segmento. Si dos segmentos
de la misma canción caen uno en train y otro en test, el modelo "reconoce la canción" y el
accuracy se infla. Muchos notebooks públicos que usan ``features_3_sec.csv`` con un
``train_test_split`` aleatorio reportan >90 % precisamente por esto.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import train_test_split
from tqdm.auto import tqdm

from . import audio, config, features

log = logging.getLogger(__name__)


# --- Descarga e índice -------------------------------------------------------------------
def download_gtzan() -> Path:
    """Descarga GTZAN desde Kaggle (caché de kagglehub) y devuelve la carpeta de géneros."""
    import kagglehub

    root = Path(kagglehub.dataset_download(config.KAGGLE_DATASET))
    return find_genres_dir(root)


def find_genres_dir(root: Path) -> Path:
    """Localiza la carpeta con ``blues/*.wav``, ``classical/*.wav``… dentro de ``root``.

    La copia de Kaggle trae también ``images_original/`` con las mismas subcarpetas de géneros
    pero llenas de PNG; por eso se exige que cada subcarpeta contenga archivos ``.wav``. El
    orden de ``rglob`` depende del sistema de archivos (en Colab aparece primero la de imágenes).
    """
    root = Path(root)
    for candidate in sorted([root, *root.rglob("*")]):
        if candidate.is_dir() and all(
            (candidate / g).is_dir() and any((candidate / g).glob("*.wav")) for g in config.GENRES
        ):
            return candidate
    raise FileNotFoundError(f"No se encontraron los .wav de GTZAN por género en {root}")


def build_index(genres_dir: Path) -> pd.DataFrame:
    """Tabla con una fila por pista: ``track_id, genre, label, path``."""
    rows = [
        {"track_id": p.stem, "genre": g, "label": config.GENRE_TO_ID[g], "path": str(p)}
        for g in config.GENRES
        for p in sorted((Path(genres_dir) / g).glob("*.wav"))
    ]
    if not rows:
        raise FileNotFoundError(f"No hay archivos .wav de géneros en {genres_dir}")
    return pd.DataFrame(rows)


# --- Extracción --------------------------------------------------------------------------
@dataclass
class SegmentDataset:
    """Features a nivel de segmento, con la pista de origen de cada uno."""

    X_feat: np.ndarray  # (N, n_features) descriptores clásicos
    X_mel: np.ndarray  # (N, N_MELS, MEL_FRAMES) espectrogramas log-Mel (float16)
    y: np.ndarray  # (N,) etiqueta del género
    track_id: np.ndarray  # (N,) id de pista → grupos para particionar sin fuga

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **self.__dict__)

    @classmethod
    def load(cls, path: Path) -> SegmentDataset:
        with np.load(path, allow_pickle=False) as d:
            return cls(**{k: d[k] for k in ("X_feat", "X_mel", "y", "track_id")})

    def subset(self, mask: np.ndarray) -> SegmentDataset:
        return SegmentDataset(
            self.X_feat[mask], self.X_mel[mask], self.y[mask], self.track_id[mask]
        )


def _process_track(path: str) -> tuple[np.ndarray, np.ndarray] | None:
    try:
        y = audio.load_audio(path, duration=config.CLIP_SECONDS)
    except Exception as exc:  # GTZAN de Kaggle trae al menos un WAV corrupto (jazz.00054)
        log.warning("Se omite %s: %s", path, exc)
        return None
    segs = audio.segment(y, pad_short=False)
    if len(segs) == 0:
        return None
    feats = np.stack([features.handcrafted_features(s) for s in segs])
    mels = np.stack([features.log_mel(s) for s in segs]).astype(np.float16)
    return feats, mels


def extract_dataset(index: pd.DataFrame, n_jobs: int = -1) -> SegmentDataset:
    """Extrae ambas representaciones para todas las pistas del índice (en paralelo)."""
    results = Parallel(n_jobs=n_jobs)(
        delayed(_process_track)(p) for p in tqdm(index["path"], desc="Extrayendo features")
    )
    X_feat, X_mel, ys, tids = [], [], [], []
    for row, res in zip(index.itertuples(), results, strict=True):
        if res is None:
            continue
        feats, mels = res
        X_feat.append(feats)
        X_mel.append(mels)
        ys.append(np.full(len(feats), row.label, dtype=np.int64))
        tids.append(np.full(len(feats), row.track_id))
    return SegmentDataset(
        np.concatenate(X_feat), np.concatenate(X_mel), np.concatenate(ys), np.concatenate(tids)
    )


# --- Particiones -------------------------------------------------------------------------
def split_tracks(
    track_ids: np.ndarray,
    labels: np.ndarray,
    test_size: float = config.TEST_SIZE,
    val_size: float = config.VAL_SIZE,
    seed: int = config.SEED,
) -> dict[str, np.ndarray]:
    """Partición train/val/test **por pista**, estratificada por género.

    Recibe los arreglos a nivel de segmento y devuelve, para cada partición, una máscara
    booleana a nivel de segmento. Ninguna pista aparece en más de una partición.
    """
    tracks = pd.DataFrame({"track": track_ids, "label": labels}).drop_duplicates("track")
    rest, test = train_test_split(
        tracks, test_size=test_size, stratify=tracks["label"], random_state=seed
    )
    train, val = train_test_split(
        rest, test_size=val_size / (1 - test_size), stratify=rest["label"], random_state=seed
    )
    return {
        name: np.isin(track_ids, part["track"])
        for name, part in (("train", train), ("val", val), ("test", test))
    }
