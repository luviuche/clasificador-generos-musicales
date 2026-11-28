"""Parámetros globales del proyecto.

Todo lo que afecta a la reproducibilidad (frecuencia de muestreo, ventanas, semilla,
particiones) vive aquí para que el notebook, la CLI y la app usen exactamente lo mismo.
"""

from __future__ import annotations

import os
from pathlib import Path

# --- Dataset -----------------------------------------------------------------------------
KAGGLE_DATASET = "andradaolteanu/gtzan-dataset-music-genre-classification"
GENRES: tuple[str, ...] = (
    "blues",
    "classical",
    "country",
    "disco",
    "hiphop",
    "jazz",
    "metal",
    "pop",
    "reggae",
    "rock",
)
GENRE_TO_ID = {g: i for i, g in enumerate(GENRES)}

# --- Audio -------------------------------------------------------------------------------
SAMPLE_RATE = 22_050  # Hz, la de GTZAN
CLIP_SECONDS = 30.0
SEGMENT_SECONDS = 3.0  # cada pista de 30 s se parte en 10 segmentos
SEGMENT_SAMPLES = int(SAMPLE_RATE * SEGMENT_SECONDS)

# --- Espectrograma / características ------------------------------------------------------
N_FFT = 2048
HOP_LENGTH = 512
N_MELS = 128
N_MFCC = 20
MEL_FRAMES = 1 + SEGMENT_SAMPLES // HOP_LENGTH  # 130 con los valores por defecto

# --- Reproducibilidad --------------------------------------------------------------------
SEED = 42
TEST_SIZE = 0.15  # fracción de *pistas* (no segmentos) para test
VAL_SIZE = 0.15  # fracción de pistas para validación (early stopping de la CNN)
CV_FOLDS = 5

# --- Rutas -------------------------------------------------------------------------------
# Se pueden redefinir con variables de entorno (útil en Colab / Drive).
DATA_DIR = Path(os.environ.get("CGM_DATA_DIR", "data"))
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = Path(os.environ.get("CGM_MODELS_DIR", "models"))
FIGURES_DIR = Path(os.environ.get("CGM_FIGURES_DIR", "report/figures"))
