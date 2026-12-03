"""Interfaz Streamlit para clasificar géneros musicales (archivo o micrófono).

Usa exactamente la misma ruta de inferencia que se evaluó en el reporte
(``predict.Predictor``): remuestreo a 22 050 Hz → descarte de silencio → ventanas de 3 s →
probabilidades por ventana → promedio.

    uv run streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import torch

from clasificador_generos_musicales import audio, config, predict

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = PROJECT_ROOT / "models"
MAX_SECONDS = 30.0
# La CPU evita incompatibilidades entre la GPU local y el wheel de PyTorch instalado.
INFERENCE_DEVICE = torch.device("cpu")

# Nombre visible → tipo de Predictor. Resultados en test (150 pistas, por pista).
MODELS = {
    "CNN (log-Mel)": "cnn",
    "SVM (features diseñados)": "classic",
}
TEST_ACCURACY = {"cnn": 0.86, "classic": 0.84}
MIC_ACCURACY = {"cnn": 0.63, "classic": 0.19}  # micrófono simulado (Fig. 3 del reporte)

st.set_page_config(
    page_title="Clasificador de géneros musicales",
    page_icon="🎵",
    layout="centered",
)


# --- Carga y análisis (en caché) -----------------------------------------------------------
@st.cache_resource(show_spinner=False)
def load_predictor(kind: str) -> predict.Predictor:
    """Carga cada modelo una sola vez por proceso de Streamlit."""
    filename = "cnn_final.pt" if kind == "cnn" else "classic_final.joblib"
    if not (MODELS_DIR / filename).is_file():
        raise FileNotFoundError(f"No se encontró el modelo en {MODELS_DIR / filename}")
    return predict.Predictor(kind, models_dir=MODELS_DIR, device=INFERENCE_DEVICE)


@st.cache_data(show_spinner=False, max_entries=20)
def analyze(data: bytes, kinds: tuple[str, ...]) -> dict:
    """Carga el audio, lo recorta a 30 s centrados y lo clasifica con cada modelo."""
    y = audio.load_audio(data)
    duration = len(y) / config.SAMPLE_RATE
    if duration > MAX_SECONDS:
        start = (len(y) - int(MAX_SECONDS * config.SAMPLE_RATE)) // 2
        y = y[start : start + int(MAX_SECONDS * config.SAMPLE_RATE)]
    results = {kind: load_predictor(kind).predict_waveform(y) for kind in kinds}
    mel = librosa.power_to_db(
        librosa.feature.melspectrogram(
            y=y,
            sr=config.SAMPLE_RATE,
            n_fft=config.N_FFT,
            hop_length=config.HOP_LENGTH,
            n_mels=config.N_MELS,
        ),
        ref=np.max,
    )
    return {
        "results": results,
        "mel": mel,
        "duration": duration,
        "analyzed": len(y) / config.SAMPLE_RATE,
    }


# --- Visualización -------------------------------------------------------------------------
def ranking_frame(result: predict.Prediction) -> pd.DataFrame:
    df = pd.DataFrame(result.ranking(), columns=["Género", "Probabilidad"])
    df["Probabilidad"] *= 100
    return df


def show_prediction(result: predict.Prediction, title: str) -> None:
    """Género principal, barras de probabilidad y tabla (diseño original del equipo)."""
    st.markdown(f"**{title}**")
    top_genre, top_p = result.ranking()[0]
    st.success(f"Género detectado: **{top_genre.capitalize()}** ({top_p:.0%})")
    ranking = ranking_frame(result)
    st.bar_chart(ranking.set_index("Género"), y="Probabilidad", horizontal=True, height=280)
    with st.expander("Ver tabla de probabilidades"):
        st.dataframe(
            ranking.style.format({"Probabilidad": "{:.2f}%"}),
            hide_index=True,
            width="stretch",
        )


def show_timeline(result: predict.Prediction) -> None:
    """Probabilidad de cada género en cada ventana de 3 s (área apilada)."""
    if len(result.segment_proba) < 2:
        st.caption("El audio tiene una sola ventana de 3 s: no hay evolución temporal que mostrar.")
        return
    df = pd.DataFrame(result.segment_proba, columns=list(config.GENRES))
    df.index = pd.Index(result.segment_starts, name="Inicio de la ventana (s)")
    top = df.mean().sort_values(ascending=False).index[:4]  # los 4 más probables, el resto agrupado
    plot = df[top].copy()
    plot["otros"] = df.drop(columns=top).sum(axis=1)
    st.area_chart(plot, height=240)
    winners = df.idxmax(axis=1)
    agreement = (winners == result.genre).mean()
    st.caption(
        f"El género final coincide con la ventana ganadora en el {agreement:.0%} de las "
        f"{len(df)} ventanas analizadas."
    )


def show_spectrogram(mel: np.ndarray) -> None:
    fig, ax = plt.subplots(figsize=(7, 2.6), dpi=120)
    img = librosa.display.specshow(
        mel,
        sr=config.SAMPLE_RATE,
        hop_length=config.HOP_LENGTH,
        x_axis="time",
        y_axis="mel",
        ax=ax,
        cmap="magma",
    )
    ax.set_xlabel("Tiempo (s)")
    ax.set_ylabel("Frecuencia (Hz, escala Mel)")
    fig.colorbar(img, ax=ax, format="%+2.0f dB", pad=0.01)
    fig.tight_layout()
    st.pyplot(fig, width="stretch")
    plt.close(fig)


def show_analysis(analysis: dict, kinds: tuple[str, ...]) -> None:
    results = analysis["results"]
    names = {v: k for k, v in MODELS.items()}

    st.subheader("Resultado")
    if len(kinds) == 1:
        show_prediction(results[kinds[0]], names[kinds[0]])
    else:
        cols = st.columns(len(kinds))
        for col, kind in zip(cols, kinds, strict=True):
            with col:
                show_prediction(results[kind], names[kind])
        if len({results[k].genre for k in kinds}) > 1:
            st.info(
                "Los modelos no coinciden. Con audio de micrófono o ruidoso, la CNN es mucho "
                "más fiable (0.63 frente a 0.19 en la prueba de micrófono simulado)."
            )

    main = results[kinds[0]]
    details = f"Se analizaron {analysis['analyzed']:.1f} s"
    if analysis["duration"] > MAX_SECONDS + 0.5:  # GTZAN dura ~30.01 s: no es "recortado"
        details += f" centrales de {analysis['duration']:.1f} s"
    details += f" · {len(main.segment_proba)} ventana(s) de 3 s"
    if main.n_discarded:
        details += f" · {main.n_discarded} ventana(s) silenciosa(s) descartada(s)"
    st.caption(details)

    st.subheader("Evolución a lo largo del audio")
    st.caption(f"Modelo: {names[kinds[0]]}")
    show_timeline(main)

    st.subheader("Espectrograma log-Mel")
    st.caption('Es la "imagen" que recibe la CNN: 128 bandas Mel en dB respecto al máximo.')
    show_spectrogram(analysis["mel"])


def classify_section(data: bytes, key: str, kinds: tuple[str, ...]) -> None:
    """Botón de clasificar + resultado persistente mientras no cambie el audio."""
    st.audio(data)
    digest = hashlib.sha1(data).hexdigest()
    state_key = f"analysis_{key}"
    if st.button("Clasificar", type="primary", key=f"classify_{key}"):
        st.session_state[state_key] = digest
    if st.session_state.get(state_key) != digest:
        return
    try:
        with st.spinner("Analizando el audio…"):
            analysis = analyze(data, kinds)
    except ValueError as exc:
        st.warning(str(exc))
    except Exception as exc:
        st.error(f"No se pudo procesar el audio: {exc}")
    else:
        show_analysis(analysis, kinds)


# --- Página --------------------------------------------------------------------------------
def sidebar() -> tuple[str, ...]:
    """Selector de modelo e información. Devuelve los tipos de modelo a usar."""
    with st.sidebar:
        st.header("Configuración")
        choice = st.radio(
            "Modelo",
            ["CNN (log-Mel)", "SVM (features diseñados)", "Comparar ambos"],
            help="La CNN es el modelo recomendado, sobre todo para el micrófono.",
        )
        st.header("Cómo funciona")
        st.markdown(
            "1. El audio se remuestrea a 22 050 Hz (mono) y se toman hasta 30 s centrales.\n"
            "2. Se descartan los tramos silenciosos y se divide en ventanas de 3 s.\n"
            "3. Cada ventana se clasifica y se promedian las probabilidades."
        )
        st.header("Desempeño en test")
        st.markdown(
            "| Modelo | Audio limpio | Micrófono simulado |\n|---|---|---|\n"
            f"| CNN | {TEST_ACCURACY['cnn']:.2f} | {MIC_ACCURACY['cnn']:.2f} |\n"
            f"| SVM | {TEST_ACCURACY['classic']:.2f} | {MIC_ACCURACY['classic']:.2f} |"
        )
        st.caption(
            "Accuracy por pista sobre 150 pistas de GTZAN no vistas. Géneros: "
            + ", ".join(config.GENRES)
            + "."
        )
        st.header("Consejos para el micrófono")
        st.markdown(
            "- Graba al menos 10 s, cerca del parlante.\n"
            "- Evita conversaciones y ruido de fondo.\n"
            "- El audio de teléfono (banda estrecha) degrada mucho el resultado."
        )
    return tuple(MODELS.values()) if choice == "Comparar ambos" else (MODELS[choice],)


def main() -> None:
    kinds = sidebar()
    st.title("🎵 Clasificador de géneros musicales")
    st.write(
        "Carga una pista o grábala con el micrófono. La aplicación estima su género entre 10 "
        "posibles con modelos entrenados en GTZAN (Inteligencia Artificial II, UD)."
    )

    try:
        for kind in kinds:
            load_predictor(kind)
    except Exception as exc:
        st.error(f"No se pudo cargar el modelo: {exc}")
        st.stop()

    file_tab, microphone_tab = st.tabs(["Archivo de audio", "Micrófono"])

    with file_tab:
        uploaded_file = st.file_uploader(
            "Selecciona un archivo de audio",
            # libsndfile (soundfile) lee estos formatos sin ffmpeg; m4a/aac requeriría ffmpeg.
            type=["wav", "mp3", "flac", "ogg"],
            help="Se analizan como máximo 30 segundos centrados de la pista.",
        )
        if uploaded_file is not None:
            classify_section(uploaded_file.getvalue(), "file", kinds)

    with microphone_tab:
        recorded_audio = st.audio_input("Pulsa para grabar una muestra (10 s o más)")
        if recorded_audio is not None:
            classify_section(recorded_audio.getvalue(), "microphone", kinds)


if __name__ == "__main__":  # Streamlit ejecuta el script como __main__
    main()
