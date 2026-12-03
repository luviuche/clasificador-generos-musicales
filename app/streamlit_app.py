"""Interfaz Streamlit para clasificar géneros musicales con la CNN entrenada."""

from pathlib import Path

import pandas as pd
import streamlit as st
import torch

from clasificador_generos_musicales import predict

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "models" / "cnn_final.pt"
MAX_SECONDS = 30.0
# La CPU evita incompatibilidades entre la GPU local y el wheel de PyTorch instalado.
INFERENCE_DEVICE = torch.device("cpu")


st.set_page_config(
    page_title="Clasificador de géneros musicales",
    page_icon="🎵",
    layout="centered",
)


@st.cache_resource(show_spinner=False)
def load_predictor():
    """Carga la CNN una sola vez por sesión de Streamlit."""
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"No se encontró el modelo en {MODEL_PATH}")
    return predict.Predictor(
        "cnn",
        models_dir=MODEL_PATH.parent,
        device=INFERENCE_DEVICE,
    )


def show_prediction(result: predict.Prediction) -> None:
    """Muestra el género principal y las probabilidades del resultado."""
    st.subheader("Resultado")
    st.success(f"Género detectado: **{result.genre.capitalize()}**")

    ranking = pd.DataFrame(
        result.ranking(),
        columns=["Género", "Probabilidad"],
    )
    ranking["Probabilidad"] = ranking["Probabilidad"] * 100
    st.bar_chart(ranking.set_index("Género"), y="Probabilidad")
    st.dataframe(
        ranking.style.format({"Probabilidad": "{:.2f}%"}),
        hide_index=True,
        use_container_width=True,
    )

    details = f"{len(result.segment_proba)} segmento(s) analizado(s)"
    if result.n_discarded:
        details += f" · {result.n_discarded} segmento(s) silencioso(s) descartado(s)"
    st.caption(details)


def classify_audio(source: bytes) -> None:
    """Clasifica los bytes de un archivo de audio y muestra el resultado."""
    try:
        with st.spinner("Analizando el audio…"):
            result = load_predictor().predict(source, max_seconds=MAX_SECONDS)
    except ValueError as exc:
        st.warning(str(exc))
    except Exception as exc:
        st.error(f"No se pudo procesar el audio: {exc}")
    else:
        show_prediction(result)


st.title("🎵 Clasificador de géneros musicales")
st.write(
    "Carga una pista o grábala con el micrófono. La aplicación usa la CNN entrenada "
    "en GTZAN para estimar su género musical."
)

try:
    load_predictor()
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
        st.audio(uploaded_file.getvalue())
        if st.button("Clasificar archivo", type="primary", key="classify_file"):
            classify_audio(uploaded_file.getvalue())

with microphone_tab:
    recorded_audio = st.audio_input("Pulsa para grabar una muestra")
    if recorded_audio is not None:
        st.audio(recorded_audio.getvalue())
        if st.button("Clasificar grabación", type="primary", key="classify_microphone"):
            classify_audio(recorded_audio.getvalue())
