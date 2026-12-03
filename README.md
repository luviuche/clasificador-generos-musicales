# 🎵 Clasificador de géneros musicales

Proyecto final de **Inteligencia Artificial II** — Universidad Distrital Francisco José de
Caldas. Clasifica un fragmento de audio (archivo subido o grabado con el micrófono) en uno de
10 géneros musicales, comparando las técnicas de los capítulos 5 y 6 de *Data-Driven Science
and Engineering* (Brunton & Kutz, 2.ª ed.).

| | |
|---|---|
| **Autores** | Luis Miguel Viuche Madroñero · Daniel Alejandro Chavez Bustos |
| **Docente** | Duván Andrés Téllez Castro |
| **Presentación** | 4 de diciembre de 2026 |
| **Notebook reproducible** | [`notebooks/clasificador_generos.ipynb`](notebooks/clasificador_generos.ipynb) · [Abrir en Colab](https://colab.research.google.com/github/luviuche/clasificador-generos-musicales/blob/main/notebooks/clasificador_generos.ipynb) |
| **Reporte técnico** | [`report/reporte.pdf`](report/reporte.pdf) |
| **App** | `uv run streamlit run app/streamlit_app.py` |

## Idea

> Dado un audio, ¿a qué género pertenece? Y, sobre todo, **¿qué tanto cambia el resultado
> entre diseñar los features a mano (Cap. 5) y dejar que una red los aprenda (Cap. 6)?**

1. **Datos** — GTZAN: 1000 pistas de 30 s, 10 géneros (100 por género), 22 050 Hz.
2. **Segmentación** — cada pista se divide en 10 ventanas de 3 s (~10 000 ejemplos).
   Las particiones se hacen **por pista** para evitar *data leakage*.
3. **Cap. 5 — features diseñados + clasificadores clásicos**
   MFCC, croma, contraste espectral, centroide, rolloff, ZCR y RMS (media y varianza)
   → `StandardScaler` → (PCA) → SVM-RBF / Random Forest / kNN / LDA, con validación
   cruzada agrupada por pista y búsqueda de hiperparámetros (C, γ).
4. **Cap. 6 — CNN sobre espectrogramas log-Mel** (128 × 130) con convolución, pooling,
   batch norm, dropout, Adam y *early stopping*.
5. **Evaluación** — accuracy por segmento y por pista (promedio de probabilidades de sus 10
   segmentos), F1 macro y matriz de confusión sobre un test que se usa una sola vez.
6. **App** — Streamlit: sube un archivo (WAV, MP3, FLAC, OGG) o graba con el micrófono → se
   descartan silencios y se segmenta igual que en el entrenamiento → probabilidades por
   género, evolución a lo largo del audio y espectrograma log-Mel. Permite elegir la CNN, el
   SVM o comparar ambos lado a lado.

## Stack

| Capa | Herramienta |
|---|---|
| Entorno | Python 3.13 · [uv](https://docs.astral.sh/uv/) (en Colab: pip con Python 3.12) |
| Audio | librosa · soundfile |
| Cap. 5 | scikit-learn |
| Cap. 6 | PyTorch (CUDA en local, GPU T4 en Colab) |
| App | Streamlit (`st.audio_input` para micrófono) |
| Reporte | LaTeX (MiKTeX / Overleaf) |
| Calidad | pytest · ruff |

## Estructura

```
├── app/streamlit_app.py           # interfaz: archivo o micrófono
├── notebooks/clasificador_generos.ipynb   # entrega reproducible (Colab)
├── src/clasificador_generos_musicales/
│   ├── config.py      # parámetros globales (sr, ventanas, semilla, rutas)
│   ├── audio.py       # carga y segmentación
│   ├── features.py    # descriptores clásicos + espectrograma log-Mel
│   ├── data.py        # descarga GTZAN, índice, extracción, partición por pista
│   ├── classic.py     # pipelines sklearn (Cap. 5)
│   ├── cnn.py         # CNN + entrenamiento (Cap. 6)
│   ├── evaluate.py    # métricas y figuras
│   ├── predict.py     # inferencia sobre audio arbitrario (misma ruta que la app)
│   ├── robustness.py  # degradaciones tipo micrófono para el test de robustez
│   └── cli.py         # `cgm prepare | train-classic | train-cnn`
├── results/           # métricas en JSON (fuente de los números del reporte)
├── models/            # modelos finales para la app
├── report/            # reporte.tex + figures/
└── tests/
```

## Reproducir los resultados

**Opción 1 — Notebook (entregable):** abre
[`notebooks/clasificador_generos.ipynb`](notebooks/clasificador_generos.ipynb)
[en Colab](https://colab.research.google.com/github/luviuche/clasificador-generos-musicales/blob/main/notebooks/clasificador_generos.ipynb),
elige un entorno con GPU (T4) y ejecuta todo (≈45–60 min en Colab gratuito). El notebook:

- reentrena todo desde cero y escribe en `outputs/` (nunca sobrescribe `models/`,
  `results/` ni `report/figures/`);
- carga los modelos publicados en `models/` y reproduce **exactamente** las cifras del reporte;
- sin GPU, omite el reentrenamiento de la CNN (en CPU tarda horas) y usa el modelo publicado.

Ya está guardado con sus salidas (ejecutado en una RTX 4060 Ti): en esa GPU, reentrenar con la
semilla 42 reproduce el modelo publicado (mejor época 60, 0.860 por pista). En otro hardware
los números varían ligeramente; por eso el reporte informa media ± desviación de 3 semillas.

**Opción 2 — Línea de comandos:**

```bash
uv sync --all-extras          # dependencias (+ streamlit)
uv run pytest                 # pruebas
uv run cgm prepare            # descarga GTZAN (Kaggle) y extrae features
uv run cgm train-classic      # Cap. 5: CV agrupada, test, figuras y modelo
uv run cgm train-cnn          # Cap. 6: CNN log-Mel en GPU (~4 min en RTX 4060 Ti)
uv run cgm robustness         # test degradado: ruido, volumen, banda, micrófono simulado
uv run streamlit run app/streamlit_app.py
```

> La descarga usa `kagglehub`. Si Kaggle pide autenticación, coloca tu `kaggle.json` en
> `~/.kaggle/` o usa `uv run cgm prepare --source <carpeta_gtzan>`.

## Hoja de ruta

- [x] Fase 0 — Definición, stack, estructura, esqueleto del reporte
- [x] Fase 1 — Carga, segmentación, features y partición sin fuga
- [x] Fase 2 — Modelos clásicos (Cap. 5) + validación cruzada (SVM-RBF: 0.84 por pista en test)
- [x] Fase 3 — CNN (Cap. 6) + curvas de entrenamiento (0.858 ± 0.010 por pista, 3 semillas)
- [x] Fase 4 — Inferencia sobre audio arbitrario + robustez (micrófono simulado: CNN 0.63 vs SVM 0.19)
- [x] Fase 5 — App Streamlit (archivo + micrófono, CNN/SVM/comparación, evolución temporal, espectrograma)
- [x] Fase 6 — Notebook reproducible (Colab), reporte final en PDF
- [ ] Opcional — Despliegue de la app en Streamlit Community Cloud
