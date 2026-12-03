"""Clasificador de géneros musicales — Inteligencia Artificial II."""

import atexit
import os
import shutil
import tempfile

__version__ = "0.1.0"


def _private_numba_cache() -> None:
    """Da a cada proceso su propia caché de numba (vacía) antes de que librosa importe numba.

    En Colab (Python 3.13), cargar desde disco la versión compilada en caché de
    ``librosa.core.pitch._parabolic_interpolation`` (un ``guvectorize`` usado por
    ``chroma_stft``) provoca un ``Segmentation fault`` en todo proceso posterior al que la
    compiló. Con una caché privada por proceso, numba siempre compila en memoria y nunca carga
    una caché compartida. Cuesta unos segundos de compilación por proceso.

    Los procesos hijos (joblib) heredan el entorno del padre, así que se marca con el PID para
    que cada hijo cree la suya en lugar de reutilizar la del padre.
    """
    if os.environ.get("CGM_NUMBA_CACHE_PID") == str(os.getpid()):
        return
    cache_dir = tempfile.mkdtemp(prefix="cgm-numba-")
    os.environ["NUMBA_CACHE_DIR"] = cache_dir
    os.environ["CGM_NUMBA_CACHE_PID"] = str(os.getpid())
    atexit.register(shutil.rmtree, cache_dir, ignore_errors=True)


_private_numba_cache()
