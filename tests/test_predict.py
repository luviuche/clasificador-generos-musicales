import numpy as np
import pytest

from clasificador_generos_musicales import config, predict, robustness

SR = config.SAMPLE_RATE


def _tone(seconds: float, amp: float = 0.5) -> np.ndarray:
    t = np.arange(int(SR * seconds)) / SR
    return (amp * np.sin(2 * np.pi * 440 * t)).astype(np.float32)


def test_select_segments_drops_leading_silence():
    y = np.concatenate([np.zeros(SR * 3, dtype=np.float32), _tone(6.0)])
    segs, starts, dropped = predict.select_segments(y)
    assert len(segs) == 2 and dropped == 1
    np.testing.assert_allclose(starts, [3.0, 6.0])


def test_select_segments_rejects_silence_and_crops():
    with pytest.raises(ValueError):
        predict.select_segments(np.zeros(SR * 4, dtype=np.float32))
    segs, _, _ = predict.select_segments(_tone(60.0), max_seconds=9)
    assert len(segs) == 3


def test_add_noise_hits_requested_snr():
    y = _tone(5.0)
    noisy = robustness.add_noise(y, 10, np.random.default_rng(0))
    snr = 10 * np.log10(np.mean(y**2) / np.mean((noisy - y) ** 2))
    assert abs(snr - 10) < 0.2


def _wav_files(tmp_path, n=2):
    import soundfile as sf

    paths = []
    for i in range(n):
        p = tmp_path / f"t{i}.wav"
        sf.write(p, _tone(9.0, amp=0.3 + 0.1 * i), SR)
        paths.append(str(p))
    return paths


def test_robustness_features_parallel_and_fallback(tmp_path, monkeypatch):
    from joblib.externals.loky.process_executor import TerminatedWorkerError

    paths = _wav_files(tmp_path)
    normal = robustness._compute_features(paths, seed=0, n_jobs=2)
    assert len(normal) == 2 and set(normal[0]) == set(robustness.CONDITIONS)

    # Simula los workers que mueren con SIGSEGV en Colab: debe reintentar en un proceso limpio.
    def crashing_parallel(*args, **kwargs):
        def call(_tasks):
            raise TerminatedWorkerError("SIGSEGV simulado")

        return call

    monkeypatch.setattr(robustness, "Parallel", crashing_parallel)
    with pytest.warns(RuntimeWarning):
        fallback = robustness._compute_features(paths, seed=0, n_jobs=2)
    for a, b in zip(normal, fallback, strict=True):
        for cond in robustness.CONDITIONS:
            # Entre procesos hay ruido de redondeo (~1e-5 dB) que, al guardar en float16, puede
            # cruzar un escalón de cuantización (0.03 dB cerca de -32 dB).
            np.testing.assert_allclose(
                a[cond]["cnn"].astype(np.float32), b[cond]["cnn"].astype(np.float32), atol=0.05
            )


def test_all_conditions_produce_valid_audio():
    y = _tone(30.0)
    for name, fn in robustness.CONDITIONS.items():
        out = fn(y, np.random.default_rng(0))
        assert out.dtype == np.float32 and np.isfinite(out).all(), name
        assert len(predict.select_segments(out)[0]) >= 1, name
