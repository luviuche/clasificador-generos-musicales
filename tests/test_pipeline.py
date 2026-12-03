import numpy as np

from clasificador_generos_musicales import audio, config, data, features


def _tone(seconds: float, freq: float = 440.0) -> np.ndarray:
    t = np.arange(int(config.SAMPLE_RATE * seconds)) / config.SAMPLE_RATE
    return (0.5 * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def test_segment_30s_gives_10_windows():
    segs = audio.segment(_tone(30.0))
    assert segs.shape == (10, config.SEGMENT_SAMPLES)


def test_segment_pads_short_recording():
    segs = audio.segment(_tone(1.2))
    assert segs.shape == (1, config.SEGMENT_SAMPLES)
    assert not audio.segment(_tone(1.2), pad_short=False).size


def test_segment_with_overlap():
    segs = audio.segment(_tone(6.0), hop_samples=config.SEGMENT_SAMPLES // 2)
    assert segs.shape[0] == 3


def test_feature_shapes_and_names():
    seg = _tone(config.SEGMENT_SECONDS)
    f = features.handcrafted_features(seg)
    assert f.shape == (len(features.feature_names()),)
    assert np.isfinite(f).all()
    m = features.log_mel(seg)
    assert m.shape == (config.N_MELS, config.MEL_FRAMES)


def test_find_genres_dir_skips_image_folders(tmp_path):
    # Estructura de la copia de Kaggle: una carpeta de PNG con las mismas subcarpetas de géneros.
    # Se nombra para que aparezca primero (en Colab rglob la devolvía antes que la de audio).
    images, wavs = tmp_path / "Data" / "a_images_original", tmp_path / "Data" / "genres_original"
    for g in config.GENRES:
        (images / g).mkdir(parents=True)
        (images / g / f"{g}00000.png").touch()
        (wavs / g).mkdir(parents=True)
        (wavs / g / f"{g}.00000.wav").touch()
    assert data.find_genres_dir(tmp_path) == wavs
    assert len(data.build_index(wavs)) == len(config.GENRES)


def test_build_index_fails_clearly_without_wavs(tmp_path):
    import pytest

    with pytest.raises(FileNotFoundError):
        data.build_index(tmp_path)


def test_split_has_no_track_leakage():
    rng = np.random.default_rng(0)
    tracks = np.repeat([f"t{i}" for i in range(200)], 10)
    labels = np.repeat(rng.integers(0, 10, 200), 10)
    masks = data.split_tracks(tracks, labels)
    sets = {k: set(tracks[m]) for k, m in masks.items()}
    assert not (sets["train"] & sets["test"])
    assert not (sets["train"] & sets["val"])
    assert not (sets["val"] & sets["test"])
    assert sum(m.sum() for m in masks.values()) == len(tracks)
