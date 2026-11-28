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
