import numpy as np
import torch

from clasificador_generos_musicales import cnn, config


def _fake_mels(n: int) -> np.ndarray:
    rng = np.random.default_rng(0)
    return (rng.uniform(-80, 0, size=(n, config.N_MELS, config.MEL_FRAMES))).astype(np.float16)


def test_forward_shape_any_duration():
    model = cnn.GenreCNN().eval()
    for frames in (config.MEL_FRAMES, 64, 300):
        out = model(torch.zeros(2, 1, config.N_MELS, frames))
        assert out.shape == (2, len(config.GENRES))


def test_augment_keeps_shape_and_is_finite():
    x = torch.from_numpy(_fake_mels(4).astype(np.float32))[:, None]
    y = cnn.augment(x, torch.Generator().manual_seed(0))
    assert y.shape == x.shape
    assert torch.isfinite(y).all()


def test_train_save_load_roundtrip(tmp_path):
    X, y = _fake_mels(32), np.arange(32) % len(config.GENRES)
    cfg = cnn.TrainConfig(epochs=2, batch_size=16, patience=5)
    res = cnn.train(X, y, X[:8], y[:8], cfg, torch.device("cpu"), log_every=0)
    p1 = cnn.predict_proba(res.model, X[:4], res.norm)
    np.testing.assert_allclose(p1.sum(1), 1, rtol=1e-5)
    cnn.save(tmp_path / "m.pt", res, cfg)
    model, norm = cnn.load(tmp_path / "m.pt", torch.device("cpu"))
    np.testing.assert_allclose(cnn.predict_proba(model, X[:4], norm), p1, rtol=1e-4, atol=1e-6)
