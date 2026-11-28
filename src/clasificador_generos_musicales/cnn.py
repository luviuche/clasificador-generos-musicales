"""CNN sobre espectrogramas log-Mel (Cap. 6).

Piezas del capítulo que aparecen aquí:
- 6.2 activaciones no lineales (ReLU) y salida softmax con una neurona por clase;
- 6.3/6.4 backprop + descenso por gradiente estocástico en mini-batches (AdamW);
- 6.5 convolución, pooling, dropout;
- early stopping: se guardan los pesos de la mejor época de validación, no los de la última.
"""

from __future__ import annotations

import copy
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import config


# --- Modelo ------------------------------------------------------------------------------
def _block(c_in: int, c_out: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class GenreCNN(nn.Module):
    """4 bloques conv → global average pooling → dropout → densa (10 clases)."""

    def __init__(
        self,
        n_classes: int = len(config.GENRES),
        channels: tuple[int, ...] = (32, 64, 128, 256),
        dropout: float = 0.3,
    ):
        super().__init__()
        layers, c_in = [], 1
        for c in channels:
            layers.append(_block(c_in, c))
            c_in = c
        self.features = nn.Sequential(*layers)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(c_in, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: (B, 1, n_mels, frames)
        x = self.features(x)
        x = x.mean(dim=(2, 3))  # global average pooling: independiente de la duración
        return self.head(self.dropout(x))  # logits; softmax va en la pérdida / predicción


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# --- Aumento de datos (solo entrenamiento) -----------------------------------------------
def augment(x: torch.Tensor, gen: torch.Generator | None = None) -> torch.Tensor:
    """Aumentos sobre un batch de log-Mel en dB (sin normalizar), forma (B, 1, M, T).

    - desplazamiento circular en el tiempo;
    - piso de ruido: suma potencia aleatoria (-60 a -25 dB respecto al máximo) para simular
      grabaciones de micrófono con ruido de fondo;
    - SpecAugment: 2 máscaras de frecuencia y 2 de tiempo.
    """
    b, _, m, t = x.shape
    dev = x.device

    def rand(*shape):
        return torch.rand(*shape, device=dev, generator=gen)

    shifts = (rand(b) * t).long()
    idx = (torch.arange(t, device=dev)[None, :] - shifts[:, None]) % t
    x = torch.gather(x, 3, idx[:, None, None, :].expand(b, 1, m, t))

    apply = rand(b, 1, 1, 1) < 0.5
    level_db = -60 + 35 * rand(b, 1, 1, 1)
    noise = 10 ** (level_db / 10) * (0.5 + rand(b, 1, m, t))
    noisy = 10 * torch.log10(10 ** (x / 10) + noise)
    x = torch.where(apply, noisy, x)

    fill = x.amin(dim=(2, 3), keepdim=True)
    for size, axis, width in ((m, 2, 15), (m, 2, 15), (t, 3, 20), (t, 3, 20)):
        w = (rand(b) * width).long()
        start = (rand(b) * (size - w)).long()
        pos = torch.arange(size, device=dev)[None, :]
        mask = (pos >= start[:, None]) & (pos < (start + w)[:, None])
        mask = mask[:, None, :, None] if axis == 2 else mask[:, None, None, :]
        x = torch.where(mask, fill, x)
    return x


# --- Entrenamiento -----------------------------------------------------------------------
@dataclass
class TrainConfig:
    epochs: int = 80
    batch_size: int = 64
    lr: float = 1e-3
    weight_decay: float = 1e-4
    dropout: float = 0.3
    patience: int = 12  # early stopping sobre la pérdida de validación
    augment: bool = True
    seed: int = config.SEED


@dataclass
class TrainResult:
    model: GenreCNN
    norm: tuple[float, float]  # media y desviación del log-Mel en train
    history: list[dict] = field(default_factory=list)
    best_epoch: int = 0
    seconds: float = 0.0


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def default_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _to_tensor(mels: np.ndarray, device: torch.device) -> torch.Tensor:
    # float16 en GPU ahorra memoria; se pasa a float32 por batch.
    return torch.from_numpy(np.ascontiguousarray(mels)).to(device)[:, None]


@torch.no_grad()
def _evaluate(model, X, y, norm, batch_size) -> tuple[float, float, np.ndarray]:
    model.eval()
    mean, std = norm
    losses, probs = [], []
    for i in range(0, len(X), batch_size):
        xb = (X[i : i + batch_size].float() - mean) / std
        logits = model(xb)
        losses.append(F.cross_entropy(logits, y[i : i + batch_size], reduction="sum").item())
        probs.append(logits.softmax(1).cpu())
    proba = torch.cat(probs).numpy()
    acc = float((proba.argmax(1) == y.cpu().numpy()).mean())
    return sum(losses) / len(X), acc, proba


def train(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    cfg: TrainConfig | None = None,
    device: torch.device | None = None,
    log_every: int = 1,
) -> TrainResult:
    cfg = cfg or TrainConfig()
    device = device or default_device()
    seed_everything(cfg.seed)
    gen = torch.Generator(device=device).manual_seed(cfg.seed)

    Xtr, Xva = _to_tensor(X_train, device), _to_tensor(X_val, device)
    ytr = torch.as_tensor(y_train, device=device)
    yva = torch.as_tensor(y_val, device=device)
    # Estadísticos de normalización solo con train (nada de leakage).
    norm = (float(Xtr.float().mean()), float(Xtr.float().std()))

    model = GenreCNN(dropout=cfg.dropout).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=4)

    best = {"loss": float("inf"), "state": None, "epoch": 0}
    history, t0 = [], time.perf_counter()
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        perm = torch.randperm(len(Xtr), device=device, generator=gen)
        tr_loss, tr_correct = 0.0, 0
        for i in range(0, len(perm), cfg.batch_size):
            idx = perm[i : i + cfg.batch_size]
            xb, yb = Xtr[idx].float(), ytr[idx]
            if cfg.augment:
                xb = augment(xb, gen)
            xb = (xb - norm[0]) / norm[1]
            logits = model(xb)
            loss = F.cross_entropy(logits, yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tr_loss += loss.item() * len(idx)
            tr_correct += (logits.argmax(1) == yb).sum().item()

        va_loss, va_acc, _ = _evaluate(model, Xva, yva, norm, 256)
        sched.step(va_loss)
        rec = {
            "epoch": epoch,
            "train_loss": tr_loss / len(Xtr),
            "train_acc": tr_correct / len(Xtr),
            "val_loss": va_loss,
            "val_acc": va_acc,
            "lr": opt.param_groups[0]["lr"],
        }
        history.append(rec)
        if va_loss < best["loss"]:
            best = {"loss": va_loss, "state": copy.deepcopy(model.state_dict()), "epoch": epoch}
        if log_every and epoch % log_every == 0:
            mark = " *" if best["epoch"] == epoch else ""
            print(
                f"época {epoch:3d} | train {rec['train_loss']:.3f} / {rec['train_acc']:.3f} "
                f"| val {va_loss:.3f} / {va_acc:.3f} | lr {rec['lr']:.1e}{mark}",
                flush=True,
            )
        if epoch - best["epoch"] >= cfg.patience:
            print(f"Early stopping: sin mejora en {cfg.patience} épocas (mejor: {best['epoch']})")
            break

    model.load_state_dict(best["state"])
    return TrainResult(model, norm, history, best["epoch"], time.perf_counter() - t0)


@torch.no_grad()
def predict_proba(
    model: GenreCNN,
    mels: np.ndarray,
    norm: tuple[float, float],
    device: torch.device | None = None,
    batch_size: int = 256,
) -> np.ndarray:
    """Probabilidades por segmento, forma (N, 10)."""
    device = device or next(model.parameters()).device
    model.eval()
    X = _to_tensor(mels, device)
    out = []
    for i in range(0, len(X), batch_size):
        xb = (X[i : i + batch_size].float() - norm[0]) / norm[1]
        out.append(model(xb).softmax(1).cpu())
    return torch.cat(out).numpy()


# --- Persistencia ------------------------------------------------------------------------
def save(path: Path, result: TrainResult, cfg: TrainConfig) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": {k: v.cpu() for k, v in result.model.state_dict().items()},
            "norm": result.norm,
            "train_config": asdict(cfg),
            "genres": list(config.GENRES),
            "audio": {
                "sample_rate": config.SAMPLE_RATE,
                "segment_seconds": config.SEGMENT_SECONDS,
                "n_mels": config.N_MELS,
                "n_fft": config.N_FFT,
                "hop_length": config.HOP_LENGTH,
            },
        },
        path,
    )


def load(path: Path, device: torch.device | None = None) -> tuple[GenreCNN, tuple[float, float]]:
    device = device or default_device()
    ckpt = torch.load(path, map_location=device, weights_only=True)
    model = GenreCNN(dropout=ckpt["train_config"]["dropout"]).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, tuple(ckpt["norm"])
