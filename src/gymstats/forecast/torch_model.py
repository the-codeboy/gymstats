"""Optional PyTorch quantile MLP candidate.

``torch`` is imported lazily.  The saved artifact contains only plain NumPy
arrays and JSON-friendly metadata, so a server without torch can load a model
bundle and keep serving the gradient-boosting predictions.  Device selection is
CUDA -> XPU (Intel iGPU) -> MPS -> CPU, with limited threads and bounded epochs.
"""

from __future__ import annotations

import contextlib
import copy
import logging
import time
from typing import Any

import numpy as np
import pandas as pd

from ..features import feature_matrix

log = logging.getLogger(__name__)

FORMAT = "gymstats-torch-quantile-mlp-v1"
QUANTILES = (0.1, 0.5, 0.9)


def runtime_available() -> bool:
    try:
        import torch  # noqa: F401
    except Exception:
        return False
    return True


def detect_device(requested: str = "auto") -> str:
    if requested and requested != "auto":
        return requested
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch, "xpu") and torch.xpu.is_available():
            return "xpu"
        mps = getattr(torch.backends, "mps", None)
        if mps is not None and mps.is_available():
            return "mps"
    except Exception:
        pass
    return "cpu"


def _build_module(in_dim: int, hidden: tuple[int, ...]):  # pragma: no cover - needs torch
    from torch import nn

    layers: list[nn.Module] = []
    previous = in_dim
    for width in hidden:
        layers.extend([nn.Linear(previous, width), nn.SiLU()])
        previous = width
    layers.append(nn.Linear(previous, len(QUANTILES)))
    return nn.Sequential(*layers)


def _torch_model_from_artifact(artifact: dict[str, Any], device: str):  # pragma: no cover
    import torch

    config = artifact["config"]
    model = _build_module(int(config["in_dim"]), tuple(config["hidden"]))
    state = {name: torch.as_tensor(value) for name, value in artifact["weights"].items()}
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model


def _prepare_matrix(frame: pd.DataFrame, feature_names: tuple[str, ...], scaler: dict[str, Any]) -> np.ndarray:
    values = feature_matrix(frame, feature_names).to_numpy(dtype=np.float32)
    median = np.asarray(scaler["median"], dtype=np.float32)
    scale = np.asarray(scaler["scale"], dtype=np.float32)
    missing = ~np.isfinite(values)
    if missing.any():
        values = np.where(missing, median, values)
    values = (values - median) / scale
    return np.clip(values, -8.0, 8.0).astype(np.float32)


def predict_quantiles(
    artifact: dict[str, Any],
    frame: pd.DataFrame,
    feature_names: tuple[str, ...] | list[str],
) -> np.ndarray | None:
    """Predict with a persisted torch candidate; returns None without torch."""
    try:
        import torch
    except Exception:
        return None
    if not artifact or artifact.get("format") != FORMAT:
        return None
    device = detect_device("auto")
    try:
        model = _torch_model_from_artifact(artifact, device)
    except Exception:
        log.warning("could not rebuild torch candidate", exc_info=True)
        return None
    values = _prepare_matrix(frame, tuple(feature_names), artifact["scaler"])
    outputs = []
    with torch.no_grad():
        for start in range(0, len(values), 8192):
            batch = torch.as_tensor(values[start : start + 8192], device=device)
            outputs.append(model(batch).detach().cpu().numpy())
    if not outputs:
        return np.zeros((0, len(QUANTILES)), dtype=float)
    return np.vstack(outputs)


def _fit_scaler(x: np.ndarray) -> dict[str, Any]:
    median = np.nanmedian(x, axis=0)
    median = np.where(np.isfinite(median), median, 0.0)
    filled = np.where(np.isfinite(x), x, median)
    q25 = np.quantile(filled, 0.25, axis=0)
    q75 = np.quantile(filled, 0.75, axis=0)
    scale = (q75 - q25) / 1.349
    std = filled.std(axis=0)
    scale = np.where(scale > 1e-6, scale, np.where(std > 1e-6, std, 1.0))
    return {"median": median.astype(np.float32), "scale": scale.astype(np.float32)}


def _pinball_torch(prediction, target, quantiles):  # pragma: no cover - needs torch
    import torch

    losses = []
    for index, q in enumerate(quantiles):
        delta = target - prediction[:, index]
        losses.append(torch.maximum(q * delta, (q - 1.0) * delta))
    return torch.stack(losses, dim=1).mean(dim=1)


def train_quantile_mlp(
    frame: pd.DataFrame,
    validation_frame: pd.DataFrame,
    feature_names: tuple[str, ...] | list[str],
    *,
    threads: int = 2,
    device: str = "auto",
    seed: int = 0,
    max_epochs: int = 30,
    patience: int = 5,
    batch_size: int = 2048,
    max_seconds: float = 240.0,
    hidden: tuple[int, ...] = (128, 64),
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """Train a compact quantile MLP with early stopping.

    Returns ``(artifact, info)``; ``artifact`` is ``None`` when torch is not
    installed or the candidate could not be trained.
    """
    try:
        import torch
    except Exception:
        return None, {"available": False, "reason": "torch not installed"}
    if len(frame) < 200:
        return None, {"available": True, "trained": False, "reason": "too few rows"}

    torch.set_num_threads(max(1, int(threads)))
    with contextlib.suppress(Exception):
        torch.set_num_interop_threads(1)
    device = detect_device(device)
    torch.manual_seed(seed)
    np.random.seed(seed)

    x_train = feature_matrix(frame, feature_names)
    y_train = frame["y"].to_numpy(dtype=np.float32)
    weight = frame["weight"].to_numpy(dtype=np.float32) if "weight" in frame else np.ones(len(frame), dtype=np.float32)
    weight = weight / max(float(weight.mean()), 1e-9)
    scaler = _fit_scaler(x_train.to_numpy(dtype=np.float32))
    train_x = _prepare_matrix(frame, tuple(feature_names), scaler)
    valid_x = _prepare_matrix(validation_frame, tuple(feature_names), scaler)
    valid_y = validation_frame["y"].to_numpy(dtype=np.float32)

    model = _build_module(train_x.shape[1], hidden).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    x_tensor = torch.as_tensor(train_x, device=device)
    y_tensor = torch.as_tensor(y_train, device=device)
    w_tensor = torch.as_tensor(weight, device=device)
    valid_x_tensor = torch.as_tensor(valid_x, device=device)
    valid_y_tensor = torch.as_tensor(valid_y, device=device)

    best_loss = float("inf")
    best_state: dict[str, np.ndarray] | None = None
    best_epoch = 0
    bad_epochs = 0
    started = time.monotonic()
    generator = np.random.default_rng(seed)
    epochs_run = 0
    for epoch in range(1, max_epochs + 1):
        if time.monotonic() - started > max_seconds:
            log.info("torch candidate hit time cap after %d epochs", epoch - 1)
            break
        model.train()
        order = generator.permutation(len(train_x))
        for start in range(0, len(order), batch_size):
            batch = torch.as_tensor(order[start : start + batch_size], device=device)
            prediction = model(x_tensor[batch])
            loss = (_pinball_torch(prediction, y_tensor[batch], QUANTILES) * w_tensor[batch]).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
        model.eval()
        with torch.no_grad():
            prediction = model(valid_x_tensor)
            valid_loss = float(_pinball_torch(prediction, valid_y_tensor, QUANTILES).mean().item())
        epochs_run = epoch
        if valid_loss < best_loss - 1e-4:
            best_loss = valid_loss
            best_epoch = epoch
            best_state = {name: value.detach().cpu().numpy() for name, value in model.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break

    if best_state is None:
        return None, {"available": True, "trained": False, "reason": "no improvement", "device": device}
    artifact = {
        "format": FORMAT,
        "config": {
            "in_dim": int(train_x.shape[1]),
            "hidden": list(hidden),
            "quantiles": list(QUANTILES),
        },
        "weights": best_state,
        "scaler": scaler,
        "feature_names": list(feature_names),
        "device_trained": device,
        "torch_version": getattr(torch, "__version__", "unknown"),
        "epochs": int(epochs_run),
        "best_epoch": int(best_epoch),
        "best_validation_pinball": float(best_loss),
    }
    info = {
        "available": True,
        "trained": True,
        "device": device,
        "epochs": epochs_run,
        "best_epoch": best_epoch,
        "best_validation_pinball": best_loss,
        "seconds": round(time.monotonic() - started, 2),
    }
    return artifact, info


def evaluate_candidate(
    artifact: dict[str, Any],
    frame: pd.DataFrame,
    feature_names: tuple[str, ...] | list[str],
) -> dict[str, float] | None:
    values = predict_quantiles(artifact, frame, feature_names)
    if values is None or len(values) == 0:
        return None
    y = frame["y"].to_numpy(dtype=float)
    valid = np.isfinite(y)
    if not valid.any():
        return None
    q10, q50, q90 = values[:, 0], values[:, 1], values[:, 2]
    pinball = np.mean(
        [
            np.mean(np.maximum(0.1 * (y[valid] - q10[valid]), -0.9 * (y[valid] - q10[valid]))),
            np.mean(np.maximum(0.5 * (y[valid] - q50[valid]), -0.5 * (y[valid] - q50[valid]))),
            np.mean(np.maximum(0.9 * (y[valid] - q90[valid]), -0.1 * (y[valid] - q90[valid]))),
        ]
    )
    return {
        "mae": float(np.mean(np.abs(y[valid] - q50[valid]))),
        "pinball": float(pinball),
        "coverage": float(np.mean((y[valid] >= q10[valid]) & (y[valid] <= q90[valid]))),
    }


def copy_artifact(artifact: dict[str, Any]) -> dict[str, Any]:
    return copy.deepcopy(artifact)
