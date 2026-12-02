"""Hybrid Physics-Constrained Neural Network (VAYU-PINN) with Autograd Monotonicity Penalty."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from src.data.features import WS_IDX
from src.models.physics_box import AtmosphericBoxModel


class VayuPINN(nn.Module):
    """Algebraic Atmospheric Dispersion Backbone + Bounded Log-Multiplicative Residual MLP.

    Prediction:
        PM2.5 = PM2.5_phys(x_raw) * exp(residual_bound * tanh(MLP_res(x_norm)))

    Because PM2.5_phys > 0 and exp(...) > 0 (bounded in [exp(-B), exp(+B)]),
    non-negativity PM2.5 >= 0 is satisfied by construction for every input, while
    supporting the ~2 order-of-magnitude dynamic range of Indian PM2.5 (10 to 600+ ug/m^3).
    """

    def __init__(
        self,
        feat_mean: torch.Tensor,
        feat_std: torch.Tensor,
        hidden_dims: list[int] | None = None,
        dropout: float = 0.05,
        residual_bound: float = 1.2,
    ) -> None:
        super().__init__()
        self.backbone = AtmosphericBoxModel(feat_mean, feat_std)
        self.residual_bound = float(residual_bound)

        dims = hidden_dims if hidden_dims is not None else [64, 64, 32]
        in_dim = int(feat_mean.numel())
        layers: list[nn.Module] = []
        for h in dims:
            layers.append(nn.Linear(in_dim, h))
            layers.append(nn.SiLU())
            if dropout > 0.0:
                layers.append(nn.Dropout(dropout))
            in_dim = h
        layers.append(nn.Linear(in_dim, 1))
        self.residual_mlp = nn.Sequential(*layers)

        # Start near pure physics backbone (exp(0) = 1.0)
        nn.init.zeros_(self.residual_mlp[-1].weight)
        nn.init.zeros_(self.residual_mlp[-1].bias)

    def forward(self, x_raw: torch.Tensor) -> torch.Tensor:
        pm_phys = self.backbone(x_raw)
        x_norm = self.backbone.normalize(x_raw)
        res = torch.tanh(self.residual_mlp(x_norm).squeeze(-1))
        return pm_phys * torch.exp(self.residual_bound * res)


def compute_wind_monotonicity_penalty(
    model: nn.Module,
    x_raw: torch.Tensor,
    margin: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute forward prediction and exact autograd wind-dilution penalty ReLU(dPM2.5/dv_wind)^2."""
    x_req = x_raw.detach().clone().requires_grad_(True)
    y_hat = model(x_req)
    grad_x = torch.autograd.grad(
        outputs=y_hat.sum(),
        inputs=x_req,
        create_graph=True,
        retain_graph=True,
    )[0]
    dpm_dws = grad_x[:, WS_IDX]
    mono_loss = torch.mean(F.relu(dpm_dws + margin) ** 2)
    return y_hat, mono_loss


def build_optimizer_param_groups(
    model: nn.Module,
    lr_nn: float,
    lr_phys: float | None = None,
    weight_decay: float = 1e-4,
) -> list[dict[str, Any]]:
    """Separate physics backbone parameters from residual MLP weights (adapted from CHAMP-PV)."""
    phys_lr = lr_phys if lr_phys is not None else lr_nn * 3.0
    phys_params: list[nn.Parameter] = []
    nn_params: list[nn.Parameter] = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if name.startswith("residual_mlp.") or name.startswith("net."):
            nn_params.append(param)
        else:
            phys_params.append(param)

    groups: list[dict[str, Any]] = []
    if phys_params:
        groups.append({"params": phys_params, "lr": phys_lr, "weight_decay": 0.0})
    if nn_params:
        groups.append({"params": nn_params, "lr": lr_nn, "weight_decay": weight_decay})
    return groups


def train_torch_model(
    model: nn.Module,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    *,
    epochs: int = 25,
    batch_size: int = 2048,
    lr: float = 2e-3,
    lr_phys: float | None = None,
    weight_decay: float = 1e-4,
    patience: int = 6,
    lam_mono: float = 0.0,
    seed: int = 42,
) -> dict[str, Any]:
    """Train a PyTorch model (Box, MLP, or VayuPINN) with dual physics/NN LRs and early stopping."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    train_ds = TensorDataset(
        torch.from_numpy(x_train.astype(np.float32)),
        torch.from_numpy(y_train.astype(np.float32)),
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False)

    x_val_t = torch.from_numpy(x_val.astype(np.float32))
    y_val_t = torch.from_numpy(y_val.astype(np.float32))

    param_groups = build_optimizer_param_groups(
        model, lr_nn=lr, lr_phys=lr_phys, weight_decay=weight_decay
    )
    optimizer = torch.optim.AdamW(param_groups)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=2
    )

    best_val = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    no_improve = 0
    history: list[dict[str, float]] = []

    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss_sum = 0.0
        tr_mono_sum = 0.0
        n_samples = 0

        for xb, yb in train_loader:
            optimizer.zero_grad(set_to_none=True)
            if lam_mono > 0.0:
                y_hat, mono_pen = compute_wind_monotonicity_penalty(model, xb)
                data_loss = F.huber_loss(y_hat, yb, delta=25.0)
                loss = data_loss + lam_mono * mono_pen
                tr_mono_sum += float(mono_pen.detach().item()) * len(xb)
            else:
                y_hat = model(xb)
                loss = F.huber_loss(y_hat, yb, delta=25.0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            tr_loss_sum += float(loss.detach().item()) * len(xb)
            n_samples += len(xb)

        # Validation pass (batched for low memory)
        model.eval()
        with torch.no_grad():
            val_preds = predict_torch_batched(model, x_val, batch_size=8192)
            val_loss = float(
                F.huber_loss(
                    torch.from_numpy(val_preds), y_val_t, delta=25.0
                ).item()
            )

        scheduler.step(val_loss)
        history.append(
            {
                "epoch": epoch,
                "train_loss": round(tr_loss_sum / max(n_samples, 1), 4),
                "train_mono_pen": round(tr_mono_sum / max(n_samples, 1), 6),
                "val_loss": round(val_loss, 4),
            }
        )

        if val_loss < best_val - 1e-4:
            best_val = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    return {
        "best_val_loss": round(best_val, 4),
        "epochs_trained": len(history),
        "history": history,
    }


def predict_torch_batched(
    model: nn.Module,
    x_raw: np.ndarray,
    batch_size: int = 8192,
) -> np.ndarray:
    """Run memory-safe batched inference on numpy float32 array."""
    model.eval()
    preds: list[np.ndarray] = []
    n = len(x_raw)
    with torch.no_grad():
        for i in range(0, n, batch_size):
            xb = torch.from_numpy(x_raw[i : i + batch_size].astype(np.float32))
            yb = model(xb).cpu().numpy()
            preds.append(yb)
    return np.concatenate(preds, axis=0).astype(np.float32)
