"""Interpretable Algebraic Atmospheric Dispersion Box-Model Backbone (PyTorch)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.data.features import RH_IDX, SOURCE_FEATURE_INDICES, WS_IDX


class AtmosphericBoxModel(nn.Module):
    """Algebraic box-model ventilation + hygroscopic RH growth + diurnal/co-pollutant source term.

    Formulation (Seinfeld & Pandis urban box model with regional background):
        PM2.5_phys = [ C_bg + Q_local(x_src) / (v_wind + v0) ] * f_RH(RH)

    where:
        - C_bg = softplus(c_bg_raw) >= 0  (regional background PM2.5 floor, ug/m^3)
        - v0 = softplus(v0_raw) + 0.15 > 0  (effective mixing/background ventilation velocity, m/s)
        - Q_local = softplus(W x_src + b) + 1.0 > 0  (local emission/co-pollutant + diurnal source)
        - f_RH = 1 + alpha_RH * ReLU(RH / 100 - 0.5)^2  (hygroscopic aerosol growth above 50% RH)

    Physical guarantees (exact everywhere):
        1. Non-negativity: PM2.5_phys > 0
        2. Strict wind-dilution monotonicity: d(PM2.5_phys) / d(v_wind) < 0
    """

    def __init__(
        self,
        feat_mean: torch.Tensor,
        feat_std: torch.Tensor,
        n_source_features: int = len(SOURCE_FEATURE_INDICES),
    ) -> None:
        super().__init__()
        self.register_buffer("feat_mean", feat_mean.clone().detach().float())
        self.register_buffer("feat_std", feat_std.clone().detach().float())
        self.register_buffer(
            "source_indices",
            torch.tensor(SOURCE_FEATURE_INDICES, dtype=torch.long),
        )

        # Learnable physical parameters
        self.c_bg_raw = nn.Parameter(torch.tensor(25.0))
        self.v0_raw = nn.Parameter(torch.tensor(0.5))
        self.alpha_rh_raw = nn.Parameter(torch.tensor(-0.5))
        self.source_linear = nn.Linear(n_source_features, 1)
        # Initialize bias so baseline output sits near Indian urban PM2.5 scale (~60-80 ug/m^3)
        nn.init.zeros_(self.source_linear.weight)
        nn.init.constant_(self.source_linear.bias, 60.0)

    @property
    def c_bg(self) -> torch.Tensor:
        return F.softplus(self.c_bg_raw)

    @property
    def v0(self) -> torch.Tensor:
        return F.softplus(self.v0_raw) + 0.15

    @property
    def alpha_rh(self) -> torch.Tensor:
        return F.softplus(self.alpha_rh_raw)

    def normalize(self, x_raw: torch.Tensor) -> torch.Tensor:
        return (x_raw - self.feat_mean) / self.feat_std

    def forward(self, x_raw: torch.Tensor) -> torch.Tensor:
        ws = torch.clamp(x_raw[:, WS_IDX], min=0.0)
        rh = torch.clamp(x_raw[:, RH_IDX], min=0.0, max=100.0)

        x_norm = self.normalize(x_raw)
        x_src = x_norm[:, self.source_indices]

        q_local = F.softplus(self.source_linear(x_src).squeeze(-1)) + 1.0
        ventilation = 1.0 / (ws + self.v0)
        rh_excess = F.relu(rh / 100.0 - 0.5)
        f_rh = 1.0 + self.alpha_rh * (rh_excess ** 2)

        return (self.c_bg + q_local * ventilation) * f_rh

    def physical_params_dict(self) -> dict[str, float]:
        return {
            "c_bg_ugm3": round(float(self.c_bg.detach().cpu().item()), 3),
            "v0_m_s": round(float(self.v0.detach().cpu().item()), 4),
            "alpha_rh": round(float(self.alpha_rh.detach().cpu().item()), 4),
        }
