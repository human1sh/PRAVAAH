# VAYU-PINN — Technical SciML Report

**Scope:** Concise technical summary of the architecture, leak-free 5-seed benchmarks, physics-constraint ablations, ONNX Runtime deployment, and honest limitations.

---

## 1. Motivation & IIT Indore Research Alignment

In my research work at **IIT Indore** on astrophysical inverse modeling (multi-wavelength SED fitting), raw multi-band observations are noisy and partially confounded, so explicit algebraic physical priors are required to prevent unphysical parameter estimates. `VAYU-PINN` transfers that same principle to urban air quality as a first SciML project: pairing a lightweight atmospheric dispersion prior with a bounded neural residual and an autograd monotonicity constraint on real **2019–2024 CPCB CAAQM** ground-station data.

---

## 2. Dataset & Leak-Free Experimental Protocol

- **Source:** Official CPCB CAAQM 15-minute mirror (`Vonter/india-cpcb-aqi` GitHub Releases, 2019–2024), ingested via HTTP Range Parquet row-group pushdown (**737.2 MB** downloaded vs. **2,981.5 MB** full archives).
- **Aggregation & QA/QC:** Converted UTC -> IST (`Asia/Kolkata`), masked sensor glitches via physical bounds (`PM2.5 ∈ [0.5, 1200]`, `WS ∈ [0, 35]`, `RH ∈ [1, 100]`), aggregated to hourly means (`3,350,607` rows across 73 stations).
- **Modeling Panel:** 54 stations with `≥ 1,000` valid `(PM2.5, WS)` hours (**2,250,870** rows: 46 Delhi-NCR, 4 Nagpur, 4 Pune). Missing secondary channels (`rh, at, sr, no2, so2, co, ozone`) are imputed using **training-split-only** cluster medians, and standard scalers are fit strictly on `train`.
- **Two Leak-Free Splits (5 seeds: `42, 101, 202, 303, 404`):**
  1. **Temporal OOD:** `train <= 2022` (1.44M), `val == 2023` (393k), `test == 2024` (416k).
  2. **Spatial Held-Out Stations:** Stratified by cluster with zero station overlap (`train`: 35 stations / 1.44M, `val`: 8 / 344k, `test`: 11 / 471k).
  - Training uses a cluster-balanced `90,000`-row deterministic subsample per seed (retaining 100% of Pune & Nagpur train rows) so Delhi-NCR does not overwhelm smaller cities; validation and test metrics always evaluate on **100%** of real val/test rows.

---

## 3. Physics-Constrained Architecture

`AtmosphericBoxModel` provides an interpretable, strictly positive, strictly wind-monotonic backbone:

$$\widehat{\text{PM}}_{2.5}^{\text{phys}}(x) = \frac{\text{softplus}(w^\top x_{\text{src}} + b) + 1}{v_{\text{wind}} + v_0} \cdot \left(1 + \alpha_{\text{RH}} \max\!\left(0, \tfrac{\text{RH}}{100} - 0.5\right)^2\right)$$

with learned $v_0 = \text{softplus}(v_{0,\text{raw}}) + 0.15 > 0$ (converges to `0.73 ± 0.03 m/s`) and $\alpha_{\text{RH}} = \text{softplus}(\alpha_{\text{raw}}) \ge 0$ (converges to `1.13 ± 0.11`).

`VayuPINN` wraps this backbone with a `[64, 64, 32]` SiLU residual MLP via a bounded log-multiplier:

$$\widehat{\text{PM}}_{2.5}(x) = \widehat{\text{PM}}_{2.5}^{\text{phys}}(x) \cdot \exp\!\left(1.2 \cdot \tanh(\text{MLP}_{\text{res}}(x_{\text{norm}}))\right)$$

1. **Exact Non-Negativity:** $\widehat{\text{PM}}_{2.5} > 0$ by construction (`0.00%` violations).
2. **Autograd Wind-Dilution Constraint:** $\mathcal{L} = \mathcal{L}_{\text{Huber}}(\widehat{y}, y) + \lambda_{\text{mono}} \cdot \mathbb{E}\!\left[\text{ReLU}\!\left(\frac{\partial \widehat{y}}{\partial v_{\text{wind}}}\right)^2\right]$, computed via `torch.autograd.grad(..., create_graph=True)`.

---

## 4. 5-Seed Benchmark Results

### (a) Strict Temporal OOD Split (Test Year: 2024, `N = 416,140`)

| Model | R² ↑ | MAE (µg/m³) ↓ | RMSE (µg/m³) ↓ | GRAP-IV F1 ↑ | Neg. Viol. (%) ↓ | Mono. Viol. (%) ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **PhysicsBox (Only)** | `0.168 ± 0.001` | `50.23 ± 0.04` | `82.49 ± 0.04` | `0.011 ± 0.000` | `0.00` | **`0.00`** |
| **HistGBR** | `0.511 ± 0.003` | `38.42 ± 0.09` | `63.22 ± 0.17` | **`0.437 ± 0.007`** | `0.01` | `16.10 ± 1.78` |
| **Unconstrained MLP** | **`0.519 ± 0.010`** | **`36.64 ± 0.30`** | **`62.69 ± 0.62`** | `0.351 ± 0.032` | `0.001` | `3.22 ± 0.72` |
| **Hybrid (`lam=0`)** | `0.494 ± 0.004` | `37.23 ± 0.22` | `64.28 ± 0.27` | `0.327 ± 0.008` | `0.00` | `19.14 ± 2.50` |
| **VAYU-PINN (`lam=5`)** | `0.488 ± 0.011` | `37.36 ± 0.30` | `64.71 ± 0.67` | `0.308 ± 0.009` | **`0.00`** | **`1.69 ± 0.43`** |

### (b) Held-Out Station Spatial Split (`N = 471,064`, 11 Unseen Stations)

| Model | R² ↑ | MAE (µg/m³) ↓ | RMSE (µg/m³) ↓ | GRAP-IV F1 ↑ | Neg. Viol. (%) ↓ | Mono. Viol. (%) ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **PhysicsBox (Only)** | `0.128 ± 0.001` | `54.41 ± 0.07` | `87.43 ± 0.07` | `0.021 ± 0.001` | `0.00` | **`0.00`** |
| **HistGBR** | **`0.583 ± 0.002`** | `36.85 ± 0.09` | **`60.47 ± 0.11`** | **`0.540 ± 0.002`** | `0.00` | `9.73 ± 0.95` |
| **Unconstrained MLP** | `0.547 ± 0.002` | **`36.17 ± 0.15`** | `63.03 ± 0.13` | `0.429 ± 0.011` | `0.007` | `5.28 ± 0.83` |
| **Hybrid (`lam=0`)** | `0.495 ± 0.002` | `37.52 ± 0.14` | `66.55 ± 0.12` | `0.370 ± 0.019` | `0.00` | `10.28 ± 1.18` |
| **VAYU-PINN (`lam=5`)** | `0.493 ± 0.001` | `37.78 ± 0.19` | `66.66 ± 0.07` | `0.379 ± 0.016` | **`0.00`** | **`1.09 ± 0.33`** |

![5-Seed Temporal and Spatial Benchmark](outputs/figures/02_benchmark_temporal_spatial.png)

![Ceteris-Paribus Wind Monotonicity Profiles](outputs/figures/03_physics_monotonicity_profiles.png)

![Bounded Residual Distribution and GRAP-IV Precision-Recall](outputs/figures/06_residual_and_grap_iv_pr.png)

### (c) High-Wind OOD Extrapolation Audit (Delhi-NCR 2024: `Train WS <= 2.5 m/s` -> `Test WS > 3.0 m/s`)

To test whether the $1/(v_{\text{wind}} + v_0)$ prior improves extrapolation into unseen wind regimes (analogous to aging extrapolation in `CHAMP-PV`), we trained all four models strictly on `WS <= 2.5 m/s` (`<= 2023`) and evaluated binned predictions against real 2024 CPCB observations up to `7.0 m/s`:

![High-Wind OOD Extrapolation on Delhi-NCR 2024](outputs/figures/07_wind_ood_extrapolation.png)

- **Key Physical Insight (Adding Regional Background `C_bg` + Dust-Storm Limit):** Adding a learnable regional background floor $C_{\text{bg}} \ge 0$ to the box model ($\widehat{\text{PM}}_{2.5}^{\text{phys}} = [C_{\text{bg}} + Q_{\text{local}} / (v_{\text{wind}} + v_0)] \cdot f_{\text{RH}}$) allows `VAYU-PINN` to track actual Delhi-NCR CPCB observations closely across `0.0–4.8 m/s` and beat `HistGBR` on unseen OOD high-wind MAE (`25.7` vs. `27.1 µg/m³`, vs. `HistGBR`'s `+7.9 µg/m³` flat-tree bias). At **`5.0–6.0 m/s`**, real Delhi-NCR PM2.5 rebounds to `~90 µg/m³` due to **pre-monsoon dust resuspension / regional dust transport (`Andhi`)**, where pure dilution still slightly under-predicts (`VAYU-PINN` bias `-10.6 µg/m³`; `Physics Box` OOD MAE `32.6`, bias `-15.9 µg/m³`) — cleanly illustrating the physical boundary of a 0-D dispersion prior.

**Core Scientific Finding:** Adding a physics backbone *without* the autograd penalty (`Hybrid, lam=0`) still lets the residual MLP override wind dilution (`19.1%` temporal / `10.3%` spatial violations). Turning on `lam_mono = 5.0` cuts violations **~10×** (`1.69%` temporal / `1.09%` spatial) with minimal accuracy cost (`ΔMAE ≈ +0.13 µg/m³` vs `lam=0`), while `HistGBR` remains stronger on raw point-wise `R²` and GRAP-IV F1 at the expense of `10–16%` unphysical wind-response inversions.

---

## 5. ONNX Runtime CPU Deployment & Drift Guardrail

| Backend | Artifact Size | p50 Latency (batch=256) | p95 Latency | Throughput (samples/s) | 2024 Test R² | 2024 Test MAE | Guardrail |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **PyTorch FP32** | 37.9 KB | `0.527 ms` | `2.209 ms` | 486k | `0.4966` | `37.135` | Baseline |
| **ONNX FP32** | 35.6 KB | **`0.153 ms`** (3.45×) | **`0.197 ms`** | **1.68M** | `0.4966` | `37.135` | Exact (`max diff 1.2e-4`) |
| **ONNX INT8** | **23.6 KB** | `0.220 ms` (2.40×) | `0.257 ms` | 1.16M | `0.4968` | `37.142` | **PASS** (`ΔR²=-0.0002`, `ΔMAE=+0.007`) |

*Systems observation:* Because the network is compact (`[64, 64, 32]`), dynamic INT8 quantization reduces disk footprint by `34%` and passes the drift guardrail (`ΔR² ≤ 0.01`, `ΔMAE ≤ 1.0`), whereas ONNX FP32 achieves the lowest CPU latency (`0.153 ms`) by avoiding runtime quantize/dequantize overhead on small matrices.

![ONNX CPU Latency and Drift Guardrail](outputs/figures/05_onnx_latency_and_drift.png)

---

## 6. Honest Limitations & Future Work

1. **Pune Out-of-Distribution Shift (`R² = -0.15`, `MAE = 22.4 µg/m³`):** In Pune, `63–87%` of meteorological channels are missing across stations, and 3 of the 4 eligible Pune stations only came online in 2023–2024 (`Karve Road` alone spans 2019–2022). Training on 2019–2022 and testing on 2024 therefore suffers from severe covariate/station-mix shift.
2. **GRAP-IV Tail Recall:** Huber loss stabilizes noisy CPCB sensors but under-predicts rare extreme smog spikes (`>250 µg/m³`, `VayuPINN` recall `0.21–0.29` vs. `HistGBR` `0.38–0.55`). Adding asymmetric tail-weighted loss or boundary-layer height (ERA5 PBLH) would improve extreme-episode recall.
3. **Box-Model Simplicity:** A 0-D box model omits upwind transport (e.g., stubble-burning trajectories into Delhi-NCR) and vertical mixing height; incorporating wind-direction advection and reanalysis PBLH is the natural next step.
