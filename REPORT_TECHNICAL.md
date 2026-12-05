# PRAVAAH (`PRAVAAH`) — Technical SciML Report (`2019–2025`)

**Scope:** Architecture, leak-free 5-seed temporal (`2025` test) and spatial (`12` held-out stations) benchmarks, physics-constraint ablations, high-wind OOD extrapolation, ONNX Runtime CPU deployment, and `2019–2025` North/Central/South meteorology-normalized NCAP audit.

---

## 1. Motivation & IIT Indore Research Alignment

In astrophysical inverse modeling at **IIT Indore** (multi-wavelength SED fitting across UltraVISTA and KiDS+VIKING catalogs), raw multi-band observations are noisy, partially missing, and confounded across parameters, making explicit algebraic physical priors essential to prevent unphysical solutions. `PRAVAAH` (*Physics-Regularized Atmospheric & Aerosol Hybrid*, codebase `PRAVAAH`) applies that exact SciML principle to real **2019–2025 Indian CPCB CAAQM** telemetry across **Delhi-NCR** (North · landlocked IGP), **Nagpur** (Central · plateau), and **Chennai** (South · coastal).

---

## 2. Dataset & Leak-Free Experimental Protocol

- **Source:** Official CPCB CAAQM 15-minute mirror (`Vonter/india-cpcb-aqi` GitHub Releases, `2019–2025`), ingested via HTTP Range Parquet row-group predicate pushdown (**`926.07 MB`** downloaded vs. **`3,743.12 MB`** full archives).
- **Aggregation & QA/QC:** Converted UTC $\to$ IST (`Asia/Kolkata`), masked sensor glitches via physical bounds ($\text{PM}_{2.5} \in [0.5, 1200]\,\mu\text{g/m}^3$, $v_{\text{wind}} \in [0, 35]\,\text{m/s}$, $\text{RH} \in [1, 100]\%$), and aggregated to hourly means (**`4,175,792` rows** across **`71` stations**; Delhi-NCR `3,494,614`, Chennai `543,515`, Nagpur `137,663`).
- **Modeling Panel:** **`59` stations** with $\ge 1{,}000$ valid $(\text{PM}_{2.5}, v_{\text{wind}})$ hours (**`2,921,245`** valid modeling rows). Secondary channels (`rh, at, sr, no2, so2, co, ozone`) are imputed with **training-split-only** cluster medians, and standardizers are fit strictly on `train`.
- **Two Leak-Free Splits (5 seeds: `42, 101, 202, 303, 404`):**
  1. **Temporal OOD:** `train <= 2023` (`2,039,344` rows, 59 stations), `val == 2024` (`452,166`, 59 stations), `test == 2025` (`429,735`, 58 stations).
  2. **Spatial Held-Out Stations:** Stratified by cluster with zero station overlap (`train`: 38 stations / `1,903,355` rows, `val`: 9 stations / `410,921` rows, `test`: 12 unseen stations / `606,969` rows).
  - Training uses a cluster-balanced `90,000`-row deterministic subsample per seed; validation and test evaluate on **100%** of held-out rows.

---

## 3. Physics-Constrained Architecture (`16` Features)

`AtmosphericBoxModel` provides an interpretable, strictly positive, strictly wind-monotonic backbone combining a learnable regional background floor $C_{\text{bg}}$, local source term $Q_{\text{local}}(x_{\text{src}})$, effective mixing velocity $v_0$, and hygroscopic relative-humidity growth $f_{\text{RH}}$:

$$\widehat{\text{PM}}_{2.5}^{\text{phys}}(x) = \left[ C_{\text{bg}} + \frac{\text{softplus}(w^\top x_{\text{src}} + b) + 1}{v_{\text{wind}} + v_0} \right] \cdot \left[1 + \alpha_{\text{RH}} \max\!\left(0, \tfrac{\text{RH}}{100} - 0.5\right)^2\right]$$

with $C_{\text{bg}} = \text{softplus}(c_{\text{bg,raw}}) \ge 0$, $v_0 = \text{softplus}(v_{0,\text{raw}}) + 0.15 > 0$, and $\alpha_{\text{RH}} = \text{softplus}(\alpha_{\text{raw}}) \ge 0$. Because $Q_{\text{local}} > 0$ and $f_{\text{RH}} \ge 1$, the backbone guarantees $\widehat{\text{PM}}_{2.5}^{\text{phys}} > 0$ and $\partial \widehat{\text{PM}}_{2.5}^{\text{phys}}/\partial v_{\text{wind}} < 0$ everywhere.

`PravaahPINN` wraps this backbone in a bounded log-multiplicative residual MLP (`[64, 64, 32]`, SiLU, dropout `0.05`):

$$\widehat{\text{PM}}_{2.5}(x) = \widehat{\text{PM}}_{2.5}^{\text{phys}}(x) \cdot \exp\!\left(1.2 \cdot \tanh(\text{MLP}_{\text{res}}(x_{\text{norm}}))\right)$$

1. **Exact Non-Negativity:** $\widehat{\text{PM}}_{2.5} > 0$ identically (`0.00%` negative violations).
2. **Autograd Wind-Dilution Regularizer:** $\mathcal{L} = \mathcal{L}_{\text{Huber}}(\widehat{y}, y;\delta=25) + \lambda_{\text{mono}} \cdot \mathbb{E}\!\left[\text{ReLU}\!\left(\frac{\partial \widehat{y}}{\partial v_{\text{wind}}}\right)^2\right]$ with $\lambda_{\text{mono}} = 5.0$, using dual learning rates (`lr_phys = 3 × lr_nn`, zero weight decay on physical parameters).

---

## 4. 5-Seed Benchmark Results (`2019–2025` Audit)

### (a) Strict Temporal OOD Split (Test Year: `2025`, `N = 429,735`)

| Model | $R^2$ $\uparrow$ | MAE ($\mu\text{g/m}^3$) $\downarrow$ | RMSE ($\mu\text{g/m}^3$) $\downarrow$ | GRAP-IV F1 $\uparrow$ | Neg. Viol. (%) $\downarrow$ | Mono. Viol. (%) $\downarrow$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **PhysicsBox (Only)** | `0.371 ± 0.003` | `39.44 ± 0.01` | `68.90 ± 0.14` | `0.002 ± 0.001` | `0.00` | **`0.00`** |
| **HistGBR** | `0.594 ± 0.004` | `34.71 ± 0.25` | `55.35 ± 0.30` | **`0.527 ± 0.006`** | `0.00` | `11.80 ± 1.59` |
| **Unconstrained MLP** | **`0.618 ± 0.004`** | **`31.77 ± 0.13`** | **`53.67 ± 0.24`** | `0.439 ± 0.030` | `0.001` | `15.66 ± 2.30` |
| **Hybrid (`lam=0`)** | `0.606 ± 0.005` | `31.88 ± 0.17` | `54.48 ± 0.32` | `0.392 ± 0.023` | `0.00` | `12.95 ± 2.74` |
| **PRAVAAH / PRAVAAH (`lam=5`)** | `0.611 ± 0.004` | `31.85 ± 0.23` | `54.17 ± 0.29` | `0.406 ± 0.020` | **`0.00`** | **`2.49 ± 0.46`** |

### (b) Held-Out Station Spatial Split (`N = 606,969`, `12` Unseen Stations)

| Model | $R^2$ $\uparrow$ | MAE ($\mu\text{g/m}^3$) $\downarrow$ | RMSE ($\mu\text{g/m}^3$) $\downarrow$ | GRAP-IV F1 $\uparrow$ | Neg. Viol. (%) $\downarrow$ | Mono. Viol. (%) $\downarrow$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **PhysicsBox (Only)** | `0.314 ± 0.005` | `43.07 ± 0.11` | `77.14 ± 0.29` | `0.004 ± 0.001` | `0.00` | **`0.00`** |
| **HistGBR** | **`0.623 ± 0.003`** | `34.98 ± 0.07` | **`57.18 ± 0.25`** | **`0.477 ± 0.006`** | `0.00` | `8.81 ± 1.52` |
| **Unconstrained MLP** | `0.589 ± 0.007` | `34.44 ± 0.21` | `59.67 ± 0.49` | `0.354 ± 0.025` | `0.00` | `13.29 ± 2.81` |
| **Hybrid (`lam=0`)** | `0.581 ± 0.009` | `34.60 ± 0.25` | `60.28 ± 0.63` | `0.306 ± 0.050` | `0.00` | `13.72 ± 1.88` |
| **PRAVAAH / PRAVAAH (`lam=5`)** | `0.587 ± 0.006` | **`34.33 ± 0.23`** | `59.83 ± 0.47` | `0.326 ± 0.028` | **`0.00`** | **`2.94 ± 0.91`** |

![5-Seed Temporal and Spatial Benchmark](outputs/figures/02_benchmark_temporal_spatial.png)

### (c) High-Wind OOD Extrapolation (`Delhi-NCR 2025`: Train `WS <= 2.5 m/s` $\to$ Test `WS > 3.0 m/s`, `N = 16,649`)

Training on `100,000` calm-to-moderate hours (`<= 2023`) and testing on unseen `2025` high-wind hours (`WS > 3.0 m/s` out of `337,298` Delhi-NCR test rows):
- **`HistGBR`:** $R^2 = 0.555$, MAE $= 22.01\,\mu\text{g/m}^3$, consistent positive flat-leaf bias (`+6.61 µg/m³` mean bias).
- **`Unconstrained MLP`:** $R^2 = 0.390$, MAE $= 21.43\,\mu\text{g/m}^3$, mean bias `-7.34 µg/m³`.
- **`PRAVAAH` (`lam=5`):** $R^2 = 0.363$, MAE $= 22.17\,\mu\text{g/m}^3$, mean bias `-7.86 µg/m³`.
- **`PhysicsBox` (with $C_{\text{bg}}$):** tracks `44.17 -> 40.69 µg/m³` across `3.25–6.75 m/s` (`MAE = 26.28 µg/m³`), cleanly exposing the **0-D dispersion boundary at `WS = 6.25–6.75 m/s`**: real Delhi-NCR $\text{PM}_{2.5}$ rebounds from `38.40` to **`65.26 µg/m³`** due to pre-monsoon *Andhi* dust resuspension, which increases rather than decreases with surface wind speed.

![High-Wind OOD Extrapolation](outputs/figures/07_wind_ood_extrapolation.png)

**Core Scientific Finding:** Adding a physics backbone without the autograd derivative constraint (`Hybrid, lam=0`) still allows the neural residual to invert wind dilution (`12.95%` temporal / `13.72%` spatial violations). Enabling `lam_mono = 5.0` cuts violations **`5.2×` vs `lam=0`** and **`6.3×` vs unconstrained MLP** temporally (`15.66% -> 2.49%`), improves temporal `R²` (`0.611`) and spatial `MAE` (`34.33 µg/m³`) over `HistGBR`, while avoiding the step-function wind plateau artifacts (`HistGBR` at `151.54 µg/m³`) seen in Ceteris-Paribus sweeps.

---

## 5. ONNX Runtime CPU Deployment & Drift Guardrail

Evaluated on full `2025` temporal test split (`429,735` rows; latency over `100` timed runs after `15` warmups at `batch_size = 256`, `opset = 17`):

| Backend | Size | p50 Latency | p95 Latency | Throughput | `2025` Test $R^2$ | `2025` Test MAE | Guardrail |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **PyTorch FP32** | — | `0.3627 ms` | `0.6008 ms` | `705,792 /s` | `0.6187` | `31.462` | Baseline |
| **ONNX FP32** | `35.83 KB` | **`0.1182 ms`** (`3.07×`) | **`0.1657 ms`** | **`2,166,490 /s`** | `0.6187` | `31.462` | Exact (`max |Δ| = 1.53e-4`) |
| **ONNX INT8** | **`23.93 KB`** | `0.1804 ms` (`2.01×`) | `0.4626 ms` | `1,418,896 /s` | `0.6185` | `31.469` | **PASS** (`ΔR² = -0.0002`, `ΔMAE = +0.007`) |

![ONNX CPU Latency and Drift Guardrail](outputs/figures/05_onnx_latency_and_drift.png)

---

## 6. Empirical Regimes & Honest Limitations

1. **Nagpur Multi-Station Paradox ($\rho_{\text{Spearman}} = +0.1499$):** Unlike Delhi-NCR (`-0.2651`) and Chennai (`-0.1100`), pooling raw Nagpur `2019–2025` hours yields a *positive* wind correlation because Nagpur expanded from `1` calm background station (`2019–2022`, mean `WS 0.45–0.58 m/s`, `PM2.5 ~34–46`) to `4` urban stations (`2023–2025`, mean `WS ~1.04 m/s`, `PM2.5 ~45–48`) — a textbook Simpson's-paradox regime shift.
2. **Chennai Coastal Variance (`R² = 0.0975` in 2025 audit):** Chennai (`91.29%` missing ambient temperature `AT`) is dominated by sea-breeze recirculation and low mean concentrations (`30.88 µg/m³`), leaving modest linear signal for meteorological predictors alone, yet low MAE (`15.64 µg/m³`).
3. **GRAP-IV Tail Recall & 0-D Box Limits:** Huber loss (`delta = 25.0`) protects training from `1000 µg/m³` sensor spikes but limits extreme `>250 µg/m³` recall (`0.305` vs `HistGBR` `0.495`), and a 0-D box model omits upwind advection (agricultural burning plumes) and reanalysis PBLH.
