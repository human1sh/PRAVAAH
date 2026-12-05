# PRAVAAH *(Physics-Regularized Atmospheric & Aerosol Hybrid)*

**Physics-Constrained Urban Air Quality & NCAP Health-Risk Modeling — India 2019–2025 (CPCB CAAQM)**

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-ee4c2c.svg)](https://pytorch.org/)
[![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-FP32%20%2F%20INT8-005CED.svg)](https://onnxruntime.ai/)

`PRAVAAH` (*Physics-Regularized Atmospheric & Aerosol Hybrid*, codebase `PRAVAAH`) is a Scientific Machine Learning (SciML) project that applies explicit algebraic physical priors (inspired by astrophysical SED inverse fitting from my research at **IIT Indore**) to regularize noisy multi-channel observations on real **2019–2025 Indian CPCB CAAQM** ground-station air quality data spanning three distinct geographic and policy regimes: **Chennai** (South · Coastal · Successful), **Nagpur** (Central · Plateau · Transitional), and **Delhi-NCR** (North · Indo-Gangetic Plain · Needs Structural Improvement).

Instead of claiming a black-box accuracy breakthrough, this project asks a focused question: **Can an algebraic atmospheric dispersion backbone plus an autograd wind-dilution constraint suppress unphysical predictions across coastal, plateau, and landlocked Indian airsheds while staying competitive with standard ML baselines?**

---

## Research Summary

| | |
|---|---|
| **Question** | Can an algebraic ventilation-dilution backbone plus an autograd wind-monotonicity constraint suppress unphysical predictions on Indian CPCB data while staying competitive with standard ML, and does wind normalisation change NCAP conclusions? |
| **Approach** | Box-model backbone (strictly positive, decreasing in wind speed) × bounded residual MLP, trained with a penalty on max(0, ∂PM2.5/∂v_wind)². |
| **Baselines & validation** | HistGBR and an unconstrained MLP; temporal OOD split (train ≤ 2023, val 2024, test 2025) and a held-out-station split; 5 seeds. |
| **Headline result** | R² 0.611 ± 0.004 vs 0.594 (HistGBR); wind-dilution violations cut 6.3× vs the unconstrained MLP and 4.7× on held-out stations (vs λ=0). Delhi-NCR: ~78% of the apparent 2025 PM2.5 dip is favourable wind. |
| **Limitations** | The accuracy gain over HistGBR is small (+0.017 R²); the main contribution is physical consistency, not raw accuracy. NCAP-normalised city values are model-based counterfactual point estimates, so differences of a few µg/m³ should be read with caution. Nagpur's 1→4 station expansion confounds its trend. |
| **Open questions** | Uncertainty intervals on the normalised city values; comparison against established weather-normalisation methods; extension to PM10 and more cities. |
| **Reproduce** | `pip install -r requirements.txt && pytest -v && python3 main.py all` |

---

## Key Results (Real 2019–2025 CPCB Data, 5-Seed Benchmark)

- **Dataset**: **4.18M hourly IST records** (`4,175,792` rows) across **71 CPCB stations** (59 modeling-eligible stations; **2.92M** valid `PM2.5 + wind speed` hours), ingested directly from `Vonter/india-cpcb-aqi` GitHub Releases via Parquet row-group pushdown (`926.1 MB` downloaded vs. `3.74 GB` full archives).
- **Temporal OOD Split (`train <= 2023`, `val = 2024`, `test = 2025`, 430k test hours)**:
  - `HistGBR` achieves `R² = 0.594` (`MAE = 34.71 µg/m³`), but violates physical wind dilution (`dPM2.5/dv_wind <= 0`) on **11.80%** of test points (and an unconstrained MLP violates **15.66%**).
  - Adding the autograd monotonicity penalty to `PravaahPINN` cuts violations **6.3×** vs. unconstrained MLP (and **5.2×** vs. `lam_mono = 0`: **12.95% → 2.49%**) with **0.00%** negative predictions while **outperforming `HistGBR`** (`R² = 0.611 ± 0.004`, `MAE = 31.85 µg/m³`).
- **Held-Out Station Spatial Split (607k test hours, zero station overlap)**:
  - `PravaahPINN` cuts wind-dilution violations **4.7×** — from **13.72%** (`lam_mono = 0`) down to **2.94%** (`lam_mono = 5.0`), vs. **8.81%** for `HistGBR` and **13.29%** for an unconstrained MLP — while achieving the lowest spatial MAE (`34.33 µg/m³`, `R² = 0.587 ± 0.006`).
- **CPU Deployment (ONNX Runtime)**:
  - Exporting `PravaahPINN` to ONNX FP32 achieves **3.07× lower p50 latency** than PyTorch (`0.118 ms` vs. `0.363 ms` per batch of 256; `35.8 KB` model). Dynamic INT8 (`23.9 KB`, `2.01×` speedup) passes the explicit accuracy-drift guardrail (`R²` drift `-0.0002`, `MAE` drift `+0.007 µg/m³`).
- **2025 Meteorology-Normalized NCAP Audit (North × Central × South)**:
  - **Chennai (South · Coastal · Successful)**: Observed `30.88 µg/m³` (compliant vs. `40 µg/m³` NAAQS); 2025 meteorology actually worked *against* dispersion (`+2.44 µg/m³` weather effect), placing meteorology-normalized PM2.5 at **`28.45 µg/m³`** (`-1.78 µg/m³` genuine emission improvement; `87` GRAP-IV hours).
  - **Nagpur (Central · Plateau · Mid)**: Observed `45.38 µg/m³` (`46.83 µg/m³` meteorology-normalized after `-1.45 µg/m³` weather assist), sitting in the transitional mid-tier (`+2.44 µg/m³` vs. `2019–2024` baseline, partly reflecting `1 → 4` station expansion; `20` GRAP-IV hours).
  - **Delhi-NCR (North · IGP · Needs Improvement)**: Observed `96.47 µg/m³` (`2.41×` NAAQS); nearly **78%** of the apparent raw dip came from favorable 2025 wind dispersion (`-4.15 µg/m³`), leaving meteorology-normalized PM2.5 structurally stalled at **`100.62 µg/m³`** (`-1.18 µg/m³` emission shift, **`24,642`** GRAP-IV severe hours).

---

## Architecture

$$\widehat{\text{PM}}_{2.5}(x) = \underbrace{\left[\frac{\text{softplus}(w^\top x_{\text{src}} + b) + 1}{v_{\text{wind}} + v_0}\right] \cdot \left[1 + \alpha_{\text{RH}} \max\!\left(0, \tfrac{\text{RH}}{100} - 0.5\right)^2\right]}_{\text{Algebraic Box-Model Backbone } (\text{strictly } >0,\; \partial/\partial v_{\text{wind}} < 0)} \cdot \exp\!\left(1.2 \cdot \tanh(\text{MLP}_{\text{res}}(x))\right)$$

Trained with Huber loss plus an autograd physics penalty $\lambda_{\text{mono}} \cdot \mathbb{E}\!\left[\text{ReLU}\!\left(\partial \widehat{\text{PM}}_{2.5} / \partial v_{\text{wind}}\right)^2\right]$.

---

## Repository Layout

```text
9_PRAVAAH/
├── configs/default.yaml          # All paths, QA/QC bounds, splits, training & ONNX settings
├── docs/
│   ├── feynman_guide/            # Intuition-first study book (PRAVAAH_Feynman_Guide.pdf)
│   └── first_principles_guide/   # Formal derivations & proofs (PRAVAAH_First_Principles_Guide.pdf)
├── main.py                       # Unified CLI entrypoint
├── src/
│   ├── config.py                 # YAML config loader
│   ├── data/                     # ingest.py, audit.py, features.py, splits.py
│   ├── models/                   # physics_box.py, pinn.py, baselines.py
│   ├── eval/                     # metrics.py, benchmark.py, ncap_audit.py, wind_ood.py
│   ├── deploy/                   # onnx_bench.py (FP32/INT8 + drift guardrail)
│   └── viz/                      # diagnostics.py (7 numbered figures)
├── tests/                        # 9 automated unit tests (pytest)
├── outputs/
│   ├── figures/                  # 01_*.png through 07_*.png
│   ├── models/                   # Trained checkpoint + ONNX FP32/INT8
│   └── reports/                  # JSON manifests, audit, benchmark, NCAP summary
├── REPORT_SIMPLE.md              # Short policy / municipal brief
└── REPORT_TECHNICAL.md           # Concise SciML technical note
```

---

## Quickstart

```bash
pip install -r requirements.txt
pytest -v

# Run full reproducible pipeline end-to-end
python3 main.py all

# Or run individual stages
python3 main.py ingest       # Fetch 2019–2025 CPCB Parquet slices (HTTP Range pushdown)
python3 main.py audit        # QA/QC missingness, station inventory, empirical wind check
python3 main.py benchmark    # 5-seed Temporal OOD (2025) + Spatial Held-Out benchmark
python3 main.py export       # ONNX FP32/INT8 export + CPU latency & drift guardrail
python3 main.py ncap-audit   # 2025 meteorology-normalized NCAP & GRAP-IV audit
python3 main.py wind-ood     # High-wind OOD extrapolation (train <= 2.5 -> test > 3.0 m/s)
python3 main.py figures      # Generate outputs/figures/01–07_*.png
```

## Documentation & Study Guides

- **Policy / Municipal Summary**: [REPORT_SIMPLE.md](REPORT_SIMPLE.md)
- **Technical SciML Note**: [REPORT_TECHNICAL.md](REPORT_TECHNICAL.md)
- **Feynman Learning Guide**: [`docs/feynman_guide/PRAVAAH_Feynman_Guide.pdf`](docs/feynman_guide/PRAVAAH_Feynman_Guide.pdf)
- **First-Principles Monograph**: [`docs/first_principles_guide/PRAVAAH_First_Principles_Guide.pdf`](docs/first_principles_guide/PRAVAAH_First_Principles_Guide.pdf)
