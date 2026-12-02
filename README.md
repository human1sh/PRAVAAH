# PRAVAAH *(Physics-Regularized Atmospheric & Aerosol Hybrid)*

**Physics-Constrained Urban Air Quality & NCAP Health-Risk Modeling — India 2024 (CPCB CAAQM)**

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-ee4c2c.svg)](https://pytorch.org/)
[![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-FP32%20%2F%20INT8-005CED.svg)](https://onnxruntime.ai/)

`PRAVAAH` (*Physics-Regularized Atmospheric & Aerosol Hybrid*, codebase `VAYU-PINN`) is a Scientific Machine Learning (SciML) project that applies explicit algebraic physical priors (inspired by astrophysical SED inverse fitting from my research at **IIT Indore**) to regularize noisy multi-channel observations on real **2019–2024 Indian CPCB CAAQM** ground-station air quality data across **Delhi-NCR, Nagpur, and Pune**.

Instead of claiming a black-box accuracy breakthrough, this project asks a focused question: **Can an algebraic atmospheric dispersion backbone plus an autograd wind-dilution constraint suppress unphysical predictions on real, noisy Indian sensor data while staying competitive with standard ML baselines?**

---

## Key Results (Real 2019–2024 CPCB Data, 5-Seed Benchmark)

- **Dataset**: **3.35M hourly IST records** across **73 CPCB stations** (54 modeling-eligible stations; **2.25M** valid `PM2.5 + wind speed` hours), ingested directly from `Vonter/india-cpcb-aqi` GitHub Releases via Parquet row-group pushdown (737 MB downloaded vs. 2.98 GB full archives).
- **Temporal OOD Split (`train <= 2022`, `val = 2023`, `test = 2024`, 416k test hours)**:
  - `HistGBR` achieves `R² = 0.511` (`MAE = 38.4 µg/m³`), but violates physical wind dilution (`dPM2.5/dv_wind <= 0`) on **16.1%** of test points.
  - Adding the autograd monotonicity penalty to `VayuPINN` reduces violations **11×** — from **19.1%** (`lam_mono = 0`) down to **1.69%** (`lam_mono = 5.0`) — with **0.00%** negative predictions and virtually unchanged accuracy (`R² = 0.488`, `MAE = 37.4 µg/m³`).
- **Held-Out Station Spatial Split (471k test hours, zero station overlap)**:
  - `VayuPINN` cuts wind-dilution violations from **10.3%** (`lam_mono = 0`) to **1.09%** (`lam_mono = 5.0`), vs. **9.7%** for `HistGBR` and **5.3%** for an unconstrained MLP.
- **CPU Deployment (ONNX Runtime)**:
  - Exporting `VayuPINN` to ONNX FP32 achieves **3.45× lower p50 latency** than PyTorch (`0.153 ms` vs. `0.527 ms` per batch of 256; `35.6 KB` model). Dynamic INT8 (`23.6 KB`) passes the explicit accuracy-drift guardrail (`R²` drift `-0.0002`, `MAE` drift `+0.007 µg/m³`).
- **2024 Meteorology-Normalized NCAP Audit**:
  - **Delhi-NCR**: Observed `99.6 µg/m³` (2.49× NAAQS annual `40 µg/m³`); favorable 2024 ventilation contributed `-2.7 µg/m³`, leaving the underlying emission trend flat (`-0.01 µg/m³`).
  - **Pune**: Dropped below NAAQS (`37.6 µg/m³`), but `-2.3 µg/m³` came from stronger 2024 winds — meteorology-normalized PM2.5 sits at `39.9 µg/m³`.
  - **Nagpur**: Observed `47.8 µg/m³` (`49.1 µg/m³` meteorology-normalized), showing a `+6.9 µg/m³` upward shift vs. 2019–2023 (partly reflecting 2023–2024 station expansion).

---

## Architecture

$$\widehat{\text{PM}}_{2.5}(x) = \underbrace{\left[\frac{\text{softplus}(w^\top x_{\text{src}} + b) + 1}{v_{\text{wind}} + v_0}\right] \cdot \left[1 + \alpha_{\text{RH}} \max\!\left(0, \tfrac{\text{RH}}{100} - 0.5\right)^2\right]}_{\text{Algebraic Box-Model Backbone } (\text{strictly } >0,\; \partial/\partial v_{\text{wind}} < 0)} \cdot \exp\!\left(1.2 \cdot \tanh(\text{MLP}_{\text{res}}(x))\right)$$

Trained with Huber loss plus an autograd physics penalty $\lambda_{\text{mono}} \cdot \mathbb{E}\!\left[\text{ReLU}\!\left(\partial \widehat{\text{PM}}_{2.5} / \partial v_{\text{wind}}\right)^2\right]$.

---

## Repository Layout

```text
5_VAYU-PINN/
├── configs/default.yaml          # All paths, QA/QC bounds, splits, training & ONNX settings
├── main.py                       # Unified CLI entrypoint
├── src/
│   ├── config.py                 # YAML config loader
│   ├── data/                     # ingest.py, audit.py, features.py, splits.py
│   ├── models/                   # physics_box.py, pinn.py, baselines.py
│   ├── eval/                     # metrics.py, benchmark.py, ncap_audit.py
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
python3 main.py ingest       # Fetch 2019–2024 CPCB Parquet slices (HTTP Range pushdown)
python3 main.py audit        # QA/QC missingness, station inventory, empirical wind check
python3 main.py benchmark    # 5-seed Temporal OOD + Spatial Held-Out benchmark
python3 main.py export       # ONNX FP32/INT8 export + CPU latency & drift guardrail
python3 main.py ncap-audit   # 2024 meteorology-normalized NCAP & GRAP-IV audit
python3 main.py figures      # Generate outputs/figures/01–05_*.png
```

## Reports

- **Policy / Municipal Summary**: [REPORT_SIMPLE.md](REPORT_SIMPLE.md)
- **Technical SciML Note**: [REPORT_TECHNICAL.md](REPORT_TECHNICAL.md)
