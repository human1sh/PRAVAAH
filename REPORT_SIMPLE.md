# PRAVAAH (PRAVAAH) — Urban Air Quality & NCAP Compliance Brief (2019–2025)

**Audience:** Municipal air-quality planners, NCAP/SPCB analysts, and general readers  
**Data:** Official CPCB CAAQM ground-station measurements (2019–2025, `4,175,792` hourly records across `71` stations in **Chennai**, **Nagpur**, and **Delhi-NCR**)

---

## 1. Why Weather Normalization Matters for NCAP

A city's annual average $\text{PM}_{2.5}$ can drop in a given year either because **local emissions actually fell** or simply because **winds and ventilation were more favorable** than average. Standard annual averages mix both effects together.

`PRAVAAH` (`PRAVAAH`) combines an explicit atmospheric box-dispersion equation (higher wind speed dilutes surface pollution) with a bounded neural network trained on `2019–2023` CPCB data and validated against unseen `2025` hours. By asking the physics-constrained model *"what would 2025 $\text{PM}_{2.5}$ have been under typical 2019–2024 regional weather?"*, we cleanly separate **weather luck** from **underlying emission trends**.

![2025 NCAP Compliance and Weather vs Emissions](outputs/figures/04_ncap_2024_meteo_normalized_audit.png)

---

## 2. 2025 City-by-City Audit (vs. CPCB NAAQS Annual Limit: `40 µg/m³`)

| Urban Cluster | `2019–2024` Baseline (`µg/m³`) | `2025` Observed (`µg/m³`) | `2025` Weather Effect (`µg/m³`) | `2025` Meteo-Normalized (`µg/m³`) | Underlying Emission Trend | `2025` GRAP-IV Hours (`>250 µg/m³`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Delhi-NCR** | `101.80` | **`96.47`** (Non-compliant) | `-4.15` (favorable) | **`100.62`** | `-1.18` (largely stalled) | `24,642` (`52.69%` >24h limit) |
| **Nagpur** | `44.39` | **`45.38`** (Non-compliant) | `-1.45` (favorable) | **`46.83`** | `+2.44` (`1 → 4` station expansion*) | `20` (`25.99%` >24h limit) |
| **Chennai** | `30.22` | **`30.88`** (Compliant) | `+2.44` (unfavorable) | **`28.45`** | **`-1.78`** (genuine drop) | `87` (`10.30%` >24h limit) |

*\*Note: Nagpur expanded from 1 CPCB station (2019–2022) to 4 stations (2023–2025), so part of its apparent multi-year rise reflects broader urban coverage rather than pure source growth.*

### Key Takeaways for Municipal Planners
1. **Delhi-NCR's `2025` dip was mostly weather luck:** Observed $\text{PM}_{2.5}$ fell by `5.33 µg/m³` relative to `2019–2024` (`101.80 → 96.47 µg/m³`), but **`4.15 µg/m³` (~78%) of that reduction came from favorable 2025 ventilation**, leaving weather-normalized concentrations structurally high at **`100.62 µg/m³`** (`2.52×` NAAQS) with **24,642 station-hours** breaching the `250 µg/m³` GRAP-IV threshold.
2. **Chennai outperformed its raw numbers:** Although Chennai's raw 2025 mean ticked slightly up (`30.22 → 30.88 µg/m³`), unfavorable meteorology added `+2.44 µg/m³` of pressure; stripping weather out reveals a genuine **`-1.78 µg/m³` emission improvement** (`28.45 µg/m³`, cleanly compliant under `40 µg/m³`).
3. **Nagpur sits near the compliance cliff:** At **`45.38 µg/m³` observed** (`46.83 µg/m³` weather-normalized), Nagpur misses the `40 µg/m³` national annual limit and experiences `26%` of hours above the `60 µg/m³` 24-hour benchmark despite only `20` extreme GRAP-IV hours.
