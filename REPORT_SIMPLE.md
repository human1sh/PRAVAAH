# VAYU-PINN — 2024 Urban Air Quality & NCAP Compliance Brief

**Audience:** Municipal air-quality planners, NCAP/SPCB analysts, and general readers  
**Data:** Official CPCB CAAQM ground-station measurements (2019–2024, 3.35M hourly records across 73 stations in Delhi-NCR, Nagpur, and Pune)

---

## 1. Why Weather Normalization Matters for NCAP

A city's annual average PM2.5 can drop in a given year either because **local emissions actually fell** or simply because **winds were stronger and dispersed pollution faster**. Standard averages mix both effects together.

`VAYU-PINN` combines a simple atmospheric dispersion equation (higher wind speed dilutes surface pollution) with a neural network trained on 2019–2023 CPCB data. By asking the model *"what would 2024 PM2.5 have been under typical 2019–2023 weather?"*, we separate **weather luck** from **underlying emission trends**.

![2024 NCAP Compliance and Weather vs Emissions](outputs/figures/04_ncap_2024_meteo_normalized_audit.png)

---

## 2. 2024 City-by-City Audit (vs. CPCB NAAQS Annual Limit: 40 µg/m³)

| Urban Cluster | 2019–2023 Mean (µg/m³) | 2024 Observed (µg/m³) | 2024 Weather Effect (µg/m³) | 2024 Meteo-Normalized (µg/m³) | Underlying Emission Trend | 2024 GRAP-IV Hours (>250 µg/m³) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Delhi-NCR** | 102.26 | **99.56** (Non-compliant) | −2.70 (favorable) | **102.25** | −0.01 (flat) | 24,915 (6.9% of hours) |
| **Nagpur** | 42.21 | **47.83** (Non-compliant) | −1.24 (favorable) | **49.06** | +6.85 (rising*) | 36 (0.11%) |
| **Pune** | 41.55 | **37.56** (Compliant) | −2.32 (favorable) | **39.88** | −1.67 (slight drop) | 96 (0.39%) |

*\*Note: Nagpur expanded from 1 CPCB station (2019–2022) to 4 stations (2023–2024), so part of its apparent rise reflects broader urban coverage rather than pure emission growth.*

### Key Takeaways for Municipal Planners
1. **Delhi-NCR remains structurally stalled:** Raw 2024 PM2.5 dipped by `2.7 µg/m³` compared to 2019–2023, but essentially **100% of that dip was favorable meteorology** (`-2.70 µg/m³`). Underlying emissions stayed flat at `~2.5×` the national annual limit, with **24,915 station-hours** breaching the GRAP-IV severe threshold (`>250 µg/m³`).
2. **Pune's 2024 compliance is fragile:** Pune fell below the `40 µg/m³` NAAQS annual target (`37.56 µg/m³`), but **more than half** of the `−3.99 µg/m³` improvement came from stronger 2024 winds (`−2.32 µg/m³`). Under normal weather, Pune sits right on the threshold (`39.88 µg/m³`), meaning a calmer winter could push it back into non-compliance.
3. **Nagpur needs sustained monitoring & source control:** Even with slightly better 2024 ventilation (`−1.24 µg/m³`), Nagpur averaged `47.83 µg/m³` (`30.5%` of hours above the 24-hour `60 µg/m³` standard).
4. **Sensor gaps remain a blind spot:** In Pune, `73.9%` of raw hourly records lack wind-speed sensors (IITM stations omit anemometers), and IMD stations in Delhi similarly lack co-located wind channels. Co-locating basic meteorological sensors at all CAAQM sites would make NCAP attribution much sharper.

---

## 3. Historical Context (2019–2024)

![Historical PM2.5 Trends and Wind Dilution](outputs/figures/01_data_audit_and_wind_dilution.png)
