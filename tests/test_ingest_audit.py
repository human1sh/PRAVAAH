"""Unit tests for VAYU-PINN data ingestion, QA/QC bounds, hourly aggregation, and audit."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import load_config
from src.data.audit import audit_dataframe
from src.data.ingest import (
    aggregate_subhourly_to_hourly,
    apply_physical_bounds,
    parse_region_targets,
)


def test_parse_region_targets_covers_all_three_clusters() -> None:
    cfg = load_config()
    state_to_cities, city_to_cluster = parse_region_targets(cfg)

    assert "Tamil Nadu" in state_to_cities
    assert "Chennai" in state_to_cities["Tamil Nadu"]
    assert "Maharashtra" in state_to_cities
    assert "Nagpur" in state_to_cities["Maharashtra"]
    assert "Delhi" in state_to_cities["Delhi"]
    assert "Gurugram" in state_to_cities["Haryana"]
    assert "Noida" in state_to_cities["Uttar Pradesh"]

    assert city_to_cluster["Chennai"] == "Chennai"
    assert city_to_cluster["Nagpur"] == "Nagpur"
    assert city_to_cluster["Delhi"] == "Delhi-NCR"
    assert city_to_cluster["Noida"] == "Delhi-NCR"


def test_apply_physical_bounds_masks_sensor_glitches() -> None:
    df = pd.DataFrame(
        {
            "pm25": [-5.0, 42.0, 2500.0, np.nan],
            "ws": [-0.5, 2.5, 99.0, 1.0],
            "rh": [0.0, 65.0, 150.0, 50.0],
        }
    )
    bounds = {"pm25": [0.5, 1200.0], "ws": [0.0, 35.0], "rh": [1.0, 100.0]}
    cleaned, glitches = apply_physical_bounds(df, bounds)

    assert glitches == {"pm25": 2, "ws": 2, "rh": 2}
    assert cleaned["pm25"].isna().tolist() == [True, False, True, True]
    assert cleaned["ws"].isna().tolist() == [True, False, True, False]
    assert cleaned["rh"].isna().tolist() == [True, False, True, False]


def test_aggregate_subhourly_to_hourly_ist_and_circular_wind() -> None:
    # 2024-01-01 00:00 UTC and 00:15 UTC -> 05:30 IST and 05:45 IST -> both floor to 05:00 IST
    df = pd.DataFrame(
        {
            "station_id": ["site_1", "site_1"],
            "station_name": ["Station A", "Station A"],
            "city": ["Pune", "Pune"],
            "state": ["Maharashtra", "Maharashtra"],
            "cluster": ["Pune", "Pune"],
            "timestamp_utc": ["2024-01-01 00:00:00+00:00", "2024-01-01 00:15:00+00:00"],
            "pm25": [60.0, 80.0],
            "pm10": [100.0, 120.0],
            "ws": [1.0, 3.0],
            "wd": [350.0, 10.0],  # circular mean should be 0.0 deg, not 180.0
            "rh": [50.0, 70.0],
            "at": [20.0, 22.0],
            "sr": [0.0, 10.0],
            "no2": [30.0, 50.0],
            "so2": [10.0, 12.0],
            "co": [0.8, 1.2],
            "ozone": [20.0, 24.0],
        }
    )
    hourly, _ = aggregate_subhourly_to_hourly(df, tz_name="Asia/Kolkata", min_subhourly_obs=1)
    assert len(hourly) == 1
    row = hourly.iloc[0]
    assert row["hour"] == 5
    assert row["n_subhourly_obs"] == 2
    assert np.isclose(row["pm25"], 70.0)
    assert np.isclose(row["ws"], 2.0)
    # Circular average of 350 and 10 deg is 0 deg (or 360)
    assert min(row["wd"], 360.0 - row["wd"]) < 1e-3


def test_audit_dataframe_computes_wind_dilution_and_exceedances() -> None:
    cfg = load_config()
    rng = np.random.default_rng(42)
    n = 120
    ws = rng.uniform(0.2, 5.0, size=n)
    pm25 = 220.0 / (ws + 0.5) + rng.normal(0.0, 5.0, size=n)
    df = pd.DataFrame(
        {
            "station_id": ["site_101"] * n,
            "station_name": ["Test Delhi Station"] * n,
            "city": ["Delhi"] * n,
            "state": ["Delhi"] * n,
            "cluster": ["Delhi-NCR"] * n,
            "timestamp_ist": pd.date_range("2024-11-01", periods=n, freq="h"),
            "year": [2024] * n,
            "pm25": pm25,
            "pm10": pm25 * 1.6,
            "ws": ws,
            "rh": rng.uniform(30, 85, size=n),
            "at": rng.uniform(15, 30, size=n),
            "sr": rng.uniform(0, 600, size=n),
            "no2": rng.uniform(20, 100, size=n),
            "so2": rng.uniform(5, 30, size=n),
            "co": rng.uniform(0.5, 3.0, size=n),
            "ozone": rng.uniform(10, 80, size=n),
        }
    )
    report, station_df = audit_dataframe(df, cfg)
    assert report["dataset_overview"]["total_hourly_rows"] == n
    assert report["wind_dilution_empirical_check"]["Delhi-NCR"]["spearman_rho"] < -0.7
    assert len(station_df) == 1
    assert station_df.iloc[0]["grap_iv_hours"] > 0
