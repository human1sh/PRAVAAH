"""Real CPCB CAAQM 2019-2024 data ingestion via HTTP Range Parquet predicate pushdown.

Source: Vonter/india-cpcb-aqi GitHub Releases (official CPCB CAAQM 15-minute repository mirror).
Uses Parquet row-group min/max statistics on (State, City) plus column pruning to fetch only
Pune, Nagpur, and Delhi-NCR stations over HTTP Range requests, then aggregates to hourly IST
with physical plausibility QA/QC bounds.
"""

from __future__ import annotations

import io
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import requests

from src.config import resolve_path

RAW_TO_CANONICAL_COLUMNS: dict[str, str] = {
    "Station ID": "station_id",
    "State": "state",
    "City": "city",
    "Station Name": "station_name",
    "Timestamp": "timestamp_utc",
    "PM2.5 (µg/m³)": "pm25",
    "PM10 (µg/m³)": "pm10",
    "NO2 (µg/m³)": "no2",
    "SO2 (µg/m³)": "so2",
    "CO (mg/m³)": "co",
    "Ozone (µg/m³)": "ozone",
    "AT (°C)": "at",
    "RH (%)": "rh",
    "WS (m/s)": "ws",
    "WD (deg)": "wd",
    "SR (W/mt2)": "sr",
}

NUMERIC_COLS: list[str] = [
    "pm25",
    "pm10",
    "no2",
    "so2",
    "co",
    "ozone",
    "at",
    "rh",
    "ws",
    "wd",
    "sr",
]


class HTTPRangeFile(io.RawIOBase):
    """Seekable read-only file-like object backed by HTTP Range requests with retries."""

    def __init__(
        self,
        url: str,
        size: int,
        timeout: int = 45,
        max_retries: int = 4,
    ) -> None:
        self.url = url
        self.size = size
        self.pos = 0
        self.timeout = timeout
        self.max_retries = max_retries
        self.bytes_read = 0
        self.requests_count = 0
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": "VAYU-PINN/1.0"})

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        elif whence == io.SEEK_END:
            self.pos = self.size + offset
        else:
            raise ValueError(f"Unsupported whence: {whence}")
        self.pos = max(0, min(self.pos, self.size))
        return self.pos

    def read(self, n: int = -1) -> bytes:
        if self.pos >= self.size:
            return b""
        end = self.size - 1 if n < 0 else min(self.pos + n - 1, self.size - 1)
        if self.pos > end:
            return b""

        last_err: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                resp = self.session.get(
                    self.url,
                    headers={"Range": f"bytes={self.pos}-{end}"},
                    timeout=self.timeout,
                )
                if resp.status_code not in (200, 206):
                    raise RuntimeError(f"HTTP {resp.status_code} for range {self.pos}-{end}")
                data = resp.content
                self.pos += len(data)
                self.bytes_read += len(data)
                self.requests_count += 1
                return data
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                time.sleep(1.5 * (attempt + 1))
        raise RuntimeError(f"Failed HTTP range read after {self.max_retries} attempts: {last_err}") from last_err

    def close(self) -> None:
        self.session.close()
        super().close()


def parse_region_targets(cfg: dict[str, Any]) -> tuple[dict[str, set[str]], dict[str, str]]:
    """Parse region_clusters config into state->cities and city->cluster lookup maps."""
    state_to_cities: dict[str, set[str]] = {}
    city_to_cluster: dict[str, str] = {}

    for cluster_name, spec in cfg["data"]["region_clusters"].items():
        if "state" in spec and "cities" in spec:
            st = spec["state"].strip()
            state_to_cities.setdefault(st, set())
            for city in spec["cities"]:
                c = city.strip()
                state_to_cities[st].add(c)
                city_to_cluster[c] = cluster_name
        elif "state_cities" in spec:
            for st_raw, cities in spec["state_cities"].items():
                st = st_raw.strip()
                state_to_cities.setdefault(st, set())
                for city in cities:
                    c = city.strip()
                    state_to_cities[st].add(c)
                    city_to_cluster[c] = cluster_name
        else:
            raise ValueError(f"Invalid region_cluster specification for {cluster_name}: {spec}")

    return state_to_cities, city_to_cluster


def _in_range(val: str, min_val: Any, max_val: Any) -> bool:
    if min_val is None or max_val is None:
        return True
    smin = min_val.decode("utf-8") if isinstance(min_val, bytes) else str(min_val)
    smax = max_val.decode("utf-8") if isinstance(max_val, bytes) else str(max_val)
    return smin.strip() <= val <= smax.strip()


def select_matching_row_groups(
    pf: pq.ParquetFile,
    state_to_cities: dict[str, set[str]],
) -> list[int]:
    """Use Parquet row-group min/max statistics on State & City to prune irrelevant row groups."""
    meta = pf.metadata
    names = pf.schema_arrow.names
    if "State" not in names or "City" not in names:
        return list(range(meta.num_row_groups))

    state_idx = pf.schema_arrow.get_field_index("State")
    city_idx = pf.schema_arrow.get_field_index("City")

    matched: list[int] = []
    for i in range(meta.num_row_groups):
        rg = meta.row_group(i)
        s_stats = rg.column(state_idx).statistics
        c_stats = rg.column(city_idx).statistics

        s_min, s_max = (s_stats.min, s_stats.max) if (s_stats and s_stats.has_min_max) else (None, None)
        c_min, c_max = (c_stats.min, c_stats.max) if (c_stats and c_stats.has_min_max) else (None, None)

        keep = False
        for state, cities in state_to_cities.items():
            if not _in_range(state, s_min, s_max):
                continue
            if any(_in_range(city, c_min, c_max) for city in cities):
                keep = True
                break
        if keep:
            matched.append(i)
    return matched


def apply_physical_bounds(
    df: pd.DataFrame,
    bounds: dict[str, list[float]],
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Mask out-of-range CPCB sensor glitches to NaN and return per-column glitch counts."""
    out = df.copy()
    glitch_counts: dict[str, int] = {}
    for col, (lo, hi) in bounds.items():
        if col not in out.columns:
            continue
        vals = pd.to_numeric(out[col], errors="coerce")
        invalid = vals.notna() & ((vals < lo) | (vals > hi))
        glitch_counts[col] = int(invalid.sum())
        out[col] = vals.mask(invalid, np.nan)
    return out, glitch_counts


def aggregate_subhourly_to_hourly(
    df: pd.DataFrame,
    tz_name: str = "Asia/Kolkata",
    min_subhourly_obs: int = 1,
    bounds: dict[str, list[float]] | None = None,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Clean 15-minute CPCB records, convert UTC -> IST, and aggregate to hourly station averages."""
    if df.empty:
        return pd.DataFrame(), {}

    work = df.copy()
    glitch_counts: dict[str, int] = {}
    if bounds:
        work, glitch_counts = apply_physical_bounds(work, bounds)

    # Parse UTC timestamps and convert to naive local IST wall-clock
    ts_utc = pd.to_datetime(work["timestamp_utc"], utc=True, errors="coerce")
    work = work.loc[ts_utc.notna()].copy()
    ts_ist = ts_utc.loc[work.index].dt.tz_convert(tz_name).dt.tz_localize(None)
    work["timestamp_ist"] = ts_ist.dt.floor("h")

    # Circular mean components for wind direction (degrees)
    if "wd" in work.columns:
        wd_rad = np.deg2rad(pd.to_numeric(work["wd"], errors="coerce"))
        work["_wd_sin"] = np.sin(wd_rad)
        work["_wd_cos"] = np.cos(wd_rad)

    group_cols = ["station_id", "station_name", "city", "state", "cluster", "timestamp_ist"]
    agg_spec: dict[str, Any] = {"timestamp_utc": "count"}
    for col in NUMERIC_COLS:
        if col in work.columns and col != "wd":
            agg_spec[col] = "mean"
    if "_wd_sin" in work.columns:
        agg_spec["_wd_sin"] = "mean"
        agg_spec["_wd_cos"] = "mean"

    hourly = work.groupby(group_cols, observed=True, as_index=False).agg(agg_spec)
    hourly = hourly.rename(columns={"timestamp_utc": "n_subhourly_obs"})

    if "_wd_sin" in hourly.columns:
        angle = np.rad2deg(np.arctan2(hourly["_wd_sin"], hourly["_wd_cos"])) % 360.0
        hourly["wd"] = angle.where(hourly["_wd_sin"].notna() & hourly["_wd_cos"].notna(), np.nan)
        hourly = hourly.drop(columns=["_wd_sin", "_wd_cos"])

    if min_subhourly_obs > 1:
        hourly = hourly.loc[hourly["n_subhourly_obs"] >= min_subhourly_obs].copy()

    # Add calendar decomposition columns in IST
    dt = hourly["timestamp_ist"].dt
    hourly["year"] = dt.year.astype(np.int16)
    hourly["month"] = dt.month.astype(np.int8)
    hourly["day"] = dt.day.astype(np.int8)
    hourly["hour"] = dt.hour.astype(np.int8)
    hourly["dayofweek"] = dt.dayofweek.astype(np.int8)
    hourly["dayofyear"] = dt.dayofyear.astype(np.int16)

    # Compact float32 storage for continuous measurements
    for col in NUMERIC_COLS:
        if col in hourly.columns:
            hourly[col] = hourly[col].astype(np.float32)

    hourly = hourly.sort_values(["cluster", "station_id", "timestamp_ist"]).reset_index(drop=True)
    return hourly, glitch_counts


def ingest_year(
    cfg: dict[str, Any],
    year: int,
    force: bool = False,
) -> tuple[Path, dict[str, Any]]:
    """Fetch and aggregate one year of real CPCB data for target urban clusters."""
    raw_dir = resolve_path(cfg, cfg["paths"]["raw_dir"])
    raw_dir.mkdir(parents=True, exist_ok=True)
    out_path = raw_dir / f"cpcb_hourly_{year}.parquet"
    meta_path = raw_dir / f"cpcb_hourly_{year}.meta.json"

    if out_path.exists() and meta_path.exists() and not force:
        with open(meta_path, "r", encoding="utf-8") as f:
            cached_meta = json.load(f)
        cached_meta["from_cache"] = True
        return out_path, cached_meta

    url = cfg["data"]["base_url"].format(year=year)
    state_to_cities, city_to_cluster = parse_region_targets(cfg)
    target_pairs = {(st, c) for st, cities in state_to_cities.items() for c in cities}

    t0 = time.perf_counter()
    head = requests.head(url, allow_redirects=True, timeout=30)
    head.raise_for_status()
    final_url = head.url
    remote_size = int(head.headers["Content-Length"])

    http_file = HTTPRangeFile(final_url, remote_size)
    try:
        pf = pq.ParquetFile(http_file)
        available_cols = [c for c in RAW_TO_CANONICAL_COLUMNS if c in pf.schema_arrow.names]
        matched_rgs = select_matching_row_groups(pf, state_to_cities)

        frames: list[pd.DataFrame] = []
        raw_rows_scanned = 0
        raw_rows_matched = 0

        for rg_idx in matched_rgs:
            table = pf.read_row_group(rg_idx, columns=available_cols)
            df_rg = table.to_pandas()
            raw_rows_scanned += len(df_rg)

            df_rg["State"] = df_rg["State"].astype(str).str.strip()
            df_rg["City"] = df_rg["City"].astype(str).str.strip()
            pair_series = list(zip(df_rg["State"], df_rg["City"]))
            mask = [p in target_pairs for p in pair_series]
            sub = df_rg.loc[mask].copy()
            if sub.empty:
                continue
            raw_rows_matched += len(sub)
            sub = sub.rename(columns={k: v for k, v in RAW_TO_CANONICAL_COLUMNS.items() if k in sub.columns})
            sub["cluster"] = sub["city"].map(city_to_cluster)
            frames.append(sub)

        bytes_downloaded = http_file.bytes_read
        http_requests = http_file.requests_count
        total_rgs = pf.metadata.num_row_groups
    finally:
        http_file.close()

    if frames:
        raw_df = pd.concat(frames, ignore_index=True)
        hourly_df, glitch_counts = aggregate_subhourly_to_hourly(
            raw_df,
            tz_name=cfg["data"]["timezone"],
            min_subhourly_obs=int(cfg["data"]["min_subhourly_obs"]),
            bounds=cfg["data"]["bounds"],
        )
        # Keep only rows belonging to the requested IST calendar year (avoid UTC->IST boundary spillover)
        hourly_df = hourly_df.loc[hourly_df["year"] == year].reset_index(drop=True)
    else:
        hourly_df = pd.DataFrame()
        glitch_counts = {}

    hourly_df.to_parquet(out_path, index=False, compression="snappy")
    elapsed_sec = round(time.perf_counter() - t0, 2)

    year_meta = {
        "year": year,
        "source_url": url,
        "remote_file_mb": round(remote_size / 1e6, 2),
        "downloaded_mb": round(bytes_downloaded / 1e6, 2),
        "savings_pct": round(100.0 * (1.0 - bytes_downloaded / max(remote_size, 1)), 2),
        "http_requests": http_requests,
        "row_groups_matched": len(matched_rgs),
        "row_groups_total": total_rgs,
        "raw_rows_scanned": raw_rows_scanned,
        "raw_rows_matched": raw_rows_matched,
        "hourly_rows": int(len(hourly_df)),
        "unique_stations": int(hourly_df["station_id"].nunique()) if not hourly_df.empty else 0,
        "glitch_counts_masked": glitch_counts,
        "elapsed_sec": elapsed_sec,
        "from_cache": False,
        "ingested_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(year_meta, f, indent=2)

    return out_path, year_meta


def ingest_all_years(
    cfg: dict[str, Any],
    years: list[int] | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Ingest all configured years (2019-2024) and write the unified processed hourly dataset."""
    target_years = years if years is not None else [int(y) for y in cfg["data"]["years"]]
    processed_dir = resolve_path(cfg, cfg["paths"]["processed_dir"])
    reports_dir = resolve_path(cfg, cfg["paths"]["reports_dir"])
    processed_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    yearly_frames: list[pd.DataFrame] = []
    yearly_summaries: list[dict[str, Any]] = []

    for yr in target_years:
        print(f"[ingest] Processing CPCB CAAQM {yr} ...")
        path, meta = ingest_year(cfg, yr, force=force)
        yearly_summaries.append(meta)
        df_y = pd.read_parquet(path)
        yearly_frames.append(df_y)
        status = "cached" if meta["from_cache"] else f"downloaded {meta['downloaded_mb']} MB / {meta['remote_file_mb']} MB"
        print(
            f"  -> {yr}: {meta['hourly_rows']:,} hourly rows, "
            f"{meta['unique_stations']} stations ({status}, {meta['elapsed_sec']}s)"
        )

    unified = pd.concat(yearly_frames, ignore_index=True)
    unified = unified.drop_duplicates(subset=["station_id", "timestamp_ist"]).sort_values(
        ["cluster", "station_id", "timestamp_ist"]
    ).reset_index(drop=True)

    unified_path = processed_dir / "vayu_hourly_2019_2025.parquet"
    unified.to_parquet(unified_path, index=False, compression="snappy")

    manifest = {
        "source_name": cfg["data"]["source_name"],
        "years": target_years,
        "unified_parquet": str(unified_path),
        "total_hourly_rows": int(len(unified)),
        "unique_stations": int(unified["station_id"].nunique()),
        "rows_by_cluster": {str(k): int(v) for k, v in unified["cluster"].value_counts().items()},
        "total_remote_mb": round(sum(m["remote_file_mb"] for m in yearly_summaries), 2),
        "total_downloaded_mb": round(sum(m["downloaded_mb"] for m in yearly_summaries), 2),
        "yearly_summaries": yearly_summaries,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    manifest_path = reports_dir / "ingestion_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    return manifest
