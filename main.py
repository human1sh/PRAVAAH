"""VAYU-PINN CLI — Reproducible Physics-Constrained Urban Air Quality & NCAP Modeling Pipeline."""

from __future__ import annotations

import argparse
import json
from typing import Any

from src.config import load_config, resolve_path
from src.data.audit import run_dataset_audit
from src.data.ingest import ingest_all_years
from src.deploy.onnx_bench import export_and_benchmark_onnx
from src.eval.benchmark import run_full_benchmark
from src.eval.ncap_audit import run_ncap_2024_audit
from src.eval.wind_ood import run_wind_ood_extrapolation
from src.viz.diagnostics import generate_all_figures


def cmd_ingest(cfg: dict[str, Any], years: list[int] | None = None, force: bool = False) -> dict[str, Any]:
    manifest = ingest_all_years(cfg, years=years, force=force)
    print("\n=== Ingestion Summary ===")
    print(
        f"Total hourly rows: {manifest['total_hourly_rows']:,} | "
        f"Unique stations: {manifest['unique_stations']} | "
        f"Downloaded: {manifest['total_downloaded_mb']:.1f} MB "
        f"(vs {manifest['total_remote_mb']:.1f} MB full archives)"
    )
    return manifest


def cmd_audit(cfg: dict[str, Any]) -> dict[str, Any]:
    report = run_dataset_audit(cfg)
    print("\n=== VAYU-PINN Dataset Audit ===")
    print(json.dumps(report["dataset_overview"], indent=2))
    audit_path = resolve_path(cfg, cfg["paths"]["reports_dir"]) / "dataset_audit.json"
    print(f"Saved audit report to {audit_path}")
    return report


def cmd_benchmark(cfg: dict[str, Any]) -> dict[str, Any]:
    report = run_full_benchmark(cfg)
    print("\n=== 5-Seed Benchmark Summary (Temporal OOD — 2024 Test) ===")
    print(json.dumps(report["temporal_ood"]["summary_mean_std"], indent=2))
    print("\n=== 5-Seed Benchmark Summary (Spatial Held-Out Stations) ===")
    print(json.dumps(report["spatial_heldout"]["summary_mean_std"], indent=2))
    return report


def cmd_export(cfg: dict[str, Any]) -> dict[str, Any]:
    report = export_and_benchmark_onnx(cfg)
    print("\n=== ONNX Runtime CPU Benchmark & Drift Guardrail ===")
    print(json.dumps(report["latency_cpu"], indent=2))
    print(json.dumps(report["drift_guardrail"], indent=2))
    return report


def cmd_ncap_audit(cfg: dict[str, Any]) -> dict[str, Any]:
    report = run_ncap_2024_audit(cfg)
    print("\n=== 2024 Meteorology-Normalized NCAP & GRAP-IV Audit ===")
    for cl, info in report["clusters"].items():
        print(
            f"  {cl}: obs_2024={info['obs_2024_mean_pm25']} | "
            f"meteo_norm_2024={info['meteo_normalized_2024_pm25']} | "
            f"weather_effect={info['weather_stagnation_effect_ugm3']:+.2f} | "
            f"emission_trend={info['emission_trend_vs_baseline_ugm3']:+.2f} µg/m³"
        )
    return report


def cmd_wind_ood(cfg: dict[str, Any]) -> dict[str, Any]:
    report = run_wind_ood_extrapolation(cfg)
    print("\n=== High-Wind OOD Extrapolation (WS > 3.0 m/s, Delhi-NCR 2024) ===")
    print(json.dumps(report["ood_metrics_ws_gt_3"], indent=2))
    return report


def cmd_figures(cfg: dict[str, Any]) -> None:
    paths = generate_all_figures(cfg)
    print("\n=== Generated Diagnostic Figures ===")
    for p in paths:
        print(f"  - {p}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="vayu-pinn",
        description="VAYU-PINN: Physics-Constrained Urban Air Quality & NCAP Health-Risk Modeling (India 2024)",
    )
    parser.add_argument("--config", type=str, default=None, help="Path to YAML configuration file")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ingest = sub.add_parser("ingest", help="Fetch real 2019-2024 CPCB CAAQM data via Parquet pushdown")
    p_ingest.add_argument("--years", type=int, nargs="+", default=None)
    p_ingest.add_argument("--force", action="store_true")

    sub.add_parser("audit", help="Run QA/QC, missingness, wind-dilution, and NCAP/GRAP-IV data audit")
    sub.add_parser("benchmark", help="Run 5-seed Temporal OOD and Spatial Held-Out benchmark")
    sub.add_parser("export", help="Export VayuPINN to ONNX FP32/INT8 and run CPU latency & drift audit")
    sub.add_parser("ncap-audit", help="Run meteorology-normalized 2024 NCAP & GRAP-IV audit")
    sub.add_parser("wind-ood", help="Run High-Wind OOD Extrapolation experiment (WS <= 2.5 -> WS > 3.0 m/s)")
    sub.add_parser("figures", help="Generate numbered diagnostic figures in outputs/figures/")
    sub.add_parser("all", help="Run full end-to-end pipeline (ingest -> audit -> benchmark -> export -> ncap-audit -> wind-ood -> figures)")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    cfg = load_config(args.config)

    if args.command == "ingest":
        cmd_ingest(cfg, years=args.years, force=args.force)
    elif args.command == "audit":
        cmd_audit(cfg)
    elif args.command == "benchmark":
        cmd_benchmark(cfg)
    elif args.command == "export":
        cmd_export(cfg)
    elif args.command == "ncap-audit":
        cmd_ncap_audit(cfg)
    elif args.command == "wind-ood":
        cmd_wind_ood(cfg)
    elif args.command == "figures":
        cmd_figures(cfg)
    elif args.command == "all":
        cmd_ingest(cfg)
        cmd_audit(cfg)
        cmd_benchmark(cfg)
        cmd_export(cfg)
        cmd_ncap_audit(cfg)
        cmd_wind_ood(cfg)
        cmd_figures(cfg)
    else:
        raise ValueError(f"Unknown command: {args.command}")


if __name__ == "__main__":
    main()
