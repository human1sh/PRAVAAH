"""Publication-grade numbered diagnostic figures for PRAVAAH."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.config import resolve_path

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 8.5,
        "figure.dpi": 150,
        "axes.grid": True,
        "grid.alpha": 0.28,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)

CLUSTER_COLORS = {
    "Delhi-NCR": "#c0392b",
    "Nagpur": "#e67e22",
    "Chennai": "#2980b9",
}

MODEL_LABELS = {
    "PhysicsBox": "Physics Box",
    "HistGBR": "HistGBR",
    "UnconstrainedMLP": "MLP (Unconst.)",
    "PravaahPINN_lam0": "Hybrid (lam=0)",
    "PravaahPINN_mono": "PRAVAAH",
}

MODEL_COLORS = {
    "PhysicsBox": "#7f8c8d",
    "HistGBR": "#2c3e50",
    "UnconstrainedMLP": "#e74c3c",
    "PravaahPINN_lam0": "#f39c12",
    "PravaahPINN_mono": "#16a085",
}


def _load_json(path: Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def plot_01_data_audit(reports_dir: Path, figures_dir: Path) -> Path:
    audit = _load_json(reports_dir / "dataset_audit.json")
    yc = audit["yearly_cluster_summary"]
    years = [2019, 2020, 2021, 2022, 2023, 2024, 2025]

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))

    # Left: Annual mean PM2.5 (2019-2025)
    ax = axes[0]
    for cl in ["Delhi-NCR", "Nagpur", "Chennai"]:
        vals = [yc.get(f"{cl}_{y}", {}).get("pm25_mean", np.nan) for y in years]
        ax.plot(years, vals, marker="o", linewidth=2.2, label=cl, color=CLUSTER_COLORS[cl])
    ax.axhline(40.0, color="#27ae60", linestyle="--", linewidth=1.3, label="NAAQS Annual (40 µg/m³)")
    ax.set_title("Annual Mean PM2.5: North, Central & South India (2019–2025)")
    ax.set_xlabel("Year")
    ax.set_ylabel("Mean PM2.5 (µg/m³)")
    ax.set_xticks(years)
    ax.legend(frameon=False)

    # Right: Calm (<1 m/s) vs Breezy (>3 m/s) Median PM2.5
    ax = axes[1]
    wd = audit["wind_dilution_empirical_check"]
    clusters = ["Delhi-NCR", "Nagpur", "Chennai"]
    x = np.arange(len(clusters))
    width = 0.34
    calm = [wd[c]["calm_ws_lt1_median_pm25"] for c in clusters]
    breezy = [wd[c]["breezy_ws_gt3_median_pm25"] for c in clusters]
    ax.bar(x - width / 2, calm, width, label="Calm (WS < 1 m/s)", color="#34495e")
    ax.bar(x + width / 2, breezy, width, label="Breezy (WS > 3 m/s)", color="#5dade2")
    for i, c in enumerate(clusters):
        rho = wd[c]["spearman_rho"]
        ax.text(
            x[i],
            max(calm[i], breezy[i]) + 3.0,
            f"ρ = {rho:+.2f}",
            ha="center",
            fontsize=8.5,
            fontweight="bold",
        )
    ax.set_title("Unconditional Wind vs. PM2.5 (Confounding Audit)")
    ax.set_xticks(x)
    ax.set_xticklabels(clusters)
    ax.set_ylabel("Median PM2.5 (µg/m³)")
    ax.set_ylim(0, max(calm + breezy) * 1.2)
    ax.legend(frameon=False)

    fig.tight_layout()
    out = figures_dir / "01_data_audit_and_wind_dilution.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_02_benchmark(reports_dir: Path, figures_dir: Path) -> Path:
    bench = _load_json(reports_dir / "benchmark_results.json")
    models = ["PhysicsBox", "HistGBR", "UnconstrainedMLP", "PravaahPINN_lam0", "PravaahPINN_mono"]
    labels = [MODEL_LABELS[m] for m in models]
    colors = [MODEL_COLORS[m] for m in models]

    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.2))
    splits = [
        ("temporal_ood", "Temporal OOD (Test: 2025)"),
        ("spatial_heldout", "Spatial Held-Out Stations"),
    ]
    metrics = [
        ("r2", "R² (higher is better)"),
        ("mae", "MAE (µg/m³, lower is better)"),
        ("mono_violation_pct", "Wind Monotonicity Violation (%)"),
    ]

    for row_idx, (s_key, s_title) in enumerate(splits):
        summ = bench[s_key]["summary_mean_std"]
        for col_idx, (m_key, m_title) in enumerate(metrics):
            ax = axes[row_idx, col_idx]
            means = [summ[m][m_key]["mean"] for m in models]
            stds = [summ[m][m_key]["std"] for m in models]
            x = np.arange(len(models))
            bars = ax.bar(x, means, yerr=stds, capsize=3, color=colors, alpha=0.92)
            for b, mu in zip(bars, means):
                ax.text(
                    b.get_x() + b.get_width() / 2.0,
                    b.get_height() + max(means) * 0.03 + 0.005,
                    f"{mu:.2f}" if m_key != "mae" else f"{mu:.1f}",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                )
            ax.set_xticks(x)
            ax.set_xticklabels(labels, rotation=18, ha="right", fontsize=8.5)
            ax.set_title(f"{s_title}\n{m_title}", fontsize=9.5)
            if m_key == "mono_violation_pct":
                ax.set_ylim(0, max(max(means) * 1.25, 5.0))
            else:
                ax.set_ylim(0, max(means) * 1.22)

    fig.suptitle("5-Seed Benchmark: Accuracy vs. Physical Wind-Dilution Compliance", fontsize=12, y=1.01)
    fig.tight_layout()
    out = figures_dir / "02_benchmark_temporal_spatial.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_03_monotonicity_profiles(reports_dir: Path, figures_dir: Path) -> Path:
    prof = _load_json(reports_dir / "monotonicity_profiles.json")
    ws = prof["ws_grid"]
    clusters = ["Delhi-NCR", "Nagpur", "Chennai"]

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.0), sharey=False)
    plot_models = ["HistGBR", "UnconstrainedMLP", "PravaahPINN_lam0", "PravaahPINN_mono"]

    for ax, cl in zip(axes, clusters):
        curves = prof["clusters"].get(cl, {})
        for m in plot_models:
            if m not in curves:
                continue
            ls = "-" if m == "PravaahPINN_mono" else "--"
            lw = 2.5 if m == "PravaahPINN_mono" else 1.6
            ax.plot(ws, curves[m], linestyle=ls, linewidth=lw, label=MODEL_LABELS[m], color=MODEL_COLORS[m])
        ax.set_title(f"{cl} (Winter Median Scene)")
        ax.set_xlabel("Wind Speed v_wind (m/s)")
        if cl == "Delhi-NCR":
            ax.set_ylabel("Predicted PM2.5 (µg/m³)")
        ax.legend(frameon=False, fontsize=8)

    fig.suptitle("Ceteris-Paribus Wind-Dilution Response: d(PM2.5)/d(v_wind) <= 0 Check", fontsize=11.5, y=1.02)
    fig.tight_layout()
    out = figures_dir / "03_physics_monotonicity_profiles.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_04_ncap_audit(reports_dir: Path, figures_dir: Path) -> Path:
    ncap = _load_json(reports_dir / "ncap_2024_audit.json")
    clusters = ["Delhi-NCR", "Nagpur", "Chennai"]

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.4))

    # Left: 2019-2023 Baseline vs Observed 2024 vs Meteo-Normalized 2024
    ax = axes[0]
    x = np.arange(len(clusters))
    w = 0.25
    base = [ncap["clusters"][c]["obs_2019_2023_mean_pm25"] for c in clusters]
    obs24 = [ncap["clusters"][c]["obs_2024_mean_pm25"] for c in clusters]
    norm24 = [ncap["clusters"][c]["meteo_normalized_2024_pm25"] for c in clusters]

    ax.bar(x - w, base, w, label="2019–2024 Baseline", color="#95a5a6")
    ax.bar(x, obs24, w, label="2025 Observed", color="#2c3e50")
    ax.bar(x + w, norm24, w, label="2025 Meteo-Normalized", color="#16a085")
    ax.axhline(40.0, color="#27ae60", linestyle="--", linewidth=1.3, label="NAAQS Annual (40 µg/m³)")
    ax.set_xticks(x)
    ax.set_xticklabels(clusters)
    ax.set_ylabel("Annual Mean PM2.5 (µg/m³)")
    ax.set_title("2025 NCAP Compliance: Raw vs. Meteorology-Normalized")
    ax.legend(frameon=False, fontsize=8)

    # Right: Decomposition of 2025 Delta (Weather vs Emission Trend)
    ax = axes[1]
    we = [ncap["clusters"][c]["weather_stagnation_effect_ugm3"] for c in clusters]
    em = [ncap["clusters"][c]["emission_trend_vs_baseline_ugm3"] for c in clusters]
    ax.bar(x - 0.18, we, 0.34, label="Weather Effect (+ = Stagnation)", color="#e67e22")
    ax.bar(x + 0.18, em, 0.34, label="Emission/Source Trend vs 2019–24", color="#2980b9")
    ax.axhline(0.0, color="#333333", linewidth=1.0)
    for i in range(len(clusters)):
        ax.text(x[i] - 0.18, we[i] + (0.4 if we[i] >= 0 else -1.2), f"{we[i]:+.1f}", ha="center", fontsize=8.5)
        ax.text(x[i] + 0.18, em[i] + (0.4 if em[i] >= 0 else -1.2), f"{em[i]:+.1f}", ha="center", fontsize=8.5)
    ax.set_xticks(x)
    ax.set_xticklabels(clusters)
    ax.set_ylabel("PM2.5 Change (µg/m³)")
    ax.set_title("2025 Attribution: Weather Stagnation vs. Emission Trend")
    ax.legend(frameon=False, fontsize=8)

    fig.tight_layout()
    out = figures_dir / "04_ncap_2024_meteo_normalized_audit.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_05_onnx_benchmark(reports_dir: Path, figures_dir: Path) -> Path:
    ob = _load_json(reports_dir / "onnx_benchmark.json")
    backends = ["PyTorch FP32", "ONNX FP32", "ONNX INT8"]
    lat = ob["latency_cpu"]
    p50s = [lat["pytorch_fp32"]["p50_ms"], lat["onnx_fp32"]["p50_ms"], lat["onnx_int8"]["p50_ms"]]
    p95s = [lat["pytorch_fp32"]["p95_ms"], lat["onnx_fp32"]["p95_ms"], lat["onnx_int8"]["p95_ms"]]

    acc = ob["accuracy_2024_test"]
    maes = [acc["pytorch_fp32"]["mae"], acc["onnx_fp32"]["mae"], acc["onnx_int8"]["mae"]]
    r2s = [acc["pytorch_fp32"]["r2"], acc["onnx_fp32"]["r2"], acc["onnx_int8"]["r2"]]

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.0))
    x = np.arange(len(backends))

    ax = axes[0]
    ax.bar(x - 0.17, p50s, 0.32, label="p50 Latency (ms)", color="#16a085")
    ax.bar(x + 0.17, p95s, 0.32, label="p95 Latency (ms)", color="#2c3e50")
    for i in range(len(backends)):
        ax.text(x[i] - 0.17, p50s[i] * 1.03, f"{p50s[i]:.2f}", ha="center", fontsize=8.5)
    ax.set_xticks(x)
    ax.set_xticklabels(backends)
    ax.set_ylabel(f"CPU Latency (ms / batch={ob['batch_size']})")
    ax.set_title("CPU Inference Latency (PyTorch vs. ONNX Runtime)")
    ax.legend(frameon=False)

    ax = axes[1]
    colors = ["#7f8c8d", "#2980b9", "#27ae60" if ob["drift_guardrail"]["int8_passed"] else "#c0392b"]
    bars = ax.bar(x, maes, 0.45, color=colors)
    for b, m, r in zip(bars, maes, r2s):
        ax.text(
            b.get_x() + b.get_width() / 2.0,
            b.get_height() + max(maes) * 0.02,
            f"MAE={m:.2f}\nR²={r:.4f}",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )
    status = "PASS" if ob["drift_guardrail"]["int8_passed"] else "FAIL (Use FP32)"
    ax.set_xticks(x)
    ax.set_xticklabels(backends)
    ax.set_ylabel("2025 Test MAE (µg/m³)")
    ax.set_ylim(0, max(maes) * 1.25)
    ax.set_title(f"Accuracy-Drift Guardrail Check: INT8 {status}")

    fig.tight_layout()
    out = figures_dir / "05_onnx_latency_and_drift.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_06_residual_and_grap_iv_pr(cfg: dict[str, Any], figures_dir: Path) -> Path:
    """Plot bounded residual multiplier distribution & GRAP-IV Precision-Recall / ROC curves."""
    import torch
    from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

    from src.data.features import LeakFreePreprocessor
    from src.data.splits import build_temporal_split, load_modeling_panel
    from src.deploy.onnx_bench import load_saved_pinn

    models_dir = resolve_path(cfg, cfg["paths"]["models_dir"])
    processed_dir = resolve_path(cfg, cfg["paths"]["processed_dir"])
    grap_iv = float(cfg["physics"]["grap_iv_severe_pm25"])

    model = load_saved_pinn(models_dir / "pravaah_temporal_best.pt")
    panel = load_modeling_panel(str(processed_dir / "pravaah_hourly_2019_2025.parquet"), cfg)
    split = build_temporal_split(panel, cfg)
    prep = LeakFreePreprocessor.fit(split.train)
    x_test = prep.transform_raw(split.test)
    y_test = split.test[cfg["data"]["target_col"]].to_numpy(dtype=np.float32)

    # Batched forward to collect physics backbone, residual multiplier, and full PINN predictions
    phys_list, mult_list, pred_list = [], [], []
    with torch.no_grad():
        for i in range(0, len(x_test), 8192):
            xb = torch.from_numpy(x_test[i : i + 8192].astype(np.float32))
            pm_phys = model.backbone(xb)
            x_norm = model.backbone.normalize(xb)
            mult = torch.exp(model.residual_bound * torch.tanh(model.residual_mlp(x_norm).squeeze(-1)))
            phys_list.append(pm_phys.numpy())
            mult_list.append(mult.numpy())
            pred_list.append((pm_phys * mult).numpy())

    y_phys = np.concatenate(phys_list)
    mult_all = np.concatenate(mult_list)
    y_pinn = np.concatenate(pred_list)
    y_true_sev = (y_test > grap_iv).astype(np.int32)

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.3))

    # Left: Distribution of bounded log-residual multiplier exp(1.2 * tanh(MLP_res))
    ax = axes[0]
    lo_b, hi_b = float(np.exp(-model.residual_bound)), float(np.exp(model.residual_bound))
    ax.hist(mult_all, bins=60, color="#16a085", alpha=0.85, edgecolor="none", density=True)
    ax.axvline(1.0, color="#c0392b", linestyle="--", linewidth=1.6, label="Pure Physics Backbone (1.0×)")
    ax.axvline(float(np.median(mult_all)), color="#2c3e50", linestyle="-", linewidth=1.5,
               label=f"Median ({np.median(mult_all):.2f}×)")
    ax.axvline(lo_b, color="#7f8c8d", linestyle=":", linewidth=1.2, label=f"Bounds [{lo_b:.2f}×, {hi_b:.2f}×]")
    ax.axvline(hi_b, color="#7f8c8d", linestyle=":", linewidth=1.2)
    ax.set_title("Bounded Residual Multiplier Distribution (2025 Test)")
    ax.set_xlabel("exp(1.2 · tanh(MLP_res(x)))")
    ax.set_ylabel("Density")
    ax.legend(frameon=False, fontsize=8.5)

    # Right: GRAP-IV Severe Episode (>250 ug/m^3) Precision-Recall & ROC summary
    ax = axes[1]
    for label, scores, color, ls in [
        ("PRAVAAH (Full)", y_pinn, "#16a085", "-"),
        ("Physics Backbone Only", y_phys, "#7f8c8d", "--"),
    ]:
        prec, rec, _ = precision_recall_curve(y_true_sev, scores)
        ap = average_precision_score(y_true_sev, scores)
        auroc = roc_auc_score(y_true_sev, scores)
        ax.plot(rec, prec, color=color, linestyle=ls, linewidth=2.2,
                label=f"{label} (PR-AUC={ap:.3f}, ROC-AUC={auroc:.3f})")

    base_rate = float(y_true_sev.mean())
    ax.axhline(base_rate, color="#95a5a6", linestyle=":", linewidth=1.2,
               label=f"Base Rate ({base_rate*100:.1f}%)")
    ax.set_title("GRAP-IV Severe Episode (>250 µg/m³) Precision-Recall (2025)")
    ax.set_xlabel("Recall (Severe Episode Detection Rate)")
    ax.set_ylabel("Precision")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.02)
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")

    fig.tight_layout()
    out = figures_dir / "06_residual_and_grap_iv_pr.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_07_wind_ood_extrapolation(reports_dir: Path, figures_dir: Path) -> Path | None:
    """Plot vis_1-style High-Wind OOD Extrapolation with Actual CPCB Ground Truth overlay."""
    json_path = reports_dir / "wind_ood_extrapolation.json"
    if not json_path.exists():
        return None
    data = _load_json(json_path)

    ws = data["bin_centers_ms"]
    curves = data["binned_mean_pm25"]
    lo_gap = float(data["train_ws_max"])
    hi_gap = float(data["test_ood_ws_min"])
    ood_m = data["ood_metrics_ws_gt_3"]

    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    styles = [
        ("Actual Data", "Actual CPCB Data (2025)", "#111111", "-o", 2.8),
        ("HistGBR", f"HistGBR (OOD MAE={ood_m['HistGBR']['mae']:.1f})", "#d95f02", "--", 2.0),
        ("UnconstrainedMLP", f"MLP Unconstrained (OOD MAE={ood_m['UnconstrainedMLP']['mae']:.1f})", "#e7298a", "--", 2.0),
        ("PhysicsBox", f"Physics Box Only (OOD MAE={ood_m['PhysicsBox']['mae']:.1f})", "#7570b3", "-", 1.9),
        ("PravaahPINN_mono", f"PRAVAAH (OOD MAE={ood_m['PravaahPINN_mono']['mae']:.1f})", "#16a085", "-", 2.8),
    ]

    for key, label, color, fmt, lw in styles:
        ax.plot(ws, curves[key], fmt, color=color, linewidth=lw, markersize=5 if key == "Actual Data" else 0, label=label)

    ax.axvspan(lo_gap, hi_gap, color="#95a5a6", alpha=0.22, label=f"Excluded Gap ({lo_gap:.1f}–{hi_gap:.1f} m/s)")
    ax.axvline(lo_gap, linestyle=":", color="#555555", linewidth=1.2)
    ax.axvline(hi_gap, linestyle=":", color="#555555", linewidth=1.2)

    ymax = max(max(v) for v in curves.values())
    ax.text(lo_gap * 0.45, ymax * 0.94, "In-Distribution\n(Train: WS ≤ 2.5 m/s)", ha="center", fontsize=8.8, color="#333333")
    ax.text(hi_gap + 1.8, ymax * 0.94, "Unseen High-Wind OOD Extrapolation\n(Test: WS > 3.0 m/s, 2025)", ha="center", fontsize=8.8, color="#333333")

    ax.set_title("PM2.5 Extrapolation to Unseen High-Wind Ventilation Regimes (Delhi-NCR 2025)")
    ax.set_xlabel("Wind Speed v_wind (m/s)  [Train ≤ 2.5 m/s | Test > 3.0 m/s]")
    ax.set_ylabel("Binned Mean PM2.5 (µg/m³)")
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, loc="lower left", fontsize=8.5)

    fig.tight_layout()
    out = figures_dir / "07_wind_ood_extrapolation.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def generate_all_figures(cfg: dict[str, Any]) -> list[Path]:
    reports_dir = resolve_path(cfg, cfg["paths"]["reports_dir"])
    figures_dir = resolve_path(cfg, cfg["paths"]["figures_dir"])
    figures_dir.mkdir(parents=True, exist_ok=True)

    paths = [
        plot_01_data_audit(reports_dir, figures_dir),
        plot_02_benchmark(reports_dir, figures_dir),
        plot_03_monotonicity_profiles(reports_dir, figures_dir),
        plot_04_ncap_audit(reports_dir, figures_dir),
        plot_05_onnx_benchmark(reports_dir, figures_dir),
        plot_06_residual_and_grap_iv_pr(cfg, figures_dir),
    ]
    p7 = plot_07_wind_ood_extrapolation(reports_dir, figures_dir)
    if p7 is not None:
        paths.append(p7)
    return paths
