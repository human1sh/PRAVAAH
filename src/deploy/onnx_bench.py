"""ONNX Runtime FP32 & INT8 export, CPU latency benchmark, and accuracy-drift guardrail."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic

from src.config import resolve_path
from src.data.features import LeakFreePreprocessor
from src.data.splits import build_temporal_split, load_modeling_panel
from src.eval.metrics import evaluate_predictions
from src.models.pinn import PravaahPINN, predict_torch_batched


def load_saved_pinn(ckpt_path: Path) -> PravaahPINN:
    """Reconstruct PravaahPINN from a saved checkpoint."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = PravaahPINN(
        feat_mean=torch.from_numpy(np.asarray(ckpt["feat_mean"], dtype=np.float32)),
        feat_std=torch.from_numpy(np.asarray(ckpt["feat_std"], dtype=np.float32)),
        hidden_dims=list(ckpt["hidden_dims"]),
        dropout=float(ckpt["dropout"]),
        residual_bound=float(ckpt["residual_bound"]),
    )
    if "backbone.c_bg_raw" not in ckpt["state_dict"]:
        # Legacy checkpoint trained without explicit C_bg floor (set C_bg ~ 0)
        ckpt["state_dict"]["backbone.c_bg_raw"] = torch.tensor(-20.0)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model


def _bench_fn(fn: Any, x_batch: np.ndarray, warmup: int, runs: int) -> dict[str, float]:
    for _ in range(warmup):
        fn(x_batch)
    lat_ms: list[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn(x_batch)
        lat_ms.append((time.perf_counter() - t0) * 1000.0)
    arr = np.asarray(lat_ms, dtype=np.float64)
    p50 = float(np.percentile(arr, 50))
    p95 = float(np.percentile(arr, 95))
    throughput = float(len(x_batch) / (p50 / 1000.0))
    return {
        "p50_ms": round(p50, 4),
        "p95_ms": round(p95, 4),
        "mean_ms": round(float(arr.mean()), 4),
        "throughput_samples_per_sec": round(throughput, 1),
    }


def _ort_predict_batched(sess: ort.InferenceSession, x_raw: np.ndarray, batch_size: int = 8192) -> np.ndarray:
    inp_name = sess.get_inputs()[0].name
    out: list[np.ndarray] = []
    for i in range(0, len(x_raw), batch_size):
        xb = x_raw[i : i + batch_size].astype(np.float32)
        yb = sess.run(None, {inp_name: xb})[0]
        out.append(yb)
    return np.concatenate(out, axis=0).astype(np.float32)


def export_and_benchmark_onnx(cfg: dict[str, Any]) -> dict[str, Any]:
    """Export trained PravaahPINN to ONNX FP32 & INT8, benchmark CPU latency, and check drift guardrails."""
    models_dir = resolve_path(cfg, cfg["paths"]["models_dir"])
    processed_dir = resolve_path(cfg, cfg["paths"]["processed_dir"])
    reports_dir = resolve_path(cfg, cfg["paths"]["reports_dir"])
    reports_dir.mkdir(parents=True, exist_ok=True)

    ckpt_path = models_dir / "pravaah_temporal_best.pt"
    model = load_saved_pinn(ckpt_path)

    # Load temporal test split for accuracy parity & drift verification
    panel = load_modeling_panel(str(processed_dir / "pravaah_hourly_2019_2025.parquet"), cfg)
    split = build_temporal_split(panel, cfg)
    prep = LeakFreePreprocessor.fit(split.train)
    x_test = prep.transform_raw(split.test)
    y_test = split.test[cfg["data"]["target_col"]].to_numpy(dtype=np.float32)

    opset = int(cfg["onnx"]["opset"])
    batch_size = int(cfg["onnx"]["batch_size"])
    warmup = int(cfg["onnx"]["warmup_runs"])
    runs = int(cfg["onnx"]["benchmark_runs"])
    grap_iv = float(cfg["physics"]["grap_iv_severe_pm25"])

    fp32_path = models_dir / "pravaah_fp32.onnx"
    int8_path = models_dir / "pravaah_int8.onnx"

    dummy = torch.from_numpy(x_test[:batch_size].astype(np.float32))
    torch.onnx.export(
        model,
        dummy,
        str(fp32_path),
        input_names=["features"],
        output_names=["pm25_pred"],
        dynamic_axes={"features": {0: "batch"}, "pm25_pred": {0: "batch"}},
        opset_version=opset,
        dynamo=False,
    )
    onnx.checker.check_model(onnx.load(str(fp32_path)))

    # Dynamic INT8 quantization of Linear layers
    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(int8_path),
        weight_type=QuantType.QInt8,
    )

    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 4
    fp32_sess = ort.InferenceSession(str(fp32_path), sess_opts, providers=["CPUExecutionProvider"])
    int8_sess = ort.InferenceSession(str(int8_path), sess_opts, providers=["CPUExecutionProvider"])

    # Benchmark CPU latency on representative batch
    x_bench = x_test[:batch_size].astype(np.float32)
    x_bench_t = torch.from_numpy(x_bench)
    fp32_in = fp32_sess.get_inputs()[0].name
    int8_in = int8_sess.get_inputs()[0].name

    with torch.no_grad():
        lat_pt = _bench_fn(lambda _: model(x_bench_t), x_bench, warmup=warmup, runs=runs)
    lat_fp32 = _bench_fn(lambda xb: fp32_sess.run(None, {fp32_in: xb}), x_bench, warmup=warmup, runs=runs)
    lat_int8 = _bench_fn(lambda xb: int8_sess.run(None, {int8_in: xb}), x_bench, warmup=warmup, runs=runs)

    # Full 2024 test-set accuracy parity & drift guardrail
    pred_pt = predict_torch_batched(model, x_test)
    pred_fp32 = _ort_predict_batched(fp32_sess, x_test)
    pred_int8 = _ort_predict_batched(int8_sess, x_test)

    m_pt = evaluate_predictions(y_test, pred_pt, grap_iv_threshold=grap_iv)
    m_fp32 = evaluate_predictions(y_test, pred_fp32, grap_iv_threshold=grap_iv)
    m_int8 = evaluate_predictions(y_test, pred_int8, grap_iv_threshold=grap_iv)

    fp32_max_abs = float(np.max(np.abs(pred_pt - pred_fp32)))
    int8_r2_drop = round(m_fp32["r2"] - m_int8["r2"], 5)
    int8_mae_inc = round(m_int8["mae"] - m_fp32["mae"], 4)

    max_r2_drop = float(cfg["onnx"]["max_int8_r2_drop"])
    max_mae_inc = float(cfg["onnx"]["max_int8_mae_increase"])
    int8_guardrail_pass = bool((int8_r2_drop <= max_r2_drop) and (int8_mae_inc <= max_mae_inc))

    report = {
        "batch_size": batch_size,
        "opset": opset,
        "artifacts": {
            "fp32_onnx": str(fp32_path),
            "fp32_size_kb": round(fp32_path.stat().st_size / 1024.0, 2),
            "int8_onnx": str(int8_path),
            "int8_size_kb": round(int8_path.stat().st_size / 1024.0, 2),
        },
        "latency_cpu": {
            "pytorch_fp32": lat_pt,
            "onnx_fp32": lat_fp32,
            "onnx_int8": lat_int8,
            "speedup_fp32_vs_pytorch": round(lat_pt["p50_ms"] / max(lat_fp32["p50_ms"], 1e-6), 2),
            "speedup_int8_vs_pytorch": round(lat_pt["p50_ms"] / max(lat_int8["p50_ms"], 1e-6), 2),
        },
        "accuracy_2024_test": {
            "pytorch_fp32": m_pt,
            "onnx_fp32": m_fp32,
            "onnx_int8": m_int8,
            "fp32_max_abs_diff_ugm3": round(fp32_max_abs, 6),
        },
        "drift_guardrail": {
            "max_allowed_r2_drop": max_r2_drop,
            "max_allowed_mae_increase": max_mae_inc,
            "observed_int8_r2_drop": int8_r2_drop,
            "observed_int8_mae_increase": int8_mae_inc,
            "int8_passed": int8_guardrail_pass,
            "recommended_artifact": "onnx_int8" if int8_guardrail_pass else "onnx_fp32",
        },
    }

    with open(reports_dir / "onnx_benchmark.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    return report
