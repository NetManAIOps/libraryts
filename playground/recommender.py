"""Data diagnosis & explainable pipeline recommendation (`libraryts recommend`).

Inspects statistical properties of any catalog or custom dataset (seasonality,
trend strength, heteroscedasticity, outliers, regime shifts, panel dimensions)
and recommends Top-3 enabled `(preprocessors, algorithm_id, params)` pipelines
with clear human- and agent-readable rationale.
"""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np

from catalog import build_catalog, get_dataset, get_enabled_algorithm
from runners import PlaygroundError, _clean_number


def _detect_seasonality(arr: np.ndarray) -> tuple[int | None, float]:
    """Estimate dominant seasonal period and ACF strength (0..1) without external deps."""
    n = len(arr)
    if n < 16:
        return None, 0.0
    t = np.arange(n, dtype=float)
    # Remove linear trend before ACF
    slope, intercept = np.polyfit(t, arr, 1)
    detrended = arr - (slope * t + intercept)
    std = float(np.std(detrended))
    if std < 1e-9:
        return None, 0.0
    z = (detrended - float(np.mean(detrended))) / std
    max_lag = min(n // 2, 168)
    if max_lag < 4:
        return None, 0.0
    acf = np.array([float(np.mean(z[:-lag] * z[lag:])) for lag in range(1, max_lag + 1)])
    # Find local peaks starting at lag >= 2
    best_lag = None
    best_val = 0.0
    for idx in range(1, len(acf) - 1):
        val = acf[idx]
        if val > acf[idx - 1] and val >= acf[idx + 1] and val > best_val:
            best_val = float(val)
            best_lag = idx + 1
    if best_lag is not None and best_val >= 0.30:
        return int(best_lag), round(best_val, 3)
    return None, round(max(0.0, float(best_val)), 3)


def _diagnose_series(values: np.ndarray, labels: np.ndarray | None = None) -> dict[str, Any]:
    n = int(len(values))
    t = np.arange(n, dtype=float)
    mean_v = float(np.mean(values)) if n else 0.0
    std_v = float(np.std(values)) if n else 0.0
    min_v = float(np.min(values)) if n else 0.0
    max_v = float(np.max(values)) if n else 0.0

    # Linear trend R^2
    trend_r2 = 0.0
    if n >= 6 and std_v > 1e-9:
        slope, intercept = np.polyfit(t, values, 1)
        fit = slope * t + intercept
        ss_res = float(np.sum((values - fit) ** 2))
        ss_tot = float(np.sum((values - mean_v) ** 2))
        trend_r2 = max(0.0, min(1.0, 1.0 - ss_res / max(ss_tot, 1e-12)))

    # Multiplicative variance growth ratio (second half std / first half std)
    var_ratio = 1.0
    if n >= 20:
        half = n // 2
        s1 = float(np.std(values[:half]))
        s2 = float(np.std(values[half:]))
        if s1 > 1e-9:
            var_ratio = s2 / s1

    # Dominant seasonality
    sp, seas_strength = _detect_seasonality(values)

    # Robust outlier rate (MAD z-score > 3.5)
    med = float(np.median(values)) if n else 0.0
    mad = float(np.median(np.abs(values - med))) if n else 0.0
    if mad > 1e-9:
        rob_z = np.abs(0.6745 * (values - med) / mad)
        outlier_rate = float(np.mean(rob_z > 3.5))
    else:
        outlier_rate = 0.0

    # Stationarity heuristic (mean shift across quartiles)
    mean_drift = 0.0
    if n >= 16 and std_v > 1e-9:
        q = n // 4
        q_means = [float(np.mean(values[i * q : (i + 1) * q])) for i in range(4)]
        mean_drift = (max(q_means) - min(q_means)) / std_v

    diag: dict[str, Any] = {
        "length": n,
        "min": _clean_number(min_v),
        "max": _clean_number(max_v),
        "mean": _clean_number(mean_v),
        "std": _clean_number(std_v),
        "positive_only": bool(min_v > 0.0),
        "trend_r2": _clean_number(trend_r2),
        "has_strong_trend": bool(trend_r2 >= 0.45),
        "seasonal_period": sp,
        "seasonality_strength": _clean_number(seas_strength),
        "has_seasonality": bool(sp is not None and seas_strength >= 0.30),
        "variance_growth_ratio": _clean_number(var_ratio),
        "heteroscedastic": bool(min_v > 0.0 and (var_ratio >= 1.65 or var_ratio <= 0.60)),
        "outlier_rate": _clean_number(outlier_rate),
        "mean_drift": _clean_number(mean_drift),
        "stationary_likely": bool(trend_r2 < 0.20 and mean_drift < 0.8),
    }
    if labels is not None and len(labels) == n:
        pos = int(np.sum(labels != 0))
        diag["positives"] = pos
        diag["positive_rate"] = _clean_number(pos / max(1, n))
    return diag


def _pick_first_enabled(candidates: list[dict], task: str) -> list[dict]:
    """Keep only candidates whose algorithm_id & preprocessors are enabled in the catalog."""
    cat = build_catalog(include_registered=True, fast=True)
    all_algos = {a["id"]: a for a in cat["algorithms"]}
    enabled_pres = {p["id"] for p in cat["preprocessors"] if p.get("enabled")}
    out: list[dict] = []
    seen: set[str] = set()
    for cand in candidates:
        aid = cand["algorithm_id"]
        entry = all_algos[aid] if aid in all_algos else get_enabled_algorithm(aid)
        if entry is None or not entry.get("enabled"):
            continue
        if aid in seen:
            continue
        seen.add(aid)
        pres = [
            p for p in (cand.get("preprocessors") or [])
            if (p["id"] if isinstance(p, dict) else p) in enabled_pres
        ]
        out.append(
            {
                "rank": len(out) + 1,
                "title": cand["title"],
                "algorithm_id": aid,
                "algorithm_name": entry["name"],
                "preprocessors": pres,
                "params": cand.get("params") or {},
                "rationale": cand["rationale"],
                "tags": cand.get("tags") or [],
            }
        )
        if len(out) >= 3:
            break
    return out


def recommend_pipeline(spec: dict) -> dict:
    """Diagnose a dataset and recommend Top-3 (preprocessors + algorithm + params) pipelines."""
    started = time.perf_counter()
    dataset_id = spec.get("dataset_id")
    task = spec.get("task")
    if not dataset_id:
        defaults = {
            "forecasting": "airline",
            "anomaly_detection": "yahoo",
            "segmentation": "lec5-square-trend",
            "classification": "gunpoint",
            "regression": "covid-3month",
            "clustering": "unit-test",
            "causal": "causal-sachs",
        }
        dataset_id = defaults.get(task or "forecasting", "airline")
    dataset = get_dataset(dataset_id)
    if dataset is None:
        raise PlaygroundError(f"Unknown dataset: {dataset_id}")
    task = task or dataset["task"]

    log: list[str] = [f"Diagnosing {dataset['name']} ({task})"]
    diagnosis: dict[str, Any] = {}
    traits: list[str] = []
    candidates: list[dict] = []

    if task == "forecasting":
        from runners import _load_forecasting_series

        y = _load_forecasting_series(dataset, log)
        vals = np.asarray(y.dropna(), dtype=float).ravel()
        diagnosis = _diagnose_series(vals)
        sp = diagnosis["seasonal_period"] or 12
        n = diagnosis["length"]

        if diagnosis["has_seasonality"]:
            traits.append(f"Strong seasonality detected (period sp={sp}, ACF={diagnosis['seasonality_strength']})")
        if diagnosis["has_strong_trend"]:
            traits.append(f"Strong trend component (linear R²={diagnosis['trend_r2']})")
        if diagnosis["heteroscedastic"]:
            traits.append(f"Multiplicative variance growth (ratio={diagnosis['variance_growth_ratio']}×) → LogTransformer recommended")
        if diagnosis["stationary_likely"]:
            traits.append("Series appears near-stationary without dominant trend")

        log_pre = (
            [{"id": "registered-preprocessor-LogTransformer", "params": {}}]
            if diagnosis["heteroscedastic"]
            else []
        )

        if diagnosis["has_seasonality"]:
            candidates.append(
                {
                    "title": "Seasonal Decomposition Forecaster (STL)",
                    "algorithm_id": "registered-forecasting-STLForecaster",
                    "preprocessors": log_pre,
                    "params": {"sp": sp, "horizon": min(24, max(6, sp))},
                    "rationale": (
                        f"Dominant period sp={sp} detected"
                        + (" with multiplicative variance (LogTransformer stabilizes amplitude)." if log_pre else ".")
                    ),
                    "tags": ["seasonal", "interpretable"],
                }
            )
            candidates.append(
                {
                    "title": "Holt-Winters Exponential Smoothing",
                    "algorithm_id": "registered-forecasting-ExponentialSmoothing",
                    "preprocessors": log_pre,
                    "params": {
                        "trend": "add" if diagnosis["has_strong_trend"] else None,
                        "seasonal": "add",
                        "sp": sp,
                        "horizon": min(24, max(6, sp)),
                    },
                    "rationale": f"Captures {'trend + ' if diagnosis['has_strong_trend'] else ''}seasonality (sp={sp}) with fast state-space updates.",
                    "tags": ["fast", "statistical"],
                }
            )
            candidates.append(
                {
                    "title": "Theta Forecaster (Robust Seasonal Baseline)",
                    "algorithm_id": "registered-forecasting-ThetaForecaster",
                    "preprocessors": log_pre,
                    "params": {"sp": sp, "horizon": min(24, max(6, sp))},
                    "rationale": "Strong M3/M4 benchmark performer combining drift and damped seasonal extrapolation.",
                    "tags": ["robust", "benchmark"],
                }
            )
        elif diagnosis["has_strong_trend"]:
            candidates.append(
                {
                    "title": "Polynomial Trend Forecaster",
                    "algorithm_id": "registered-forecasting-PolynomialTrendForecaster",
                    "preprocessors": log_pre,
                    "params": {"degree": 2 if n >= 40 else 1, "horizon": min(24, max(6, n // 6))},
                    "rationale": f"High trend R²={diagnosis['trend_r2']} without strong seasonality; polynomial trend fits cleanly.",
                    "tags": ["trend", "fast"],
                }
            )
            candidates.append(
                {
                    "title": "Direct Ridge Reduction Forecaster",
                    "algorithm_id": "registered-forecasting-DirectReductionForecaster",
                    "preprocessors": log_pre,
                    "params": {"window_length": min(24, max(6, n // 5)), "horizon": min(12, max(4, n // 8))},
                    "rationale": "Supervised lagged Ridge regression adapts smoothly to trend & short-term autocorrelation.",
                    "tags": ["ml-reduction", "fast"],
                }
            )
        if n >= 300:
            candidates.append(
                {
                    "title": "DLinear (LTSF Rolling Baseline)",
                    "algorithm_id": "registered-forecasting-DLinearForecaster",
                    "preprocessors": [],
                    "params": {"seq_len": min(96, n // 4), "pred_len": 24, "horizon": 24, "eval_mode": "rolling"},
                    "rationale": f"Long series ({n} pts) is well suited for lightweight neural trend-seasonal decomposition.",
                    "tags": ["deep", "rolling"],
                }
            )
        candidates.extend(
            [
                {
                    "title": "Direct Ridge Reduction Forecaster",
                    "algorithm_id": "registered-forecasting-DirectReductionForecaster",
                    "preprocessors": log_pre,
                    "params": {
                        "window_length": min(24, max(6, sp)),
                        "horizon": min(12, max(4, n // 8)),
                    },
                    "rationale": "Zero-extra-dependency lagged Ridge regression adapting smoothly to both trend and seasonality.",
                    "tags": ["ml-reduction", "fast"],
                },
                {
                    "title": "Seasonal + Trend Ensemble Forecaster",
                    "algorithm_id": "registered-forecasting-EnsembleForecaster",
                    "preprocessors": log_pre,
                    "params": {"horizon": min(12, max(4, n // 8))},
                    "rationale": "Combines Seasonal Naive and Polynomial Trend to reduce single-model variance.",
                    "tags": ["ensemble", "robust"],
                },
                {
                    "title": "Seasonal Naive Baseline",
                    "algorithm_id": "naive-seasonal-last",
                    "preprocessors": [],
                    "params": {"seasonal_period": sp, "horizon": min(12, max(4, n // 8))},
                    "rationale": "Zero-cost sanity baseline to benchmark every complex model against.",
                    "tags": ["baseline"],
                },
                {
                    "title": "Polynomial Trend Forecaster",
                    "algorithm_id": "registered-forecasting-PolynomialTrendForecaster",
                    "preprocessors": [],
                    "params": {"degree": 1, "horizon": min(12, max(4, n // 8))},
                    "rationale": "Low-variance linear trend extrapolation for short or noisy series.",
                    "tags": ["fast"],
                },
            ]
        )

    elif task == "anomaly_detection":
        from runners import _load_anomaly_series_raw

        raw, y_true, _ = _load_anomaly_series_raw(dataset, {}, log)
        vals = raw.to_numpy(dtype=float)
        diagnosis = _diagnose_series(vals, y_true)
        n = diagnosis["length"]
        win = max(8, min(32, (diagnosis["seasonal_period"] or 16)))

        if diagnosis["outlier_rate"] > 0.005:
            traits.append(f"Point spikes detected (robust outlier rate={diagnosis['outlier_rate'] * 100:.2f}%)")
        if diagnosis["has_seasonality"]:
            traits.append(f"Periodic background (sp={diagnosis['seasonal_period']}) — subsequence detectors excel")
        if diagnosis["has_strong_trend"]:
            traits.append(f"Non-stationary trend (R²={diagnosis['trend_r2']}) — Detrender / rolling window helps")
        if diagnosis.get("positives"):
            traits.append(f"{diagnosis['positives']} labeled ground-truth anomaly point(s) in {n} steps")

        detrend_pre = (
            [{"id": "registered-preprocessor-Detrender", "params": {}}]
            if diagnosis["has_strong_trend"]
            else []
        )
        candidates = [
            {
                "title": "SubPCA (Subsequence PCA Detector)",
                "algorithm_id": "registered-anomaly_detection-SubPCA",
                "preprocessors": detrend_pre,
                "params": {"win_len": win},
                "rationale": f"Fast spectral subsequence detector (win_len={win}); excels on periodic and pattern anomalies.",
                "tags": ["subsequence", "fast"],
            },
            {
                "title": "Isolation Forest (Windowed IForest)",
                "algorithm_id": "registered-anomaly_detection-IForest",
                "preprocessors": detrend_pre,
                "params": {"win_len": win, "n_estimators": 50},
                "rationale": "Tree-based isolation handles multi-scale point and collective spikes without Gaussian assumptions.",
                "tags": ["ensemble", "robust"],
            },
            {
                "title": "Rolling-Median Threshold Detector",
                "algorithm_id": "threshold-detector",
                "preprocessors": [],
                "params": {"threshold": 2.5, "window": max(12, win)},
                "rationale": "Transparent rolling z-score baseline; supports both semi-supervised Split and Rolling Window modes.",
                "tags": ["baseline", "interpretable"],
            },
        ]

    elif task == "segmentation":
        from runners import _load_anomaly_series_raw

        raw, y_true, _ = _load_anomaly_series_raw(dataset, {}, log)
        vals = raw.to_numpy(dtype=float)
        diagnosis = _diagnose_series(vals, y_true)
        n = diagnosis["length"]
        sp = diagnosis["seasonal_period"] or 10
        traits.append(f"Series length={n} pts" + (f", {diagnosis.get('positives', 0)} labeled true change point(s)" if diagnosis.get("positives") else ""))
        if diagnosis["has_seasonality"]:
            traits.append(f"Periodic regimes detected (period≈{sp}) — ClaSP & Windowed methods excel")
        else:
            traits.append("Piecewise level/variance shifts — Binary Segmentation & Optimal Partitioning excel")

        candidates = [
            {
                "title": "MLE Binary Segmentation",
                "algorithm_id": "registered-segmentation-MLEBinSeg",
                "preprocessors": [],
                "params": {"beta": 40},
                "rationale": "Exact mean/variance penalized search; fast and crisp on piecewise regime shifts.",
                "tags": ["fast", "exact-cost"],
            },
            {
                "title": "ClaSP Segmentation",
                "algorithm_id": "registered-segmentation-ClaSPSegmentation",
                "preprocessors": [],
                "params": {"period_length": max(4, min(50, sp))},
                "rationale": f"Self-supervised k-NN profile segmentation (period_length={max(4, min(50, sp))}) handles shape & frequency shifts.",
                "tags": ["self-supervised", "periodic"],
            },
            {
                "title": "Greedy Gaussian Segmentation",
                "algorithm_id": "registered-segmentation-GreedyGaussianSegmentation",
                "preprocessors": [],
                "params": {"k_max": 6},
                "rationale": "Multivariate-ready Gaussian log-likelihood segmenter for covariance and mean shifts.",
                "tags": ["gaussian", "general"],
            },
        ]

    elif task == "classification":
        from runners import _load_panel_xy

        X_tr, y_tr, X_te, y_te = _load_panel_xy(dataset, log)
        n_tr, n_te = len(y_tr), len(y_te)
        classes, counts = np.unique(np.asarray([str(v) for v in y_tr]), return_counts=True)
        imbalance = float(counts.max() / max(1, counts.min())) if len(counts) else 1.0
        diagnosis = {
            "train_instances": int(n_tr),
            "test_instances": int(n_te),
            "total_instances": int(n_tr + n_te),
            "n_classes": int(len(classes)),
            "class_imbalance_ratio": _clean_number(imbalance),
        }
        traits.append(f"{n_tr} train / {n_te} test series across {len(classes)} classes")
        if imbalance > 2.0:
            traits.append(f"Class imbalance detected ({imbalance:.1f}×) — prefer Stratified K-Fold CV & Macro F1")
        if n_tr < 80:
            traits.append("Small training set — ROCKET / kNN-DTW + K-Fold CV give lower variance estimates")

        candidates = [
            {
                "title": "RocketClassifier (Random Convolutional Kernels)",
                "algorithm_id": "registered-classification-RocketClassifier",
                "preprocessors": [],
                "params": {"num_kernels": 500, "random_state": 7},
                "rationale": "Top accuracy/speed Pareto frontier across UCR benchmarks; handles shape and frequency cues.",
                "tags": ["sota-fast", "ucr"],
            },
            {
                "title": "k-NN DTW Classifier",
                "algorithm_id": "registered-classification-KNeighborsTimeSeriesClassifier",
                "preprocessors": [],
                "params": {"n_neighbors": 3, "distance": "dtw"},
                "rationale": "Elastic time-warping distance handles phase shifts cleanly on small datasets.",
                "tags": ["elastic", "interpretable"],
            },
            {
                "title": "Summary Features + Random Forest",
                "algorithm_id": "summary-random-forest",
                "preprocessors": [],
                "params": {"n_estimators": 50, "random_state": 7},
                "rationale": "Fast, zero-extra-dependency feature baseline for quick K-Fold CV checks.",
                "tags": ["baseline", "fast"],
            },
        ]

    elif task == "regression":
        from runners import _load_panel_xy

        X_tr, y_tr, X_te, y_te = _load_panel_xy(dataset, log)
        y_arr = np.asarray(y_tr, dtype=float)
        diagnosis = {
            "train_instances": int(len(y_tr)),
            "test_instances": int(len(y_te)),
            "target_mean": _clean_number(float(np.mean(y_arr))),
            "target_std": _clean_number(float(np.std(y_arr))),
        }
        traits.append(f"{len(y_tr)} train / {len(y_te)} test series (target mean={diagnosis['target_mean']}, std={diagnosis['target_std']})")
        candidates = [
            {
                "title": "RocketRegressor",
                "algorithm_id": "registered-regression-RocketRegressor",
                "preprocessors": [],
                "params": {"num_kernels": 500, "random_state": 7},
                "rationale": "Fast convolutional kernel features + Ridge regression; top performer on TSER benchmarks.",
                "tags": ["sota-fast"],
            },
            {
                "title": "Summary Features + Random Forest Regressor",
                "algorithm_id": "summary-random-forest-regressor",
                "preprocessors": [],
                "params": {"n_estimators": 50, "random_state": 7},
                "rationale": "Robust tabular summary baseline; works smoothly with K-Fold CV.",
                "tags": ["baseline", "fast"],
            },
            {
                "title": "k-NN Time Series Regressor",
                "algorithm_id": "registered-regression-KNeighborsTimeSeriesRegressor",
                "preprocessors": [],
                "params": {"n_neighbors": 3},
                "rationale": "Distance-based non-parametric regressor for shape-driven targets.",
                "tags": ["distance"],
            },
        ]

    elif task == "clustering":
        from runners import _load_panel_xy

        X_tr, y_tr, X_te, y_te = _load_panel_xy(dataset, log)
        n_classes = len(set(str(v) for v in y_tr))
        diagnosis = {
            "train_instances": int(len(y_tr)),
            "test_instances": int(len(y_te)),
            "estimated_clusters": int(max(2, n_classes)),
        }
        traits.append(f"{len(y_tr) + len(y_te)} series · suggested k={max(2, n_classes)}")
        candidates = [
            {
                "title": "k-Shape (Cross-Correlation Shape Clustering)",
                "algorithm_id": "registered-clustering-TimeSeriesKShapes",
                "preprocessors": [],
                "params": {"n_clusters": max(2, n_classes), "random_state": 7},
                "rationale": "Shift- and scale-invariant SBD centroid clustering ideal for waveform shape grouping.",
                "tags": ["shape-based", "sota"],
            },
            {
                "title": "TimeSeriesKMeans",
                "algorithm_id": "ts-kmeans",
                "preprocessors": [],
                "params": {"n_clusters": max(2, n_classes), "random_state": 7},
                "rationale": "Fast centroid baseline supporting both held-out and fused `fit_on=all` protocols.",
                "tags": ["baseline", "fast"],
            },
        ]

    elif task == "causal":
        from domain_runners import _load_causal_dataset

        X, true_edges = _load_causal_dataset(dataset, log)
        n_rows, n_vars = int(len(X)), int(X.shape[1])
        diagnosis = {"length": n_rows, "n_vars": n_vars, "true_edges": len(true_edges)}
        has_lagged = any("[t-" in str(s) for s, _ in true_edges)
        traits.append(f"{n_rows} observations × {n_vars} variables ({len(true_edges)} reference edges)")
        if has_lagged:
            traits.append("Time-lagged causal structure present — PCMCI recommended for lag discovery")
        else:
            traits.append("Contemporaneous DAG structure — NOTEARS / PC / GES recommended")
        candidates = [
            *(
                [
                    {
                        "title": "PCMCI (Time-Lagged Causal Discovery)",
                        "algorithm_id": "causal-pcmci",
                        "preprocessors": [],
                        "params": {"max_lag": 2},
                        "rationale": "Explicitly models time-lagged conditional independence across multivariate time series.",
                        "tags": ["lagged", "time-series"],
                    }
                ]
                if has_lagged
                else []
            ),
            {
                "title": "NOTEARS (Continuous DAG Optimization)",
                "algorithm_id": "causal-notears",
                "preprocessors": [],
                "params": {"max_samples": min(2000, n_rows)},
                "rationale": "Dependency-free continuous acyclicity optimization; supports static and Rolling Window DAGs.",
                "tags": ["fast", "no-extra-deps"],
            },
            {
                "title": "PC Algorithm (Constraint-Based)",
                "algorithm_id": "causal-pc",
                "preprocessors": [],
                "params": {"max_samples": min(2000, n_rows)},
                "rationale": "Classic conditional-independence skeleton + collider orientation.",
                "tags": ["constraint-based"],
            },
            {
                "title": "GES (Score-Based BIC Search)",
                "algorithm_id": "causal-ges",
                "preprocessors": [],
                "params": {"max_samples": min(2000, n_rows)},
                "rationale": "Greedy equivalence search maximizing BIC score over CPDAGs.",
                "tags": ["score-based"],
            },
        ]
    else:
        diagnosis = {"task": task, "dataset_id": dataset_id}
        traits.append(f"Exploratory task `{task}`")

    recommendations = _pick_first_enabled(candidates, task)
    elapsed_ms = round((time.perf_counter() - started) * 1000, 1)
    return {
        "status": "ok",
        "task": task,
        "dataset": {"id": dataset["id"], "name": dataset["name"], "task": dataset["task"]},
        "diagnosis": diagnosis,
        "traits": traits,
        "recommendations": recommendations,
        "duration_ms": elapsed_ms,
        "log": log,
    }
