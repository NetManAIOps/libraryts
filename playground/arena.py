"""Multi-Model Benchmark Arena (`compare`) & Hyperparameter Grid Sweep (`sweep`).

Both functions reuse the exact same ``run_experiment`` runner as Studio and CLI
so every slice, split, rolling-window, K-Fold CV, and preprocessor option works
identically across compared models and swept grid points.
"""

from __future__ import annotations

import itertools
import time
from typing import Any

from catalog import build_catalog, get_enabled_algorithm
from runners import PlaygroundError, _clean_number, run_experiment

# Primary ranking metric & direction ("min" or "max") per task
TASK_PRIMARY_METRIC: dict[str, tuple[str, str]] = {
    "forecasting": ("MAE", "min"),
    "anomaly_detection": ("F1", "max"),
    "segmentation": ("Covering", "max"),
    "classification": ("Accuracy", "max"),
    "regression": ("MAE", "min"),
    "clustering": ("ARI", "max"),
    "causal": ("Edge F1", "max"),
}

# Curated fast one-click Arena packs per task
ARENA_PACKS: dict[str, dict[str, list[str]]] = {
    "forecasting": {
        "fast": [
            "naive-seasonal-last",
            "recursive-sma",
            "registered-forecasting-PolynomialTrendForecaster",
            "registered-forecasting-DirectReductionForecaster",
            "registered-forecasting-EnsembleForecaster",
            "registered-forecasting-ExponentialSmoothing",
            "registered-forecasting-ThetaForecaster",
            "registered-forecasting-STLForecaster",
        ],
        "foundation": [
            "naive-seasonal-last",
            "registered-forecasting-ChronosForecaster",
            "registered-forecasting-TinyTimeMixerForecaster",
            "registered-forecasting-MomentFMForecaster",
            "registered-forecasting-TimesFMForecaster",
            "registered-forecasting-TimeMoEForecaster",
        ],
    },
    "anomaly_detection": {
        "fast": [
            "threshold-detector",
            "registered-anomaly_detection-SubPCA",
            "registered-anomaly_detection-IForest",
            "registered-anomaly_detection-KMeansAD",
        ],
    },
    "segmentation": {
        "fast": [
            "registered-segmentation-MLEBinSeg",
            "registered-segmentation-OptimalPartitioning",
            "registered-segmentation-GreedyGaussianSegmentation",
            "registered-segmentation-ClaSPSegmentation",
        ],
    },
    "classification": {
        "fast": [
            "summary-random-forest",
            "registered-classification-KNeighborsTimeSeriesClassifier",
            "registered-classification-TimeSeriesForestClassifier",
            "registered-classification-RocketClassifier",
        ],
    },
    "regression": {
        "fast": [
            "summary-random-forest-regressor",
            "registered-regression-KNeighborsTimeSeriesRegressor",
            "registered-regression-RocketRegressor",
        ],
    },
    "clustering": {
        "fast": [
            "ts-kmeans",
            "registered-clustering-TimeSeriesKShapes",
            "registered-clustering-TimeSeriesKMedoids",
        ],
    },
    "causal": {
        "fast": [
            "causal-notears",
            "causal-pc",
            "causal-ges",
        ],
    },
}


def _resolve_arena_algorithms(task: str, algorithms: list[str] | None, pack: str) -> list[str]:
    if algorithms:
        return [str(a).strip() for a in algorithms if str(a).strip()]
    cat = build_catalog(include_registered=True, fast=True)
    task_algos = {a["id"]: a for a in cat["algorithms"] if a.get("task") == task}
    candidates = (ARENA_PACKS.get(task) or {}).get(pack) or (ARENA_PACKS.get(task) or {}).get("fast") or []
    picked = []
    for aid in candidates:
        if aid in task_algos:
            if task_algos[aid].get("enabled"):
                picked.append(aid)
        elif (get_enabled_algorithm(aid) or {}).get("enabled"):
            picked.append(aid)
    if not picked:
        picked = [aid for aid, a in task_algos.items() if a.get("enabled")][:4]
    return picked[:6]


def run_arena_compare(spec: dict) -> dict:
    """Run multiple algorithms on the exact same dataset/split/rolling protocol and rank them."""
    started = time.perf_counter()
    task = str(spec.get("task") or "forecasting").strip()
    dataset_id = spec.get("dataset_id")
    pack = str(spec.get("pack") or "fast").strip().lower()
    raw_algos = spec.get("algorithms")
    if isinstance(raw_algos, str):
        raw_algos = [a.strip() for a in raw_algos.split(",") if a.strip()]
    algo_ids = _resolve_arena_algorithms(task, raw_algos, pack)
    if not algo_ids:
        raise PlaygroundError(f"No enabled algorithms available to compare for task `{task}`.")

    shared_params = dict(spec.get("params") or {})
    preprocessors = spec.get("preprocessors") or []
    metrics_req = spec.get("metrics") or []

    primary_metric, direction = TASK_PRIMARY_METRIC.get(task, ("MAE", "min"))
    runs: list[dict] = []
    leaderboard: list[dict] = []
    errors: list[dict] = []

    for aid in algo_ids:
        run_spec: dict[str, Any] = {
            "task": task,
            "algorithm_id": aid,
            "params": shared_params,
        }
        if dataset_id:
            run_spec["dataset_id"] = dataset_id
        if preprocessors:
            run_spec["preprocessors"] = preprocessors
        if metrics_req:
            run_spec["metrics"] = metrics_req
        try:
            res = run_experiment(run_spec)
        except Exception as exc:
            errors.append({"algorithm_id": aid, "error": str(exc)})
            continue
        if res.get("status") != "ok":
            errors.append({"algorithm_id": aid, "error": res.get("error") or "blocked"})
            continue
        runs.append(res)
        m = res.get("metrics") or {}
        score_val = m.get(primary_metric)
        if score_val is None and m:
            first_num = next((v for v in m.values() if isinstance(v, (int, float))), None)
            score_val = first_num
        leaderboard.append(
            {
                "algorithm_id": aid,
                "algorithm": res["algorithm"]["name"],
                "duration_ms": res.get("duration_ms"),
                "primary_metric": primary_metric,
                "primary_score": _clean_number(score_val) if isinstance(score_val, (int, float)) else None,
                "metrics": m,
                "run_id": res.get("run_id"),
            }
        )

    if not runs:
        msg = "; ".join(f"{e['algorithm_id']}: {e['error']}" for e in errors[:3])
        raise PlaygroundError(f"All Arena models failed: {msg}")

    def _sort_key(row):
        val = row.get("primary_score")
        if val is None:
            return (1, 0.0)
        return (0, val if direction == "min" else -val)

    leaderboard.sort(key=_sort_key)
    for rank, row in enumerate(leaderboard, start=1):
        row["rank"] = rank

    # Sort runs to match ranked leaderboard order
    run_by_id = {r["run_id"]: r for r in runs}
    ordered_runs = [run_by_id[row["run_id"]] for row in leaderboard if row["run_id"] in run_by_id]

    elapsed_ms = round((time.perf_counter() - started) * 1000, 1)
    best = leaderboard[0]
    return {
        "status": "ok",
        "task": task,
        "dataset": ordered_runs[0]["dataset"],
        "pack": pack,
        "primary_metric": primary_metric,
        "direction": direction,
        "leaderboard": leaderboard,
        "runs": ordered_runs,
        "errors": errors,
        "duration_ms": elapsed_ms,
        "summary": (
            f"Arena compared {len(leaderboard)} {task} models on {ordered_runs[0]['dataset']['name']}: "
            f"best = {best['algorithm']} ({primary_metric}={best['primary_score']})."
        ),
    }


def _parse_grid_values(raw_vals) -> list[Any]:
    if isinstance(raw_vals, list):
        return raw_vals
    if isinstance(raw_vals, str):
        out = []
        for token in raw_vals.split(","):
            s = token.strip()
            if not s:
                continue
            if s.lower() == "true":
                out.append(True)
            elif s.lower() == "false":
                out.append(False)
            elif s.lower() in {"none", "null"}:
                out.append(None)
            else:
                try:
                    f = float(s)
                    out.append(int(f) if f.is_integer() and "." not in s else f)
                except ValueError:
                    out.append(s)
        return out
    return [raw_vals]


def run_param_sweep(spec: dict) -> dict:
    """Run a 1D or 2D hyperparameter grid sweep and return sensitivity curve/heatmap data."""
    started = time.perf_counter()
    task = str(spec.get("task") or "forecasting").strip()
    dataset_id = spec.get("dataset_id")
    algorithm_id = spec.get("algorithm_id")
    if not algorithm_id:
        raise PlaygroundError("`algorithm_id` is required for parameter sweep.")

    raw_grid = spec.get("grid") or {}
    if not isinstance(raw_grid, dict) or not raw_grid:
        raise PlaygroundError("`grid` must be a non-empty dict like {\"param\": [v1, v2, v3]}.")
    grid_keys = list(raw_grid.keys())[:2]
    grid_lists = [_parse_grid_values(raw_grid[k]) for k in grid_keys]
    if any(len(vals) == 0 for vals in grid_lists):
        raise PlaygroundError("Each grid parameter must have at least one value.")

    combos = list(itertools.product(*grid_lists))
    if len(combos) > 36:
        raise PlaygroundError(
            f"Grid sweep has {len(combos)} combinations (limit: 36 for responsive execution). Reduce grid size."
        )

    base_params = dict(spec.get("params") or {})
    preprocessors = spec.get("preprocessors") or []
    default_metric, default_dir = TASK_PRIMARY_METRIC.get(task, ("MAE", "min"))
    target_metric = str(spec.get("target_metric") or default_metric)
    direction = str(spec.get("direction") or "").lower()
    if direction not in {"min", "max"}:
        low_tok = ("mae", "mse", "rmse", "mape", "smape", "shd", "error", "loss", "width")
        direction = "min" if any(t in target_metric.lower() for t in low_tok) else "max"

    trials: list[dict] = []
    best_trial: dict | None = None
    dataset_meta = None
    algo_meta = None

    for combo in combos:
        override = dict(zip(grid_keys, combo))
        run_spec: dict[str, Any] = {
            "task": task,
            "algorithm_id": algorithm_id,
            "params": {**base_params, **override},
        }
        if dataset_id:
            run_spec["dataset_id"] = dataset_id
        if preprocessors:
            run_spec["preprocessors"] = preprocessors
        try:
            res = run_experiment(run_spec)
        except Exception as exc:
            trials.append({"params": override, "status": "error", "score": None, "error": str(exc)})
            continue
        if res.get("status") != "ok":
            trials.append({"params": override, "status": "blocked", "score": None, "error": res.get("error")})
            continue
        dataset_meta = dataset_meta or res.get("dataset")
        algo_meta = algo_meta or res.get("algorithm")
        metrics = res.get("metrics") or {}
        raw_score = metrics.get(target_metric)
        if raw_score is None:
            # Case-insensitive fallback
            for mk, mv in metrics.items():
                if mk.lower() == target_metric.lower():
                    raw_score = mv
                    target_metric = mk
                    break
        score = _clean_number(raw_score) if isinstance(raw_score, (int, float)) else None
        trial = {
            "params": override,
            "status": "ok",
            "score": score,
            "metrics": metrics,
            "duration_ms": res.get("duration_ms"),
        }
        trials.append(trial)
        if score is not None:
            if best_trial is None or (
                (score < best_trial["score"]) if direction == "min" else (score > best_trial["score"])
            ):
                best_trial = trial

    if best_trial is None:
        first_err = next((t.get("error") for t in trials if t.get("error")), "all grid runs failed")
        raise PlaygroundError(f"Sweep produced no valid trials: {first_err}")

    if len(grid_keys) == 1:
        p1 = grid_keys[0]
        series = {
            "kind": "sweep_1d",
            "param": p1,
            "metric": target_metric,
            "direction": direction,
            "points": [
                {
                    "x": t["params"][p1],
                    "label": str(t["params"][p1]),
                    "score": t["score"],
                    "is_best": t is best_trial,
                }
                for t in trials
            ],
        }
    else:
        p1, p2 = grid_keys
        xs = grid_lists[0]
        ys = grid_lists[1]
        lookup = {(t["params"][p1], t["params"][p2]): t["score"] for t in trials}
        matrix = [[lookup.get((xv, yv)) for xv in xs] for yv in ys]
        series = {
            "kind": "sweep_2d",
            "param_x": p1,
            "param_y": p2,
            "x_labels": [str(v) for v in xs],
            "y_labels": [str(v) for v in ys],
            "matrix": matrix,
            "metric": target_metric,
            "direction": direction,
            "best": {"x": str(best_trial["params"][p1]), "y": str(best_trial["params"][p2]), "score": best_trial["score"]},
        }

    table_rows = [
        {
            **{k: t["params"][k] for k in grid_keys},
            target_metric: t["score"],
            "status": t["status"],
            "duration_ms": t.get("duration_ms"),
        }
        for t in trials
    ]
    elapsed_ms = round((time.perf_counter() - started) * 1000, 1)
    best_str = ", ".join(f"{k}={v}" for k, v in best_trial["params"].items())
    return {
        "status": "ok",
        "task": task,
        "dataset": dataset_meta or {"id": dataset_id, "name": dataset_id},
        "algorithm": algo_meta or {"id": algorithm_id, "name": algorithm_id},
        "metric": target_metric,
        "direction": direction,
        "best_params": best_trial["params"],
        "best_score": best_trial["score"],
        "metrics": {
            f"Best {target_metric}": best_trial["score"],
            "Trials": len(trials),
            "Succeeded": sum(1 for t in trials if t["status"] == "ok"),
        },
        "series": series,
        "tables": {"sweep": table_rows},
        "trials": trials,
        "duration_ms": elapsed_ms,
        "summary": (
            f"Swept {len(trials)} configs for {(algo_meta or {}).get('name', algorithm_id)}: "
            f"best {target_metric}={best_trial['score']} at {best_str}."
        ),
    }
