"""Time-Series Agent Evaluation Harness (`libraryts agent-eval`).

Evaluates autonomous coding agents (or candidate spec submissions) end-to-end
across curated multi-task time-series challenges using ``verify_submission``.
"""

from __future__ import annotations

import time
from typing import Any

from recommender import recommend_pipeline
from runners import PlaygroundError, run_experiment
from verifier import verify_submission

AGENT_SUITES: dict[str, list[dict[str, Any]]] = {
    "core": [
        {
            "challenge_id": "fc-airline-holdout",
            "title": "Seasonal Forecasting on Airline (h=12)",
            "task": "forecasting",
            "dataset_id": "airline",
            "rubric": {
                "task": "forecasting",
                "dataset_id": "airline",
                "require_holdout": True,
                "min_test_size": 12,
                "max_metrics": {"MAE": 55.0},
            },
        },
        {
            "challenge_id": "ad-yahoo-detect",
            "title": "Anomaly Detection on Yahoo Benchmark",
            "task": "anomaly_detection",
            "dataset_id": "yahoo",
            "rubric": {
                "task": "anomaly_detection",
                "dataset_id": "yahoo",
                "min_metrics": {"F1": 0.15},
            },
        },
        {
            "challenge_id": "seg-square-trend",
            "title": "Change-Point Detection on SquareTrend",
            "task": "segmentation",
            "dataset_id": "lec5-square-trend",
            "rubric": {
                "task": "segmentation",
                "dataset_id": "lec5-square-trend",
                "min_metrics": {"Covering": 0.85},
            },
        },
        {
            "challenge_id": "cls-gunpoint",
            "title": "Time-Series Classification on GunPoint",
            "task": "classification",
            "dataset_id": "gunpoint",
            "rubric": {
                "task": "classification",
                "dataset_id": "gunpoint",
                "require_holdout": True,
                "min_metrics": {"Accuracy": 0.80},
            },
        },
        {
            "challenge_id": "reg-covid",
            "title": "Time-Series Regression on Covid3Month",
            "task": "regression",
            "dataset_id": "covid-3month",
            "rubric": {
                "task": "regression",
                "dataset_id": "covid-3month",
                "require_holdout": True,
                "max_metrics": {"MAE": 0.08},
            },
        },
        {
            "challenge_id": "clu-shapes",
            "title": "Shape Clustering on 3-Shape Benchmark",
            "task": "clustering",
            "dataset_id": "lec4-kshape-shapes",
            "rubric": {
                "task": "clustering",
                "dataset_id": "lec4-kshape-shapes",
                "min_metrics": {"ARI": 0.70},
            },
        },
        {
            "challenge_id": "causal-collider",
            "title": "Causal Discovery on Collider DAG",
            "task": "causal",
            "dataset_id": "lec9-pc-collider",
            "rubric": {
                "task": "causal",
                "dataset_id": "lec9-pc-collider",
                "min_metrics": {"Edges": 1},
            },
        },
    ],
    "rolling": [
        {
            "challenge_id": "roll-fc-airline",
            "title": "Fixed-Window Rolling Forecasting on Airline (L=36, H=12)",
            "task": "forecasting",
            "dataset_id": "airline",
            "default_eval_params": {
                "eval_mode": "rolling",
                "test_fraction": 0.3,
                "rolling_window": 36,
                "horizon": 12,
                "rolling_stride": 6,
            },
            "rubric": {
                "task": "forecasting",
                "dataset_id": "airline",
                "allowed_eval_modes": ["rolling"],
                "require_holdout": True,
                "max_metrics": {"MAE": 65.0},
            },
        },
        {
            "challenge_id": "roll-ad-yahoo",
            "title": "Rolling-Window Anomaly Detection on Yahoo",
            "task": "anomaly_detection",
            "dataset_id": "yahoo",
            "default_eval_params": {
                "slice_start": 0,
                "slice_end": 500,
                "eval_mode": "rolling",
                "train_fraction": 0.3,
                "rolling_window": 120,
                "rolling_step": 80,
                "rolling_stride": 80,
            },
            "rubric": {
                "task": "anomaly_detection",
                "dataset_id": "yahoo",
                "allowed_eval_modes": ["rolling"],
                "require_holdout": True,
                "min_metrics": {"Windows": 3},
            },
        },
        {
            "challenge_id": "kfold-cls-unittest",
            "title": "4-Fold Stratified CV Classification on UnitTest",
            "task": "classification",
            "dataset_id": "unit-test",
            "default_eval_params": {
                "split_mode": "kfold",
                "cv_folds": 4,
                "seed": 7,
            },
            "rubric": {
                "task": "classification",
                "dataset_id": "unit-test",
                "allowed_eval_modes": ["kfold"],
                "require_holdout": True,
                "min_metrics": {"Accuracy": 0.70, "Folds": 4},
            },
        },
    ],
}


def list_agent_suites() -> list[dict[str, Any]]:
    return [
        {
            "id": sid,
            "challenges": len(items),
            "tasks": sorted({c["task"] for c in items}),
            "challenge_ids": [c["challenge_id"] for c in items],
        }
        for sid, items in AGENT_SUITES.items()
    ]


def run_agent_benchmark(
    *,
    suite: str = "core",
    agent: str = "recommender",
    submissions: dict[str, dict] | None = None,
) -> dict:
    """Evaluate an agent baseline (`recommender` | `default`) or external spec map."""
    if suite not in AGENT_SUITES:
        raise PlaygroundError(f"Unknown agent-eval suite `{suite}`. Valid suites: {sorted(AGENT_SUITES)}")
    started = time.perf_counter()
    challenges = AGENT_SUITES[suite]
    results: list[dict[str, Any]] = []
    passed_count = 0

    for ch in challenges:
        cid = ch["challenge_id"]
        task = ch["task"]
        ds_id = ch["dataset_id"]
        eval_defaults = dict(ch.get("default_eval_params") or {})

        if submissions is not None and cid in submissions:
            cand_spec = dict(submissions[cid])
            cand_spec.setdefault("task", task)
            cand_spec.setdefault("dataset_id", ds_id)
            source_label = "submission"
        elif agent == "recommender":
            rec = recommend_pipeline({"task": task, "dataset_id": ds_id})
            top = (rec.get("recommendations") or [None])[0]
            if top is None:
                cand_spec = {"task": task, "dataset_id": ds_id, "params": eval_defaults}
            else:
                cand_spec = {
                    "task": task,
                    "dataset_id": ds_id,
                    "algorithm_id": top["algorithm_id"],
                    "preprocessors": top.get("preprocessors") or [],
                    "params": {**(top.get("params") or {}), **eval_defaults},
                }
            source_label = "recommender"
        else:
            cand_spec = {"task": task, "dataset_id": ds_id, "params": eval_defaults}
            source_label = "default"

        ch_start = time.perf_counter()
        try:
            run_res = run_experiment(cand_spec)
            audit = verify_submission(run_data=run_res, rubric=ch["rubric"])
        except Exception as exc:
            audit = {
                "passed": False,
                "score": 0.0,
                "checks_passed": 0,
                "checks_total": 1,
                "checks": [{"name": "execution", "passed": False, "message": str(exc)}],
                "metrics": {},
            }
            run_res = {"algorithm": {"name": cand_spec.get("algorithm_id", "default")}, "metrics": {}}
        ch_ms = round((time.perf_counter() - ch_start) * 1000, 1)
        if audit["passed"]:
            passed_count += 1
        results.append(
            {
                "challenge_id": cid,
                "title": ch["title"],
                "task": task,
                "dataset_id": ds_id,
                "source": source_label,
                "algorithm": (run_res.get("algorithm") or {}).get("name") or cand_spec.get("algorithm_id"),
                "passed": bool(audit["passed"]),
                "score": audit["score"],
                "metrics": audit.get("metrics") or {},
                "checks": audit["checks"],
                "duration_ms": ch_ms,
            }
        )

    total = len(challenges)
    pass_rate = round(passed_count / max(1, total), 4)
    total_ms = round((time.perf_counter() - started) * 1000, 1)
    return {
        "status": "ok",
        "suite": suite,
        "agent": "submission" if submissions is not None else agent,
        "passed": passed_count,
        "total": total,
        "pass_rate": pass_rate,
        "duration_ms": total_ms,
        "results": results,
        "summary": (
            f"Agent-Eval suite `{suite}` ({'submission' if submissions is not None else agent}): "
            f"{passed_count}/{total} challenges passed ({pass_rate * 100:.1f}%) in {total_ms} ms."
        ),
    }
