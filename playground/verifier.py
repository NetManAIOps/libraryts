"""Course Assignment & Anti-Leakage Rubric Verifier (`libraryts verify`).

Audits a saved Studio/CLI run snapshot (or executes a candidate spec) against a
declarative rubric covering task/dataset match, split/leakage hygiene, and
metric quality thresholds.
"""

from __future__ import annotations

from typing import Any

from runners import PlaygroundError, run_experiment


def verify_submission(
    *,
    run_data: dict | None = None,
    spec: dict | None = None,
    rubric: dict,
) -> dict:
    """Verify a student or agent experiment against a course/benchmark rubric.

    Rubric keys (all optional):
      - ``task``: expected task string
      - ``dataset_id``: expected dataset id
      - ``allowed_eval_modes``: list of permitted eval_mode / split_mode values
      - ``min_test_size``: minimum held-out test size
      - ``require_holdout``: bool — blocks full-series evaluation without holdout
      - ``max_metrics``: dict ``{metric_name: upper_bound}`` (e.g. ``{"MAE": 30.0}``)
      - ``min_metrics``: dict ``{metric_name: lower_bound}`` (e.g. ``{"Accuracy": 0.85}``)
      - ``max_duration_ms``: optional runtime ceiling in milliseconds
    """
    if not isinstance(rubric, dict):
        raise PlaygroundError("`rubric` must be a JSON object.")
    if run_data is None:
        if not spec:
            raise PlaygroundError("Provide either a saved run snapshot (`--from`) or a `--spec`.")
        run_data = run_experiment(spec)

    if run_data.get("status") != "ok":
        return {
            "status": "ok",
            "passed": False,
            "score": 0.0,
            "checks": [
                {
                    "name": "run_status",
                    "passed": False,
                    "expected": "ok",
                    "actual": run_data.get("status"),
                    "message": run_data.get("error") or "Run did not succeed.",
                }
            ],
            "summary": "Verification failed: submitted run did not complete with status=ok.",
        }

    checks: list[dict[str, Any]] = []
    run_spec = run_data.get("spec") or {}
    run_params = run_spec.get("params") or {}
    ds = run_data.get("dataset") or {}
    metrics = run_data.get("metrics") or {}
    data_summary = run_data.get("data_summary") or {}

    # 1. Task match
    if rubric.get("task"):
        exp_task = str(rubric["task"])
        act_task = str(run_data.get("task") or run_spec.get("task") or "")
        ok = act_task == exp_task
        checks.append(
            {
                "name": "task",
                "passed": ok,
                "expected": exp_task,
                "actual": act_task,
                "message": "Task matches rubric." if ok else f"Expected task `{exp_task}`, got `{act_task}`.",
            }
        )

    # 2. Dataset match
    if rubric.get("dataset_id"):
        exp_ds = str(rubric["dataset_id"])
        act_ds = str(ds.get("id") or run_spec.get("dataset_id") or "")
        ok = act_ds == exp_ds
        checks.append(
            {
                "name": "dataset_id",
                "passed": ok,
                "expected": exp_ds,
                "actual": act_ds,
                "message": "Dataset matches rubric." if ok else f"Expected dataset `{exp_ds}`, got `{act_ds}`.",
            }
        )

    # 3. Allowed evaluation / split mode
    if rubric.get("allowed_eval_modes"):
        allowed = {str(m).lower() for m in rubric["allowed_eval_modes"]}
        act_mode = str(
            run_params.get("eval_mode")
            or run_params.get("split_mode")
            or data_summary.get("split_mode")
            or ("single" if run_data.get("task") == "forecasting" else "official")
        ).lower()
        ok = act_mode in allowed
        checks.append(
            {
                "name": "eval_mode",
                "passed": ok,
                "expected": sorted(allowed),
                "actual": act_mode,
                "message": (
                    f"Split/eval mode `{act_mode}` is allowed."
                    if ok
                    else f"Mode `{act_mode}` not in allowed modes {sorted(allowed)}."
                ),
            }
        )

    # 4. Anti-leakage / holdout hygiene
    if rubric.get("require_holdout"):
        split_label = str(data_summary.get("split_label") or "").lower()
        test_size = data_summary.get("test_size")
        is_full_only = "full series" in split_label or data_summary.get("fit_on") == "all"
        ok = (not is_full_only) and (test_size is None or int(test_size) >= 1)
        checks.append(
            {
                "name": "holdout_hygiene",
                "passed": ok,
                "expected": "held-out test/validation split (no full-series train==test leakage)",
                "actual": split_label or f"test_size={test_size}",
                "message": (
                    "Verified held-out evaluation split."
                    if ok
                    else "Detected full-series evaluation without holdout split."
                ),
            }
        )

    if rubric.get("min_test_size") is not None:
        min_te = int(rubric["min_test_size"])
        act_te = data_summary.get("test_size")
        if act_te is None:
            act_te = (run_data.get("series") or {}).get("meta", {}).get("horizon")
        ok = act_te is not None and int(act_te) >= min_te
        checks.append(
            {
                "name": "min_test_size",
                "passed": ok,
                "expected": f">= {min_te}",
                "actual": act_te,
                "message": f"Test size ({act_te}) meets minimum ({min_te})." if ok else f"Test size ({act_te}) < {min_te}.",
            }
        )

    # 5. Metric thresholds (case-insensitive lookup)
    metric_lower = {k.lower(): (k, v) for k, v in metrics.items()}

    for m_name, bound in (rubric.get("max_metrics") or {}).items():
        pair = metric_lower.get(str(m_name).lower())
        act_val = pair[1] if pair else None
        ok = isinstance(act_val, (int, float)) and float(act_val) <= float(bound)
        checks.append(
            {
                "name": f"metric:{m_name}",
                "passed": ok,
                "expected": f"<= {bound}",
                "actual": act_val,
                "message": (
                    f"{m_name}={act_val:.4g} <= {bound}"
                    if ok
                    else f"{m_name}={act_val} failed ceiling <= {bound}."
                ),
            }
        )

    for m_name, bound in (rubric.get("min_metrics") or {}).items():
        pair = metric_lower.get(str(m_name).lower())
        act_val = pair[1] if pair else None
        ok = isinstance(act_val, (int, float)) and float(act_val) >= float(bound)
        checks.append(
            {
                "name": f"metric:{m_name}",
                "passed": ok,
                "expected": f">= {bound}",
                "actual": act_val,
                "message": (
                    f"{m_name}={act_val:.4g} >= {bound}"
                    if ok
                    else f"{m_name}={act_val} failed floor >= {bound}."
                ),
            }
        )

    if rubric.get("max_duration_ms") is not None:
        ceil_ms = float(rubric["max_duration_ms"])
        act_ms = run_data.get("duration_ms")
        ok = isinstance(act_ms, (int, float)) and float(act_ms) <= ceil_ms
        checks.append(
            {
                "name": "max_duration_ms",
                "passed": ok,
                "expected": f"<= {ceil_ms} ms",
                "actual": act_ms,
                "message": f"Runtime {act_ms} ms within budget." if ok else f"Runtime {act_ms} ms exceeded {ceil_ms} ms.",
            }
        )

    n_passed = sum(1 for c in checks if c["passed"])
    score = round(n_passed / max(1, len(checks)), 4)
    all_passed = all(c["passed"] for c in checks) if checks else True
    return {
        "status": "ok",
        "passed": all_passed,
        "score": score,
        "checks_passed": n_passed,
        "checks_total": len(checks),
        "checks": checks,
        "metrics": metrics,
        "summary": (
            f"PASS ({n_passed}/{len(checks)} checks)"
            if all_passed
            else f"FAIL ({n_passed}/{len(checks)} checks passed)"
        ),
    }
