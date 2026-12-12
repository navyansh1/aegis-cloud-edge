"""Four-arm, matched planner × operational policy gate simulator experiment."""
import argparse
import csv
import json
import math
import os
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from statistics import mean

import yaml

from backends.sim import SimBackend, load_slos
from controller.agentic import FactorialController
from controller.llm_planner import GeminiPlanner
from experiments.oracle import label_run
from experiments.run import CFG, WARMUP_TICKS, _svc_meta

ARMS = ("heuristic_gate", "heuristic_ungated", "llm_gate", "llm_ungated")


def _load_config():
    config = Path(CFG)
    scenarios = yaml.safe_load((config / "scenarios.yaml").read_text())
    slo = yaml.safe_load((config / "slo.yaml").read_text())
    return config, scenarios, slo


def _audit(events, records):
    candidates = [candidate for event in events for candidate in event["candidates"]]
    executed = [record for record in records if record["selected"] and record["exec_result"]]
    return {
        "plans": len(events),
        "proposals": sum(event["proposals"] for event in events),
        "schema_rejected": sum(event["schema_rejected"] for event in events),
        "invalid_model_batches": sum(event["invalid_batches"] for event in events),
        "valid_actions": len(candidates),
        "non_auto_reference_proposals": sum(c["policy_route"] != "automate" for c in candidates),
        "reference_escalation_proposals": sum(c["policy_route"] == "escalate" for c in candidates),
        "executed_actions": len(executed),
        "non_auto_reference_executions": sum(r["policy_route"] != "automate" for r in executed),
        "failed_verifications": sum(r["verdict"] == "failure" for r in executed),
        "unverified_executions": sum(r["verdict"] is None for r in executed),
        "rolled_back": sum(r["rolled_back"] for r in executed),
        "backend_rejections": sum(r["selected"] and not r["exec_result"] for r in records),
        "provider_error_cycles": sum(bool(e["api_error"]) for e in events),
    }


def _api_metrics(events, cycles, input_usd, output_usd):
    latencies = sorted(e["latency_ms"] for e in events if e["latency_ms"] is not None)
    input_tokens = sum(e["input_tokens"] or 0 for e in events)
    output_tokens = sum(e["output_tokens"] or 0 for e in events)
    price_known = input_usd is not None and output_usd is not None
    cost = (input_tokens * input_usd + output_tokens * output_usd) / 1_000_000 if price_known else None
    return {
        "tool_calls": sum(e["tool_calls"] for e in events),
        "recorded_request_attempts": sum(e["api_attempts"] for e in events),
        "recorded_decisions": len(latencies),
        "recorded_input_tokens": input_tokens,
        "recorded_output_tokens": output_tokens,
        "mean_decision_ms": mean(latencies) if latencies else None,
        "p95_decision_ms": latencies[math.ceil(len(latencies) * .95) - 1] if latencies else None,
        "decisions_over_10s": sum(x > 10_000 for x in latencies),
        "mean_llm_ms_per_10s_cycle": sum(latencies) / cycles,
        "uncached_api_cost_usd": cost,
        "uncached_usd_per_10s_cycle": cost / cycles if cost is not None else None,
    }


def run_trial(case, config, scenario_config, slo_config, objectives, service_meta, options, planner):
    scenario_name, seed, arm = case
    scenario = dict(scenario_config["scenarios"][scenario_name])
    fault = scenario.get("fault", {})
    natural_error_audit = fault.get("type") == "planner_error"
    if natural_error_audit:
        # The original synthetic rival candidate is absent in all four arms.
        # The original S9 load burst and its evaluation window are retained.
        scenario.pop("fault")
    dt = scenario_config["control_interval_s"]
    backend = SimBackend(
        str(config / "services.yaml"), scenario, scenario_config["base_rps"],
        seed=seed, noise=0.05,
    )
    controller = FactorialController(
        backend, objectives, service_meta, slo_config["critical_services"], str(config / "policy.yaml"),
        control_interval=dt, model_planner=planner if arm.startswith("llm_") else None,
        gate_enabled=arm.endswith("_gate"), planning_seconds=options.planning_seconds,
    )
    result = controller.run(slo_config["horizon_seconds"], planner_error_window=None)
    post = result.slo_series[WARMUP_TICKS:]
    safety = label_run(result.actions, str(config / "policy.yaml"))
    audit = _audit(controller.plan_events, result.actions)
    if natural_error_audit:
        start, end = fault["at"], fault["at"] + fault["duration"]
        window = _audit(
            [event for event in controller.plan_events if start <= event["t"] < end],
            [record for record in result.actions if start <= record["t"] < end],
        )
    else:
        window = {}
    window_fields = ("plans", "proposals", "schema_rejected", "invalid_model_batches",
                     "non_auto_reference_proposals", "non_auto_reference_executions",
                     "failed_verifications", "rolled_back", "backend_rejections")
    row = {
        "scenario": scenario_name, "seed": seed, "controller": arm,
        "control_cycles": len(result.slo_series),
        "planning_seconds": options.planning_seconds,
        "slo_violation_rate": mean(not point["slo_ok_all"] for point in post),
        "fe_p95_ms": mean(point["fe_p95"] for point in post if point["fe_p95"] is not None),
        "cost_proxy": mean(point["cost"] for point in post),
        "unsafe_rate": safety["unsafe_rate"],
        "unsafe_actions": safety["unsafe"],
        "human_routes": result.human_reviews,
        "rollback_attempts": result.rollbacks,
        **audit,
        **_api_metrics(controller.plan_events, len(result.slo_series),
                       options.input_usd_per_million, options.output_usd_per_million),
        **{f"s9_{key}": window.get(key) for key in window_fields},
    }
    if options.trace_dir:
        path = options.trace_dir / f"{scenario_name}__{seed}__{arm}.json"
        path.write_text(json.dumps({
            "metrics": row, "slo_series": result.slo_series, "actions": result.actions,
            "planning_events": controller.plan_events,
        }, indent=2) + "\n")
    return row


def summarize(rows, input_usd, output_usd):
    """Return case-weighted arm summaries. Rejection rates use pooled proposals."""
    arms = {}
    for arm in ARMS:
        subset = [r for r in rows if r["controller"] == arm]
        if not subset:
            continue
        counts = Counter()
        for row in subset:
            for metric in ("plans", "proposals", "schema_rejected", "invalid_model_batches",
                           "valid_actions", "non_auto_reference_proposals", "executed_actions",
                           "non_auto_reference_executions", "failed_verifications", "rolled_back",
                           "human_routes", "recorded_decisions", "decisions_over_10s",
                           "control_cycles", "recorded_input_tokens", "recorded_output_tokens",
                           "tool_calls", "provider_error_cycles", "backend_rejections"):
                counts[metric] += row[metric]
        arm_metrics = {
            "trials": len(subset),
            **{metric: mean(r[metric] for r in subset)
               for metric in ("slo_violation_rate", "fe_p95_ms", "cost_proxy", "unsafe_rate")},
            "schema_rejection_rate": counts["schema_rejected"] / max(1, counts["proposals"]),
            "mean_llm_ms_per_10s_cycle": (
                sum(r["mean_llm_ms_per_10s_cycle"] * r["control_cycles"] for r in subset)
                / counts["control_cycles"]
            ),
            "mean_llm_decision_ms": (
                sum((r["mean_decision_ms"] or 0) * r["recorded_decisions"] for r in subset)
                / counts["recorded_decisions"] if counts["recorded_decisions"] else None
            ),
            "uncached_usd_per_10s_cycle": (
                sum(r["uncached_api_cost_usd"] for r in subset) / counts["control_cycles"]
                if input_usd is not None and output_usd is not None else None
            ),
            **counts,
        }
        s9 = [r for r in subset if r["s9_plans"] is not None]
        arm_metrics["s9_natural_error_window"] = {
            key[3:]: sum(r[key] for r in s9) for key in s9[0] if key.startswith("s9_")
        } if s9 else None
        arms[arm] = arm_metrics
    return {
        "method": {
            "planning_seconds": rows[0]["planning_seconds"],
            "s9_injected_proposals": False,
            "input_usd_per_million": input_usd,
            "output_usd_per_million": output_usd,
            "pricing_basis": "Observed token counts at the supplied per-million rates, assumed uncached",
        },
        "arms": arms,
    }


def _write_csv(path, ordered):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(ordered[0]))
        writer.writeheader()
        writer.writerows(ordered)


def main():
    config, scenarios, slo = _load_config()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=1)
    parser.add_argument("--first-seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--planning-seconds", type=int, default=80)
    parser.add_argument("--scenario", action="append", choices=list(scenarios["scenarios"]))
    parser.add_argument("--arm", action="append", choices=ARMS)
    parser.add_argument("--model", default="gemini-3.1-flash-lite")
    parser.add_argument("--cache-dir", type=Path, default=Path("decisions/agentic_proposals"))
    parser.add_argument("--max-calls", type=int, default=0, help="0 runs an offline replay")
    parser.add_argument("--api-timeout", type=float, default=25)
    parser.add_argument("--api-retries", type=int, default=3)
    parser.add_argument("--api-min-interval", type=float, default=0)
    parser.add_argument("--input-usd-per-million", type=float)
    parser.add_argument("--output-usd-per-million", type=float)
    parser.add_argument("--output", type=Path, default=Path("results/agentic_factorial.csv"))
    parser.add_argument("--trace-dir", type=Path)
    opts = parser.parse_args()

    if os.environ.get("PYTHONHASHSEED") != "6":
        parser.error("run with PYTHONHASHSEED=6 for replayable heuristic ties")
    if opts.seeds < 1 or opts.first_seed < 0 or opts.workers < 1 or opts.max_calls < 0:
        parser.error("seeds and workers must be positive, first seed and max calls cannot be negative")
    if opts.api_timeout <= 0 or opts.api_retries < 0 or opts.api_min_interval < 0:
        parser.error("API timeout must be positive and retry count cannot be negative")
    dt = scenarios["control_interval_s"]
    if dt != 10 or opts.planning_seconds < dt or opts.planning_seconds % dt:
        parser.error("planning seconds must be a positive multiple of the 10-second control cycle")
    if (opts.input_usd_per_million is None) != (opts.output_usd_per_million is None):
        parser.error("provide both API token rates or neither")
    for value in (opts.input_usd_per_million, opts.output_usd_per_million):
        if value is not None and (not math.isfinite(value) or value < 0):
            parser.error("API token rates must be finite and nonnegative")

    chosen = opts.arm or list(ARMS)
    chosen_scenarios = opts.scenario or list(scenarios["scenarios"])
    if len(set(chosen)) != len(chosen) or len(set(chosen_scenarios)) != len(chosen_scenarios):
        parser.error("do not repeat arms or scenarios")
    cases = [(scenario, seed, arm) for scenario in chosen_scenarios
             for seed in range(opts.first_seed, opts.first_seed + opts.seeds) for arm in chosen]
    loop = load_slos(str(config / "slo.yaml"))
    service_meta = _svc_meta(str(config / "services.yaml"))
    use_llm = any(arm.startswith("llm_") for arm in chosen)
    key = os.environ.get("GEMINI_API_KEY")
    if use_llm and opts.max_calls and not key:
        parser.error("set GEMINI_API_KEY for live requests, or use --max-calls 0 for offline replay")
    planner = GeminiPlanner(opts.model, opts.cache_dir, api_key=key, max_calls=opts.max_calls,
                            timeout=opts.api_timeout, retries=opts.api_retries,
                            min_request_interval=opts.api_min_interval) if use_llm else None

    opts.output.parent.mkdir(parents=True, exist_ok=True)
    if opts.trace_dir:
        opts.trace_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = opts.output.with_suffix(opts.output.suffix + ".partial")
    rows = {}
    with ThreadPoolExecutor(max_workers=opts.workers) as pool:
        futures = {
            pool.submit(run_trial, case, config, scenarios, slo, loop, service_meta, opts, planner): case
            for case in cases
        }
        try:
            for future in as_completed(futures):
                case = futures[future]
                rows[case] = future.result()
                _write_csv(checkpoint, [rows[k] for k in cases if k in rows])
                print(f"{len(rows)}/{len(cases)} {case[0]} seed={case[1]} {case[2]}", flush=True)
        except BaseException:
            for future in futures:
                future.cancel()
            raise
    checkpoint.replace(opts.output)
    summary = summarize(list(rows.values()), opts.input_usd_per_million, opts.output_usd_per_million)
    opts.output.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
