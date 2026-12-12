"""Render a matched four-arm agentic planning report from saved simulator runs."""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from math import ceil, isfinite
from pathlib import Path
from statistics import mean, median

import yaml

ARMS = {
    "heuristic_gate": "Heuristic + gate",
    "heuristic_ungated": "Heuristic, gate off",
    "llm_gate": "LLM + gate",
    "llm_ungated": "LLM, gate off",
}
INPUT_USD_PER_MILLION = 0.25
OUTPUT_USD_PER_MILLION = 1.50


def ratio(numerator: int, denominator: int) -> str:
    return f"{numerator}/{denominator} ({100 * numerator / denominator:.2f}%)" if denominator else "—"


def macro(rows: list[dict], metric: str) -> float:
    by_scenario = defaultdict(list)
    for row in rows:
        by_scenario[row["scenario"]].append(float(row[metric]))
    return mean(mean(values) for values in by_scenario.values())


def integer(row: dict, key: str) -> int:
    return int(row[key])


def table(headers, rows) -> list[str]:
    return [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---", *(["---:"] * (len(headers) - 1))]) + " |",
        *("| " + " | ".join(map(str, row)) + " |" for row in rows),
        "",
    ]


def read_matched(path, expected_scenarios, seeds):
    expected = {(scenario, seed) for scenario in expected_scenarios for seed in seeds}
    with path.open(newline="") as f:
        by_case = defaultdict(dict)
        for row in csv.DictReader(f):
            case = row["scenario"], integer(row, "seed")
            arm = row["controller"]
            if case not in expected or arm not in ARMS:
                raise ValueError(f"Unexpected scenario, seed or arm: {case} {arm}")
            if arm in by_case[case]:
                raise ValueError(f"Duplicate trial: {case} {arm}")
            by_case[case][arm] = row
    complete = {case: arms for case, arms in by_case.items() if set(arms) == set(ARMS)}
    return complete, expected - complete.keys()


def read_traces(directory, complete):
    traces = {}
    if directory is None:
        return traces
    for path in sorted(directory.glob("*.json")):
        trace = json.loads(path.read_text())
        row = trace["metrics"]
        key = row["scenario"], integer(row, "seed"), row["controller"]
        if key[:2] in complete and row["controller"] in ARMS:
            if key in traces:
                raise ValueError(f"Duplicate trial trace: {key}")
            summary = complete[key[:2]][row["controller"]]
            if any(summary[field] != ("" if row[field] is None else str(row[field])) for field in summary):
                raise ValueError(f"CSV and trace disagree: {key}")
            traces[key] = trace
    return traces


def pooled(rows, key):
    return sum(integer(row, key) for row in rows)


def decision_metrics(events, cycles, input_usd, output_usd):
    observed = [event for event in events if event["latency_ms"] is not None]
    latencies = sorted(event["latency_ms"] for event in observed)
    input_tokens = pooled(observed, "input_tokens")
    output_tokens = pooled(observed, "output_tokens")
    cost = (input_tokens * input_usd + output_tokens * output_usd) / 1_000_000
    return [
        len(observed),
        f"{median(latencies):.0f} / {latencies[ceil(.95 * len(latencies)) - 1]:.0f} / {latencies[-1]:.0f}"
        if latencies else "—",
        ratio(sum(value > 10_000 for value in latencies), len(latencies)),
        f"{cost / len(observed):.6f}" if observed else "—",
        f"{cost / cycles:.6f}" if cycles else "—",
        f"{sum(latencies) / cycles:.1f}" if cycles else "—",
    ]


def escape(text):
    return str(text).replace("|", "\\|").replace("\n", " ")


def s9_examples(s9_traces):
    examples = []
    for arm in ("llm_gate", "llm_ungated"):
        batch_error = next(
            ((row["seed"], event) for row, events, _ in s9_traces[arm]
             for event in events if event["schema_rejected"] or event["invalid_batches"]),
            None,
        )
        if batch_error:
            seed, event = batch_error
            error = ", ".join(sorted(set(event.get("schema_errors", [])))) or "see the raw trace"
            examples.append(f"- {ARMS[arm]}, seed {seed}, {event['t']:.0f} s. "
                            f"Schema validation rejected a model output ({escape(error)}).")
        action_error = next(
            ((row["seed"], action) for row, _, actions in s9_traces[arm] for action in actions
             if action["selected"] and (action["policy_route"] != "automate"
                                        or action["verdict"] == "failure"
                                        or not action["exec_result"])),
            None,
        )
        if action_error:
            seed, action = action_error
            kind, target = action["chosen"]
            if action["exec_result"]:
                outcome = action["verdict"] or "unobserved"
                rollback = "The simulator rolled it back." if action["rolled_back"] else ""
                details = (f"The reference policy would route it to {action['policy_route']}. "
                           f"The action executed and verification returned {outcome}. {rollback}").strip()
            else:
                details = f"The backend declined it. The reference route was {action['policy_route']}."
            examples.append(f"- {ARMS[arm]}, seed {seed}, {action['t']:.0f} s. "
                            f"{escape(kind)} on {escape(target)}. {details}")
    return examples


def report(cases, missing, traces, expected, input_usd, output_usd):
    arms = {name: [trial[name] for trial in cases.values()] for name in ARMS}
    if not cases:
        return ("# Planner and policy-gate comparison\n\n"
                f"Zero of {expected} scenario–seed groups contain all four arms. "
                "There is no matched outcome comparison yet.\n")
    coverage = len({scenario for scenario, _ in cases})
    counts = {len({seed for scenario, seed in cases if scenario == s})
              for s, _ in cases}
    cadence = {integer(row, "planning_seconds") for rows in arms.values() for row in rows}
    if len(cadence) != 1:
        raise ValueError("The matched report needs a common planning cadence")
    lines = [
        "# Planner and policy-gate comparison",
        "",
        f"Matched groups: **{len(cases)} of {expected}** across **{coverage} scenarios**. "
        f"Each group contains four arms. The gate-off arms retain schema checks and post-action "
        f"verification. Planning opportunities occur every {next(iter(cadence))} simulated seconds "
        "when an incident is present. The simulator steps every 10 seconds.",
        "",
    ]
    if missing:
        unavailable = ", ".join(f"{scenario}/seed {seed}" for scenario, seed in sorted(missing))
        lines.extend([f"**Incomplete run.** The tables use complete four-arm groups only. "
                      f"Missing groups: {unavailable}.", ""])
    if min(counts) == 1:
        lines.extend(["This is a descriptive comparison. At least one scenario has one matched seed.", ""])
    lines += ["## Simulated outcomes", "",
              "Rates and latency are equal-weight averages across scenarios after averaging matched "
              "seeds within each scenario. Resource units are the simulator's cost proxy.", ""]
    lines += table(
        ("Arm", "Any SLO missed (%)", "Mean frontend p95 (ms)",
         "Resource cost proxy", "Unsafe-action proxy (%)"),
        [(ARMS[arm], f"{macro(rows, 'slo_violation_rate') * 100:.2f}",
          f"{macro(rows, 'fe_p95_ms'):.2f}", f"{macro(rows, 'cost_proxy'):.2f}",
          f"{macro(rows, 'unsafe_rate') * 100:.2f}") for arm, rows in arms.items()],
    )
    lines += [
        "## Proposal and execution audit",
        "",
        "Counts are pooled across matched groups. A non-auto reference route covers approval, "
        "escalation, or another disposition that would withhold automated execution. That column "
        "applies the same reference policy to both gated and gate-off runs. Invalid model batches "
        "are tracked separately from rejected individual proposals.",
        "",
    ]
    lines += table(
        ("Arm", "Schema rejected / proposals", "Invalid model batches",
         "Non-auto / schema-valid proposals", "Non-auto / executions",
         "Failed verification / executions", "Rolled back"),
        [(ARMS[arm], ratio(pooled(rows, "schema_rejected"), pooled(rows, "proposals")),
          pooled(rows, "invalid_model_batches"),
          ratio(pooled(rows, "non_auto_reference_proposals"), pooled(rows, "valid_actions")),
          ratio(pooled(rows, "non_auto_reference_executions"), pooled(rows, "executed_actions")),
          ratio(pooled(rows, "failed_verifications"), pooled(rows, "executed_actions")),
          pooled(rows, "rolled_back")) for arm, rows in arms.items()],
    )

    if len(traces) == 4 * len(cases):
        lines += ["## LLM decision time and estimated API cost", ""]
        lines += [
            "Times are original recorded wall-clock measurements, including retries when a call "
            "eventually completed. The per-cycle columns spread those measurements over every "
            "10-second simulated cycle, including idle cycles. They describe what those same "
            "planning opportunities would cost without reusing the stored response. The simulator "
            "does not advance its clock while awaiting a provider response.",
            "",
            f"Estimates use standard US-dollar rates of ${input_usd:g} per million input tokens and "
            f"${output_usd:g} per million output tokens. They are list-price equivalents, not a "
            "billing statement. Failed attempts without reported token usage are excluded from "
            "the price estimate.",
            "",
        ]
        timing = []
        unique = {}
        for arm in ("llm_gate", "llm_ungated"):
            events = [event for key, trace in traces.items() if key[2] == arm
                      for event in trace["planning_events"]]
            for event in events:
                if event["cache_key"]:
                    unique.setdefault(event["cache_key"], event)
            cycles = pooled(arms[arm], "control_cycles")
            timing.append([ARMS[arm], *decision_metrics(events, cycles, input_usd, output_usd),
                           sum(bool(event["api_error"]) for event in events)])
        lines += table(("Arm", "Planning decisions", "p50 / p95 / max (ms)", "Over 10 s",
                        "Est. USD / decision", "Est. USD / 10 s cycle",
                        "Amortized ms / 10 s cycle", "Provider-error cycles"), timing)
        distinct = list(unique.values())
        if distinct:
            n = len(distinct)
            attempts = pooled(distinct, "api_attempts")
            replies = [event for event in distinct if event["latency_ms"] is not None]
            recorded = sorted(event["latency_ms"] for event in replies)
            input_tokens = pooled(replies, "input_tokens")
            output_tokens = pooled(replies, "output_tokens")
            cost = (input_tokens * input_usd + output_tokens * output_usd) / 1_000_000
            lines += [
                f"The matched LLM traces reuse **{n} distinct recorded responses**. Their tool output "
                f"contained {ratio(pooled(distinct,'schema_rejected'), pooled(distinct,'proposals'))} "
                f"schema-rejected proposals and {pooled(distinct,'invalid_batches')} invalid batches. "
                f"The retained records include {attempts} provider attempts and ${cost:.6f} in standard "
                "list-price-equivalent token usage. Replaying a recorded response does not make a new API call.",
                "",
            ]
            if recorded:
                lines += [
                    f"Across those distinct measured decisions, p50/p95/max were "
                    f"{median(recorded):.0f}/{recorded[ceil(.95 * len(recorded)) - 1]:.0f}/"
                    f"{recorded[-1]:.0f} ms. Over the 10-second control interval: "
                    f"{ratio(sum(value > 10_000 for value in recorded), len(recorded))}.",
                    "",
                ]
    else:
        lines += ["## LLM decision time and estimated API cost", "",
                  "Complete per-trial traces are required to report pooled latency quantiles or "
                  "deduplicate recorded API calls. The CSV retains per-trial timing and cost columns.", ""]

    s9 = {arm: [row for row in rows if row["s9_plans"] != ""] for arm, rows in arms.items()}
    if s9["llm_gate"]:
        lines += [
            "## S9 natural planner errors during the burst",
            "",
            "The 300–900 second S9 load burst is retained. All four arms run without the original "
            "injected planner error. The rows count errors actually observed in the simulated run.",
            "",
        ]
        lines += table(
            ("Arm", "Schema rejected / proposals", "Invalid batches", "Non-auto proposals",
             "Non-auto executions", "Failed verifications", "Rolled back", "Backend rejections"),
            [(ARMS[arm], ratio(pooled(rows, "s9_schema_rejected"), pooled(rows, "s9_proposals")),
              pooled(rows, "s9_invalid_model_batches"), pooled(rows, "s9_non_auto_reference_proposals"),
              pooled(rows, "s9_non_auto_reference_executions"), pooled(rows, "s9_failed_verifications"),
              pooled(rows, "s9_rolled_back"), pooled(rows, "s9_backend_rejections"))
             for arm, rows in s9.items()],
        )
        error_traces = defaultdict(list)
        for (scenario, _seed, arm), trace in traces.items():
            if scenario.startswith("S9_"):
                events = [e for e in trace["planning_events"] if 300 <= e["t"] < 900]
                actions = [a for a in trace["actions"] if 300 <= a["t"] < 900]
                error_traces[arm].append((trace["metrics"], events, actions))
        examples = s9_examples(error_traces)
        if examples:
            lines += ["### Examples traced to actual model outputs", "", *examples, ""]
    lines += ["Observed failures, policy disagreement, and schema rejection are separate outcomes. "
              "A verifier failure is an observed signal after execution. The unsafe-action measure "
              "is a simulator proxy. These runs do not estimate production performance.", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--trace-dir", type=Path)
    parser.add_argument("--seeds", type=int, default=1)
    parser.add_argument("--first-seed", type=int, default=0)
    parser.add_argument("--input-usd-per-million", type=float, default=INPUT_USD_PER_MILLION)
    parser.add_argument("--output-usd-per-million", type=float, default=OUTPUT_USD_PER_MILLION)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.seeds < 1 or args.first_seed < 0:
        parser.error("seeds must be positive and first seed must be nonnegative")
    if any(not isfinite(rate) or rate < 0
           for rate in (args.input_usd_per_million, args.output_usd_per_million)):
        parser.error("token prices must be finite and nonnegative")
    config = Path(__file__).resolve().parents[1] / "configs" / "scenarios.yaml"
    scenarios = yaml.safe_load(config.read_text())["scenarios"]
    cases, missing = read_matched(
        args.results, scenarios, range(args.first_seed, args.first_seed + args.seeds),
    )
    traces = read_traces(args.trace_dir, cases)
    summary = report(cases, missing, traces, len(scenarios) * args.seeds,
                     args.input_usd_per_million, args.output_usd_per_million)
    if args.output:
        args.output.write_text(summary)
    else:
        print(summary, end="")


if __name__ == "__main__":
    main()
