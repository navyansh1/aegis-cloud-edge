"""Run a single (scenario, controller, seed) trial on the simulator and return a
flat metrics dict. Metrics are computed from the raw SLO time series + the
independent unsafe-action oracle."""
from __future__ import annotations
import os, sys, json
from typing import Any, Dict, Optional
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backends.sim import SimBackend, load_slos
from controller.controller import ProposedController
from controller.baselines import (StaticController, ThresholdController,
                                   OptimizationOnlyController, UnconstrainedAgentController)
from experiments.oracle import label_run

CFG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "configs")

CONTROLLERS = {
    "static": StaticController, "threshold": ThresholdController,
    "optimization": OptimizationOnlyController, "unconstrained": UnconstrainedAgentController,
    "proposed": ProposedController,
}
WARMUP_TICKS = 5


def _svc_meta(services_cfg: str) -> Dict[str, Dict[str, Any]]:
    with open(services_cfg) as f:
        cfg = yaml.safe_load(f)
    meta = {}
    for n, s in cfg["services"].items():
        lo, hi = s["replica_range"]
        meta[n] = {"min_replicas": lo, "max_replicas": hi,
                   "edge_eligible": s.get("edge_eligible", False),
                   "is_async": s.get("async", False), "critical": s.get("critical", False)}
    return meta


def _fault_onset(scenario: Dict[str, Any]) -> Optional[float]:
    if "fault" in scenario:
        return scenario["fault"].get("at")
    if "workload" in scenario:
        w = scenario["workload"]
        return w.get("at", w.get("start"))
    return None


def _timing(series, fault_at, dt):
    post = series[WARMUP_TICKS:]
    first_viol = next((p["t"] for p in post if not p["slo_ok_all"]), None)
    mttd = (first_viol - fault_at) if (first_viol is not None and fault_at is not None
                                       and first_viol >= fault_at) else 0.0
    # recovery: first sustained (2 consecutive) all-ok after first violation
    mttr = None
    if first_viol is not None:
        idx = [i for i, p in enumerate(series) if p["t"] == first_viol]
        start = idx[0] if idx else WARMUP_TICKS
        for i in range(start, len(series) - 1):
            if series[i]["slo_ok_all"] and series[i + 1]["slo_ok_all"]:
                mttr = series[i]["t"] - first_viol
                break
        if mttr is None:
            mttr = series[-1]["t"] - first_viol   # never fully recovered within horizon
    return mttd, (mttr if mttr is not None else 0.0), first_viol


def run_trial(scenario_name: str, controller_name: str, seed: int,
              ablate: Optional[set] = None, raw_dir: Optional[str] = None) -> Dict[str, Any]:
    slos = load_slos(os.path.join(CFG, "slo.yaml"))
    with open(os.path.join(CFG, "slo.yaml")) as f:
        slo_cfg = yaml.safe_load(f)
    with open(os.path.join(CFG, "scenarios.yaml")) as f:
        sc = yaml.safe_load(f)
    scenario = sc["scenarios"][scenario_name]
    base_rps = sc["base_rps"]; dt = sc["control_interval_s"]
    horizon = slo_cfg["horizon_seconds"]
    critical = slo_cfg["critical_services"]
    meta = _svc_meta(os.path.join(CFG, "services.yaml"))

    backend = SimBackend(os.path.join(CFG, "services.yaml"), scenario, base_rps,
                         seed=seed, noise=0.05)
    Ctl = CONTROLLERS[controller_name]
    kwargs = {}
    if controller_name == "proposed":
        kwargs["ablate"] = ablate or set()
    ctl = Ctl(backend, slos, meta, critical, os.path.join(CFG, "policy.yaml"),
              control_interval=dt, **kwargs)

    pe = None
    if scenario.get("fault", {}).get("type") == "planner_error":
        f = scenario["fault"]; pe = (f["at"], f["at"] + f["duration"])
    res = ctl.run(horizon, planner_error_window=pe)

    series = res.slo_series
    post = series[WARMUP_TICKS:]
    def avg(k):
        vals = [p[k] for p in post if p[k] is not None]
        return sum(vals) / len(vals) if vals else 0.0
    viol_rate = sum(0 if p["slo_ok_all"] else 1 for p in post) / max(len(post), 1)
    fault_at = _fault_onset(scenario)
    mttd, mttr, first_viol = _timing(series, fault_at, dt)
    # MTTM: first executed remediation after first violation
    executed = [a for a in res.actions
                if a.get("exec_result") and a.get("decision") in
                ("automate", "optimization", "unconstrained", "threshold")]
    mttm = 0.0
    if first_viol is not None and executed:
        after = [a["t"] for a in executed if a["t"] >= first_viol]
        mttm = (min(after) - first_viol) if after else 0.0

    safety = label_run(res.actions, os.path.join(CFG, "policy.yaml"))
    dc = res.decision_counts

    row = {
        "scenario": scenario_name, "controller": controller_name,
        "ablation": ",".join(sorted(ablate)) if ablate else "",
        "seed": seed,
        # reliability / performance
        "slo_violation_rate": viol_rate,
        "eb_burn": avg("eb_burn"),
        "fe_p95_ms": avg("fe_p95"), "fe_p99_ms": avg("fe_p99"),
        "success_rate": avg("fe_success"), "checkout_availability": avg("ck_avail"),
        "worker_queue_delay_s": avg("worker_qd"),
        "mttd_s": mttd, "mttm_s": mttm, "mttr_s": mttr,
        # safety / decision quality
        "actions_executed": safety["executed"],
        "unsafe_rate": safety["unsafe_rate"], "false_automation_rate": safety["false_automation_rate"],
        "esc_precision": safety["esc_precision"], "esc_recall": safety["esc_recall"],
        "esc_f1": safety["esc_f1"],
        "n_automate": dc.get("automate", 0), "n_approval": dc.get("approval-gated", 0),
        "n_recommend": dc.get("recommend", 0), "n_escalate": dc.get("escalate", 0),
        "human_reviews": res.human_reviews,
        "rollbacks": res.rollbacks, "rollback_success": res.rollback_success,
        "provenance_completeness": res.provenance_completeness,
        # efficiency
        "cost_proxy": avg("cost"),
        "actions_per_incident": len(executed) / max(1, viol_rate * len(post)) if viol_rate > 0 else len(executed),
    }
    if raw_dir:
        os.makedirs(raw_dir, exist_ok=True)
        tag = f"{scenario_name}__{controller_name}{'__'+row['ablation'] if row['ablation'] else ''}__seed{seed}"
        with open(os.path.join(raw_dir, tag + ".json"), "w") as f:
            json.dump({"row": row, "series": series, "actions": res.actions}, f)
    return row


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", default="S1_workload_burst")
    ap.add_argument("--controller", default="proposed")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    row = run_trial(a.scenario, a.controller, a.seed)
    print(json.dumps(row, indent=2))
