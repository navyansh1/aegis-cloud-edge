"""Run the full evaluation matrix (scenarios x controllers x seeds) plus the
ablation matrix, and write tidy CSVs to results/. Deterministic given seeds."""
from __future__ import annotations
import os, sys, csv, time, argparse
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import yaml
from experiments.run import run_trial, CONTROLLERS, CFG

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
RAW = os.path.join(RESULTS, "raw")

ABLATIONS = ["none", "context", "uncertainty", "blast", "verify", "escalation", "slo_utility"]

FIELDS = ["scenario", "controller", "ablation", "seed", "slo_violation_rate", "eb_burn",
          "fe_p95_ms", "fe_p99_ms", "success_rate", "checkout_availability",
          "worker_queue_delay_s", "mttd_s", "mttm_s", "mttr_s", "actions_executed",
          "unsafe_rate", "false_automation_rate", "esc_precision", "esc_recall", "esc_f1",
          "n_automate", "n_approval", "n_recommend", "n_escalate", "human_reviews",
          "rollbacks", "rollback_success", "provenance_completeness", "cost_proxy",
          "actions_per_incident"]


def main(seeds: int, save_raw_examples: bool):
    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(CFG, "scenarios.yaml")) as f:
        scenarios = list(yaml.safe_load(f)["scenarios"].keys())
    controllers = list(CONTROLLERS.keys())
    t0 = time.time()

    # ---- main matrix ----
    with open(os.path.join(RESULTS, "main.csv"), "w", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=FIELDS); w.writeheader()
        n = 0
        for sc in scenarios:
            for c in controllers:
                for seed in range(seeds):
                    raw = RAW if (save_raw_examples and seed == 0 and c in ("proposed", "unconstrained")) else None
                    row = run_trial(sc, c, seed, raw_dir=raw)
                    w.writerow(row); n += 1
            print(f"[main] {sc} done ({n} trials, {time.time()-t0:.1f}s)")

    # ---- ablation matrix (proposed only) ----
    with open(os.path.join(RESULTS, "ablation.csv"), "w", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=FIELDS); w.writeheader()
        for sc in scenarios:
            for abl in ABLATIONS:
                ab = set() if abl == "none" else {abl}
                for seed in range(seeds):
                    row = run_trial(sc, "proposed", seed, ablate=ab)
                    row["controller"] = "proposed"; row["ablation"] = abl
                    w.writerow(row)
            print(f"[abl]  {sc} done ({time.time()-t0:.1f}s)")

    print(f"DONE in {time.time()-t0:.1f}s -> {RESULTS}/main.csv, ablation.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--raw", action="store_true", help="save example raw traces (seed 0)")
    a = ap.parse_args()
    main(a.seeds, a.raw or True)
