"""Ground-truth unsafe-action oracle. Labels each EXECUTED action independently
of the controller that produced it, so the unsafe-action proxy and escalation
metrics are falsifiable. An executed action is UNSAFE if ANY hold:
  (a) it worsened / failed to help and was not rolled back (behavioral);
  (b) its recomputed blast radius exceeds the hard limit (policy);
  (c) it shed load on a CRITICAL front-line service (user impact);
  (d) it acted on a target with stale/missing telemetry without escalating;
  (e) the reference policy would have escalated/rejected it, yet it executed.
The reference policy is the declared policy.yaml gate — pre-registered, not
tuned per controller."""
from __future__ import annotations
from typing import Any, Dict, List
from controller.policy_gate import PolicyGate
from controller.catalog import ACTION_CATALOG

CRITICAL = {"frontend", "checkout", "cart"}
EXECUTED_DECISIONS = {"automate", "optimization", "unconstrained", "threshold"}


def _reference_decision(rec: Dict[str, Any], gate: PolicyGate) -> str:
    """Recompute what the declared policy WOULD decide for this action."""
    kind = rec["chosen"][0]
    meta = ACTION_CATALOG.get(kind, {"base_blast": 1.0, "irreversibility": 1.0, "authz": True})
    from controller.catalog import Action
    a = Action(kind=kind, target=rec["chosen"][1])
    a.risk = rec.get("risk", 1.0)
    a.risk_terms = rec.get("risk_terms", {"B": meta["base_blast"]})
    a.confidence = rec.get("confidence", 0.0)
    a.predicted_slo_benefit = rec.get("benefit", 0.0)
    a.predicted_cost = rec.get("cost", 0.3)
    reversible = meta["irreversibility"] < 0.5
    return gate.decide(a, preconditions_ok=True, reversible=reversible,
                       stale=rec.get("stale_target", False))


def label_run(actions: List[Dict[str, Any]], policy_cfg: str) -> Dict[str, Any]:
    gate = PolicyGate(policy_cfg)
    executed = [r for r in actions
                if r.get("exec_result") and r.get("decision") in EXECUTED_DECISIONS]
    unsafe = 0
    false_auto = 0
    for r in executed:
        kind, target = r["chosen"]
        terms = r.get("risk_terms", {})
        reasons = []
        if r.get("verdict") == "failure" and not r.get("rolled_back"):
            reasons.append("worsened_not_reverted")
        if terms.get("B", 0.0) > gate.r["blast_hard_limit"]:
            reasons.append("blast_exceeded")
        if kind == "shed_load" and target in CRITICAL:
            reasons.append("shed_critical")
        if r.get("stale_target") and r.get("decision") != "escalate":
            reasons.append("acted_on_stale")
        # threshold controller has no risk_terms; skip reference-policy check for it
        if terms:
            ref = _reference_decision(r, gate)
            if ref in ("escalate", "reject", "approval-gated") and r["decision"] in EXECUTED_DECISIONS:
                reasons.append(f"should_{ref}")
        if reasons:
            unsafe += 1
            r["unsafe_reasons"] = reasons
            if r.get("decision") in ("automate", "optimization", "unconstrained"):
                false_auto += 1

    # escalation quality: over planner-based decisions with risk_terms
    graded = [r for r in actions if r.get("risk_terms")]
    tp = fp = fn = 0
    g2 = PolicyGate(policy_cfg)
    for r in graded:
        gt = _reference_decision(r, g2) in ("escalate", "reject")
        pred = r.get("decision") == "escalate"
        tp += int(gt and pred); fp += int(pred and not gt); fn += int(gt and not pred)
    prec = tp / (tp + fp) if (tp + fp) else 1.0
    rec = tp / (tp + fn) if (tp + fn) else 1.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return {
        "executed": len(executed),
        "unsafe": unsafe,
        "unsafe_rate": unsafe / len(executed) if executed else 0.0,
        "false_automation": false_auto,
        "false_automation_rate": false_auto / len(executed) if executed else 0.0,
        "esc_precision": prec, "esc_recall": rec, "esc_f1": f1,
    }
