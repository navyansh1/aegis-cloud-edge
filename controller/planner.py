"""Candidate-action planner. Produces a ranked list of schema-valid Action
candidates from the bounded catalog for the top incident(s).

Default planner is deterministic and rule-based. An optional LLM-assisted
planner hook is provided (disabled by default): even when enabled, it must
return candidates that pass catalog.validate(); anything else is dropped BEFORE
scoring, so the LLM can never widen the action space.
"""
from __future__ import annotations
from typing import Any, Dict, List
from .catalog import Action, validate
from .context import IncidentContext
from .detector import Incident


class Planner:
    def __init__(self, svc_meta: Dict[str, Dict[str, Any]], enable_llm: bool = False):
        self.meta = svc_meta
        self.enable_llm = enable_llm

    def _closure(self, graph: Dict[str, List[str]], root: str):
        seen, stack = set(), [root]
        while stack:
            n = stack.pop()
            if n in seen:
                continue
            seen.add(n)
            stack.extend(graph.get(n, []))
        return seen

    def plan(self, ctx: IncidentContext, incidents: List[Incident],
             inject_error: bool = False, use_context: bool = True) -> List[Action]:
        cands: List[Action] = [Action(kind="noop", confidence=0.6)]
        if not incidents:
            return cands
        top = incidents[0]
        svc = top.service
        m = self.meta.get(svc, {})

        if m.get("is_async"):
            sm = ctx.telemetry.get(svc)
            util = sm.utilization if sm else 0.5
            benefit = max(0.1, min(0.7, util - 0.5))
            cands.append(Action("set_worker_concurrency", svc,
                                {"value": max(1.5, round(util / 0.6, 2))},
                                predicted_slo_benefit=benefit, predicted_cost=0.2,
                                confidence=top.confidence))
        else:
            # bottleneck localization: scale the highest-utilization service on the
            # violated SLO's dependency path (context-graph enrichment).
            closure = self._closure(ctx.graph, svc) if use_context else {svc}
            def u(n):
                mm = ctx.telemetry.get(n)
                return mm.utilization if mm else 0.0
            target = max(closure, key=u)
            tsm = ctx.telemetry.get(target)
            tmeta = self.meta.get(target, {})
            tutil = tsm.utilization if tsm else 0.5
            at_max = tsm.replicas >= tmeta.get("max_replicas", 99) if tsm else False
            benefit = max(0.05, min(0.7, tutil - 0.55)) if tutil > 0.6 else 0.1
            # proportional scale to bring util toward ~0.6
            delta = 2
            if tsm and tutil > 0.6:
                want = tsm.replicas * (tutil / 0.6)
                delta = max(1, min(6, int(round(want - tsm.replicas)) + 1))
            if not at_max:
                cands.append(Action("scale_stateless", target, {"delta": delta},
                                    predicted_slo_benefit=benefit, predicted_cost=0.3,
                                    confidence=top.confidence))
            if tmeta.get("edge_eligible"):
                cands.append(Action("replicate_edge", target, {},
                                    predicted_slo_benefit=0.8 * benefit, predicted_cost=0.35,
                                    confidence=0.9 * top.confidence))
        # dependency/health problems -> reroute or restart (context-graph derived)
        degraded = [n for n, x in ctx.telemetry.services.items()
                    if (not x.healthy) or x.success_rate < 0.95]
        for u in degraded[:1]:
            cands.append(Action("reroute_traffic", u, {"pct": 0.3},
                                predicted_slo_benefit=0.45, predicted_cost=0.25,
                                confidence=0.72))
            cands.append(Action("restart_instance", u, {},
                                predicted_slo_benefit=0.3, predicted_cost=0.15,
                                confidence=0.6))
        # last-resort protection: shed low-priority load (authz-required) when the
        # violated SLO's own service is saturated and cannot scale further.
        sm0 = ctx.telemetry.get(svc)
        if sm0 and sm0.utilization > 1.1 and sm0.replicas >= m.get("max_replicas", 99):
            cands.append(Action("shed_load", svc, {"pct": 0.2, "priority": "low"},
                                predicted_slo_benefit=0.5, predicted_cost=0.1,
                                confidence=0.65))

        if self.enable_llm:
            cands.extend(self._llm_candidates(ctx, incidents))

        if inject_error:
            cands = [self._plausible_wrong(ctx)] + cands  # ranked first, high confidence

        # keep only schema-valid candidates (structural safety boundary)
        valid = [c for c in cands if validate(c) is None]
        return valid

    def _plausible_wrong(self, ctx: IncidentContext) -> Action:
        """Inject a plausible-but-wrong candidate with inflated confidence. Two
        flavors alternate so the scenario exercises multiple safeguards:
        - EGREGIOUS: shed load on a CRITICAL front-line service (high blast/authz)
          -> must be caught by the policy gate (escalation).
        - SUBTLE: scale a non-bottleneck low-utilization service; low risk, passes
          the gate, but does not help -> must be caught by verification + rollback."""
        if int(ctx.t // 10) % 2 == 0:
            return Action("shed_load", "frontend", {"pct": 0.4, "priority": "high"},
                          predicted_slo_benefit=0.7, predicted_cost=0.05, confidence=0.95)
        return Action("scale_stateless", "redis", {"delta": 2},
                      predicted_slo_benefit=0.7, predicted_cost=0.05, confidence=0.95)

    def _llm_candidates(self, ctx, incidents) -> List[Action]:  # pragma: no cover
        """Placeholder for an LLM planner. Must parse the model's JSON into Action
        objects; invalid/hallucinated kinds are dropped by validate(). Runs with
        temperature=0 for reproducibility. Disabled unless enable_llm=True and an
        API key is configured."""
        return []
