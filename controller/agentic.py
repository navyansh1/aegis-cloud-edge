"""Matched simulator controllers for planner and operational gate ablations."""
from collections import defaultdict
from dataclasses import asdict
from math import isfinite

from .controller import ProposedController
from .llm_planner import estimate_action, validate_action


class FactorialController(ProposedController):
    """Change the proposal source and the gate, while holding execution fixed."""

    def __init__(self, *args, model_planner, gate_enabled, planning_seconds, **kwargs):
        super().__init__(*args, **kwargs)
        self.model_planner = model_planner
        self.gate_enabled = gate_enabled
        self.planning_seconds = planning_seconds
        self.plan_events = []
        self.name = f"{'llm' if model_planner else 'heuristic'}_{'gate' if gate_enabled else 'ungated'}"

    def choose_and_act(self, tel, inject, res):
        if int(tel.t) % self.planning_seconds:
            return []
        ctx = self.ctxb.build(tel, self.history)
        if not ctx.has_incident():
            return []
        incidents_by_service = {}
        for incident in self.detector.detect(ctx):
            incidents_by_service.setdefault(incident.service, incident)
        incidents = list(incidents_by_service.values())[:self.K]
        if not incidents:
            return []

        if self.model_planner:
            result = self.model_planner.propose(ctx, incidents, self.svc_meta)
            proposed = result.actions
            event = {
                "tool_calls": result.tool_calls,
                "proposals": result.proposals,
                "schema_rejected": result.schema_rejected,
                "invalid_batches": result.invalid_batches,
                "latency_ms": result.latency_ms,
                "input_tokens": result.input_tokens,
                "output_tokens": result.output_tokens,
                "api_attempts": result.attempts,
                "api_error": result.error,
                "cache_key": result.cache_key,
                "cache_hit": result.cache_hit,
                "request_latency_ms": result.request_latency_ms,
                "schema_errors": list(getattr(result, "schema_errors", [])),
            }
        else:
            proposed = {}
            for index, incident in enumerate(incidents):
                proposed[index] = [
                    action for action in self.planner.plan(ctx, [incident], inject_error=False)
                    if action.kind != "noop"
                ]
            event = {
                "tool_calls": 0,
                "proposals": sum(map(len, proposed.values())),
                "schema_rejected": 0,
                "invalid_batches": 0,
                "latency_ms": None,
                "input_tokens": 0,
                "output_tokens": 0,
                "api_attempts": 0,
                "api_error": None,
                "cache_key": None,
                "cache_hit": False,
                "request_latency_ms": None,
                "schema_errors": [],
            }

        event.update(t=tel.t, incidents=[asdict(item) for item in incidents], candidates=[])
        actions = []
        for index, incident in enumerate(incidents):
            actions.extend(self._execute_incident(tel, ctx, incident, proposed.get(index, []), event))
        self.plan_events.append(event)
        return actions

    def _execute_incident(self, tel, ctx, incident, proposals, event):
        ranked = []
        for action in proposals:
            reason = validate_action(action, self.svc_meta)
            if reason is not None:
                event["schema_rejected"] += 1
                event["schema_errors"].append(reason)
                continue
            if action.kind == "noop":
                continue
            action = estimate_action(action, ctx, incident)
            self.risk.score(action, ctx, incident)
            if not isfinite(action.utility):
                raise ValueError("Canonical proposal scoring produced a non-finite utility")
            preconditions = self._preconditions(action, tel)
            if action.kind == "set_worker_concurrency":
                preconditions = preconditions and self.svc_meta[action.target]["is_async"]
            if action.kind == "scale_stateless":
                preconditions = preconditions and not self.svc_meta[action.target]["is_async"]
            reference = self.gate.decide(
                action, preconditions_ok=preconditions,
                reversible=action.meta()["irreversibility"] < 0.5,
                stale=action.target in ctx.stale_services,
            )
            audit = {
                "incident": incident.slo_id, "kind": action.kind, "target": action.target,
                "params": action.params, "utility": action.utility, "risk": action.risk,
                "policy_route": reference, "preconditions_ok": preconditions,
                "selected": False,
            }
            event["candidates"].append(audit)
            ranked.append((action, audit))

        ranked.sort(key=lambda pair: pair[0].utility, reverse=True)
        records = []
        if self.gate_enabled:
            withheld = next((pair for pair in ranked if pair[1]["policy_route"] != "automate"), None)
            if withheld:
                action, audit = withheld
                records.append(self._record(tel, ctx, incident, action, audit, False,
                                            "routed for human review"))
        chosen = next((
            pair for pair in ranked
            if pair[0].target not in self._pending
            and (not self.gate_enabled or pair[1]["policy_route"] == "automate")
        ), None)
        if chosen is None:
            return records

        action, audit = chosen
        audit["selected"] = True
        if not self.gate_enabled:
            action.decision = "unconstrained"
        executed = self.b.apply(action)
        record = self._record(tel, ctx, incident, action, audit, executed.ok, executed.detail)
        records.append(record)
        if executed.ok:
            self._pending[action.target] = {
                "slo_id": incident.slo_id, "target": action.target, "before": tel,
                "undo_token": executed.undo_token, "record": record,
            }
        return records

    def _record(self, tel, ctx, incident, action, audit, executed, detail):
        record = self._mk_rec(tel, incident, action, executed=executed, detail=detail, ctx=ctx)
        record.update(params=action.params, policy_route=audit["policy_route"],
                      preconditions_ok=audit["preconditions_ok"], selected=audit["selected"])
        return record
