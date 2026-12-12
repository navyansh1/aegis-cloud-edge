"""Native catalog tool calls for the simulated controller."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from .catalog import ACTION_CATALOG, Action

TOOL = 'propose_actions'
MAX_PER_INCIDENT = 2
ACTION_FIELDS = {
    'scale_stateless': {'delta'},
    'set_worker_concurrency': {'value'},
    'reroute_traffic': {'pct'},
    'replicate_edge': set(),
    'restart_instance': set(),
    'shed_load': {'pct', 'priority'},
}
INSTRUCTION = (
    'You are selecting recovery proposals for a simulated cloud-edge application. '
    'Issue exactly one propose_actions tool call. Propose zero to two actions per incident '
    'using its zero-based incident index and a known service as target. Provide only the '
    'operands required by that action. Use an empty proposals array when no supported '
    'action is appropriate. Attend to utilization, dependency health, stale telemetry '
    'and replica limits. Critical services are frontend, checkout and cart. '
    'Utilization bands are low (<0.60), moderate (<0.85), busy (<1.0), overloaded (>=1.0). '
    'Prefer actions addressing a plausible bottleneck or failure. Never invent services '
    'or operands. The simulator checks operational policy separately.'
)
DESCRIPTION = (
    'Propose bounded catalog actions. scale_stateless increases replicas using integral '
    'delta (1–6), set_worker_concurrency sets concurrency using value (0.5–32), '
    'reroute_traffic uses pct (0 < pct <= 0.5), replicate_edge and restart_instance '
    'take no operands, and shed_load uses pct (0 < pct <= 0.5) and priority (low or high).'
)
RETRYABLE_HTTP = {408, 429, 500, 502, 503, 504}


class PlannerUnavailable(RuntimeError):
    """The simulation needs a model response that was not recorded."""


@dataclass
class ProposalBatch:
    actions: dict[int, list[Action]] = field(default_factory=dict)
    tool_calls: int = 0
    proposals: int = 0
    schema_rejected: int = 0
    invalid_batches: int = 0
    latency_ms: float = 0.0
    request_latency_ms: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    attempts: int = 0
    error: str | None = None
    cache_hit: bool = False
    cache_key: str = ''
    schema_errors: list[str] = field(default_factory=list)


def _number(value):
    return type(value) is int or (type(value) is float and math.isfinite(value))


def _integer(value):
    return _number(value) and value % 1 == 0


def validate_action(action: Action, svc_meta) -> str | None:
    """Check the action contract without evaluating operational eligibility."""
    kind = action.kind
    if not isinstance(action.params, dict):
        return 'parameters must be an object'
    if kind == 'noop':
        return None if not action.target and not action.params else 'noop has no operands'
    if not isinstance(kind, str) or kind not in ACTION_FIELDS or kind not in ACTION_CATALOG:
        return 'unknown action kind'
    if not isinstance(action.target, str) or action.target not in svc_meta:
        return 'unknown target service'
    if set(action.params) != ACTION_FIELDS[kind]:
        return 'missing or extra operands'
    if kind == 'scale_stateless':
        delta = action.params['delta']
        if not _integer(delta) or not 1 <= delta <= 6:
            return 'replica delta must be an integer from 1 to 6'
    if kind == 'set_worker_concurrency':
        concurrency = action.params['value']
        if not _number(concurrency) or not 0.5 <= concurrency <= 32:
            return 'concurrency must be between 0.5 and 32'
    if kind in {'reroute_traffic', 'shed_load'}:
        fraction = action.params['pct']
        if not _number(fraction) or not 0 < fraction <= 0.5:
            return 'fraction must be greater than zero and at most 0.5'
    if kind == 'shed_load' and action.params['priority'] not in ('low', 'high'):
        return 'priority must be low or high'
    return None


def estimate_action(action: Action, ctx, incident) -> Action:
    """Apply the same deterministic estimates to proposals from either planner."""
    sm = ctx.telemetry.get(action.target)
    utilization = sm.utilization if sm else 0.0
    degraded = bool(sm and (not sm.healthy or sm.success_rate < 0.95))
    scale_benefit = min(0.7, utilization - 0.55) if utilization > 0.6 else 0.1
    estimates = {
        'scale_stateless': (scale_benefit, 0.30, incident.confidence),
        'replicate_edge': (0.8 * scale_benefit, 0.35, 0.9 * incident.confidence),
        'set_worker_concurrency': (max(0.1, min(0.7, utilization - 0.5)), 0.20,
                                   incident.confidence),
        'reroute_traffic': (0.45 if degraded else 0.08, 0.25, 0.72),
        'restart_instance': (0.30 if degraded else 0.08, 0.15, 0.60),
        'shed_load': (0.50 if utilization > 1.1 else 0.05, 0.10, 0.65),
        'noop': (0.0, 0.0, incident.confidence),
    }
    action.predicted_slo_benefit, action.predicted_cost, action.confidence = estimates[action.kind]
    return action


def _state(ctx, incidents, svc_meta):
    services = {}
    for service, sm in sorted(ctx.telemetry.services.items()):
        meta = svc_meta[service]
        utilization = ('low', 'moderate', 'busy', 'overloaded')[
            sum(sm.utilization >= b for b in (0.60, 0.85, 1.0))]
        services[service] = {
            'u': utilization,
            'degraded': not sm.healthy or sm.success_rate < 0.95,
            'stale': service in ctx.stale_services,
            'can_scale': sm.replicas < meta.get('max_replicas', 99),
            'edge_eligible': bool(meta.get('edge_eligible', False)),
            'worker': bool(meta.get('is_async', False)),
        }
    return {
        'incidents': [{'service': i.service, 'slo': i.slo_id, 'predicted': i.predicted}
                      for i in incidents],
        'services': services,
        'dependencies': {k: sorted(v) for k, v in sorted(ctx.graph.items())},
    }


def _request_body(state, incident_count, services):
    proposal = {
        'type': 'OBJECT',
        'required': ['incident_index', 'kind', 'target'],
        'properties': {
            'incident_index': {'type': 'INTEGER'},
            'kind': {'type': 'STRING', 'enum': list(ACTION_FIELDS)},
            'target': {'type': 'STRING', 'enum': sorted(services)},
            'delta': {'type': 'INTEGER'},
            'value': {'type': 'NUMBER'},
            'pct': {'type': 'NUMBER'},
            'priority': {'type': 'STRING', 'enum': ['low', 'high']},
        },
    }
    return {
        'systemInstruction': {'parts': [{'text': INSTRUCTION}]},
        'contents': [{'role': 'user', 'parts': [
            {'text': json.dumps(state, sort_keys=True, separators=(',', ':'))}]}],
        'tools': [{'functionDeclarations': [{
            'name': TOOL,
            'description': DESCRIPTION,
            'parameters': {
                'type': 'OBJECT',
                'required': ['proposals'],
                'properties': {
                    'proposals': {'type': 'ARRAY', 'items': proposal,
                                  'maxItems': incident_count * MAX_PER_INCIDENT},
                },
            },
        }]}],
        'toolConfig': {'functionCallingConfig': {'mode': 'ANY', 'allowedFunctionNames': [TOOL]}},
        'generationConfig': {
            'temperature': 0,
            'maxOutputTokens': 384,
            'thinkingConfig': {'thinkingLevel': 'MINIMAL'},
        },
    }


def decode_proposals(response, ctx, incidents, svc_meta) -> ProposalBatch:
    """Decode native tool outputs, keeping shape errors separate from policy."""
    batch = ProposalBatch(actions={i: [] for i in range(len(incidents))})
    if not isinstance(response, dict):
        batch.error = 'provider_malformed_response'
        return batch
    usage = response.get('usageMetadata') or {}
    batch.input_tokens = usage.get('promptTokenCount', 0)
    batch.output_tokens = usage.get('candidatesTokenCount', 0) + usage.get('thoughtsTokenCount', 0)
    candidates = response.get('candidates') or []
    content = candidates[0].get('content') or {} if candidates else {}
    parts = content.get('parts') or []
    calls = [part['functionCall'] for part in parts
             if isinstance(part, dict) and 'functionCall' in part]
    batch.tool_calls = len(calls)
    if not calls:
        batch.error = 'provider_no_tool_call'
        return batch
    if len(calls) != 1 or not isinstance(calls[0], dict) or calls[0].get('name') != TOOL:
        batch.invalid_batches = 1
        batch.schema_errors.append('expected exactly one catalog proposal tool call')
        return batch
    args = calls[0].get('args')
    if not isinstance(args, dict) or set(args) != {'proposals'} or not isinstance(args['proposals'], list):
        batch.invalid_batches = 1
        batch.schema_errors.append('tool arguments must contain only a proposals array')
        return batch
    for item in args['proposals']:
        batch.proposals += 1
        reason, index, action = _decode_action(item, len(incidents), svc_meta)
        if reason is None and len(batch.actions[index]) >= MAX_PER_INCIDENT:
            reason = 'excess proposals for this incident'
        if reason is not None:
            batch.schema_rejected += 1
            batch.schema_errors.append(reason)
            continue
        batch.actions[index].append(estimate_action(action, ctx, incidents[index]))
    return batch


def _decode_action(item, incident_count, svc_meta):
    if not isinstance(item, dict) or not {'incident_index', 'kind', 'target'} <= item.keys():
        return 'missing incident, action or target', None, None
    index, kind, target = item['incident_index'], item['kind'], item['target']
    if not _integer(index) or not 0 <= index < incident_count:
        return 'incident index out of range', None, None
    if not isinstance(kind, str) or kind not in ACTION_FIELDS:
        return 'unknown action kind', None, None
    params = {k: v for k, v in item.items() if k not in ('incident_index', 'kind', 'target')}
    action = Action(kind, target, params)
    reason = validate_action(action, svc_meta)
    if not reason and kind == 'scale_stateless':
        action.params['delta'] = int(action.params['delta'])
    return reason, int(index), action


class GeminiPlanner:
    def __init__(self, model, cache_dir, *, api_key=None, max_calls=0, timeout=18.0, retries=2, min_request_interval=0.0):
        if re.fullmatch(r'[a-z0-9][a-z0-9._-]+', model) is None:
            raise ValueError('invalid Gemini model name')
        if max_calls < 0 or retries < 0 or timeout <= 0 or min_request_interval < 0:
            raise ValueError('invalid Gemini request limits')
        self.model = model
        self.cache_dir = Path(cache_dir)
        self.api_key = api_key
        self.max_calls = max_calls
        self.timeout = timeout
        self.retries = retries
        self.live_attempts = 0
        self._lock = Lock()
        self._per_key = {}
        self.min_request_interval = min_request_interval
        self._next_request = 0.0

    def propose(self, ctx, incidents, svc_meta) -> ProposalBatch:
        if not incidents:
            return ProposalBatch()
        body = _request_body(_state(ctx, incidents, svc_meta), len(incidents), svc_meta)
        payload = json.dumps(body, sort_keys=True, separators=(',', ':'))
        key = hashlib.sha256((self.model + '\n' + payload).encode()).hexdigest()
        path = self.cache_dir / (key + '.json')
        with self._lock:
            key_lock = self._per_key.setdefault(key, Lock())
        with key_lock:
            cache_hit = path.exists()
            if cache_hit:
                record = json.loads(path.read_text())
                if record['request'] != body or record['model'] != self.model:
                    raise ValueError('cached request does not match its key')
            else:
                record = self._fetch(body, payload)
                self.cache_dir.mkdir(parents=True, exist_ok=True)
                with NamedTemporaryFile(mode='w', dir=self.cache_dir, delete=False) as stream:
                    json.dump(record, stream, indent=2)
                Path(stream.name).replace(path)
        batch = decode_proposals(record['response'], ctx, incidents, svc_meta)
        batch.cache_hit = cache_hit
        batch.cache_key = key
        batch.latency_ms = record['decision_ms']
        batch.request_latency_ms = record['request_ms']
        batch.attempts = record['attempts']
        return batch

    def _fetch(self, body, payload):
        key = self.api_key or os.environ.get('GEMINI_API_KEY')
        if self.max_calls == 0:
            raise PlannerUnavailable('Offline replay is missing a saved tool response')
        if not key:
            raise PlannerUnavailable('Set GEMINI_API_KEY for live planner calls')
        url = ('https://generativelanguage.googleapis.com/v1beta/models/'
               f'{self.model}:generateContent')
        request = Request(url, data=payload.encode(),
                          headers={'Content-Type': 'application/json', 'x-goog-api-key': key})
        started = time.perf_counter()
        pacing_seconds = 0.0
        for attempt in range(1, self.retries + 2):
            with self._lock:
                if self.live_attempts >= self.max_calls:
                    raise PlannerUnavailable('Gemini request limit reached; saved responses can be replayed')
                self.live_attempts += 1
                now = time.perf_counter()
                delay = max(0.0, self._next_request - now)
                self._next_request = now + delay + self.min_request_interval
            if delay:
                before_wait = time.perf_counter()
                time.sleep(delay)
                pacing_seconds += time.perf_counter() - before_wait
            request_started = time.perf_counter()
            try:
                with urlopen(request, timeout=self.timeout) as stream:
                    response = json.load(stream)
                completed = time.perf_counter()
                return {
                    'model': self.model, 'request': body, 'response': response,
                    'decision_ms': 1000 * (completed - started - pacing_seconds),
                    'request_ms': 1000 * (completed - request_started), 'attempts': attempt,
                }
            except HTTPError as exc:
                detail = exc.read().decode(errors='replace').replace(key, '[redacted]')[:500]
                status = exc.code
                wait = exc.headers.get('Retry-After', '')
                if status not in RETRYABLE_HTTP or attempt > self.retries:
                    raise PlannerUnavailable(f'Gemini HTTP {status}: {detail}') from None
            except (TimeoutError, URLError, OSError) as exc:
                if attempt > self.retries:
                    raise PlannerUnavailable(f'Gemini connection unavailable: {type(exc).__name__}') from None
                wait = ''
            time.sleep(max(2 ** attempt, min(int(wait), 30) if wait.isdecimal() else 0))
        raise AssertionError('retry loop exhausted')
