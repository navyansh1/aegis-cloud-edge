"""Paired simulation. The model chooses among policy-permitted alternatives."""
import argparse
import csv
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock
import yaml
from experiments.run import CFG, CONTROLLERS, run_trial
from controller.controller import ProposedController

INSTRUCTIONS = """Choose one permitted action to restore the indicated service objective.
Prefer relieving overloaded dependencies and recovering unhealthy services.
Consider expected benefit, cost, and risk. Utilization bands are low (<0.6),
moderate (<0.85), busy (<1), overloaded (>=1). Return only the zero-based
integer index of your choice in the actions array."""

def describe(ctx, incident, actions):
    choices = []
    for a in actions:
        target = ctx.telemetry.get(a.target)
        band = sum(target.utilization >= threshold for threshold in (0.6, 0.85, 1))
        choices.append(dict(kind=a.kind, target=a.target, healthy=target.healthy,
                            utilization=['low','moderate','busy','overloaded'][band],
                            benefit=round(a.predicted_slo_benefit,1),
                            cost=round(a.predicted_cost,2), risk=round(a.risk,1)))
    return dict(objective=incident.slo_id, threatened_only=incident.predicted, actions=choices)

class DecisionLog:
    def __init__(self, directory, model, choose=None):
        self.directory = directory
        self.directory.mkdir(parents=True, exist_ok=True)
        self.model = model
        self.choose = choose
        self.decisions = 0
        self.unique = set()
        self.changes = 0
        self.lock = Lock()
        self.prompt_locks = {}

    def select(self, actions, ctx, incident):
        baseline = max(actions, key=lambda a: a.utility)
        if len(actions) == 1:
            return baseline
        state = describe(ctx, incident, actions)
        request = dict(model=self.model, instruction=INSTRUCTIONS, state=state)
        key = hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()
        with self.lock:
            self.decisions += 1
            self.unique.add(key)
            prompt_lock = self.prompt_locks.setdefault(key, Lock())
        if self.choose is None:
            return baseline
        with prompt_lock:
            index = self.resolve(key, request, len(actions))
        with self.lock:
            self.changes += int(actions[index] is not baseline)
        return actions[index]

    def resolve(self, key, request, action_count):
        path = self.directory / (key + '.json')
        cached = path.exists()
        if cached:
            record = json.loads(path.read_text())
            if record['request'] != request:
                raise ValueError('Decision cache mismatch')
        else:
            record = dict(request=request, response=self.choose(request))
        index = record['response']['index']
        if type(index) is not int or not 0 <= index < action_count:
            raise ValueError('Invalid model selection')
        if not cached:
            tmp = path.with_suffix('.tmp')
            tmp.write_text(json.dumps(record, indent=2))
            tmp.replace(path)
        return index

def evaluate(log, seeds, output, workers=1):
    class RankedController(ProposedController):
        def select_action(self, autos, ctx, incident):
            return log.select(autos, ctx, incident)

    CONTROLLERS['ranked'] = RankedController
    scenarios = yaml.safe_load((Path(CFG)/'scenarios.yaml').read_text())['scenarios']
    def run_pair(case):
        scenario, seed = case
        base = run_trial(scenario, 'proposed', seed)
        ranked = run_trial(scenario, 'ranked', seed)
        if log.choose is None:
            assert all(base[k] == ranked[k] for k in base if k != 'controller')
        return base, ranked

    rows = []
    checkpoint = output.with_name(output.name + '.partial') if output else None
    cases = [(scenario, seed) for scenario in scenarios for seed in range(seeds)]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for index, pair in enumerate(pool.map(run_pair, cases), 1):
            rows.extend(pair)
            if index % seeds == 0:
                if checkpoint is not None:
                    with checkpoint.open('w', newline='') as f:
                        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                        writer.writeheader()
                        writer.writerows(rows)
                print(pair[0]['scenario'], 'completed', seeds, 'pairs', flush=True)
    if checkpoint is not None:
        checkpoint.replace(output)
    print('Eligible choices:', log.decisions, '| distinct prompts:', len(log.unique))
    print('Actions differing from utility ranking:',log.changes)
    return rows

if __name__ == '__main__':
    if os.environ.get('PYTHONHASHSEED') != '6':
        raise SystemExit('Run with PYTHONHASHSEED=6')
    parser = argparse.ArgumentParser()
    parser.add_argument('--seeds',type=int,default=25)
    args = parser.parse_args()
    evaluate(DecisionLog(Path('cache'),'offline-estimate'),args.seeds,None)
