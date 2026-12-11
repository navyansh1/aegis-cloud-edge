"""Measure the effect of one cached model decision in a matching baseline state."""
import json
import os
from pathlib import Path
from compare import describe
from controller.controller import ProposedController
from experiments.run import CONTROLLERS, run_trial

def replay_case(record):
    applied = False
    class BranchController(ProposedController):
        def select_action(self, actions, ctx, incident):
            nonlocal applied
            if (not applied and ctx.t == record['tick']
                    and len(actions) > 1 and describe(ctx, incident, actions) == record['state']):
                applied = True
                return actions[record['gemini']]
            return super().select_action(actions, ctx, incident)

    CONTROLLERS['branch'] = BranchController
    baseline = run_trial(record['scenario'], 'proposed', record['seed'])
    branch = run_trial(record['scenario'], 'branch', record['seed'])
    if not applied:
        raise ValueError('Stored decision point did not occur in the simulation')
    return dict(scenario=record['scenario'], seed=record['seed'], tick=record['tick'],
                rule_action=record['state']['actions'][record['baseline']],
                model_action=record['state']['actions'][record['gemini']],
                baseline=baseline, branch=branch)

def main():
    if os.environ.get('PYTHONHASHSEED') != '6':
        raise SystemExit('Run with PYTHONHASHSEED=6')
    shadow = json.loads(Path('shadow_results.json').read_text())
    outcomes = [replay_case(r) for r in shadow['records'] if r['baseline'] != r['gemini']]
    Path('shadow_branch_results.json').write_text(json.dumps(outcomes, indent=2) + '\n')
    for r in outcomes:
        print(r['scenario'], r['tick'])
        for key in ('slo_violation_rate', 'fe_p95_ms', 'unsafe_rate', 'rollbacks', 'cost_proxy'):
            print(key, r['baseline'][key], r['branch'][key])
if __name__ == '__main__':
    main()
