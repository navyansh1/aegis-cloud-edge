"""Generate the GitHub Pages data file from a verified paired simulation CSV."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from random import Random
from statistics import mean

METRICS = (
    ('slo_violation_rate', 'SLO violation rate', 100, '%', 'pp'),
    ('fe_p95_ms', 'Average frontend p95', 1, 'ms', 'ms'),
    ('unsafe_rate', 'Unsafe-action proxy', 100, '%', 'pp'),
    ('cost_proxy', 'Resource cost proxy', 1, '', ''),
    ('human_reviews', 'Human reviews per trial', 1, '', ''),
)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--eligible', type=int)
    parser.add_argument('--different', type=int)
    parser.add_argument('--prompts', type=int)
    args = parser.parse_args()
    pairs = defaultdict(dict)
    with args.csv.open(newline='') as stream:
        for row in csv.DictReader(stream):
            trial = pairs[row['scenario'], int(row['seed'])]
            if row['controller'] in trial:
                raise ValueError('Duplicate controller within a matched pair')
            trial[row['controller']] = row
    if not pairs or any(set(trial) != {'proposed', 'ranked'} for trial in pairs.values()):
        raise ValueError('Each trial needs exactly one rule-based and one Gemini-ranked result.')
    by_scenario = defaultdict(list)
    for (scenario, _), trial in sorted(pairs.items()):
        by_scenario[scenario].append(trial)
    groups = list(by_scenario.values())
    sizes = set(map(len, groups))
    if len(sizes) != 1:
        raise ValueError('Each scenario needs the same number of matched seeds.')
    seeds = sizes.pop()
    outputs = []
    for key, label, scale, unit, delta_unit in METRICS:
        rule = [[float(trial['proposed'][key]) * scale for trial in g] for g in groups]
        model = [[float(trial['ranked'][key]) * scale for trial in g] for g in groups]
        interval = None
        if seeds > 1:
            deltas = [[b - a for a, b in zip(i, j)] for i, j in zip(rule, model)]
            rng = Random(0)
            boot = sorted(mean(mean(rng.choices(stratum, k=seeds)) for stratum in deltas)
                          for _ in range(5000))
            interval = [boot[125], boot[4874]]
        outputs.append(dict(label=label, unit=unit, deltaUnit=delta_unit,
                            rule=mean(map(mean, rule)), gemini=mean(map(mean, model)),
                            interval=interval))
    scenarios = []
    for key, trials in by_scenario.items():
        index, label = key.split('_', 1)
        data = dict(label=index + ' · ' + label.replace('_', ' ').capitalize())
        for side, controller in (('rule', 'proposed'), ('gemini', 'ranked')):
            data[side + 'Slo'] = 100 * mean(float(row[controller]['slo_violation_rate']) for row in trials)
            data[side + 'P95'] = mean(float(row[controller]['fe_p95_ms']) for row in trials)
        scenarios.append(data)
    counts = [args.eligible, args.different, args.prompts]
    if any(v is not None for v in counts) and not all(v is not None for v in counts):
        raise ValueError('Provide all three decision counts together.')
    report = dict(scope=dict(pairs=len(pairs), scenarioCount=len(groups), seedsPerScenario=seeds),
                  metrics=outputs, scenarios=scenarios)
    if seeds == 1:
        report['finding'] = ('The pilot used one seed per scenario. Its results show how the model '
                             'behaved in those simulations and give no estimate of variation across seeds.')
    else:
        report['finding'] = ('Differences compare Gemini with the rule-based controller on the same scenario '
                             'and seed. The intervals resample matched pairs within each scenario.')
    if all(v is not None for v in counts):
        report['decisionCounts'] = dict(eligible=args.eligible, different=args.different, prompts=args.prompts)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n')

if __name__ == '__main__':
    main()
