"""Summarize matched simulation runs without pooling unmatched seeds."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
from random import Random
from statistics import mean

METRICS = {
    'slo_violation_rate': ('SLO violation (%)', 100),
    'fe_p95_ms': ('Frontend p95 (ms)', 1),
    'unsafe_rate': ('Unsafe-action proxy (%)', 100),
    'cost_proxy': ('Resource cost proxy', 1),
    'human_reviews': ('Human reviews per trial', 1),
}

def main():
    cli = argparse.ArgumentParser()
    cli.add_argument('results', type=Path)
    args = cli.parse_args()
    pairs = defaultdict(dict)
    with args.results.open(newline='') as data:
        for row in csv.DictReader(data):
            pair = pairs[row['scenario'], row['seed']]
            if row['controller'] in pair:
                raise ValueError('Duplicate scenario, seed and controller')
            pair[row['controller']] = row
    if not pairs or any(set(pair) != {'proposed', 'ranked'} for pair in pairs.values()):
        raise ValueError('Both controllers must be present in every matched pair')
    by_scenario = defaultdict(list)
    for (scenario, _), pair in pairs.items():
        by_scenario[scenario].append(pair)
    print(f'{len(pairs)} matched pairs across {len(by_scenario)} scenarios')
    print('| Metric | Rule-based | Gemini-ranked | Gemini − rule | Paired 95% interval |')
    print('|---|---:|---:|---:|---:|')
    for metric, (label, scale) in METRICS.items():
        baseline = []
        ranked = []
        groups = []
        for trials in by_scenario.values():
            a = [float(pair['proposed'][metric]) * scale for pair in trials]
            b = [float(pair['ranked'][metric]) * scale for pair in trials]
            baseline.append(mean(a))
            ranked.append(mean(b))
            groups.append([y - x for x, y in zip(a, b)])
        interval = '—'
        if min(map(len, groups)) > 1:
            rng = Random(0)
            differences = sorted(mean(mean(rng.choices(group, k=len(group))) for group in groups)
                                 for _ in range(5000))
            interval = f'[{differences[125]:.3f}, {differences[4874]:.3f}]'
        print(f'| {label} | {mean(baseline):.3f} | {mean(ranked):.3f} | '
              f'{mean(ranked)-mean(baseline):+.3f} | {interval} |')

if __name__ == '__main__':
    main()
