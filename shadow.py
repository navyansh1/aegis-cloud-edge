"""Compare model and utility choices on fixed baseline decision points."""
import argparse
import json
import os
import time
from urllib.error import HTTPError, URLError
from pathlib import Path
from urllib.request import Request, urlopen
import yaml
from compare import describe, INSTRUCTIONS
from controller.controller import ProposedController
from experiments.run import CFG, CONTROLLERS, run_trial

def cases():
    if os.environ.get('PYTHONHASHSEED') != '6':
        raise SystemExit('Run with PYTHONHASHSEED=6')
    matrix = yaml.safe_load((Path(CFG)/'scenarios.yaml').read_text())['scenarios']
    records = []
    seen = set()
    class CapturingController(ProposedController):
        def select_action(self, actions, ctx, incident):
            baseline = super().select_action(actions, ctx, incident)
            if len(actions) > 1:
                state = describe(ctx, incident, actions)
                canonical = json.dumps(state, sort_keys=True)
                if canonical not in seen and len(records) < limit:
                    seen.add(canonical)
                    records.append(dict(scenario=scenario, seed=seed, tick=ctx.t,
                                        state=state, baseline=actions.index(baseline)))
            return baseline

    CONTROLLERS['capture'] = CapturingController
    for scenario in matrix:
        limit = len(records) + 2
        seen.clear()
        for seed in range(25):
            run_trial(scenario, 'capture', seed)
            if len(records) == limit:
                break
    return records

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--sample-only', action='store_true')
    parser.add_argument('--model', default='gemini-3.1-flash-lite')
    args = parser.parse_args()
    sample = cases()
    if args.sample_only:
        print(len(sample))
        return
    prompt = (INSTRUCTIONS.split('Return only')[0] + 'Rank each sample independently. '
              'Return a JSON array of integers in input order, with exactly one index per sample. '
              'Indices start at zero.\n' + json.dumps([r['state'] for r in sample], separators=(',', ':')))
    request = Request(
        'https://generativelanguage.googleapis.com/v1beta/models/' + args.model + ':generateContent',
        data=json.dumps(dict(contents=[dict(parts=[dict(text=prompt)])],
                             generationConfig=dict(temperature=0, maxOutputTokens=256,
                                                   responseMimeType='application/json',
                                                   thinkingConfig={'thinkingLevel':'MINIMAL'}))).encode(),
        headers={'Content-Type':'application/json','x-goog-api-key':os.environ['GEMINI_API_KEY']})
    for attempt in range(4):
        try:
            with urlopen(request, timeout=30) as response:
                reply = json.load(response)
            break
        except HTTPError as error:
            body = error.read().decode(errors='replace')
            if error.code not in (500, 502, 503, 504) or attempt == 3:
                raise SystemExit(f'Gemini HTTP {error.code}: {body[:450]}') from None
            print(f'Gemini HTTP {error.code}; retrying the batch', flush=True)
        except (TimeoutError, URLError):
            if attempt == 3:
                raise SystemExit('Gemini batch request timed out') from None
            print('Gemini batch connection interrupted; retrying', flush=True)
        time.sleep(2 ** (attempt + 1))
    parts = reply['candidates'][0]['content']['parts']
    indices = json.loads(''.join(part.get('text','') for part in parts if not part.get('thought')))
    if len(indices) != len(sample):
        raise ValueError('Gemini returned the wrong number of action indices')
    for record, index in zip(sample, indices):
        if type(index) is not int or not 0 <= index < len(record['state']['actions']):
            raise ValueError('Gemini returned an invalid action index')
        record['gemini'] = index
    artifact = dict(model=reply.get('modelVersion'), usage=reply.get('usageMetadata'),
                    response_id=reply.get('responseId'), prompt=prompt, records=sample)
    Path('shadow_results.json').write_text(json.dumps(artifact, indent=2)+'\n')
    differences = sum(record['baseline'] != record['gemini'] for record in sample)
    print(f'{differences}/{len(sample)} selections differed across {len({r["scenario"] for r in sample})} scenarios.')

if __name__ == '__main__':
    main()
