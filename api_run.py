"""Run an API-ranked simulation or replay the saved model decisions."""
import argparse
import json
import os
import time
import re
from urllib.error import HTTPError, URLError
from pathlib import Path
from threading import Lock
from urllib.request import Request, urlopen
from compare import DecisionLog, evaluate

ENDPOINTS = {
    'openai': 'https://api.openai.com/v1/chat/completions',
    'gemini': 'https://generativelanguage.googleapis.com/v1beta/openai/chat/completions',
}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--provider', choices=ENDPOINTS, required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--max-calls', type=int, default=0)
    parser.add_argument('--seeds', type=int, default=25)
    parser.add_argument('--output', type=Path, default=Path('paired_results.csv'))
    parser.add_argument('--workers', type=int, choices=(1, 2, 3), default=1)
    args = parser.parse_args()
    if os.environ.get('PYTHONHASHSEED') != '6':
        raise SystemExit('Run with PYTHONHASHSEED=6')
    if not 1 <= args.seeds <= 25:
        raise SystemExit('Use between 1 and 25 seeds')
    calls = 0
    call_lock = Lock()
    def choose(prompt):
        nonlocal calls
        if calls >= args.max_calls:
            raise SystemExit('Call limit reached or replay cache missing a model decision.')
        secret = os.environ[args.provider.upper()+'_API_KEY']
        body = dict(model=args.model, messages=[
            dict(role='system',content=prompt['instruction']),
            dict(role='user',content=json.dumps(prompt['state'],sort_keys=True))])
        if args.provider == 'openai':
            body['max_completion_tokens'] = 32
        else:
            body['max_tokens'] = 32
        request = Request(ENDPOINTS[args.provider],data=json.dumps(body).encode(),
                          headers={'Content-Type':'application/json','Authorization':'Bearer '+secret})
        for attempt in range(5):
            with call_lock:
                if calls >= args.max_calls:
                    raise SystemExit('Call limit reached. Saved decisions can be replayed.')
                calls += 1
            try:
                with urlopen(request, timeout=30) as response:
                    result = json.load(response)
                break
            except HTTPError as error:
                message = error.read().decode(errors='replace').replace(secret, '[redacted]')
                if error.code not in (429, 500, 502, 503, 504) or attempt == 4:
                    raise SystemExit(f'API HTTP {error.code}: {message[:900]}') from None
                retry_after = error.headers.get('Retry-After', '')
                delay = int(retry_after) if retry_after.isdecimal() else 2 ** (attempt + 1)
                match = re.search(r'retry in ([0-9.]+)s', message, re.IGNORECASE)
                if match:
                    delay = max(delay, int(float(match[1])) + 1)
                if delay > 60 or 'perday' in message.lower():
                    raise SystemExit(f'Gemini quota exhausted: {message[:900]}') from None
                print(f'API HTTP {error.code}, retrying in {delay}s', flush=True)
                time.sleep(delay)
            except (TimeoutError, URLError) as error:
                if attempt == 4:
                    raise SystemExit(f'API connection failed: {error.reason if isinstance(error, URLError) else error}') from None
                delay = 2 ** (attempt + 1)
                print(f'API connection interrupted, retrying in {delay}s', flush=True)
                time.sleep(delay)
        answer = result['choices'][0]['message']['content'].strip()
        if not answer.isdecimal():
            raise ValueError('Expected an integer decision from the model')
        return dict(index=int(answer),raw=answer,model=result.get('model'),
                    usage=result.get('usage'),response_id=result.get('id'))

    log = DecisionLog(Path('decisions')/args.provider,args.model,choose)
    evaluate(log, args.seeds, args.output, workers=args.workers)
    print('New API calls:', calls)

if __name__ == '__main__':
    main()
