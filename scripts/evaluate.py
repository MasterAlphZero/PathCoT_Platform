"""Run the same fixed image/question set through three inference variants.

Input JSONL: id, image (path relative to manifest), question, answer (A/B/C/D).
Only real model calls are accepted. Missing predictions are counted as incorrect.
"""
import argparse
import base64
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import statistics
import time

import requests


def extract_letter(text, allowed='ABCD'):
    value = text.strip()
    letters = re.escape(''.join(allowed))
    match = re.match(
        rf'^(?:(?:Answer|答案|回答)\s*[:：]\s*)?[\(（]?([{letters}])[\)）.、:：\s]|^([{letters}])$',
        value, re.I,
    )
    return (match[1] or match[2]).upper() if match else None


def main():
    p = argparse.ArgumentParser()
    p.add_argument('manifest', type=Path)
    p.add_argument('--url', default='http://127.0.0.1:5000')
    p.add_argument('--output', type=Path, default=Path('output/evaluation'))
    p.add_argument('--variant', action='append', choices=('direct', 'no_checker', 'full'),
                   help='Run selected variants. Default: all three.')
    args = p.parse_args()
    records = [json.loads(line) for line in args.manifest.read_text(encoding='utf-8-sig').splitlines() if line.strip()]
    if not records or len({r['id'] for r in records}) != len(records):
        raise ValueError('Manifest must be nonempty with unique IDs.')
    for row in records:
        if row.get('answer') not in ('A', 'B', 'C', 'D'):
            raise ValueError('This evaluator requires manually verified A-D answers.')
    args.output.mkdir(parents=True, exist_ok=True)
    all_summary = {}
    for variant in dict.fromkeys(args.variant or ('direct', 'no_checker', 'full')):
        results = []
        with (args.output / f'{variant}.jsonl').open('w', encoding='utf-8') as output:
            for row in records:
                started = time.perf_counter()
                image_path = (args.manifest.parent / row['image']).resolve()
                payload = {'image': base64.b64encode(image_path.read_bytes()).decode(),
                           'question': row['question'],
                           'mode': 'model', 'variant': variant}
                result = {'id': row['id'], 'reference': row['answer'], 'variant': variant}
                try:
                    response = requests.post(args.url + '/api/chat', json=payload, timeout=3600)
                    response.raise_for_status()
                    model = response.json()['result']
                    if model['mode'] != 'model':
                        raise ValueError('Refusing demo output')
                    result.update(output=model, prediction=extract_letter(model['answer']))
                except (requests.RequestException, ValueError, KeyError) as exc:
                    result.update(error=str(exc), prediction=None)
                result['wall_seconds'] = round(time.perf_counter() - started, 3)
                result['correct'] = result['prediction'] == row['answer']
                output.write(json.dumps(result, ensure_ascii=False) + '\n')
                output.flush()
                results.append(result)
                print(variant, row['id'], result['prediction'], flush=True)
        successful = [r for r in results if 'error' not in r]
        all_summary[variant] = {'n': len(results), 'completed': len(successful),
            'correct': sum(r['correct'] for r in results),
            'accuracy_all': sum(r['correct'] for r in results) / len(results),
            'mean_wall_seconds_all': statistics.mean(r['wall_seconds'] for r in results),
            'successful_latency_mean': statistics.mean(r['wall_seconds'] for r in successful) if successful else None}
    report = {'created_at': datetime.now(timezone.utc).isoformat(), 'manifest': str(args.manifest),
              'results': all_summary, 'note': 'Small local examples are smoke tests, not a benchmark.'}
    (args.output / 'summary.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
