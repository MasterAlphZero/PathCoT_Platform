"""Evaluate the course PathCoT on an authorized local PathMMU release."""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import statistics
from string import ascii_uppercase
import time

import requests

from scripts.evaluate import extract_letter

ROOT = Path(__file__).resolve().parents[1]
EXPECTED = {
    'test_tiny': {'PubMed': 281, 'EduContent': 255, 'Atlas': 208, 'PathCLS': 177},
    'test': {'PubMed': 2787, 'EduContent': 1683, 'Atlas': 799, 'PathCLS': 1632},
}


def load_dataset(directory, split, subsets=None):
    annotation_file = directory / 'data.json'
    if not annotation_file.is_file():
        raise ValueError(f'Missing {annotation_file}. Obtain the authorized PathMMU release first.')
    annotation_bytes = annotation_file.read_bytes()
    data = json.loads(annotation_bytes.decode('utf-8-sig'))
    image_root = (directory / 'images').resolve()
    samples, missing = [], {}
    selected = subsets or EXPECTED[split]
    for subset, count in EXPECTED[split].items():
        if subset not in selected:
            continue
        rows = data.get(subset, {}).get(split)
        if not isinstance(rows, list) or len(rows) != count:
            actual = len(rows) if isinstance(rows, list) else 'missing'
            raise ValueError(f'{subset}/{split}: paper reports {count} questions, this release has {actual}.')
        for number, row in enumerate(rows):
            identifier = f'{subset}:{number}'
            question, options = row['question'], row['options']
            if not isinstance(options, list) or not 2 <= len(options) <= len(ascii_uppercase):
                raise ValueError(f'{identifier}: invalid number of options.')
            allowed = ascii_uppercase[:len(options)]
            letters = [extract_letter(option, allowed) for option in options]
            answer = extract_letter(row['answer'], allowed)
            if letters != list(allowed) or answer not in letters:
                raise ValueError(f'{identifier}: the labelled options or answer are invalid.')
            image = (image_root / row['img']).resolve()
            if not image.is_relative_to(image_root):
                raise ValueError(f'{identifier}: image path is outside images/.')
            if not image.is_file():
                missing.setdefault(subset, set()).add(row['img'])
            samples.append({'id': identifier, 'subset': subset, 'question': '\n'.join([question, *options]),
                            'reference': answer, 'image': image, 'allowed': allowed})
    if missing:
        counts = ', '.join(f'{subset}={len(images)}' for subset, images in missing.items())
        raise ValueError(f'Required images are missing ({counts}). Check the official supplement instructions, or select complete subsets with --subset.')
    return samples, hashlib.sha256(annotation_bytes).hexdigest()


def run_request(session, url, sample):
    image = base64.b64encode(sample['image'].read_bytes()).decode('ascii')
    started = time.perf_counter()
    response = session.post(f'{url}/api/chat', json={'mode': 'model', 'variant': 'full',
                                'image': image, 'question': sample['question']}, timeout=(10, 3600))
    response.raise_for_status()
    result = response.json()['result']
    if result['mode'] != 'model' or result['variant'] != 'full':
        raise ValueError('Request did not return a full model result.')
    direct = next(stage['text'] for stage in result['stages'] if stage['key'] == 'direct')
    return {'id': sample['id'], 'subset': sample['subset'], 'reference': sample['reference'],
            'direct_prediction': extract_letter(direct, sample['allowed']),
            'prediction': extract_letter(result['answer'], sample['allowed']),
            'seconds': round(time.perf_counter() - started, 3), 'model_calls': result['model_calls'],
            'answer': result['answer'], 'stages': result['stages']}


def metrics(rows, expected):
    correct = sum(r['prediction'] == r['reference'] for r in rows)
    direct_correct = sum(r['direct_prediction'] == r['reference'] for r in rows)
    return {'expected': expected, 'completed': len(rows), 'correct': correct, 'direct_correct': direct_correct,
            'accuracy_pct': round(100 * correct / expected, 2) if len(rows) == expected else None,
            'direct_accuracy_pct': round(100 * direct_correct / expected, 2) if len(rows) == expected else None,
            'unparsed': sum(r['prediction'] is None for r in rows),
            'mean_seconds': round(statistics.mean(r['seconds'] for r in rows), 2) if rows else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', type=Path, help='Authorized release folder containing data.json and images/.')
    parser.add_argument('--split', choices=EXPECTED, default='test_tiny')
    parser.add_argument('--check-only', action='store_true')
    parser.add_argument('--subset', action='append', choices=tuple(EXPECTED['test_tiny']),
                        help='Evaluate a complete subset; repeat to select several. Default: all four.')
    parser.add_argument('--url', default='http://127.0.0.1:5000')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    try:
        samples, annotations_sha = load_dataset(args.dataset, args.split, args.subset)
    except (KeyError, OSError, ValueError) as exc:
        parser.error(str(exc))
    selected = {name: count for name, count in EXPECTED[args.split].items()
                if not args.subset or name in args.subset}
    print(f'{args.split}: {len(samples)} selected questions. {selected}', flush=True)
    if args.check_only:
        return
    url = args.url.rstrip('/')
    session = requests.Session()
    health_response = session.get(f'{url}/api/health', timeout=10)
    health_response.raise_for_status()
    health = health_response.json()
    if not health['model_ready']:
        parser.error('Start the local LLaVA worker and API before evaluation.')
    worker = session.get(f"{health['model_url']}/health", timeout=10)
    worker.raise_for_status()
    model_info = worker.json()
    source_hash = hashlib.sha256()
    for filename in ('backend/pipeline.py', 'method/PathCoT_prompt.py', 'scripts/model_server.py',
                     'app_server.py', 'scripts/evaluate.py', 'scripts/evaluate_pathmmu.py'):
        source_hash.update((ROOT / filename).read_bytes())
    protocol = {'split': args.split, 'annotations_sha256': annotations_sha, 'code_sha256': source_hash.hexdigest(),
                'model': model_info['model'], 'quantization': model_info['quantization'],
                'scoring': 'explicit leading option allowed by each item; unparsed responses are incorrect'}
    dest = args.output or ROOT / 'output' / 'pathmmu' / args.split
    dest.mkdir(parents=True, exist_ok=True)
    protocol_file, predictions = dest / 'protocol.json', dest / 'predictions.jsonl'
    if protocol_file.exists():
        if json.loads(protocol_file.read_text(encoding='utf-8')) != protocol:
            parser.error('The existing run has a different dataset, model, quantization or code. Choose another --output.')
    else:
        if predictions.exists():
            parser.error('Existing predictions lack a protocol record. Choose another --output.')
        protocol_file.write_text(json.dumps(protocol, indent=2), encoding='utf-8')
    rows = [json.loads(line) for line in predictions.read_text(encoding='utf-8').splitlines()] if predictions.exists() else []
    seen = {row['id'] for row in rows}
    expected = EXPECTED[args.split]
    all_ids = {f'{subset}:{number}' for subset, count in expected.items() for number in range(count)}
    if len(seen) != len(rows) or not seen.issubset(all_ids):
        parser.error('Invalid or duplicate IDs in predictions.jsonl.')

    def write_summary():
        scores = {name: metrics([row for row in rows if row['subset'] == name], count)
                  for name, count in expected.items()}
        scores['Overall'] = metrics(rows, sum(expected.values()))
        summary = {'protocol': protocol, 'scores': scores}
        temporary = dest / 'summary.tmp'
        temporary.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
        temporary.replace(dest / 'summary.json')

    try:
        with predictions.open('a', encoding='utf-8') as stream:
            for sample in samples:
                if sample['id'] in seen:
                    continue
                row = run_request(session, url, sample)
                stream.write(json.dumps(row, ensure_ascii=False) + '\n')
                stream.flush()
                rows.append(row)
                write_summary()
                print(f"{len(rows)}/{sum(expected.values())} {row['id']} {row['prediction']} {row['seconds']} s", flush=True)
    finally:
        write_summary()


if __name__ == '__main__':
    main()
