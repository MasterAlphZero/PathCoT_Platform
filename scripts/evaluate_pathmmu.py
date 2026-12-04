"""Evaluate the course PathCoT on an authorized local PathMMU release."""
import argparse
from collections import Counter
import hashlib
import json
from math import comb
import os
from pathlib import Path
from random import Random
import statistics
from string import ascii_uppercase
import time

from PIL import Image, ImageOps
import requests

from backend.expert_review import REVIEW_RULES, review
from backend.full_expert_review import EVIDENCE_LIMITS, full_review
from backend.pipeline import Pipeline, ModelUnavailable, evaluation_limits
from scripts.evaluate import extract_letter

ROOT = Path(__file__).resolve().parents[1]
RESTORED_REVIEWS = ('restored', 'restored_order_mean')
ALL_REVIEWS = ('candidate', *REVIEW_RULES, *RESTORED_REVIEWS)
EXPECTED = {
    'test_tiny': {'PubMed': 281, 'EduContent': 255, 'Atlas': 208, 'PathCLS': 177},
    'test': {'PubMed': 2787, 'EduContent': 1683, 'Atlas': 799, 'PathCLS': 1632},
    'val': {'PubMed': 233, 'EduContent': 146},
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
                            'reference': answer, 'image': image, 'image_id': image.relative_to(image_root).as_posix(),
                            'allowed': allowed})
    if missing:
        counts = ', '.join(f'{subset}={len(images)}' for subset, images in missing.items())
        raise ValueError(f'Required images are missing ({counts}). Check the official supplement instructions, or select complete subsets with --subset.')
    return samples, hashlib.sha256(annotation_bytes).hexdigest()


def development_sample(directory, samples, per_subset):
    data = json.loads((directory / 'data.json').read_text(encoding='utf-8-sig'))
    excluded = {Path(row['img']).as_posix() for group in data.values()
                for split in ('test', 'test_tiny') for row in group.get(split, [])}
    shuffled = samples.copy()
    Random(296121).shuffle(shuffled)
    chosen, counts = [], Counter()
    for sample in shuffled:
        name = sample['subset']
        if counts[name] < per_subset and sample['image_id'] not in excluded:
            chosen.append(sample)
            excluded.add(sample['image_id'])
            counts[name] += 1
    if counts != dict.fromkeys({sample['subset'] for sample in samples}, per_subset):
        raise ValueError('Insufficient separate development images.')
    return chosen


def run_question(pipeline, sample, procedure, answer_limit, *, record_ablations=False):
    started = time.perf_counter()
    with Image.open(sample['image']) as source:
        image = ImageOps.exif_transpose(source).convert('RGB')
    question, allowed = sample['question'], sample['allowed']
    if procedure in REVIEW_RULES:
        output = review(pipeline, image, question, answer_limit, procedure)
    elif procedure in RESTORED_REVIEWS:
        output = full_review(pipeline, image, question, answer_limit, procedure, record_ablations=record_ablations)
    else:
        result = pipeline.run(image, question, variant='full')
        direct = next(stage['text'] for stage in result['stages'] if stage['key'] == 'direct')
        output = {'direct_prediction': extract_letter(direct, allowed),
                  'prediction': extract_letter(result['answer'], allowed),
                  'model_calls': result['model_calls'], 'answer': result['answer'], 'stages': result['stages']}
    return {'id': sample['id'], 'subset': sample['subset'], 'reference': sample['reference'],
            'image_id': sample['image_id'], 'seconds': round(time.perf_counter() - started, 3), **output}


def mcnemar_exact(wins, losses):
    """Two-sided exact McNemar p-value for paired correctness labels."""
    discordant = wins + losses
    tail = sum(comb(discordant, k) for k in range(min(wins, losses) + 1))
    return min(1.0, (2 * tail) / (1 << discordant))


def image_paired_pvalue(rows, baseline):
    """Exact two-sided sign-flip test with shared images kept together."""
    if not rows or not all('image_id' in row for row in rows):
        return None
    changes = Counter()
    for row in rows:
        reference = row['reference']
        changes[row['image_id']] += (row['prediction'] == reference) - (row[baseline] == reference)
    observed = abs(sum(changes.values()))
    if observed == 0:
        return 1.0
    distribution = Counter({0: 1})
    for change in filter(None, changes.values()):
        next_distribution = Counter()
        for offset, multiplicity in distribution.items():
            next_distribution[offset + change] += multiplicity
            next_distribution[offset - change] += multiplicity
        distribution = next_distribution
    return sum(count for offset, count in distribution.items() if abs(offset) >= observed) / distribution.total()


def paired_metrics(rows, expected, baseline, *, group_by_image=False):
    wins = sum(r['prediction'] == r['reference'] != r[baseline] for r in rows)
    losses = sum(r[baseline] == r['reference'] != r['prediction'] for r in rows)
    result = {
        'pathcot_only_correct': wins,
        'baseline_only_correct': losses,
        'delta_pp': round(100 * (wins - losses) / expected, 2) if len(rows) == expected else None,
        'mcnemar_pvalue': mcnemar_exact(wins, losses) if len(rows) == expected else None,
    }
    if group_by_image:
        result['image_pvalue'] = image_paired_pvalue(rows, baseline) if len(rows) == expected else None
    return result


def metrics(rows, expected, *, group_by_image=False):
    correct = sum(r['prediction'] == r['reference'] for r in rows)
    direct_correct = sum(r['direct_prediction'] == r['reference'] for r in rows)
    direct_comparison = paired_metrics(rows, expected, 'direct_prediction', group_by_image=group_by_image)
    result = {'expected': expected, 'completed': len(rows), 'correct': correct, 'direct_correct': direct_correct,
            'accuracy_pct': round(100 * correct / expected, 2) if len(rows) == expected else None,
            'direct_accuracy_pct': round(100 * direct_correct / expected, 2) if len(rows) == expected else None,
            'unparsed': sum(r['prediction'] is None for r in rows),
            'pathcot_only_correct': direct_comparison['pathcot_only_correct'],
            'direct_only_correct': direct_comparison['baseline_only_correct'],
            'direct_delta_pp': direct_comparison['delta_pp'],
            'direct_mcnemar_pvalue': direct_comparison['mcnemar_pvalue'],
            'mean_seconds': round(statistics.mean(r['seconds'] for r in rows), 2) if rows else None}
    if group_by_image:
        result['direct_image_pvalue'] = direct_comparison['image_pvalue']
    if rows and all('balanced_direct_prediction' in r for r in rows):
        balanced_correct = sum(r['balanced_direct_prediction'] == r['reference'] for r in rows)
        result.update(balanced_direct_correct=balanced_correct,
                      balanced_direct_accuracy_pct=round(100 * balanced_correct / expected, 2) if len(rows) == expected else None,
                      versus_balanced_direct=paired_metrics(rows, expected, 'balanced_direct_prediction',
                                                            group_by_image=group_by_image))
    return result


CODE_FILES = ('backend/pipeline.py', 'backend/choice_review.py', 'method/PathCoT_prompt.py', 'scripts/model_server.py',
              'scripts/cached_model_server.py', 'backend/expert_review.py', 'backend/full_expert_review.py', 'scripts/evaluate.py',
              'scripts/evaluate_pathmmu.py')


def build_protocol(split, annotations_sha, model_info, stage_limits, choice_review='candidate'):
    source_hash = hashlib.sha256()
    for filename in CODE_FILES:
        source_hash.update((ROOT / filename).read_bytes())
    return {'split': split, 'annotations_sha256': annotations_sha, 'code_sha256': source_hash.hexdigest(),
            'model': model_info['model'], 'quantization': model_info['quantization'],
            'worker_max_tokens': model_info.get('max_tokens', 384), 'stage_token_limits': stage_limits,
            'choice_review': choice_review, 'review_margin': REVIEW_RULES.get(
                'order_mean' if choice_review == 'restored_order_mean' else choice_review),
            'evidence_token_limits': EVIDENCE_LIMITS if choice_review in RESTORED_REVIEWS else {},
            'scoring': 'explicit leading option allowed by each item; unparsed responses are incorrect'}


def write_json(path, output):
    staging = path.with_suffix('.tmp')
    staging.write_text(json.dumps(output, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    staging.replace(path)


def read_checkpoint(path, sample_ids):
    if not path.is_file():
        return []
    raw = path.read_bytes()
    lines = raw.split(b'\n')
    tail = lines.pop()
    rows = [json.loads(line) for line in lines]
    recovered = None
    if tail:
        try:
            recovered = json.loads(tail)
        except (UnicodeError, ValueError):
            pass
        else:
            rows.append(recovered)
    if [row['id'] for row in rows] != sample_ids[:len(rows)]:
        raise ValueError('Invalid, duplicate or out-of-order checkpoint IDs.')
    if tail:
        with path.open('r+b') as stream:
            if recovered is None:
                stream.truncate(len(raw) - len(tail))
            else:
                stream.seek(0, os.SEEK_END)
                stream.write(b'\n')
            stream.flush()
            os.fsync(stream.fileno())
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', type=Path, help='Authorized release folder containing data.json and images/.')
    parser.add_argument('--split', choices=EXPECTED, default='test_tiny')
    parser.add_argument('--check-only', action='store_true')
    parser.add_argument('--subset', action='append', choices=tuple(EXPECTED['test_tiny']),
                        help='Evaluate a complete subset; repeat to select several. Default: all available subsets.')
    parser.add_argument('--url', default='http://127.0.0.1:18001', help='LLaVA worker URL; no Web app is needed.')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--fast', action='store_true', help='Use the same 64-token answer limit for both methods.')
    parser.add_argument('--review', choices=ALL_REVIEWS, default='candidate',
                        help='Choose the PathCoT workflow to compare with unchanged direct answering.')
    parser.add_argument('--val-per-subset', type=int, default=24,
                        help='Development images per subset, sampled reproducibly.')
    args = parser.parse_args()
    if args.val_per_subset < 1:
        parser.error('--val-per-subset must be positive.')
    if args.subset and set(args.subset).difference(EXPECTED[args.split]):
        parser.error('The selected subset does not exist in this split.')
    try:
        samples, annotations_sha = load_dataset(args.dataset, args.split, args.subset)
        if args.split == 'val':
            samples = development_sample(args.dataset, samples, args.val_per_subset)
    except (KeyError, OSError, ValueError) as exc:
        parser.error(str(exc))
    selected = dict(Counter(sample['subset'] for sample in samples))
    ids = [sample['id'] for sample in samples]
    print(f'{args.split}: {len(samples)} selected questions. {selected}', flush=True)
    if args.check_only:
        return
    url = args.url.rstrip('/')
    os.environ.update(PATHCOT_MODEL_URL=url, PATHCOT_FAST_EVAL='1' if args.fast else '0')
    try:
        response = requests.get(f'{url}/health', timeout=10)
        response.raise_for_status()
        model_info = response.json()
    except (requests.RequestException, ValueError) as exc:
        parser.error(f'Cannot contact the LLaVA worker at {url}: {exc}')
    if not model_info.get('ready') or 'quantization' not in model_info:
        parser.error('Start the LLaVA model worker and wait for ready=true.')
    stage_limits = evaluation_limits()
    answer_limit = stage_limits.get('direct', model_info['max_tokens'])
    caps = {**stage_limits, **(EVIDENCE_LIMITS if args.review in RESTORED_REVIEWS else {})}
    if any(limit > model_info['max_tokens'] for limit in caps.values()):
        parser.error('The worker token cap is smaller than the evaluation stage limits.')
    protocol = build_protocol(args.split, annotations_sha, model_info, stage_limits, args.review)
    protocol.update(selected=selected, sample_ids_sha256=hashlib.sha256('\n'.join(ids).encode()).hexdigest())
    dest = args.output or ROOT / 'output' / 'pathmmu' / args.split
    dest.mkdir(parents=True, exist_ok=True)
    protocol_file, predictions = dest / 'protocol.json', dest / 'predictions.jsonl'
    if protocol_file.exists():
        if json.loads(protocol_file.read_text(encoding='utf-8')) != protocol:
            parser.error('The existing run uses a different protocol. Choose another --output.')
    elif predictions.exists():
        parser.error('Existing predictions lack a protocol record. Choose another --output.')
    else:
        write_json(protocol_file, protocol)
    rows = read_checkpoint(predictions, ids)
    pipeline = Pipeline()

    def write_summary():
        scores = {name: metrics([row for row in rows if row['subset'] == name], count, group_by_image=True)
                  for name, count in selected.items()}
        scores['Overall'] = metrics(rows, len(ids), group_by_image=True)
        summary = {'protocol': protocol, 'scores': scores}
        if args.split == 'val' and args.review in RESTORED_REVIEWS:
            summary['development_ablations'] = {name: metrics(
                [{**row, 'prediction': row['restored_predictions'][name]} for row in rows], len(ids),
                group_by_image=True) for name in RESTORED_REVIEWS}
            summary['development_ablations']['no_checker'] = metrics(
                [{**row, 'prediction': row['candidate_prediction']} for row in rows], len(ids),
                group_by_image=True)
        write_json(dest / 'summary.json', summary)

    try:
        with predictions.open('a', encoding='utf-8') as stream:
            for sample in samples[len(rows):]:
                for attempt in range(3):
                    try:
                        row = run_question(pipeline, sample, args.review, answer_limit,
                                           record_ablations=args.split == 'val')
                        break
                    except ModelUnavailable:
                        if attempt == 2:
                            raise
                        time.sleep(3)
                stream.write(json.dumps(row, ensure_ascii=False) + '\n')
                stream.flush()
                os.fsync(stream.fileno())
                rows.append(row)
                if len(rows) % 20 == 0:
                    write_summary()
                print(f"{len(rows)}/{len(ids)} {row['id']} {row['prediction']} {row['seconds']} s", flush=True)
    finally:
        write_summary()


if __name__ == '__main__':
    main()
