"""Select a visual evidence rule on val, then verify it on an unseen PathMMU Test sample."""
import argparse
from collections import Counter
from functools import lru_cache
from hashlib import sha256
import json
import os
from pathlib import Path
from random import Random
import time

from PIL import Image, ImageOps
import requests

from backend.choice_review import split_choices
from backend.evidence_rerank import EVIDENCE_TOKENS, RULES, predict, rank
from backend.pipeline import FAST_ANSWER_LIMIT, ModelUnavailable, Pipeline
from scripts.evaluate_pathmmu import CODE_FILES, load_dataset, metrics, read_checkpoint, write_json


ROOT = Path(__file__).resolve().parents[1]
SEED = 296131
DEV_PER_SUBSET = 40
TEST_PER_SUBSET = 32


def select(val, tiny, test, earlier, digest):
    rng = Random(SEED)
    published = {row['image_id'] for row in [*tiny, *test]}
    forbidden_dev = {digest(row) for row in earlier['development']}
    forbidden_test = {digest(row) for row in [*val, *tiny, *earlier['test']]}

    def take(samples, excluded, per_subset, split):
        counts, chosen = Counter(), []
        shuffled = list(samples)
        rng.shuffle(shuffled)
        for row in shuffled:
            group = row['subset']
            if counts[group] >= per_subset:
                continue
            if split == 'val' and row['image_id'] in published:
                continue
            image_hash = digest(row)
            if image_hash not in excluded:
                excluded.add(image_hash)
                chosen.append(row)
                counts[group] += 1
        if counts != dict.fromkeys({row['subset'] for row in samples}, per_subset):
            raise ValueError(f'Not enough eligible images in {split}: {counts}')
        return chosen

    development = take(val, forbidden_dev, DEV_PER_SUBSET, 'val')
    # Also exclude byte-identical copies under another filename from the development sample.
    formal_digests = {digest(row) for row in [*test, *tiny]}
    if any(digest(row) in formal_digests for row in development):
        development = take(val, {digest(row) for row in earlier['development']} | formal_digests,
                           DEV_PER_SUBSET, 'val')
    return development, take(test, forbidden_test, TEST_PER_SUBSET, 'test')


def previously_scored(output_root, val, test):
    selected = {'development': [], 'test': []}
    for run, phase, default in [('verified_val', 'development', val),
                                ('calibrated_review', 'development', val),
                                ('calibrated_review', 'test', test)]:
        path = output_root / run / ('development.jsonl' if run == 'calibrated_review' and phase == 'development'
                                    else 'predictions.jsonl')
        if not path.is_file():
            continue
        lookup = {row['id']: row for row in default}
        with path.open(encoding='utf-8') as stream:
            for line in stream:
                ident = json.loads(line)['id']
                group, *_, number = ident.split(':')
                if f'{group}:{number}' in lookup:
                    selected[phase].append(lookup[f'{group}:{number}'])
    return selected


def freeze(dataset, output, worker):
    val, data_hash = load_dataset(dataset, 'val')
    tiny, _ = load_dataset(dataset, 'test_tiny')
    test, _ = load_dataset(dataset, 'test')
    sets = {'development': val, 'test': test}
    code_files = (*CODE_FILES, 'backend/evidence_rerank.py', 'scripts/evaluate_evidence_rerank.py')
    run_spec = {'annotation_sha256': data_hash,
                'code_sha256': sha256(b''.join((ROOT / name).read_bytes() for name in code_files)).hexdigest(),
                'model': worker['model'], 'quantization': worker['quantization'], 'answer_limit': FAST_ANSWER_LIMIT,
                'evidence_limit': EVIDENCE_TOKENS, 'seed': SEED, 'rules': [list(r) for r in RULES],
                'development_per_subset': DEV_PER_SUBSET, 'test_per_subset': TEST_PER_SUBSET,
                'gate': 'Evidence rule must improve both unchanged direct and best image-only rule on val.'}
    if (output / 'protocol.json').is_file():
        saved = json.loads((output / 'protocol.json').read_text(encoding='utf-8'))
        if any(saved.get(k) != v for k, v in run_spec.items()):
            raise ValueError('Run protocol changed; choose another output directory.')
        groups = []
        for phase, samples in sets.items():
            by_id = {sample['id']: sample for sample in samples}
            groups.append([by_id[ident] for ident in saved['ids'][phase]])
        return groups

    @lru_cache(maxsize=None)
    def file_digest(path):
        return sha256(path.read_bytes()).digest()

    def digest(sample):
        return file_digest(sample['image'])

    prior = previously_scored(ROOT / 'output' / 'pathmmu', val, test)
    annotations = json.loads((dataset / 'data.json').read_text(encoding='utf-8-sig'))
    root = (dataset / 'images').resolve()
    seen_images = {q['img'] for group in annotations.values()
                   for split in ('val', 'test_tiny') for q in group.get(split, [])}
    for name in sorted(seen_images):
        image = (root / name).resolve()
        if not image.is_relative_to(root):
            raise ValueError('Annotation image is outside images/.')
        if image.is_file():
            prior['test'].append({'image': image})
    groups = select(val, tiny, test, prior, digest)
    for phase, samples in zip(sets, groups):
        if len({digest(sample) for sample in samples}) != len(samples):
            raise ValueError(f'Duplicate image content in {phase}.')
        for sample in samples:
            _, letters, _ = split_choices(sample['question'])
            if letters != sample['allowed']:
                raise ValueError(f'Invalid option text: {sample["id"]}')
    run_spec.update(ids={phase: [row['id'] for row in group] for phase, group in zip(sets, groups)})
    write_json(output / 'protocol.json', run_spec)
    return groups


def score_rows(output, phase, samples, pipeline):
    filename = output / f'{phase}.jsonl'
    rows = read_checkpoint(filename, [row['id'] for row in samples])
    with filename.open('a', encoding='utf-8') as stream:
        for sample in samples[len(rows):]:
            started = time.perf_counter()
            with Image.open(sample['image']) as source:
                image = ImageOps.exif_transpose(source).convert('RGB')
            for attempt in range(3):
                try:
                    row = rank(pipeline, image, sample['question'])
                    break
                except ModelUnavailable:
                    if attempt == 2:
                        raise
                    time.sleep(2)
            row.update({key: sample[key] for key in ('id', 'image_id', 'subset', 'reference')},
                       seconds=round(time.perf_counter() - started, 3))
            stream.write(json.dumps(row, ensure_ascii=False) + '\n')
            stream.flush()
            os.fsync(stream.fileno())
            rows.append(row)
            print(f'{phase} {len(rows)}/{len(samples)} {row["id"]} {row["seconds"]:.1f}s', flush=True)
    return rows


def choose(rows):
    results = []
    for rule in RULES:
        answers = [predict(row, rule) for row in rows]
        correct = sum(answer == row['reference'] for answer, row in zip(answers, rows))
        changed = sum(answer != row['direct_prediction'] for answer, row in zip(answers, rows))
        results.append({'rule': rule, 'correct': correct, 'changes': changed})
    best = lambda name: max((entry for entry in results if entry['rule'][0] == name),
                            key=lambda entry: (entry['correct'], -entry['changes']))
    expert, image, direct = (best(name) for name in ('evidence', 'image', 'direct'))
    return {'n': len(rows), 'evidence': expert, 'image_only': image, 'direct': direct,
            'eligible': expert['correct'] > max(image['correct'], direct['correct']), 'all_rules': results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--url', default='http://127.0.0.1:18001')
    args = parser.parse_args()
    url = args.url.rstrip('/')
    os.environ.update(PATHCOT_MODEL_URL=url, PATHCOT_FAST_EVAL='1')
    response = requests.get(url + '/health', timeout=8)
    response.raise_for_status()
    worker = response.json()
    if not worker.get('ready') or worker.get('quantization') != '4bit' or worker.get('max_tokens', 0) < EVIDENCE_TOKENS:
        parser.error('Start the 4-bit LLaVA model worker first.')
    args.output.mkdir(parents=True, exist_ok=True)
    dev, test = freeze(args.dataset, args.output, worker)
    pipeline = Pipeline()
    print(f'Protocol frozen: {len(dev)} validation and {len(test)} held-out test questions', flush=True)
    selection = choose(score_rows(args.output, 'development', dev, pipeline))
    write_json(args.output / 'selection.json', selection)
    print(json.dumps(selection), flush=True)
    if not selection['eligible']:
        print('No evidence-specific validation improvement. Held-out test was not run.', flush=True)
        return
    rows = score_rows(args.output, 'test', test, pipeline)
    evaluation = [{**row, 'prediction': predict(row, selection['evidence']['rule']),
                   'balanced_direct_prediction': predict(row, selection['image_only']['rule'])} for row in rows]
    summary = metrics(evaluation, len(test), group_by_image=True)
    same_threshold = ('image', 0.0, selection['evidence']['rule'][2])
    matched = [{**row, 'balanced_direct_prediction': predict(row, same_threshold)} for row in evaluation]
    write_json(args.output / 'summary.json', {'development': selection, 'test': summary,
               'image_only_at_same_threshold': metrics(matched, len(test), group_by_image=True)})
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
