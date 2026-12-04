"""Calibrate evidence weighting on PathMMU val, then score a fixed test sample."""

import argparse
from collections import Counter
import hashlib
import json
from math import log, sqrt
import os
from pathlib import Path
from random import Random
import re
from string import ascii_uppercase
import time

from PIL import Image, ImageOps
import requests

from backend.choice_review import score_choices, split_choices
from backend.pipeline import ModelUnavailable, Pipeline
from scripts.evaluate import extract_letter
from scripts.evaluate_pathmmu import CODE_FILES, metrics


GROUPS = ('PubMed', 'EduContent', 'Atlas', 'PathCLS')
STOP_WORDS = set('the and is a of in on what which are does these this that with from most likely based image above following'.split())


def words(text):
    return {word for word in re.findall(r'[a-z0-9]{3,}', text.lower()) if word not in STOP_WORDS}


def item(data, ident):
    group, split, number = ident.split(':')
    return data[group][split][int(number)]


def choose_split(data, development, dataset):
    rng = Random(296117)
    dev = []
    for group in GROUPS[:2]:
        ids = [ident for ident in development if ident.startswith(group + ':val:')]
        dev.extend(rng.sample(ids, 12))
    excluded = {row['img'] for splits in data.values() for name in ('val', 'test_tiny') for row in splits.get(name, ())}
    test = []
    for group in GROUPS:
        indices = list(range(len(data[group]['test'])))
        rng.shuffle(indices)
        selected = []
        for i in indices:
            row = data[group]['test'][i]
            source = dataset / 'images' / row['img']
            if row['img'] not in excluded and source.is_file():
                excluded.add(row['img'])
                selected.append(f'{group}:test:{i}')
                if len(selected) == 16:
                    break
        if len(selected) != 16:
            raise ValueError(f'{group} lacks enough untouched test images.')
        test.extend(selected)
    rng.shuffle(dev)
    rng.shuffle(test)
    return dev, test


class ReferenceBank:
    def __init__(self, data, excluded):
        self.records = []
        for group in GROUPS:
            for row in data[group]['val']:
                if row['img'] in excluded or not row.get('explanation'):
                    continue
                stem, labels, options = split_choices('\n'.join([row['question'], *row['options']]))
                label = extract_letter(row['answer'], labels)
                if label is not None:
                    self.records.append((stem, words(stem), options[labels.index(label)], row['explanation']))
        df = Counter(term for _, terms, _, _ in self.records for term in terms)
        self.idf = {term: 1 + log((1 + len(self.records)) / (1 + count)) for term, count in df.items()}

    def notes(self, stem):
        terms = words(stem)
        related = []
        for text, reference, answer, explanation in self.records:
            shared = terms & reference
            if text.strip().lower() == stem.strip().lower() or len(shared) < 2:
                continue
            relevance = sum(self.idf[token] for token in shared) / sqrt(len(terms) * len(reference))
            related.append((relevance, answer, explanation))
        related.sort(reverse=True)
        if not related:
            return ''
        notes = ['General criteria from different cases. Use only if applicable to the current image.']
        notes.extend(f'- {answer}: {explanation.strip()[:360]}' for _, answer, explanation in related[:2])
        return '\n'.join(notes)


def chosen(row, weight, margin):
    base, evidence = row['plain_scores'], row['evidence_scores']
    ranked = sorted(evidence, key=evidence.get, reverse=True)
    confidence = evidence[ranked[0]] - evidence[ranked[1]]
    if confidence < margin:
        return max(base, key=base.get)
    return max(base, key=lambda key: (1 - weight) * base[key] + weight * evidence[key])


def calibrate(rows):
    def quality(rule):
        weight, margin = rule
        correct = sum(chosen(row, weight, margin) == row['reference'] for row in rows)
        return correct, -weight, margin

    rules = [(w, m) for w in (0.25, 0.50, 0.75, 1.0) for m in (0, 0.05, 0.15)]
    weight, margin = max(rules, key=quality)
    return {'weight': weight, 'margin': margin, 'development_correct': quality((weight, margin))[0]}


def score_item(pipeline, bank, source, dataset):
    started = time.perf_counter()
    with Image.open(dataset / 'images' / source['img']) as raw:
        image = ImageOps.exif_transpose(raw).convert('RGB')
    question = '\n'.join([source['question'], *source['options']])
    stem, labels, options = split_choices(question)
    notes = bank.notes(stem)
    alternatives = '\n'.join(f'- {option}' for option in options)
    observed = pipeline.generate(image, f'{stem}\nIn two short sentences, describe the relevant visible features.',
                                 'Act as the most relevant pathology expert for this visual question.', max_tokens=64)
    evidence = pipeline.generate(
        image, f'{stem}\nPossible interpretations:\n{alternatives}\nPrior observation: {observed}\n{notes}\n'
        'Check the image for two features that distinguish these interpretations. State the signs you actually see; omit answer letters.',
        'Use the most relevant cell, tissue, organ or staining expertise.', max_tokens=64)

    def score(prompt, allowed):
        result = pipeline.request_model(image, prompt, '', choice_labels=allowed)
        if not isinstance(result.get('choice_log_probs'), dict):
            raise ModelUnavailable('The worker did not return choice probabilities.')
        return result['choice_log_probs']

    plain = score_choices(question, score, notes)
    guided = score_choices(question, score, '\n'.join([notes, f'Visual observation: {observed}', f'Expert evidence: {evidence}']))
    direct = pipeline.run(image, question, variant='direct')['answer']
    return {'image_id': source['img'], 'reference': extract_letter(source['answer'], labels),
            'direct_prediction': extract_letter(direct, labels),
            'balanced_direct_prediction': max(plain, key=plain.get), 'plain_scores': plain,
            'evidence_scores': guided, 'seconds': round(time.perf_counter() - started, 3)}


def read_rows(path, ids):
    raw = path.read_bytes() if path.is_file() else b''
    lines = raw.split(b'\n')
    tail = lines.pop()
    rows = [json.loads(line) for line in lines]
    if tail:
        try:
            rows.append(json.loads(tail))
        except (UnicodeDecodeError, json.JSONDecodeError):
            tail = None
    existing = {row['id'] for row in rows}
    if len(existing) != len(rows) or not existing.issubset(ids):
        raise ValueError(f'{path} has duplicate or unexpected question IDs.')
    if raw and not raw.endswith(b'\n'):
        with path.open('r+b') as stream:
            if tail is None:
                stream.truncate(raw.rfind(b'\n') + 1)
            else:
                stream.seek(0, os.SEEK_END)
                stream.write(b'\n')
            stream.flush()
            os.fsync(stream.fileno())
    return rows, existing


def write_json(path, value):
    staged = path.with_suffix('.tmp')
    staged.write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8')
    staged.replace(path)


def run_rows(path, ids, data, dataset, pipeline, bank, policy=None):
    rows, existing = read_rows(path, ids)
    with path.open('a', encoding='utf-8') as stream:
        for ident in ids:
            if ident in existing:
                continue
            for attempt in range(3):
                try:
                    row = score_item(pipeline, bank, item(data, ident), dataset)
                    break
                except ModelUnavailable:
                    if attempt == 2:
                        raise
                    time.sleep(2)
            row.update(id=ident, subset=ident.split(':', 1)[0])
            if policy is not None:
                row['prediction'] = chosen(row, policy['weight'], policy['margin'])
            stream.write(json.dumps(row) + '\n')
            stream.flush()
            os.fsync(stream.fileno())
            rows.append(row)
            print(f'{path.stem} {len(rows)}/{len(ids)} {ident} {row["seconds"]}s', flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--development', type=Path, help='Sample manifest to initialize the development split.')
    parser.add_argument('--url', default='http://127.0.0.1:18001')
    args = parser.parse_args()
    os.environ.update(PATHCOT_MODEL_URL=args.url, PATHCOT_FAST_EVAL='1')
    pipeline = Pipeline()
    health = requests.get(args.url.rstrip('/') + '/health', timeout=5)
    health.raise_for_status()
    worker = health.json()
    if not worker.get('ready'):
        parser.error('Start the local model worker first.')
    annotations = (args.dataset / 'data.json').read_bytes()
    data = json.loads(annotations.decode('utf-8-sig'))
    root = Path(__file__).resolve().parents[1]
    sources = (*CODE_FILES, 'scripts/evaluate_calibrated.py')
    protocol = {'data_sha256': hashlib.sha256(annotations).hexdigest(),
                'code_sha256': hashlib.sha256(b''.join((root / src).read_bytes() for src in sources)).hexdigest(),
                'model': worker['model'], 'quantization': worker['quantization'], 'answer_limit': 64,
                'selection': 'one question per distinct image',
                'seed': 296117, 'criterion': 'positive accuracy difference and two-sided paired p < .05'}
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = args.output / 'protocol.json'
    if manifest.is_file():
        saved = json.loads(manifest.read_text(encoding='utf-8'))
        if any(saved.get(key) != value for key, value in protocol.items()):
            parser.error('The selected data, code or model differs from the saved protocol.')
        protocol = saved
    elif args.development:
        dev, test = choose_split(data, json.loads(args.development.read_text(encoding='utf-8-sig'))['ids'], args.dataset)
        protocol.update(development_ids=dev, test_ids=test)
        write_json(manifest, protocol)
    else:
        parser.error('Supply --development when initializing the run.')
    dev, test = protocol['development_ids'], protocol['test_ids']
    excluded = {row['img'] for groups in data.values() for split in ('test', 'test_tiny') for row in groups.get(split, ())}
    excluded.update(item(data, ident)['img'] for ident in dev)
    bank = ReferenceBank(data, excluded)
    calibration = calibrate(run_rows(args.output / 'development.jsonl', dev, data, args.dataset, pipeline, bank))
    write_json(args.output / 'calibration.json', calibration)
    comparison = run_rows(args.output / 'predictions.jsonl', test, data, args.dataset, pipeline, bank, calibration)
    result = metrics(comparison, len(test), group_by_image=True)
    write_json(args.output / 'summary.json', {'protocol': protocol, 'calibration': calibration, 'scores': {'Overall': result}})
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
