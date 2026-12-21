"""Evaluate direct multiple-choice answers with unquantized FP16 LLaVA."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import time

import accelerate
from PIL import Image
import torch
import transformers

from scripts.evaluate import extract_letter
from scripts.evaluate_original_pathmmu import LLavaEngine, MAX_TOKENS, ROOT
from scripts.evaluate_pathmmu import EXPECTED, load_dataset, read_checkpoint, write_json


def direct_choice_prompt(annotation):
    stem = annotation['question']
    options = '\n'.join(annotation['options'])
    return (
        f'Question: {stem}\nOptions: {options}\n'
        "Please directly answer with the option's letter from the given choices."
    )


def explicit_choice_letter(answer, allowed):
    value = re.sub(r'^(?:Answer|答案|回答)\s*[:：]\s*', '', answer.strip(), count=1, flags=re.I)
    # Space alone does not mark a choice. In particular, "A bone" starts with an article.
    if re.match(r'^[（(]?[A-Z](?:$|[)）.、:：]|\r?\n)', value, flags=re.I):
        return extract_letter(value, allowed)
    return None


def direct_metrics(rows, expected):
    correct = sum(row['direct_prediction'] == row['reference'] for row in rows)
    return {
        'expected': expected,
        'completed': len(rows),
        'direct_correct': correct,
        'direct_unparsed': sum(row['direct_prediction'] is None for row in rows),
        'direct_accuracy_pct': round(100 * correct / expected, 2) if len(rows) == expected else None,
    }


def evaluate_item(engine, sample, annotation):
    started = time.perf_counter()
    path = sample['image']
    with Image.open(path) as image:
        answer = engine.get_response(direct_choice_prompt(annotation), image, str(path))
    return {
        'id': sample['id'], 'image_id': sample['image_id'], 'subset': sample['subset'],
        'reference': sample['reference'], 'direct_prediction': explicit_choice_letter(answer, sample['allowed']),
        'direct_answer': answer, 'model_calls': 1, 'seconds': round(time.perf_counter() - started, 3),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', type=Path)
    parser.add_argument('--split', choices=('test_tiny', 'test'), default='test_tiny')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--model', type=Path, default=ROOT / 'models/llava-1.5-7b-hf')
    parser.add_argument('--processor', type=Path, default=ROOT / 'models/llava-original-processor-a272c74')
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--gpu-memory', default='10GiB', help='VRAM budget, or "all" with sufficient VRAM.')
    parser.add_argument('--stop-after', type=int, help='Stop after this many total saved samples.')
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    if args.stop_after is not None and args.stop_after < 1:
        parser.error('--stop-after must be positive')
    samples, annotation_sha = load_dataset(args.dataset, args.split)
    print(f'{args.split}: {len(samples)} questions; FP16 direct answers with all options', flush=True)
    if args.check_only:
        return
    if not torch.cuda.is_available():
        parser.error('FP16 reproduction requires CUDA.')

    raw = json.loads((args.dataset / 'data.json').read_text(encoding='utf-8-sig'))
    files = (
        Path(__file__), ROOT / 'visual_engine/LLava.py', ROOT / 'scripts/evaluate.py',
        ROOT / 'scripts/evaluate_pathmmu.py', ROOT / 'scripts/evaluate_original_pathmmu.py',
    )
    settings = {
        'split': args.split, 'mode': 'direct', 'prompt': 'image, original question and all labelled options',
        'scoring': 'explicit leading option letter; ambiguous leading bare letter with prose is unparsed',
        'annotation_sha256': annotation_sha, 'code_sha256': sha256(b''.join(p.read_bytes() for p in files)).hexdigest(),
        'model': str(args.model.resolve()), 'model_revision': (args.model / 'revision.txt').read_text().strip(),
        'processor': str(args.processor.resolve()),
        'processor_revision': (args.processor / 'revision.txt').read_text().strip(),
        'processor_sha256': sha256(b''.join(p.read_bytes() for p in sorted(args.processor.iterdir()) if p.is_file())).hexdigest(),
        'quantization': 'none', 'dtype': 'float16', 'gpu_memory': args.gpu_memory, 'device': args.device,
        'gpu': torch.cuda.get_device_name(args.device), 'max_new_tokens': MAX_TOKENS, 'do_sample': False,
        'torch': torch.__version__, 'transformers': transformers.__version__, 'accelerate': accelerate.__version__,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    protocol = args.output / 'protocol.json'
    predictions = args.output / 'predictions.jsonl'
    if protocol.exists():
        if json.loads(protocol.read_text(encoding='utf-8')) != settings:
            parser.error('Protocol differs from the saved run. Use a new output directory.')
    elif predictions.exists():
        parser.error('Existing predictions have no protocol record.')
    else:
        write_json(protocol, settings)
    rows = read_checkpoint(predictions, [sample['id'] for sample in samples])
    stop = min(args.stop_after or len(samples), len(samples))

    def save_summary():
        scores = {name: direct_metrics([row for row in rows if row['subset'] == name], count)
                  for name, count in EXPECTED[args.split].items()}
        scores['Overall'] = direct_metrics(rows, len(samples))
        write_json(args.output / 'summary.json', {'protocol': settings, 'scores': scores})

    if len(rows) >= stop:
        save_summary()
        print(f'{len(rows)} already saved.', flush=True)
        return
    engine = LLavaEngine(device=args.device, max_tokens=MAX_TOKENS, model_path=args.model,
                         processor_path=args.processor, gpu_memory=None if args.gpu_memory == 'all' else args.gpu_memory)
    try:
        with predictions.open('a', encoding='utf-8') as stream:
            for sample in samples[len(rows):stop]:
                subset, index = sample['id'].split(':')
                row = evaluate_item(engine, sample, raw[subset][args.split][int(index)])
                stream.write(json.dumps(row, ensure_ascii=False) + '\n')
                stream.flush()
                os.fsync(stream.fileno())
                rows.append(row)
                if len(rows) % 20 == 0:
                    save_summary()
                print(f'{len(rows)}/{len(samples)} {row["id"]} {row["direct_prediction"]} {row["seconds"]:.1f}s', flush=True)
    finally:
        save_summary()


if __name__ == '__main__':
    main()
