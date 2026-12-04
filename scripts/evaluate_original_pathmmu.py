"""PathMMU reproduction with the original prompts and unquantized FP16 LLaVA."""
import argparse
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import time

from PIL import Image
import torch
import transformers
import accelerate
from method.PathCoT import (
    get_checker_prompt, get_direct_promt, postprocess_prompt, prepare_caption_prompt,
    prepare_decision_prompt, prepare_expert_prompt, split_task, summary,
)
from scripts.evaluate import extract_letter
from scripts.evaluate_pathmmu import EXPECTED, load_dataset, metrics, read_checkpoint, write_json
from utils.output_utils import dict2sent
from visual_engine.LLava import LLavaEngine


ROOT = Path(__file__).resolve().parents[1]
MAX_TOKENS = 1000


def evaluate_item(engine, sample):
    began = time.perf_counter()
    stem, options = sample['stem'], sample['options']
    inputs = {'question': stem, 'options': options}
    image_path = sample['image']
    calls = 0
    with Image.open(image_path) as image:
        def ask(question, system=''):
            nonlocal calls
            calls += 1
            return engine.get_response(question, image, str(image_path), system)

        caption = ask(*prepare_caption_prompt(stem, options))
        planner = ask(*prepare_decision_prompt(stem, options, caption))
        findings = {role: ask(*prepare_expert_prompt(role, task)) for role, task in split_task(planner).items()}
        inputs.update(caption=caption, experts=dict2sent(findings))
        _, aggregate_prompt = summary(inputs)
        aggregate = ask(aggregate_prompt)
        direct = ask(get_direct_promt(inputs))
        inputs.update(first_pred=aggregate, direct_pred=direct)
        _, checker_prompt = get_checker_prompt(inputs)
        checked = ask(checker_prompt)
    # Retain the original checker output format. Count missing/invalid answers as incorrect.
    try:
        final, rationale = postprocess_prompt(checked)
    except (AttributeError, ValueError):
        final, rationale = '', ''
    labels = sample['allowed']
    return {'id': sample['id'], 'image_id': sample['image_id'], 'subset': sample['subset'],
            'reference': sample['reference'], 'prediction': extract_letter(final, labels),
            'direct_prediction': extract_letter(direct, labels), 'aggregate_prediction': extract_letter(aggregate, labels),
            'seconds': round(time.perf_counter() - began, 3), 'model_calls': calls, 'caption': caption,
            'expert_plan': planner, 'expert_findings': findings, 'aggregated_answer': aggregate,
            'direct_answer': direct, 'checker_reply': checked, 'checker_rationale': rationale}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', type=Path)
    parser.add_argument('--split', choices=('test_tiny', 'test'), default='test_tiny')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--model', type=Path, default=ROOT / 'models/llava-1.5-7b-hf')
    parser.add_argument('--processor', type=Path, default=ROOT / 'models/llava-original-processor-a272c74')
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--gpu-memory', default='10GiB', help='VRAM budget; use "all" on a GPU with sufficient memory.')
    parser.add_argument('--stop-after', type=int, help='Stop after this many total saved samples; resume in the same output directory.')
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    if args.stop_after is not None and args.stop_after < 1:
        parser.error('--stop-after must be positive')
    samples, annotation_sha = load_dataset(args.dataset, args.split)
    print(f'{args.split}: {len(samples)} questions; original prompts, greedy FP16, max_new_tokens={MAX_TOKENS}', flush=True)
    if args.check_only:
        return
    if not torch.cuda.is_available():
        parser.error('FP16 reproduction requires CUDA.')
    raw = json.loads((args.dataset / 'data.json').read_text(encoding='utf-8-sig'))
    for sample in samples:
        subset, idx = sample['id'].split(':')
        annotation = raw[subset][args.split][int(idx)]
        sample.update(stem=annotation['question'], options='\n'.join(annotation['options']))
    files = ('method/PathCoT.py', 'method/PathCoT_prompt.py', 'visual_engine/LLava.py',
             'utils/output_utils.py', 'scripts/evaluate.py', 'scripts/evaluate_pathmmu.py',
             'scripts/evaluate_original_pathmmu.py')
    settings = {'split': args.split, 'model': str(args.model.resolve()), 'model_revision': (args.model/'revision.txt').read_text().strip(),
                'processor': str(args.processor.resolve()), 'processor_revision': (args.processor/'revision.txt').read_text().strip(),
                'processor_sha256': sha256(b''.join(p.read_bytes() for p in sorted(args.processor.glob('*')) if p.is_file())).hexdigest(),
                'annotation_sha256': annotation_sha, 'code_sha256': sha256(b''.join((ROOT/f).read_bytes() for f in files)).hexdigest(),
                'quantization': 'none', 'dtype': 'float16', 'gpu_memory': args.gpu_memory, 'device': args.device,
                'gpu': torch.cuda.get_device_name(args.device), 'max_new_tokens': MAX_TOKENS, 'do_sample': False,
                'torch': torch.__version__, 'transformers': transformers.__version__, 'accelerate': accelerate.__version__}
    args.output.mkdir(parents=True, exist_ok=True)
    protocol, predictions = (args.output / f for f in ('protocol.json', 'predictions.jsonl'))
    if protocol.is_file():
        if json.loads(protocol.read_text(encoding='utf-8')) != settings:
            parser.error('Protocol differs from the saved run. Use a new output directory.')
    elif predictions.exists():
        parser.error('Existing predictions have no protocol record.')
    else:
        write_json(protocol, settings)
    rows = read_checkpoint(predictions, [sample['id'] for sample in samples])
    stop = min(args.stop_after or len(samples), len(samples))

    def save_summary():
        counts = EXPECTED[args.split]
        scores = {name: metrics([row for row in rows if row['subset'] == name], count, group_by_image=True)
                  for name, count in counts.items()}
        scores['Overall'] = metrics(rows, len(samples), group_by_image=True)
        write_json(args.output/'summary.json', {'protocol': settings, 'scores': scores})

    if len(rows) >= stop:
        save_summary()
        print(f'{len(rows)} already saved.', flush=True)
        return
    engine = LLavaEngine(device=args.device, max_tokens=MAX_TOKENS, model_path=args.model,
                         processor_path=args.processor, gpu_memory=None if args.gpu_memory == 'all' else args.gpu_memory)
    placement = dict(Counter(str(where) for where in getattr(engine.model, 'hf_device_map', {}).values()))
    print(f'FP16 weights ready; parameter dtype {engine.model.dtype}; placement {placement or {"cuda": "all"}}', flush=True)
    try:
        with predictions.open('a', encoding='utf-8') as stream:
            for sample in samples[len(rows):stop]:
                row = evaluate_item(engine, sample)
                stream.write(json.dumps(row, ensure_ascii=False) + '\n')
                stream.flush()
                os.fsync(stream.fileno())
                rows.append(row)
                if len(rows) % 20 == 0:
                    save_summary()
                print(f'{len(rows)}/{len(samples)} {row["id"]} {row["prediction"]} {row["seconds"]:.1f}s', flush=True)
    finally:
        save_summary()


if __name__ == '__main__':
    main()
