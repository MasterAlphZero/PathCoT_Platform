"""Run the reviewer on saved, real Direct VQA and no-checker candidates.

Usage: python -m scripts.review_pairs docs/smoke_eval.jsonl output/evaluation
The measured time covers only the new reviewer call.
"""
import argparse
import base64
from io import BytesIO
import json
import os
from pathlib import Path
import time

from PIL import Image, ImageOps
import requests

from backend.pipeline import CHOICE_LINE, SAFE, checker_request, extract_checked_answer
from scripts.evaluate import extract_letter


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8-sig').splitlines() if line.strip()]


def candidates_by_id(path):
    return {row['id']: row['output'] for row in read_rows(path) if row.get('output', {}).get('mode') == 'model'}


def review(url, payload):
    deadline = time.monotonic() + 150
    while True:
        started = time.perf_counter()
        response = requests.post(f'{url}/generate', json=payload, timeout=(5, 600))
        if response.status_code != 429 or time.monotonic() >= deadline:
            response.raise_for_status()
            return response.json()['text'], round(time.perf_counter() - started, 3)
        time.sleep(2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    url = os.getenv('PATHCOT_MODEL_URL', 'http://127.0.0.1:8001').rstrip('/')
    status_response = requests.get(f'{url}/health', timeout=5)
    status_response.raise_for_status()
    status = status_response.json()
    if not status.get('ready'):
        parser.error('The model worker must be ready.')
    detached = candidates_by_id(args.directory / 'direct.jsonl')
    aggregated = candidates_by_id(args.directory / 'no_checker.jsonl')

    output_path = args.directory / 'paired_checker.jsonl'
    with output_path.open('w', encoding='utf-8') as output:
        for row in read_rows(args.manifest):
            identifier, question = row['id'], row['question']
            direct, aggregate = detached[identifier], aggregated[identifier]
            if any(candidate['model'] != status['model'] or candidate['question'] != question
                   for candidate in (direct, aggregate)):
                raise ValueError(f'Candidate question or model differs for {identifier}.')
            if [match[1] for match in CHOICE_LINE.finditer(question)] != list('ABCD'):
                raise ValueError(f'{identifier} needs the original A, B, C, D options.')
            with Image.open(args.manifest.parent / row['image']) as source:
                image = ImageOps.exif_transpose(source).convert('RGB')
            if list(image.size) != direct['input_size'] or list(image.size) != aggregate['input_size']:
                raise ValueError(f'Candidate image size differs for {identifier}.')
            image_bytes = BytesIO()
            image.save(image_bytes, format='PNG')
            question_prompt, instruction = checker_request(question, aggregate['answer'], direct['answer'], True)
            raw, elapsed = review(url, {'image': base64.b64encode(image_bytes.getvalue()).decode(),
                                       'question': question_prompt, 'system': SAFE + instruction})
            answer = extract_checked_answer(raw)
            prediction = extract_letter(answer)
            result = {'id': identifier, 'reference': row['answer'], 'prediction': prediction,
                      'correct': prediction == row['answer'], 'answer': answer, 'reviewer_raw': raw,
                      'reviewer_seconds': elapsed, 'source_candidate_ids': [aggregate['id'], direct['id']],
                      'aggregate_answer': aggregate['answer'], 'direct_answer': direct['answer'],
                      'question': question, 'model': status['model'], 'quantization': status['quantization']}
            output.write(json.dumps(result, ensure_ascii=False) + '\n')
            output.flush()
            print(identifier, prediction, f'{elapsed:.2f} s', flush=True)


if __name__ == '__main__':
    main()
