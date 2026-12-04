"""Multiple-choice review with matched scoring across option orders."""

import math
import re
from string import ascii_uppercase


CHOICE_LINE = re.compile(r'^\s*([A-Z])[.)、：:]\s*\S', re.MULTILINE)
ORDER_REFERENCE = re.compile(
    r'\b(?:above|below|former|latter|previous (?:option|choice)|following (?:options|choices))\b'
    r'|\b(?:option|choice)\s+[A-Z]\b|\b[A-Z]\s*(?:and|or|\+|&)\s*[A-Z]\b',
    re.IGNORECASE,
)


def split_choices(question):
    matches = list(CHOICE_LINE.finditer(question))
    letters = ascii_uppercase[:len(matches)]
    if len(matches) < 2 or ''.join(match[1] for match in matches) != letters:
        raise ValueError('Expected consecutive multiple-choice labels.')
    stem = question[:matches[0].start()].strip()
    options = []
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(question)
        options.append(question[match.end(1) + 1:end].strip())

    return stem, letters, options


def score_choices(question, score, evidence=''):
    """Average option probabilities after mapping each ordering to the original labels."""
    stem, letters, options = split_choices(question)
    count = len(options)
    order_count = 1 if ORDER_REFERENCE.search(' '.join([stem, *options])) else min(4, count)
    totals = [0.0] * count
    for step in range(order_count):
        offset = step * count // order_count
        order = [*range(offset, count), *range(offset)]
        if order_count == 1:
            displayed = question
        else:
            displayed = '\n'.join([stem, *(f'{label}) {options[i]}' for label, i in zip(letters, order))])
        prompt = displayed + '\nSelect the option best supported by the image. Reply with one option letter.'
        if evidence:
            prompt = 'Reference observations (verify against the image):\n' + evidence + '\n\n' + prompt
        scores = score(prompt, letters)
        if set(scores) != set(letters) or any(not math.isfinite(value) for value in scores.values()):
            raise ValueError('The model returned invalid option scores.')
        for label, original in zip(letters, order):
            totals[original] += math.exp(scores[label])
    return {label: total / order_count for label, total in zip(letters, totals)}
