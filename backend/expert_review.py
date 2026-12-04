"""Experimental PathCoT review that keeps the original answer unless verified."""
from math import isfinite, log

from backend.choice_review import ORDER_REFERENCE, split_choices
from backend.pipeline import ModelUnavailable
from scripts.evaluate import extract_letter


# Require both orders to favor the challenger by at least 3:2.
REVIEW_MARGIN = log(1.5)
REVIEW_RULES = {'verified': REVIEW_MARGIN, 'order_mean': 0.0}


def supports_challenger(margins, rule):
    if rule == 'order_mean':
        # Swapping labels makes the average less sensitive to A/B position bias.
        return sum(margins) / len(margins) > REVIEW_RULES[rule]
    return min(margins) >= REVIEW_RULES[rule]


def verify(pipeline, image, stem, original, challenger, *, on_call=None):
    margins = []
    for original_label, challenger_label in ('AB', 'BA'):
        options = {original_label: original, challenger_label: challenger}
        if on_call:
            on_call()
        result = pipeline.request_model(
            image,
            f'{stem}\n\nCandidate A: {options["A"]}\nCandidate B: {options["B"]}\n'
            'Inspect the image for a feature that distinguishes these two candidates. '
            'Select the candidate supported by the image. Answer with A or B.',
            'You are independently checking two interpretations of a pathology image.',
            choice_labels='AB',
        )
        scores = result.get('choice_log_probs')
        if (not isinstance(scores, dict) or set(scores) != {'A', 'B'} or
                not all(isinstance(x, (int, float)) and isfinite(x) for x in scores.values())):
            raise ModelUnavailable('The model worker returned invalid verifier scores.')
        margins.append(scores[challenger_label] - scores[original_label])
    return margins


def review(pipeline, image, question, answer_limit, rule='verified', *,
           direct_answer=None, on_stage=None, on_call=None):
    stem, labels, options = split_choices(question)
    raw = (pipeline.run(image, question, variant='direct')['answer']
           if direct_answer is None else direct_answer)
    direct = extract_letter(raw, labels)
    if on_call:
        on_call()
    observation = pipeline.generate(
        image, f'{question}\nWhich observable features would distinguish these options? '
        'Describe up to two findings actually visible in this image. Do not choose an option yet.',
        'Examine the morphology, tissue organization or stain relevant to the question.', max_tokens=48,
    )
    if on_stage:
        on_stage('experts', '专家观察', observation)
    if on_call:
        on_call()
    raw_candidate = pipeline.generate(
        image, f'{question}\nProvisional image observations: {observation}\n'
        'Verify the observations against the image and select the best option. '
        'Begin with the option letter.',
        'Integrate the image and expert findings to answer the pathology question.', max_tokens=answer_limit,
    )
    candidate = extract_letter(raw_candidate, labels)
    if on_stage:
        on_stage('summary', '专家候选', raw_candidate)
    margins = []
    accepted = direct is None and candidate is not None
    if direct and candidate and direct != candidate and not any(ORDER_REFERENCE.search(x) for x in options):
        margins = verify(pipeline, image, stem, options[labels.index(direct)], options[labels.index(candidate)],
                         on_call=on_call)
        accepted = supports_challenger(margins, rule)
    return {'direct_prediction': direct, 'candidate_prediction': candidate,
            'prediction': candidate if accepted else direct, 'override': accepted,
            'review_log_odds': margins, 'model_calls': 3 + len(margins),
            'direct_answer': raw, 'expert_observation': observation, 'expert_answer': raw_candidate}
