"""Evidence-conditioned scoring for PathMMU. No reference answers enter this module."""
from math import isfinite

from backend.choice_review import score_choices, split_choices
from backend.pipeline import ModelUnavailable
from scripts.evaluate import extract_letter


EVIDENCE_TOKENS = 64
# The same anchoring rules are available to both the image-only and evidence scorers.
RULES = (
    ('direct', 0.0, 0.0),
    ('image', 0.0, 0.0), ('image', 0.0, 0.10), ('image', 0.0, 0.20),
    ('evidence', 0.5, 0.0), ('evidence', 0.5, 0.10), ('evidence', 0.5, 0.20),
    ('evidence', 1.0, 0.0), ('evidence', 1.0, 0.10), ('evidence', 1.0, 0.20),
)


def predict(row, rule):
    method, weight, margin = rule
    direct = row['direct_prediction']
    if method == 'direct':
        return direct
    image, evidence = row['image_scores'], row['evidence_scores']
    scores = {key: (1 - weight) * image[key] + weight * evidence[key] for key in image}
    best = max(scores, key=scores.__getitem__)
    if direct is not None and scores[best] - scores[direct] <= margin:
        return direct
    return best


def rank(pipeline, image, question):
    stem, labels, options = split_choices(question)
    direct = pipeline.run(image, question, variant='direct')['answer']
    concepts = '\n'.join(f'- {option}' for option in options)
    distinctions = pipeline.generate(
        image, f'Question: {stem}\nPossible findings or interpretations:\n{concepts}\n'
        'Identify the most useful visible feature for distinguishing these alternatives. '
        'Briefly explain how the alternatives would differ in a real pathology image. '
        'Do not give an option letter or a final answer.',
        'You are a pathology expert identifying discriminating visual criteria.', max_tokens=EVIDENCE_TOKENS,
    )
    observation = pipeline.generate(
        image, f'Question: {stem}\nProposed visual criteria: {distinctions}\n'
        'Inspect this particular image. State up to two features that are actually visible and relevant '
        'to those criteria. Separate a visible feature from one you cannot verify. Do not choose an option.',
        'You are an independent pathology image observer.', max_tokens=EVIDENCE_TOKENS,
    )

    def score(prompt, allowed):
        result = pipeline.request_model(image, prompt, '', choice_labels=allowed).get('choice_log_probs')
        if (not isinstance(result, dict) or set(result) != set(allowed) or
                any(not isinstance(v, (int, float)) or not isfinite(v) for v in result.values())):
            raise ModelUnavailable('The model worker returned invalid choice scores.')
        return result

    image_scores = score_choices(question, score)
    evidence_scores = score_choices(question, score, f'Visible findings to verify: {observation}')
    return {'direct_prediction': extract_letter(direct, labels), 'image_scores': image_scores,
            'evidence_scores': evidence_scores, 'expert_criteria': distinctions, 'expert_observation': observation}
