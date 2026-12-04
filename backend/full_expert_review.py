"""Evaluate the full PathCoT stages with the original evidence prompts."""
from backend.choice_review import ORDER_REFERENCE, split_choices
from backend.expert_review import supports_challenger, verify
from backend.pipeline import PROMPTS, extract_checked_answer, split_experts
from scripts.evaluate import extract_letter


# Give observations and planning room to finish; both final candidates have the
# same generation limit. This profile is intended for offline evaluation.
EVIDENCE_LIMITS = {'caption': 128, 'decision': 224, 'expert': 128}


def full_review(pipeline, image, question, answer_limit, rule, *, record_ablations=False):
    stem, labels, options = split_choices(question)
    direct_text = pipeline.run(image, question, variant='direct')['answer']
    direct = extract_letter(direct_text, labels)
    calls = 1

    def ask(prompt, system, limit):
        nonlocal calls
        calls += 1
        return pipeline.generate(image, prompt, system, max_tokens=limit)

    caption = ask(
        f'Question:\n{stem}\nFollow the requested format.',
        PROMPTS['DESCRIPTION_PROMPT'], EVIDENCE_LIMITS['caption'],
    )
    plan = ask(
        f'Question and choices:\n{question}\nAssign specific visual checks to the applicable experts. '
        'Write each role on a separate line. Use N/A for irrelevant experts. Do not select an option.',
        PROMPTS['DECISION_PROMPT'], EVIDENCE_LIMITS['decision'],
    )
    findings = {}
    for role, task in split_experts(plan).items():
        findings[role] = ask(
            f'Question: {stem}\nTask: {task}\nReport the features visible in this image that help '
            'with this task, and say if the image gives insufficient evidence. Use at most two sentences.',
            f'You are the {role}. Base your observation on the image.', EVIDENCE_LIMITS['expert'],
        )
    notes = '\n'.join(f'{role}: {finding}' for role, finding in findings.items())
    aggregate = ask(
        f'{question}\n\nImage description: {caption}\nExpert observations:\n{notes}\n'
        'Use the image to verify these provisional observations. Select the most supported option '
        'and begin your answer with its original letter.',
        'You are a knowledgeable pathologist skilled in integrating image evidence. The notes may be incorrect.',
        answer_limit,
    )
    candidate = extract_letter(aggregate, labels)
    checker = None
    margins = []
    if direct and candidate and direct != candidate:
        if record_ablations or rule == 'restored':
            checker = extract_letter(extract_checked_answer(ask(
                f'{question}\n\nCandidate Answer1: {candidate}. {options[labels.index(candidate)]}\n'
                f'Candidate Answer2: {direct}. {options[labels.index(direct)]}',
                PROMPTS['CHECKER_PROMPT'], answer_limit,
            )), labels)
        if (record_ablations or rule == 'restored_order_mean') and not any(
                ORDER_REFERENCE.search(option) for option in options):
            margins = verify(pipeline, image, stem, options[labels.index(direct)], options[labels.index(candidate)])
            calls += len(margins)
    candidates = {direct, candidate}
    checker_prediction = checker if checker in candidates and checker is not None else direct or candidate
    averaged = candidate if margins and supports_challenger(margins, 'order_mean') else direct or candidate
    variants = {'restored': checker_prediction, 'restored_order_mean': averaged}
    return {'direct_prediction': direct, 'candidate_prediction': candidate, 'prediction': variants[rule],
            **({'restored_predictions': variants} if record_ablations else {}),
            'review_log_odds': margins, 'model_calls': calls,
            'direct_answer': direct_text, 'caption': caption, 'expert_plan': plan,
            'expert_findings': findings, 'expert_answer': aggregate}
