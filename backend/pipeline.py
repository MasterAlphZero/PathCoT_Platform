"""Single-image PathCoT orchestration with auditable stage outputs."""
import base64
from datetime import datetime, timezone
from io import BytesIO
import os
from pathlib import Path
import re
import runpy
from string import ascii_uppercase
import time
import uuid

from PIL import ImageStat
import requests

from backend.choice_review import CHOICE_LINE, split_choices

PROMPTS = runpy.run_path(str(Path(__file__).resolve().parents[1] / 'method' / 'PathCoT_prompt.py'))
EXPERTS = ('Cellular Expert', 'Tissue Expert', 'Organ Expert', 'Biomarker Expert')
CHOICE_FORMAT = '\nStart the answer with one selected option letter: A, B, C, or D.'
FAST_ANSWER_LIMIT = 64
FAST_EVAL_LIMITS = {'caption': 80, 'decision': 160, 'expert': 64,
                    'summary': FAST_ANSWER_LIMIT, 'direct': FAST_ANSWER_LIMIT, 'checker': FAST_ANSWER_LIMIT}



def evaluation_limits():
    return FAST_EVAL_LIMITS if os.getenv('PATHCOT_FAST_EVAL') == '1' else {}


SAFE = ('Answer in Chinese if the question is Chinese. Report only observable evidence and uncertainties. '
        'Do not infer immunohistochemistry, molecular status, prognosis or treatment from H&E alone. '
        'Do not invent measurements or diagnoses. This is a research prototype. ')


class ModelUnavailable(RuntimeError):
    pass


def split_experts(text):
    clean = text.replace('**', '')
    pattern = r'(Cellular Expert|Tissue Expert|Organ Expert|Biomarker Expert|Morphology Expert)\s*:\s*'
    matches = list(re.finditer(pattern, clean, re.I))
    tasks = {}
    for index, match in enumerate(matches):
        task = clean[match.end():matches[index + 1].start() if index + 1 < len(matches) else len(clean)].strip()
        task = re.sub(r'\n\s*\d+[.)]\s*$', '', task).strip()
        if not task or re.match(r'^(?:N/A\b|None\b|No\b|Not required\b|Not needed\b|无需|不需要)', task, re.I):
            continue
        name = next((n for n in EXPERTS if n.lower() == match[1].lower()), 'Organ Expert')
        tasks[name] = task
    return tasks


def checker_request(question, aggregate, direct, multiple_choice):
    if multiple_choice:
        prompt = (
            f"{PROMPTS['CHECKER_PROMPT']}\nQuestion and options:\n{question}\n\n"
            f'Candidate Answer1: {aggregate.strip()}\nCandidate Answer2: {direct.strip()}'
        )
        return prompt, ''

    response_format = 'Format the reply as Answer: <answer> followed by Rationale: <brief evidence summary>.'
    prompt = f'{question}\nCandidate 1:\n{aggregate}\nCandidate 2:\n{direct}\n{response_format}'
    return prompt, 'Compare candidates with the image. Do not force either if unsupported.'


def extract_checked_answer(text):
    match = re.search(r'Answer:\s*([\s\S]*?)(?:Rationale:|$)', text, re.I)
    return match[1].strip() if match and match[1].strip() else text


class Pipeline:
    def __init__(self, generate=None):
        self.generate_override = generate

    def status(self):
        url = os.getenv('PATHCOT_MODEL_URL', 'http://127.0.0.1:8001').rstrip('/')
        try:
            response = requests.get(url + '/health', timeout=1)
            response.raise_for_status()
            details = response.json()
            ready = details.get('ready') is True
        except (requests.RequestException, ValueError):
            ready, details = False, {}
        return {'model_ready': ready, 'model': details.get('model', 'llava-hf/llava-1.5-7b-hf'),
                'model_url': url, 'default_mode': 'demo', 'model_status': details.get('status', 'offline'),
                'stage_token_limits': evaluation_limits()}

    def generate(self, image, question, system, *, max_tokens=None):
        if self.generate_override:
            return self.generate_override(image, question, system)
        settings = {} if max_tokens is None else {'max_tokens': max_tokens}
        response = self.request_model(image, question, system, **settings)
        if not response.get('text'):
            raise ModelUnavailable('模型返回空结果，请检查模型服务日志。')
        return response['text']

    def request_model(self, image, question, system, **settings):
        output = BytesIO()
        image.save(output, format='PNG')
        payload = {'image': base64.b64encode(output.getvalue()).decode(), 'question': question,
                   'system': SAFE + system, **settings}
        try:
            response = requests.post(os.getenv('PATHCOT_MODEL_URL', 'http://127.0.0.1:8001').rstrip('/') + '/generate',
                                     json=payload, timeout=(5, 600))
            response.raise_for_status()
            return response.json()
        except (requests.RequestException, ValueError) as exc:
            raise ModelUnavailable('LLaVA 服务尚未就绪或推理失败。请按“本机启动”说明执行模型命令，查看终端日志后重试。') from exc

    def run(self, image, question, mode='model', variant='full', history=None, on_event=None):
        started = time.perf_counter()
        stages = []
        calls = 0
        def stage(key, title, text):
            item = {'key': key, 'title': title, 'text': text}
            stages.append(item)
            if on_event:
                on_event('stage', item)
            return text
        def progress():
            nonlocal calls
            calls += 1
            if on_event:
                on_event('progress', {'call': calls, 'text': '正在调用视觉语言模型'})
        def ask(prompt, system='', *, step=None):
            progress()
            return self.generate(image, prompt, system, max_tokens=limits.get(step))

        context = '\n'.join(f"{row['role']}: {row['content']}" for row in (history or [])[-6:])
        choices = list(CHOICE_LINE.finditer(question))
        letters = ''.join(match[1] for match in choices)
        is_multiple_choice = len(letters) >= 2 and letters == ascii_uppercase[:len(letters)]
        limits = evaluation_limits() if is_multiple_choice else {}
        choice_format = CHOICE_FORMAT
        if is_multiple_choice and letters != 'ABCD':
            choice_format = '\nStart the answer with one selected option letter: ' + ', '.join(letters) + '.'
        evidence_question = question[:choices[0].start()].strip() if is_multiple_choice else question
        context_prefix = f'Previous conversation (context only):\n{context}\nCurrent question: ' if context else ''
        query = context_prefix + question
        evidence_query = context_prefix + evidence_question
        answer_query = query + (choice_format if is_multiple_choice else '')
        if mode == 'demo':
            means = [round(v, 1) for v in ImageStat.Stat(image.resize((128, 128))).mean]
            stage('caption', '图像概览', f'输入已解码为 RGB 图像，尺寸 {image.width} × {image.height} 像素；缩略图 RGB 通道均值为 {means}。这是图像统计，不是病理判断。')
            stage('decision', '任务规划示例', '演示流程：观察细胞形态与组织结构，并记录证据不足的项目。未运行任务规划模型。')
            stage('experts', '专家模块示例', '细胞 / 组织 / 器官 / 标志物为提示词角色，共享同一模型，并非四个独立训练模型。当前未调用任何专家模型。')
            stage('checker', '一致性检查示例', '真实模式将比较聚合答案与直接答案。演示模式没有生成候选答案，也没有运行检查器。')
            answer = '图像与问题已接收。当前为演示模式，未调用 LLaVA，不能据此得出细胞特征、病理诊断或治疗结论。切换到 LLaVA 推理并启动模型服务后，可获得真实模型输出。'
        elif variant == 'direct':
            answer = ask(answer_query, 'Answer the question directly based on the image.', step='direct')
            stage('direct', '直接问答', answer)
        elif variant == 'order_mean':
            if not is_multiple_choice:
                raise ValueError('换序复核需要逐行标注的选择题。')
            if history:
                raise ValueError('换序复核按单题评测，请先清空对话再提交。')
            from backend.expert_review import review

            # Use the same protocol as the standalone order_mean evaluator.
            progress()
            direct = stage('direct', '独立直接回答', self.generate(
                image, answer_query, 'Answer the question directly based on the image.',
                max_tokens=FAST_ANSWER_LIMIT))
            result = review(self, image, question, FAST_ANSWER_LIMIT, 'order_mean',
                            direct_answer=direct, on_stage=stage, on_call=progress)
            selected = result['prediction']
            margins = result['review_log_odds']
            if margins:
                details = '两种候选顺序的对数分数差：' + '、'.join(f'{margin:+.3f}' for margin in margins)
                details += f'。平均差 {sum(margins)/len(margins):+.3f}。'
            else:
                details = '无需换序比较。'
            stage('checker', '换序复核', details +
                  ('采纳专家候选。' if result['override'] else '沿用直接回答。'))
            _, labels, options = split_choices(question)
            answer = f'{selected}) {options[labels.index(selected)]}' if selected else direct
        else:
            caption_prompt = evidence_query + '\nDescribe visible image evidence relevant to the question.'
            if limits:
                caption_prompt += ' Use one short paragraph.'
            caption = stage('caption', '图像概览', ask(caption_prompt, PROMPTS['DESCRIPTION_PROMPT'], step='caption'))
            plan_prompt = (evidence_query + '\nObserved image description:\n' + caption
                           + '\nList tasks using the expert role headings. Do not answer the question yet.')
            plan_system = PROMPTS['DECISION_PROMPT']
            if limits:
                plan_system = plan_system.split('When faced with a question', 1)[0]
                plan_prompt = (query + '\nObserved image description:\n' + caption
                               + '\nWrite exactly four short lines in this order: Cellular Expert, Tissue Expert, '
                               'Organ Expert, Biomarker Expert. On each line write Role: visual task. '
                               'Give a specific task for each relevant role and N/A for each irrelevant role. '
                               'Do not give an answer or rationale.')
            decision = stage('decision', '任务规划', ask(plan_prompt, plan_system, step='decision'))
            responses = {}
            for name, task in split_experts(decision).items():
                instruction = f'You are the {name}. Give concise observable findings and limitations.'
                if limits:
                    instruction += ' Use at most two short sentences.'
                responses[name] = ask(evidence_query + '\nTask: ' + task, instruction, step='expert')
            evidence = '\n\n'.join(f'{k}: {v}' for k, v in responses.items()) or 'Planner did not request specialist tasks.'
            stage('experts', '专家证据', evidence)
            answer = stage('summary', '证据聚合', ask(query + '\nDescription:\n' + caption + '\nExpert evidence:\n' + evidence + (choice_format if is_multiple_choice else ''),
                'Integrate evidence into a concise answer. Distinguish observations, inferences, and missing evidence.', step='summary'))
            if variant == 'full':
                direct = stage('direct', '独立直接回答', ask(answer_query, 'Answer the question directly based on the image.', step='direct'))
                checked = ask(*checker_request(query, answer, direct, is_multiple_choice), step='checker')
                stage('checker', '答案复核', checked)
                answer = extract_checked_answer(checked)
        return {'id': str(uuid.uuid4()), 'created_at': datetime.now(timezone.utc).isoformat(),
                'mode': mode, 'variant': variant, 'question': question, 'answer': answer,
                'stages': stages, 'model_calls': calls,
                'elapsed_seconds': round(time.perf_counter() - started, 3),
                'input_size': list(image.size), 'model': 'none' if mode == 'demo' else self.status()['model']}
