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

PROMPTS = runpy.run_path(str(Path(__file__).resolve().parents[1] / 'method' / 'PathCoT_prompt.py'))
EXPERTS = ('Cellular Expert', 'Tissue Expert', 'Organ Expert', 'Biomarker Expert')
CHOICE_LINE = re.compile(r'^\s*([A-Z])[.)、：:]\s*\S', re.MULTILINE)
CHOICE_FORMAT = '\nStart the answer with one selected option letter: A, B, C, or D.'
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
    expected = '<one selected option letter>' if multiple_choice else '<answer>'
    response_format = f'Format the reply as Answer: {expected} followed by Rationale: <brief evidence summary>.'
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
                'model_url': url, 'default_mode': 'demo', 'model_status': details.get('status', 'offline')}

    def generate(self, image, question, system):
        if self.generate_override:
            return self.generate_override(image, question, system)
        output = BytesIO()
        image.save(output, format='PNG')
        try:
            response = requests.post(os.getenv('PATHCOT_MODEL_URL', 'http://127.0.0.1:8001').rstrip('/') + '/generate',
                json={'image': base64.b64encode(output.getvalue()).decode(), 'question': question,
                      'system': SAFE + system}, timeout=(5, 600))
            response.raise_for_status()
            payload = response.json()
            if not payload.get('text'):
                raise ModelUnavailable('模型返回空结果，请检查模型服务日志。')
            return payload['text']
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
        def ask(prompt, system=''):
            nonlocal calls
            calls += 1
            if on_event:
                on_event('progress', {'call': calls, 'text': '正在调用视觉语言模型'})
            return self.generate(image, prompt, system)
        context = '\n'.join(f"{row['role']}: {row['content']}" for row in (history or [])[-6:])
        choices = list(CHOICE_LINE.finditer(question))
        letters = ''.join(match[1] for match in choices)
        is_multiple_choice = len(letters) >= 2 and letters == ascii_uppercase[:len(letters)]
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
            answer = ask(answer_query, 'Answer the question directly based on the image.')
            stage('direct', '直接问答', answer)
        else:
            caption = stage('caption', '图像概览', ask(evidence_query + '\nDescribe visible image evidence relevant to the question.', PROMPTS['DESCRIPTION_PROMPT']))
            decision = stage('decision', '任务规划', ask(evidence_query + '\nObserved image description:\n' + caption + '\nList tasks using the expert role headings. Do not answer the question yet.', PROMPTS['DECISION_PROMPT']))
            responses = {}
            for name, task in split_experts(decision).items():
                responses[name] = ask(evidence_query + '\nTask: ' + task, f'You are the {name}. Give concise observable findings and limitations.')
            evidence = '\n\n'.join(f'{k}: {v}' for k, v in responses.items()) or 'Planner did not request specialist tasks.'
            stage('experts', '专家证据', evidence)
            answer = stage('summary', '证据聚合', ask(query + '\nDescription:\n' + caption + '\nExpert evidence:\n' + evidence + (choice_format if is_multiple_choice else ''),
                'Integrate evidence into a concise answer. Distinguish observations, inferences, and missing evidence.'))
            if variant == 'full':
                direct = stage('direct', '独立直接回答', ask(answer_query, 'Answer the question directly based on the image.'))
                checked = ask(*checker_request(query, answer, direct, is_multiple_choice))
                stage('checker', '答案复核', checked)
                answer = extract_checked_answer(checked)
        return {'id': str(uuid.uuid4()), 'created_at': datetime.now(timezone.utc).isoformat(),
                'mode': mode, 'variant': variant, 'question': question, 'answer': answer,
                'stages': stages, 'model_calls': calls, 'elapsed_seconds': round(time.perf_counter() - started, 3),
                'input_size': list(image.size), 'model': 'none' if mode == 'demo' else self.status()['model']}
