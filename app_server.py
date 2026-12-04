"""PathCoT local application. Run with python app_server.py."""
import base64
import binascii
from io import BytesIO
from pathlib import Path
import os
import warnings
import json
import queue
import threading

from flask import Flask, Response, jsonify, request, send_from_directory, stream_with_context
from PIL import Image, ImageOps, UnidentifiedImageError
from werkzeug.exceptions import HTTPException

from backend.pipeline import Pipeline, ModelUnavailable

ROOT = Path(__file__).resolve().parent
app = Flask(__name__, static_folder=str(ROOT / 'frontend'), static_url_path='/assets')
app.config['MAX_CONTENT_LENGTH'] = 24 * 1024 * 1024
pipeline = Pipeline()
EXAMPLES = [
    {'id': 'VQA4', 'title': 'PathMMU · PathCLS / Tiny Test 100',
     'file': 'pathmmu-tiny-pathcls-100.jpg', 'pathmmu': True,
     'reference_source': 'PathMMU 原题及参考答案 · 切片：Kriegsmann 等，SkinCancer（CC BY 4.0）'},
    {'id': 'VQA0', 'title': 'PathOPEN · 淋巴结 H&E（200×）',
     'file': 'img_pathopen_2_01_orig.jpg',
     'reference_source': 'PathOPEN · case 2 · CC BY 4.0（界面问题与参考答案为中文译文）'},
    {'id': 'VQA1', 'title': '细胞排列模式', 'file': '20250328110124.png'},
    {'id': 'VQA2', 'title': '细胞核与核质比', 'file': '20250401211520.png'},
    {'id': 'VQA3', 'title': '局部区域探索', 'file': '20250401212737.png'},
]


def read_image(value):
    if not isinstance(value, str) or not value:
        raise ValueError('请先上传图像。')
    try:
        raw = base64.b64decode(value.split(',')[-1], validate=True)
        if len(raw) > 16 * 1024 * 1024:
            raise ValueError('图像文件不能超过 16 MB。')
        with warnings.catch_warnings():
            warnings.simplefilter('error', Image.DecompressionBombWarning)
            with Image.open(BytesIO(raw)) as source:
                if source.format not in {'PNG', 'JPEG', 'TIFF', 'WEBP'}:
                    raise ValueError('仅支持 PNG、JPEG、TIFF 和 WebP 图像。')
                if source.width * source.height > 40_000_000:
                    raise ValueError('图像超过 4000 万像素，请先导出切片区域。')
                return ImageOps.exif_transpose(source).convert('RGB')
    except (binascii.Error, UnidentifiedImageError, OSError, Image.DecompressionBombWarning,
            Image.DecompressionBombError) as exc:
        raise ValueError('无法读取图像，请上传有效的 PNG/JPEG/TIFF/WebP 文件。') from exc


def data_body():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        raise ValueError('请求必须包含 JSON 对象。')
    return data


@app.errorhandler(Exception)
def error_response(exc):
    if isinstance(exc, ModelUnavailable):
        code, message = 503, str(exc)
    elif isinstance(exc, ValueError):
        code, message = 400, str(exc)
    elif isinstance(exc, HTTPException):
        code, message = exc.code, exc.description
    else:
        app.logger.exception('Request failed')
        code, message = 500, '服务发生错误，请检查服务终端日志。'
    return jsonify(success=False, error=message), code


@app.get('/')
def index():
    return send_from_directory(ROOT / 'frontend', 'index.html')


@app.get('/api/health')
def health():
    return jsonify(success=True, **pipeline.status())


def pathmmu_example():
    path = ROOT / 'data' / 'data.json'
    try:
        row = json.loads(path.read_text(encoding='utf-8-sig'))['PathCLS']['test_tiny'][100]
        if row['No'] != 100 or row['img'] != 'ea3dee411dd92b1f8b2269a072910f80af51a4f8d73632f71f58a1be0cbb9dd9.jpg':
            return None
        return '\n'.join((row['question'], *row['options'])), row['answer']
    except (OSError, KeyError, IndexError, ValueError, TypeError):
        return None


@app.get('/api/examples')
def examples():
    rows = []
    for sample in EXAMPLES:
        directory = ROOT / 'examples' / sample['id']
        if not (directory / sample['file']).is_file():
            continue
        if sample.get('pathmmu'):
            contents = pathmmu_example()
            if contents is None:
                continue
            question, reference = contents
        else:
            number = sample['id'][-1]
            question = (directory / f'question{number}.txt').read_text(encoding='utf-8').strip()
            ref_path = directory / f'answer{number}.txt'
            reference = ref_path.read_text(encoding='utf-8').strip() if ref_path.exists() else None
        rows.append({**sample, 'url': f"/api/examples/{sample['id']}/image", 'question': question,
                     'reference': reference,
                     'reference_source': sample.get('reference_source', '本地已有参考文本，未经独立专家复核；不是模型预测')})
    return jsonify(success=True, examples=rows)


@app.get('/api/examples/<sample_id>/image')
def example_image(sample_id):
    sample = next((s for s in EXAMPLES if s['id'] == sample_id), None)
    if not sample or not (ROOT / 'examples' / sample['id'] / sample['file']).is_file():
        return jsonify(success=False, error='示例不存在。'), 404
    return send_from_directory(ROOT / 'examples' / sample_id, sample['file'])


@app.post('/api/preview')
def preview():
    image = read_image(data_body().get('image'))
    output = BytesIO()
    image.save(output, format='PNG')
    return jsonify(success=True, width=image.width, height=image.height,
                   image='data:image/png;base64,' + base64.b64encode(output.getvalue()).decode())


def prepare_analysis(data):
    image = read_image(data.get('image'))
    question = data.get('question', data.get('message', '请描述图像中可观察的细胞与组织特征。'))
    if not isinstance(question, str) or not question.strip() or len(question) > 4000:
        raise ValueError('问题不能为空，且不能超过 4000 字符。')
    mode = data.get('mode', 'demo')
    variant = data.get('variant', 'full')
    if mode not in {'demo', 'model'} or variant not in {'direct', 'no_checker', 'full', 'order_mean'}:
        raise ValueError('不支持的运行模式或实验配置。')
    region = data.get('region')
    original_size = image.size
    if request.path.endswith('analyze-region') and region is None:
        raise ValueError('请先框选区域。')
    if region is not None:
        if not isinstance(region, dict):
            raise ValueError('选区格式错误。')
        values = [region.get(k) for k in ('x1', 'y1', 'x2', 'y2')]
        if any(type(v) not in (int, float) or not __import__('math').isfinite(v) for v in values):
            raise ValueError('选区坐标必须是有限数值。')
        x1, y1, x2, y2 = map(round, values)
        if not (0 <= x1 < x2 <= image.width and 0 <= y1 < y2 <= image.height):
            raise ValueError('选区超出图像边界，或选区面积为零。')
        image = image.crop((x1, y1, x2, y2))
        region = dict(zip(('x1', 'y1', 'x2', 'y2'), (x1, y1, x2, y2)))
    history = data.get('history', [])
    if not isinstance(history, list) or len(history) > 12:
        raise ValueError('对话历史格式错误，最多允许 12 条。')
    for row in history:
        if (not isinstance(row, dict) or row.get('role') not in {'user', 'assistant'} or
                not isinstance(row.get('content'), str) or len(row['content']) > 8000):
            raise ValueError('对话历史内容格式错误。')
    return image, question.strip(), mode, variant, history, region, original_size


@app.post('/api/chat')
@app.post('/api/analyze')
@app.post('/api/analyze-region')
def analyze():
    image, question, mode, variant, history, region, original_size = prepare_analysis(data_body())
    result = pipeline.run(image, question, mode, variant, history)
    result['region'] = region
    result['original_size'] = original_size
    return jsonify(success=True, result=result, response=result['answer'], analysis=result['answer'])


@app.post('/api/chat/stream')
def stream_chat():
    image, question, mode, variant, history, region, original_size = prepare_analysis(data_body())
    events = queue.Queue()
    disconnected = threading.Event()

    def publish(kind, value):
        if disconnected.is_set():
            raise ModelUnavailable('Client disconnected')
        events.put((kind, value))

    def work():
        try:
            result = pipeline.run(image, question, mode, variant, history, on_event=publish)
            result.update(region=region, original_size=original_size)
            publish('result', result)
        except Exception as exc:
            events.put(('error', {'error': str(exc) if isinstance(exc, (ValueError, ModelUnavailable)) else '推理服务发生错误，请查看终端日志。'}))
        finally:
            events.put(('done', {}))

    @stream_with_context
    def generate():
        threading.Thread(target=work, daemon=True).start()
        try:
            while True:
                try:
                    kind, value = events.get(timeout=10)
                except queue.Empty:
                    yield ': heartbeat\n\n'
                    continue
                yield 'event: ' + kind + '\ndata: ' + json.dumps(value, ensure_ascii=False) + '\n\n'
                if kind == 'done':
                    break
        finally:
            disconnected.set()
    return Response(generate(), mimetype='text/event-stream',
                    headers={'Cache-Control': 'no-cache', 'X-Accel-Buffering': 'no'})


if __name__ == '__main__':
    port = int(os.getenv('PORT', '5000'))
    print(f'PathCoT 工作台 http://127.0.0.1:{port}', flush=True)
    app.run(host='127.0.0.1', port=port, debug=False, threaded=True)
