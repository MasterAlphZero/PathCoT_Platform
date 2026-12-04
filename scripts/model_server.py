"""Loopback-only, single-model LLaVA worker. No Gradio or Flask dependency."""
import argparse
import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
from string import ascii_uppercase
import sys
import threading
import traceback

from PIL import Image, ImageOps


class Worker:
    def __init__(self, args):
        self.args = args
        self.lock = threading.Lock()
        self.ready = False
        self.status = 'loading'

    def load(self):
        try:
            import torch
            from transformers import AutoProcessor, LlavaForConditionalGeneration, BitsAndBytesConfig
            self.torch = torch
            kwargs = {'device_map': 'auto', 'low_cpu_mem_usage': True,
                      'torch_dtype': torch.float16 if torch.cuda.is_available() else torch.float32,
                      'local_files_only': not self.args.allow_download}
            if self.args.quantization != 'none':
                if not torch.cuda.is_available():
                    raise RuntimeError('Quantization needs a supported CUDA environment. Use --quantization none for CPU.')
                kwargs['quantization_config'] = BitsAndBytesConfig(
                    load_in_4bit=self.args.quantization == '4bit', load_in_8bit=self.args.quantization == '8bit',
                    bnb_4bit_quant_type='nf4', bnb_4bit_compute_dtype=torch.float16,
                    bnb_4bit_use_double_quant=True)
            self.processor = AutoProcessor.from_pretrained(self.args.model, local_files_only=not self.args.allow_download)
            self.model = LlavaForConditionalGeneration.from_pretrained(self.args.model, **kwargs).eval()
            if not getattr(self.processor, 'patch_size', None):
                self.processor.patch_size = self.model.config.vision_config.patch_size
                self.processor.vision_feature_select_strategy = self.model.config.vision_feature_select_strategy
                self.processor.num_additional_image_tokens = 1
            self.ready, self.status = True, 'ready'
            print('LLaVA ready on http://127.0.0.1:' + str(self.args.port), flush=True)
        except Exception as exc:
            self.status = 'load_failed: ' + type(exc).__name__
            traceback.print_exc()

    def generate(self, data):
        raw = base64.b64decode(data['image'], validate=True)
        with Image.open(BytesIO(raw)) as source:
            if source.width * source.height > 40_000_000:
                raise ValueError('Image exceeds pixel limit')
            image = ImageOps.exif_transpose(source).convert('RGB')
        question, system = data.get('question', ''), data.get('system', '')
        if not isinstance(question, str) or not isinstance(system, str) or len(question) + len(system) > 50000:
            raise ValueError('Invalid prompt')
        max_tokens = data.get('max_tokens', self.args.max_tokens)
        if type(max_tokens) is not int or not 1 <= max_tokens <= self.args.max_tokens:
            raise ValueError('max_tokens must be an integer between 1 and the worker limit.')
        # The published LLaVA-1.5 checkpoint uses the Vicuna chat format.
        prompt = f'{system}\nUSER: <image>\n{question}\nASSISTANT:'
        inputs = self.processor(images=image, text=prompt, return_tensors='pt')
        inputs = inputs.to(self.model.device, dtype=self.model.dtype)
        labels = data.get('choice_labels')
        with self.torch.inference_mode():
            if labels is not None:
                return self.choice_log_probs(inputs, labels)
            output = self.model.generate(**inputs, max_new_tokens=max_tokens, do_sample=False)
        generated = output[0][inputs['input_ids'].shape[-1]:]
        return self.processor.decode(generated, skip_special_tokens=True).strip()

    def choice_log_probs(self, inputs, labels):
        if not isinstance(labels, str) or not 2 <= len(labels) <= 26 or labels != ascii_uppercase[:len(labels)]:
            raise ValueError('choice_labels must be consecutive uppercase letters beginning with A.')
        tokenizer = self.processor.tokenizer
        tokens = [tokenizer.encode(label, add_special_tokens=False) for label in labels]
        if any(len(t) != 1 for t in tokens) or len({t[0] for t in tokens}) != len(labels):
            raise ValueError('Choice labels must have unique single-token encodings.')
        logits = self.model(**inputs, use_cache=False, logits_to_keep=1).logits[0, -1]
        scores = logits[[t[0] for t in tokens]].float().log_softmax(dim=0).tolist()
        return dict(zip(labels, scores))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', default='llava-hf/llava-1.5-7b-hf')
    parser.add_argument('--quantization', choices=['4bit', '8bit', 'none'], default='4bit')
    parser.add_argument('--port', type=int, default=8001)
    parser.add_argument('--max-tokens', type=int, default=384)
    parser.add_argument('--allow-download', action='store_true', help='Allow fetching public model files when missing')
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    if args.check_only:
        import importlib.util
        for name in ('torch', 'transformers', 'accelerate', 'bitsandbytes'):
            print(name, bool(importlib.util.find_spec(name)))
        import torch
        print('CUDA', torch.cuda.is_available())
        print('Model', args.model)
        return
    worker = Worker(args)

    class Handler(BaseHTTPRequestHandler):
        def reply(self, code, data):
            body = json.dumps(data, ensure_ascii=False).encode('utf-8')
            self.send_response(code)
            self.send_header('Content-Type', 'application/json; charset=utf-8')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path != '/health':
                self.reply(404, {'error': 'Not found'})
                return
            self.reply(200, {'ready': worker.ready, 'model': args.model, 'status': worker.status,
                             'quantization': args.quantization, 'max_tokens': args.max_tokens})

        def do_POST(self):
            if self.path != '/generate':
                self.reply(404, {'error': 'Not found'})
                return
            if not worker.ready:
                self.reply(503, {'error': worker.status})
                return
            if not worker.lock.acquire(blocking=False):
                self.reply(429, {'error': 'Model is busy. Retry after the current request.'})
                return
            try:
                length = int(self.headers.get('Content-Length', '0'))
                if not 0 < length <= 24 * 1024 * 1024:
                    self.reply(413, {'error': 'Invalid request size'})
                    return
                data = json.loads(self.rfile.read(length))
                result = worker.generate(data)
                self.reply(200, {'choice_log_probs': result} if isinstance(result, dict) else {'text': result})
            except Exception:
                traceback.print_exc()
                self.reply(500, {'error': 'Inference failed; inspect the worker log.'})
            finally:
                worker.lock.release()

    server = ThreadingHTTPServer(('127.0.0.1', args.port), Handler)
    threading.Thread(target=worker.load, daemon=True).start()
    print('Model worker starting; /health reports readiness.', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == '__main__':
    main()
