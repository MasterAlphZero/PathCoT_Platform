import torch
from transformers import LlavaForConditionalGeneration, AutoProcessor
from utils.register import register_class
from .base_visual_engine import BaseVisualEngine


@register_class(alias="LLava")
class LLavaEngine(BaseVisualEngine):
    def __init__(self, temperature=0.0, max_tokens=1000, device=0, *, model_path=None,
                 processor_path=None, gpu_memory=None):
        self.model_id = "llava-hf/llava-1.5-7b-hf"
        self.device = device
        options = {'dtype': torch.float16, 'low_cpu_mem_usage': True,
                   'local_files_only': model_path is not None}
        if gpu_memory is not None:
            options.update(device_map='auto', max_memory={device: gpu_memory, 'cpu': '12GiB'})
        self.model = LlavaForConditionalGeneration.from_pretrained(model_path or self.model_id, **options).eval()
        if gpu_memory is None:
            self.model = self.model.to(device)
        elif set(self.model.hf_device_map.values()) - {device, 'cpu'}:
            raise RuntimeError(f'Unplanned placement: {self.model.hf_device_map}')
        self.processor = AutoProcessor.from_pretrained(
            processor_path or self.model_id, local_files_only=processor_path is not None,
            **({} if processor_path is not None else {'revision': 'a272c74'}),
        )
        if not getattr(self.processor, 'patch_size', None):
            self.processor.patch_size = self.model.config.vision_config.patch_size
            self.processor.vision_feature_select_strategy = self.model.config.vision_feature_select_strategy
            self.processor.num_additional_image_tokens = 1
        self.temperature = temperature
        self.max_tokens = max_tokens

    def get_response(self, user_input, image, image_path, system_input=''):
        if system_input is not None:
            prompt = f"SYSTEM: {system_input}" + "\nUSER: <image>\n" + user_input + "\nASSISTANT:"
        else: 
            prompt = "\nUSER: <image>\n" + user_input + "\nASSISTANT:"
        inputs = self.processor(text=prompt, images=image, return_tensors='pt').to(self.device, torch.float16)
        with torch.inference_mode():
            output = self.model.generate(**inputs, max_new_tokens=self.max_tokens, do_sample=False)
        generated = output[0, inputs['input_ids'].shape[-1]:]
        return self.processor.decode(generated, skip_special_tokens=True).strip()
