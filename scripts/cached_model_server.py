"""Run the existing LLaVA worker with a one-image preprocessing and vision cache.

Prompts, checkpoint, quantization, generation and API responses are inherited from
model_server. Only deterministic image work is reused between requests.
"""
from copy import copy
from hashlib import sha256

from scripts import model_server


class LastImage:
    def __init__(self):
        self.key = None
        self.value = None
        self.hits = 0

    def get(self, key, compute):
        if key != self.key or self.value is None:
            self.value = compute()
            self.key = key
        else:
            self.hits += 1
        return self.value


def size_key(image_sizes):
    if image_sizes is None:
        return None
    if hasattr(image_sizes, 'tolist'):
        image_sizes = image_sizes.tolist()
    return tuple(tuple(shape) for shape in image_sizes)


class CachedWorker(model_server.Worker):
    def __init__(self, args):
        super().__init__(args)
        self.image_key = None
        self.preprocessed = LastImage()
        self.projected = LastImage()
        self.cache_installed = False
        self.reported_hit = False

    def install_cache(self):
        image_processor = self.processor.image_processor
        preprocess = image_processor.preprocess
        multimodal_model = self.model.model
        project_image = multimodal_model.get_image_features

        def cached_preprocess(images, *args, **kwargs):
            # The inherited worker sends one image and fixed preprocessing options.
            if self.image_key is None:
                return preprocess(images, *args, **kwargs)
            key = (self.image_key, repr(args), repr(sorted(kwargs.items())))
            features = self.preprocessed.get(key, lambda: preprocess(images, *args, **kwargs))
            # Keep the cached mapping isolated from BatchFeature.to() and merges.
            return copy(features)

        def cached_projection(pixel_values, vision_feature_layer=None,
                              vision_feature_select_strategy=None, **kwargs):
            def calculate():
                return project_image(pixel_values, vision_feature_layer,
                                     vision_feature_select_strategy, **kwargs)

            if self.image_key is None or kwargs.keys() - {'image_sizes'}:
                return calculate()
            layer = (tuple(vision_feature_layer) if isinstance(vision_feature_layer, list)
                     else vision_feature_layer)
            key = (self.image_key, tuple(pixel_values.shape), pixel_values.dtype,
                   pixel_values.device, layer, vision_feature_select_strategy,
                   size_key(kwargs.get('image_sizes')))
            # LLaVA concatenates these projected features into a new tensor.
            return self.projected.get(key, calculate)

        image_processor.preprocess = cached_preprocess
        multimodal_model.get_image_features = cached_projection
        self.cache_installed = True

    def generate(self, data):
        # The inherited HTTP handler holds the model lock for this whole call.
        if not self.cache_installed:
            self.install_cache()
        image = data.get('image')
        self.image_key = sha256(image.encode('ascii')).digest() if isinstance(image, str) else None
        try:
            answer = super().generate(data)
            if self.projected.hits and not self.reported_hit:
                print('Image cache verified: reused projected features in the live worker.', flush=True)
                self.reported_hit = True
            return answer
        finally:
            self.image_key = None


if __name__ == '__main__':
    model_server.Worker = CachedWorker
    model_server.main()
