import torch
from torch import nn

from .vision_encoder import (
    MoPImageProcessor, MoPVisionEncoderConfig, MoPVisionEncoderModel,
)


class MoPVisionEncoder(nn.Module):
    def __init__(self, vision_encoder, args, delay_load=False):
        super().__init__()

        self.is_loaded = False

        self.vision_encoder_name = vision_encoder
        self.args = args

        if not delay_load:
            # self.attn_implementation = getattr(args, 'mm_attn_implementation', 'flash_attention_2')
            self.attn_implementation = getattr(args, '_attn_implementation', 'flash_attention_2')
            self.load_model(self.args)
        else:
            # uncertain whether flash-attention-2 is supported during inference phase.
            self.attn_implementation = 'sdpa' # 'eager'
            self.cfg_only = MoPVisionEncoderConfig.from_pretrained(self.vision_encoder_name)

    def load_model(self, args):
        if self.is_loaded:
            print('Vision tower is already loaded, `load model` call again, skipping.')
            return

        self.image_processor = MoPImageProcessor.from_pretrained(self.vision_encoder_name)
        self.cfg_only = MoPVisionEncoderConfig.from_pretrained(self.vision_encoder_name)

        self.vision_encoder = MoPVisionEncoderModel.from_pretrained(
            self.vision_encoder_name, torch_dtype=args.torch_dtype,
            attn_implementation=self.attn_implementation, model_cfg=args,
        )

        self.is_loaded = True

    def forward(self, pixel_values, grid_sizes, merge_sizes, domain_identifiers=None, **kwargs):
        return self.vision_encoder(pixel_values, grid_sizes, merge_sizes, domain_identifiers)

    @property
    def dummy_feature(self):
        return torch.zeros(1, self.hidden_size, device=self.device, dtype=self.dtype)

    @property
    def dtype(self):
        return self.vision_encoder.dtype

    @property
    def device(self):
        return self.vision_encoder.device

    @property
    def config(self):
        if self.is_loaded:
            return self.vision_encoder.config
        else:
            return self.cfg_only

    @property
    def hidden_size(self):
        return self.config.hidden_size

    @property
    def num_patches(self):
        return -1

    @property
    def num_patches_per_side(self):
        return -1

    @property
    def image_size(self):
        return -1


def build_vision_encoder(vision_encoder_cfg, **kwargs):
    vision_encoder = getattr(vision_encoder_cfg, 'mm_vision_encoder', getattr(vision_encoder_cfg, 'vision_encoder', None))

    return MoPVisionEncoder(vision_encoder, args=vision_encoder_cfg, **kwargs)
