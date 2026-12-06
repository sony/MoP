# Adopted from https://github.com/haotian-liu/LLaVA. Below is the original copyright:
#    Copyright 2023 Haotian Liu
#
#    Licensed under the Apache License, Version 2.0 (the "License");
#    you may not use this file except in compliance with the License.
#    You may obtain a copy of the License at
#
#        http://www.apache.org/licenses/LICENSE-2.0
#
#    Unless required by applicable law or agreed to in writing, software
#    distributed under the License is distributed on an "AS IS" BASIS,
#    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#    See the License for the specific language governing permissions and
#    limitations under the License.
import os
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoTokenizer

from .mop_qwen2 import MoPQwen2Config, MoPQwen2ForCausalLM

VLLMs = {"mop_qwen2": MoPQwen2ForCausalLM}
VLLMConfigs = {"mop_qwen2": MoPQwen2Config}


def load_pretrained_model(model_path, model_base=None, device_map="auto"):
    """Rebuild a MoP model from its converted base, learned probes/projectors and LoRA."""
    checkpoint = Path(model_path)
    for filename in ("config.json", "adapter_config.json", "adapter_model.bin", "non_lora_trainables.bin"):
        if not (checkpoint / filename).is_file():
            raise FileNotFoundError(checkpoint / filename)
    model_base = model_base or os.environ.get("MOP_BASE_MODEL")
    if not model_base:
        raise ValueError("Set MOP_BASE_MODEL to the converted VideoLLaMA3-7B-Image directory.")
    metadata, _ = MoPQwen2Config.get_config_dict(checkpoint)
    if metadata.get("model_type") not in ("mop_qwen2", "viscop_qwen2"):
        raise ValueError(f"Unsupported MoP checkpoint model_type: {metadata.get('model_type')!r}")
    config = MoPQwen2Config.from_dict(metadata)
    tokenizer = AutoTokenizer.from_pretrained(model_base, use_fast=False)
    model = MoPQwen2ForCausalLM.from_pretrained(
        model_base, config=config, low_cpu_mem_usage=True, torch_dtype=config.torch_dtype,
        attn_implementation="flash_attention_2", device_map=device_map,
    )
    weights = torch.load(checkpoint / "non_lora_trainables.bin", map_location="cpu", weights_only=True)
    weights = {key.removeprefix("base_model.model."): value for key, value in weights.items()}
    expected = {k for k in model.state_dict() if any(part in k for part in (
        "interaction_modules", "visual_probes", "mm_projector",
    ))}
    missing = expected.difference(weights)
    if missing:
        raise ValueError(f"Missing trained MoP weights: {sorted(missing)[:5]}")
    unexpected = model.load_state_dict(weights, strict=False).unexpected_keys
    if unexpected:
        raise ValueError(f"Unrecognized trained MoP weights: {unexpected[:5]}")
    model = PeftModel.from_pretrained(model, str(checkpoint)).merge_and_unload()
    model.eval()
    return tokenizer, model, model.get_vision_encoder().image_processor
