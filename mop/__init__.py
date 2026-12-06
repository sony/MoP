import torch

from .constants import DEFAULT_PROBE_TOKEN
from .mm_utils import KeywordsStoppingCriteria
from .model import load_pretrained_model
from .model.processor import MoPProcessor


def model_init(model_path, max_visual_tokens=None, **kwargs):
    tokenizer, model, image_processor = load_pretrained_model(model_path, **kwargs)
    if max_visual_tokens is not None:
        image_processor.max_tokens = max_visual_tokens

    if tokenizer.pad_token is None and tokenizer.unk_token is not None:
        tokenizer.pad_token = tokenizer.unk_token

    tokenizer.add_tokens([DEFAULT_PROBE_TOKEN], special_tokens=True)
    model.config.probe_token_index = tokenizer.convert_tokens_to_ids(DEFAULT_PROBE_TOKEN) # out of caution, update probe token index in model config to match the loaded model's tokenizer


    include_general_domain = getattr(model.config, "include_general_domain", False)
    processor = MoPProcessor(image_processor, tokenizer, include_visual_tokens=model.config.include_visual_tokens, include_visual_probes=model.config.include_visual_probes, num_visual_probes=model.config.num_visual_probes, include_general_domain=include_general_domain)

    return model, processor


def mm_infer(data_dict, model, tokenizer, modal='video', domain_identifier=None, **kwargs):
    keywords = [tokenizer.eos_token]
    stopping_criteria = KeywordsStoppingCriteria(keywords, tokenizer, data_dict["input_ids"])

    do_sample = kwargs.get('do_sample', False)
    temperature = kwargs.get('temperature', 0.2 if do_sample else 1.0)
    top_p = kwargs.get('top_p', 0.9 if do_sample else 1.0)
    top_k = kwargs.get('top_k', 20 if do_sample else 50)
    max_new_tokens = kwargs.get('max_new_tokens', 2048)

    model_domain_names = list(getattr(model.config, "domain_names", []) or [])
    include_general_domain = bool(getattr(model.config, "include_general_domain", False))

    if domain_identifier is None:
        if include_general_domain:
            domain_identifier = "general"
        elif model_domain_names:
            domain_identifier = model_domain_names[0]
        else:
            domain_identifier = "general"
    elif model_domain_names and domain_identifier not in model_domain_names:
        if include_general_domain:
            domain_identifier = "general"
        else:
            domain_identifier = model_domain_names[0]

    # Allow callers to pass per-chunk routing (e.g., mixed audio+video in one sample).
    if "modals" not in data_dict:
        data_dict["modals"] = modal if isinstance(modal, list) else [modal]
    if "domain_identifiers" not in data_dict:
        data_dict["domain_identifiers"] = (
            domain_identifier if isinstance(domain_identifier, list) else [domain_identifier]
        )
    data_dict = {k: v.cuda() if isinstance(v, torch.Tensor) else v for k, v in data_dict.items()}
    if "pixel_values" in data_dict:
        data_dict["pixel_values"] = data_dict["pixel_values"].to(torch.bfloat16)

    with torch.inference_mode():
        output_ids = model.generate(
            **data_dict,
            do_sample=do_sample,
            temperature=temperature,
            max_new_tokens=max_new_tokens,
            top_p=top_p,
            top_k=top_k,
            use_cache=True,
            stopping_criteria=[stopping_criteria],
            pad_token_id=tokenizer.eos_token_id,
        )

    outputs = tokenizer.batch_decode(output_ids, skip_special_tokens=True)[0].strip()

    return outputs
