"""Shared prompt, tokenizer and generation helpers for the Qwen BDE-OP pipeline."""

from __future__ import annotations

import re
import platform
from typing import Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


DEFAULT_MODEL = "Qwen/Qwen2.5-3B"
from qwen_prompts import SYSTEM_PROMPT, user_prompt, assistant_answer, chat_messages

# Supervised task serialization for the Base checkpoint, which has no chat template.
# The same template is used for training, evaluation and interactive inference.
BASE_TEMPLATE = (
    "{% for message in messages %}"
    "{% if message['role'] == 'system' %}Task instructions:\n{{ message['content'] }}\n\n"
    "{% elif message['role'] == 'user' %}Input:\n{{ message['content'] }}\n\n"
    "{% elif message['role'] == 'assistant' %}Answer:\n{{ message['content'] }}{{ eos_token }}\n\n"
    "{% else %}{{ raise_exception('Unsupported role in BDE-OP Base input') }}{% endif %}"
    "{% endfor %}"
    "{% if add_generation_prompt %}Answer:\n{% endif %}"
)
FP16_BASE_INITIAL_SCALE = 256.0


def configure_base_tokenizer(tokenizer):
    if tokenizer.eos_token_id == 151643 and type(tokenizer).__name__.startswith("Qwen2"):
        tokenizer.chat_template = BASE_TEMPLATE
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def configure_base_scaler(trainer, tokenizer):
    """Avoid initial FP16 overflow on Turing; resume restores its saved scaler."""
    scaler = trainer.accelerator.scaler
    if getattr(tokenizer, "eos_token_id", None) == 151643 and trainer.args.fp16 and scaler is not None:
        state = scaler.state_dict()
        state["scale"] = FP16_BASE_INITIAL_SCALE
        scaler.load_state_dict(state)


def model_dtype() -> torch.dtype:
    if torch.cuda.is_available():
        try:
            native_bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
        except TypeError:
            # Older Torch versions do not expose the emulation switch.
            native_bf16 = (torch.cuda.get_device_capability()[0] >= 8
                           and torch.cuda.is_bf16_supported())
        if native_bf16:
            return torch.bfloat16
    return torch.float16


def runtime_info(dtype: torch.dtype):
    """Record hardware-dependent arithmetic separately from the method recipe."""
    return dict(
        python=platform.python_version(),
        torch=str(torch.__version__),
        cuda_runtime=torch.version.cuda,
        gpu=torch.cuda.get_device_name() if torch.cuda.is_available() else None,
        gpu_capability=list(torch.cuda.get_device_capability()) if torch.cuda.is_available() else None,
        compute_dtype=str(dtype),
    )


def load_tokenizer(model_name: str, padding_side: str = "right"):
    tokenizer = AutoTokenizer.from_pretrained(
        model_name, padding_side=padding_side, trust_remote_code=True
    )
    # Qwen has no pad token in some releases. EOS is the correct padding token for
    # causal-LM batching and avoids introducing an untrained embedding.
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    return configure_base_tokenizer(tokenizer)


def load_4bit_model(model_name: str):
    if not torch.cuda.is_available():
        raise RuntimeError("QLoRA requires a CUDA GPU; no CUDA device is available.")
    dtype = model_dtype()
    quant_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=dtype,
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=quant_config,
        torch_dtype=dtype,
        device_map="auto",
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    )
    return model, dtype


def format_for_generation(tokenizer, trace: str, ask_cause: bool = False) -> str:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt(trace, ask_cause=ask_cause)},
    ]
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )


def extract_label(text: str) -> str:
    match = re.search(r"\bthe\s+trace\s+is\s+(normal|anomalous)\b", text, re.IGNORECASE)
    if not match:
        match = re.search(r"\b(normal|anomalous)\b", text, re.IGNORECASE)
    return match.group(1).lower() if match else ""


def input_device(model):
    return next(model.parameters()).device
