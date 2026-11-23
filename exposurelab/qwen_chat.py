"""One explicit non-thinking rendering policy for Qwen training and evaluation."""

from __future__ import annotations

import hashlib


MODEL_ID = "Qwen/Qwen3.8-27B"
MODEL_REVISION = "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0"
NONTHINKING_KWARGS = {"enable_thinking": False, "preserve_thinking": True}
EMPTY_THINK_PREFIX = "<|im_start|>assistant\n<think>\n\n</think>\n\n"


def render_nonthinking(tokenizer, messages, *, add_generation_prompt=False, tokenize=False):
    """Keep native empty-think delimiters, but request no deliberation."""
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=add_generation_prompt,
        **NONTHINKING_KWARGS,
    )
    if add_generation_prompt and not text.endswith(EMPTY_THINK_PREFIX):
        raise ValueError("Non-thinking generation prefix differs from the pinned Qwen template.")
    if tokenize:
        tokens = tokenizer.encode(text, add_special_tokens=False)
        direct = tokenizer.apply_chat_template(
            messages, tokenize=True, return_dict=False,
            add_generation_prompt=add_generation_prompt,
            **NONTHINKING_KWARGS,
        )
        if list(tokens) != list(direct):
            raise ValueError("String and tokenized non-thinking templates disagree.")
        return tokens
    return text


def rendering_receipt(tokenizer):
    """Verify training and evaluation share the same answer-start prefix."""
    messages = [{"role": "user", "content": "Name the city."}]
    prefix = render_nonthinking(tokenizer, messages, add_generation_prompt=True)
    answer = "Bellora City."
    complete = render_nonthinking(
        tokenizer, [*messages, {"role": "assistant", "content": answer}]
    )
    if not complete.startswith(prefix + answer):
        raise ValueError("Training answer prefix differs from evaluation answer prefix.")
    prefix_ids = render_nonthinking(
        tokenizer, messages, add_generation_prompt=True, tokenize=True
    )
    return {
        "model": MODEL_ID,
        "revision": MODEL_REVISION,
        "chat_template_kwargs": dict(NONTHINKING_KWARGS),
        "chat_template_sha256": hashlib.sha256(tokenizer.chat_template.encode()).hexdigest(),
        "generation_prefix_sha256": hashlib.sha256(prefix.encode()).hexdigest(),
        "training_render_sha256": hashlib.sha256(complete.encode()).hexdigest(),
        "answer_prefix_string_parity": True,
        "string_tokenizer_parity": True,
        "prefix_token_count": len(prefix_ids),
        "prefix": prefix,
        "completed_training_example": complete,
    }
