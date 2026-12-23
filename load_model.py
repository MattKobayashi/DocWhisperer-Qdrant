import copy
import os
import re
from collections.abc import Sequence

from huggingface_hub import hf_hub_download
from llama_index.core.base.llms.types import ChatMessage, MessageRole
from llama_index.llms.llama_cpp import LlamaCPP

from docwhisperer_config import (
    get_model_file,
    get_model_format,
    get_model_repo,
    get_model_revision,
)
from embedding_model import build_embedding_model

_THINKING_BLOCK_PATTERN = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_OPEN_THINK_TAG = "<think>"
_CLOSE_THINK_TAG = "</think>"


def download_model() -> str:
    return hf_hub_download(
        repo_id=get_model_repo(),
        filename=get_model_file(),
        revision=get_model_revision(),
    )


def qwen_messages_to_prompt(messages: Sequence[ChatMessage]) -> str:
    prompt_parts = []
    for message in messages:
        role = (
            message.role.value
            if isinstance(message.role, MessageRole)
            else str(message.role)
        )
        role = "user" if role == "chatbot" else role
        content = message.content or ""
        prompt_parts.append(f"<|im_start|>{role}\n{content}<|im_end|>")

    prompt_parts.append("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    return "\n".join(prompt_parts)


def qwen_completion_to_prompt(prompt: str) -> str:
    return qwen_messages_to_prompt([ChatMessage(role=MessageRole.USER, content=prompt)])


def remove_thinking_blocks(text: str) -> str:
    text = _THINKING_BLOCK_PATTERN.sub("", text)
    text = text.replace("<think>", "").replace("</think>", "")
    return text.lstrip()


def _trailing_tag_prefix_len(text: str, tags: tuple[str, ...]) -> int:
    lower = text.lower()
    best = 0
    for tag in tags:
        max_check = min(len(lower), len(tag) - 1)
        for length in range(max_check, best, -1):
            if lower.endswith(tag[:length]):
                best = length
                break
    return best


def _stream_strip_thinking(response_gen):
    buffer = ""
    in_think = False
    visible_text = ""
    last_response = None
    yielded_last = False

    for response in response_gen:
        last_response = response
        yielded_last = False
        buffer += response.delta or ""
        emitted_parts = []

        while buffer:
            lower = buffer.lower()
            if in_think:
                close_idx = lower.find(_CLOSE_THINK_TAG)
                if close_idx != -1:
                    buffer = buffer[close_idx + len(_CLOSE_THINK_TAG) :]
                    in_think = False
                    continue
                keep = _trailing_tag_prefix_len(buffer, (_CLOSE_THINK_TAG,))
                buffer = buffer[-keep:] if keep else ""
                break

            open_idx = lower.find(_OPEN_THINK_TAG)
            close_idx = lower.find(_CLOSE_THINK_TAG)
            candidates = [
                (idx, kind)
                for idx, kind in ((open_idx, "open"), (close_idx, "close"))
                if idx != -1
            ]
            if candidates:
                idx, kind = min(candidates)
                if idx > 0:
                    emitted_parts.append(buffer[:idx])
                if kind == "open":
                    buffer = buffer[idx + len(_OPEN_THINK_TAG) :]
                    in_think = True
                else:
                    buffer = buffer[idx + len(_CLOSE_THINK_TAG) :]
                continue

            hold = _trailing_tag_prefix_len(
                buffer, (_OPEN_THINK_TAG, _CLOSE_THINK_TAG)
            )
            if hold:
                if hold < len(buffer):
                    emitted_parts.append(buffer[:-hold])
                buffer = buffer[-hold:]
            else:
                emitted_parts.append(buffer)
                buffer = ""
            break

        delta = "".join(emitted_parts)
        if not visible_text:
            delta = delta.lstrip()
        if delta:
            visible_text += delta
            response.delta = delta
            response.text = visible_text
            yielded_last = True
            yield response

    if not in_think and buffer and last_response is not None:
        delta = buffer if visible_text else buffer.lstrip()
        if delta:
            visible_text += delta
            flush_response = copy.copy(last_response) if yielded_last else last_response
            flush_response.delta = delta
            flush_response.text = visible_text
            yield flush_response


class ThinkingStrippingLlamaCPP(LlamaCPP):
    def complete(self, *args, **kwargs):
        response = super().complete(*args, **kwargs)
        response.text = remove_thinking_blocks(response.text)
        return response

    def stream_complete(self, *args, **kwargs):
        return _stream_strip_thinking(super().stream_complete(*args, **kwargs))


def load_gguf_llm():
    return ThinkingStrippingLlamaCPP(
        model_url=None,
        model_path=download_model(),
        temperature=0.1,
        max_new_tokens=1024,
        context_window=3900,
        generate_kwargs={"stop": ["<|im_end|>"]},
        model_kwargs={"n_gpu_layers": 1, "chat_format": "chatml"},
        messages_to_prompt=qwen_messages_to_prompt,
        completion_to_prompt=qwen_completion_to_prompt,
        verbose=True,
    )


def load_safetensors_llm():
    from llama_index.llms.huggingface import HuggingFaceLLM

    class ThinkingStrippingHuggingFaceLLM(HuggingFaceLLM):
        def complete(self, *args, **kwargs):
            response = super().complete(*args, **kwargs)
            response.text = remove_thinking_blocks(response.text)
            return response

        def stream_complete(self, *args, **kwargs):
            return _stream_strip_thinking(super().stream_complete(*args, **kwargs))

    model_name = get_model_repo()
    revision = os.getenv("MODEL_REVISION")
    model_kwargs = {"revision": revision} if revision else {}
    return ThinkingStrippingHuggingFaceLLM(
        model_name=model_name,
        tokenizer_name=model_name,
        context_window=3900,
        max_new_tokens=1024,
        generate_kwargs={"temperature": 0.1, "do_sample": True},
        model_kwargs=model_kwargs,
        tokenizer_kwargs=model_kwargs,
        messages_to_prompt=qwen_messages_to_prompt,
        completion_to_prompt=qwen_completion_to_prompt,
        device_map="auto",
        is_chat_model=True,
    )


def load_models():
    embed_model = build_embedding_model()
    llm = (
        load_safetensors_llm()
        if get_model_format() == "safetensors"
        else load_gguf_llm()
    )
    return embed_model, llm
