import re
from collections.abc import Sequence

from huggingface_hub import hf_hub_download
from llama_index.core.base.llms.types import ChatMessage, MessageRole
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.llama_cpp import LlamaCPP

from docwhisperer_config import (
    get_embedding_model_name,
    get_model_file,
    get_model_repo,
    get_model_revision,
)

_THINKING_BLOCK_PATTERN = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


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


class ThinkingStrippingLlamaCPP(LlamaCPP):
    def complete(self, *args, **kwargs):
        response = super().complete(*args, **kwargs)
        response.text = remove_thinking_blocks(response.text)
        return response

    def stream_complete(self, *args, **kwargs):
        response_gen = super().stream_complete(*args, **kwargs)

        def gen():
            raw_text = ""
            visible_text = ""
            for response in response_gen:
                raw_text += response.delta or ""
                cleaned_text = remove_thinking_blocks(raw_text)
                delta = cleaned_text[len(visible_text) :]
                visible_text = cleaned_text
                response.delta = delta
                response.text = visible_text
                if delta:
                    yield response

        return gen()


def load_models():
    embed_model = HuggingFaceEmbedding(model_name=get_embedding_model_name())
    llm = ThinkingStrippingLlamaCPP(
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
    return embed_model, llm
