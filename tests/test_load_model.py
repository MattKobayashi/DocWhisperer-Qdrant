from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from llama_index.core.base.llms.types import ChatMessage, MessageRole
import llama_index.llms.huggingface as hf_module

import load_model


class DummyEmbedding:
    def __init__(self, **kwargs):
        self.kwargs = kwargs


def test_load_models_defaults_to_gguf(monkeypatch):
    monkeypatch.delenv("MODEL_FORMAT", raising=False)
    monkeypatch.setattr("embedding_model.HuggingFaceEmbedding", DummyEmbedding)
    monkeypatch.setattr(load_model, "load_gguf_llm", lambda: "gguf-llm")
    monkeypatch.setattr(load_model, "load_safetensors_llm", lambda: "safetensors-llm")

    embed_model, llm = load_model.load_models()

    assert isinstance(embed_model, DummyEmbedding)
    assert embed_model.kwargs["model_name"] == "all-MiniLM-L12-v2"
    assert llm == "gguf-llm"


def test_load_models_uses_safetensors_when_configured(monkeypatch):
    monkeypatch.setenv("MODEL_FORMAT", "safetensors")
    monkeypatch.setattr("embedding_model.HuggingFaceEmbedding", DummyEmbedding)
    monkeypatch.setattr(load_model, "load_gguf_llm", lambda: "gguf-llm")
    monkeypatch.setattr(load_model, "load_safetensors_llm", lambda: "safetensors-llm")

    _, llm = load_model.load_models()

    assert llm == "safetensors-llm"


def test_load_models_passes_custom_embedding_config(monkeypatch):
    monkeypatch.setenv("EMBED_MODEL_NAME", "BAAI/bge-small-en-v1.5")
    monkeypatch.setenv("EMBED_MODEL_REVISION", "abc123")
    monkeypatch.setenv("EMBED_MODEL_DEVICE", "cpu")
    monkeypatch.setenv("EMBED_MODEL_CACHE_FOLDER", "/tmp/hf-cache")
    monkeypatch.setenv("EMBED_MODEL_TRUST_REMOTE_CODE", "yes")
    monkeypatch.setattr("embedding_model.HuggingFaceEmbedding", DummyEmbedding)
    monkeypatch.setattr(load_model, "load_gguf_llm", lambda: "gguf-llm")

    embed_model, _ = load_model.load_models()

    assert embed_model.kwargs == {
        "model_name": "BAAI/bge-small-en-v1.5",
        "trust_remote_code": True,
        "device": "cpu",
        "cache_folder": "/tmp/hf-cache",
        "model_kwargs": {"revision": "abc123"},
        "tokenizer_kwargs": {"revision": "abc123"},
    }


def test_qwen_messages_to_prompt_formats_roles_and_content():
    messages = [
        ChatMessage(role=MessageRole.SYSTEM, content="Be helpful"),
        ChatMessage(role=MessageRole.CHATBOT, content="Question"),
        SimpleNamespace(role="assistant", content=None),
    ]

    prompt = load_model.qwen_messages_to_prompt(messages)

    assert prompt == (
        "<|im_start|>system\nBe helpful<|im_end|>\n"
        "<|im_start|>user\nQuestion<|im_end|>\n"
        "<|im_start|>assistant\n<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )


def test_qwen_completion_to_prompt_wraps_user_message():
    prompt = load_model.qwen_completion_to_prompt("Summarize this")

    assert prompt == (
        "<|im_start|>user\nSummarize this<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("<think>secret</think>\n\nFinal answer", "Final answer"),
        ("<THINK>\nline 1\nline 2\n</THINK>  Answer", "Answer"),
        ("<think>one</think>A<think>two</think>B", "AB"),
        ("</think>  Orphan closing <think>", "Orphan closing "),
    ],
)
def test_remove_thinking_blocks_strips_multiline_case_insensitive_and_stray_tags(
    raw, expected
):
    assert load_model.remove_thinking_blocks(raw) == expected


def test_thinking_stripping_llama_cpp_complete_removes_think_blocks(monkeypatch):
    monkeypatch.setattr(
        load_model.LlamaCPP,
        "complete",
        lambda self, *args, **kwargs: SimpleNamespace(
            text="<think>reasoning</think>\n\nAnswer"
        ),
    )
    llm = object.__new__(load_model.ThinkingStrippingLlamaCPP)

    response = llm.complete("hi")

    assert response.text == "Answer"


@pytest.mark.xfail(
    strict=True,
    reason="Bug in load_model.py stream_complete: remove_thinking_blocks strips unclosed <think> tags before </think> arrives, leaking reasoning text.",
)
@pytest.mark.parametrize(
    ("chunks", "expected"),
    [
        (["<think>", "internal ", "thoughts", "</think>", "\n\nHello", " world"], "Hello world"),
        (["<th", "ink>secret</th", "ink>Hi"], "Hi"),
    ],
)
def test_thinking_stripping_llama_cpp_stream_complete_hides_multi_chunk_think_blocks(
    monkeypatch, chunks, expected
):
    monkeypatch.setattr(
        load_model.LlamaCPP,
        "stream_complete",
        lambda self, *args, **kwargs: (
            SimpleNamespace(delta=chunk, text="") for chunk in chunks
        ),
    )
    llm = object.__new__(load_model.ThinkingStrippingLlamaCPP)

    yielded = list(llm.stream_complete("hi"))

    assert "".join(item.delta for item in yielded) == expected
    assert yielded[-1].text == expected


def test_download_model_uses_configured_repo_file_and_revision(monkeypatch):
    monkeypatch.setenv("MODEL_REPO", "org/model")
    monkeypatch.setenv("MODEL_FILE", "weights.gguf")
    monkeypatch.setenv("MODEL_REVISION", "rev-123")
    mock_download = MagicMock(return_value="/path/to/weights.gguf")
    monkeypatch.setattr(load_model, "hf_hub_download", mock_download)

    result = load_model.download_model()

    assert result == "/path/to/weights.gguf"
    mock_download.assert_called_once_with(
        repo_id="org/model",
        filename="weights.gguf",
        revision="rev-123",
    )


def test_load_gguf_llm_passes_expected_chatml_and_stop_config(monkeypatch):
    monkeypatch.setattr(load_model, "download_model", lambda: "/models/qwen.gguf")
    mock_cls = MagicMock(return_value="gguf-instance")
    monkeypatch.setattr(load_model, "ThinkingStrippingLlamaCPP", mock_cls)

    result = load_model.load_gguf_llm()

    assert result == "gguf-instance"
    kwargs = mock_cls.call_args.kwargs
    assert kwargs["model_url"] is None
    assert kwargs["model_path"] == "/models/qwen.gguf"
    assert kwargs["generate_kwargs"] == {"stop": ["<|im_end|>"]}
    assert kwargs["model_kwargs"] == {"n_gpu_layers": 1, "chat_format": "chatml"}
    assert kwargs["messages_to_prompt"] is load_model.qwen_messages_to_prompt
    assert kwargs["completion_to_prompt"] is load_model.qwen_completion_to_prompt


def _make_fake_hf_base(captured_kwargs):
    class FakeHuggingFaceLLM:
        def __init__(self, **kwargs):
            captured_kwargs.update(kwargs)

        def complete(self, *args, **kwargs):
            return SimpleNamespace(text="<think>hidden</think>\n\nVisible")

        def stream_complete(self, *args, **kwargs):
            for chunk in ["<think>", "hidden", "</think>", "\n\nVis", "ible"]:
                yield SimpleNamespace(delta=chunk, text="")

    return FakeHuggingFaceLLM


def test_load_safetensors_llm_omits_default_gguf_revision_and_complete_strips_thinking(
    monkeypatch,
):
    captured = {}
    monkeypatch.setenv("MODEL_REPO", "org/safetensors-model")
    monkeypatch.setenv("MODEL_FILE", "ignored.gguf")
    monkeypatch.delenv("MODEL_REVISION", raising=False)
    monkeypatch.setattr(hf_module, "HuggingFaceLLM", _make_fake_hf_base(captured))

    llm = load_model.load_safetensors_llm()

    assert captured["model_name"] == "org/safetensors-model"
    assert captured["tokenizer_name"] == "org/safetensors-model"
    assert captured["model_kwargs"] == {}
    assert captured["tokenizer_kwargs"] == {}
    assert "model_file" not in captured
    assert llm.complete("q").text == "Visible"


@pytest.mark.xfail(
    strict=True,
    reason="Bug in load_model.py stream_complete: remove_thinking_blocks strips unclosed <think> tags before </think> arrives, leaking reasoning text.",
)
def test_load_safetensors_llm_stream_complete_hides_multi_chunk_think_blocks(
    monkeypatch,
):
    captured = {}
    monkeypatch.setenv("MODEL_REPO", "org/safetensors-model")
    monkeypatch.delenv("MODEL_REVISION", raising=False)
    monkeypatch.setattr(hf_module, "HuggingFaceLLM", _make_fake_hf_base(captured))

    llm = load_model.load_safetensors_llm()

    yielded = list(llm.stream_complete("q"))
    assert "".join(item.delta for item in yielded) == "Visible"
    assert yielded[-1].text == "Visible"


def test_load_safetensors_llm_forwards_explicit_revision(monkeypatch):
    captured = {}
    monkeypatch.setenv("MODEL_REPO", "org/safetensors-model")
    monkeypatch.setenv("MODEL_REVISION", "st-rev-1")
    monkeypatch.setattr(hf_module, "HuggingFaceLLM", _make_fake_hf_base(captured))

    load_model.load_safetensors_llm()

    assert captured["model_kwargs"] == {"revision": "st-rev-1"}
    assert captured["tokenizer_kwargs"] == {"revision": "st-rev-1"}
