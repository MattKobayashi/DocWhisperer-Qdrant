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
