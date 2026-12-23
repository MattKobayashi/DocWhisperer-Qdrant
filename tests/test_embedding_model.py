import embedding_model


class DummyEmbedding:
    def __init__(self, **kwargs):
        self.kwargs = kwargs


def test_build_embedding_model_defaults_omit_optional_kwargs(monkeypatch):
    for env_var in (
        "EMBED_MODEL_NAME",
        "EMBED_MODEL_REVISION",
        "EMBED_MODEL_DEVICE",
        "EMBED_MODEL_CACHE_FOLDER",
        "EMBED_MODEL_TRUST_REMOTE_CODE",
    ):
        monkeypatch.delenv(env_var, raising=False)
    monkeypatch.setattr(embedding_model, "HuggingFaceEmbedding", DummyEmbedding)

    model = embedding_model.build_embedding_model()

    assert model.kwargs == {
        "model_name": "all-MiniLM-L12-v2",
        "trust_remote_code": False,
    }


def test_build_embedding_model_treats_empty_optional_env_vars_as_unset(monkeypatch):
    monkeypatch.delenv("EMBED_MODEL_NAME", raising=False)
    monkeypatch.delenv("EMBED_MODEL_TRUST_REMOTE_CODE", raising=False)
    monkeypatch.setenv("EMBED_MODEL_REVISION", "")
    monkeypatch.setenv("EMBED_MODEL_DEVICE", "")
    monkeypatch.setenv("EMBED_MODEL_CACHE_FOLDER", "")
    monkeypatch.setattr(embedding_model, "HuggingFaceEmbedding", DummyEmbedding)

    model = embedding_model.build_embedding_model()

    assert model.kwargs == {
        "model_name": "all-MiniLM-L12-v2",
        "trust_remote_code": False,
    }
