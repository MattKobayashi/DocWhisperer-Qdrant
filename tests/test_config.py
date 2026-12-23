import pytest

from docwhisperer_config import (
    DEFAULT_COLLECTION_NAME,
    DEFAULT_EMBEDDING_MODEL_NAME,
    DEFAULT_EMBEDDING_MODEL_TRUST_REMOTE_CODE,
    DEFAULT_MODEL_FILE,
    DEFAULT_MODEL_FORMAT,
    DEFAULT_MODEL_REPO,
    DEFAULT_MODEL_REVISION,
    DEFAULT_QDRANT_HOST,
    DEFAULT_QDRANT_PORT,
    DEFAULT_UPLOAD_MAX_FILE_SIZE_MB,
    DEFAULT_UPLOAD_MAX_FILES,
    get_collection_name,
    get_embedding_model_cache_folder,
    get_embedding_model_device,
    get_embedding_model_name,
    get_embedding_model_revision,
    get_embedding_model_trust_remote_code,
    get_model_file,
    get_model_format,
    get_model_repo,
    get_model_revision,
    get_qdrant_host,
    get_qdrant_port,
    get_upload_max_file_size_bytes,
    get_upload_max_files,
)


def test_default_config(monkeypatch):
    monkeypatch.delenv("QDRANT_COLLECTION", raising=False)
    monkeypatch.delenv("EMBED_MODEL_NAME", raising=False)
    monkeypatch.delenv("EMBED_MODEL_REVISION", raising=False)
    monkeypatch.delenv("EMBED_MODEL_DEVICE", raising=False)
    monkeypatch.delenv("EMBED_MODEL_CACHE_FOLDER", raising=False)
    monkeypatch.delenv("EMBED_MODEL_TRUST_REMOTE_CODE", raising=False)
    monkeypatch.delenv("MODEL_FILE", raising=False)
    monkeypatch.delenv("MODEL_FORMAT", raising=False)
    monkeypatch.delenv("MODEL_REPO", raising=False)
    monkeypatch.delenv("MODEL_REVISION", raising=False)
    monkeypatch.delenv("QDRANT_HOST", raising=False)
    monkeypatch.delenv("QDRANT_PORT", raising=False)
    monkeypatch.delenv("UPLOAD_MAX_FILE_SIZE_MB", raising=False)
    monkeypatch.delenv("UPLOAD_MAX_FILES", raising=False)

    assert get_collection_name() == DEFAULT_COLLECTION_NAME
    assert get_embedding_model_name() == DEFAULT_EMBEDDING_MODEL_NAME
    assert get_embedding_model_revision() is None
    assert get_embedding_model_device() is None
    assert get_embedding_model_cache_folder() is None
    assert (
        get_embedding_model_trust_remote_code()
        is DEFAULT_EMBEDDING_MODEL_TRUST_REMOTE_CODE
    )
    assert get_model_file() == DEFAULT_MODEL_FILE
    assert get_model_format() == DEFAULT_MODEL_FORMAT
    assert get_model_repo() == DEFAULT_MODEL_REPO
    assert get_model_revision() == DEFAULT_MODEL_REVISION
    assert get_qdrant_host() == DEFAULT_QDRANT_HOST
    assert get_qdrant_port() == DEFAULT_QDRANT_PORT
    assert (
        get_upload_max_file_size_bytes()
        == DEFAULT_UPLOAD_MAX_FILE_SIZE_MB * 1024 * 1024
    )
    assert get_upload_max_files() == DEFAULT_UPLOAD_MAX_FILES


def test_env_config(monkeypatch):
    monkeypatch.setenv("QDRANT_COLLECTION", "test-collection")
    monkeypatch.setenv("EMBED_MODEL_NAME", "test-embedding")
    monkeypatch.setenv("EMBED_MODEL_REVISION", "embed-abc123")
    monkeypatch.setenv("EMBED_MODEL_DEVICE", "cpu")
    monkeypatch.setenv("EMBED_MODEL_CACHE_FOLDER", "/tmp/embed-cache")
    monkeypatch.setenv("EMBED_MODEL_TRUST_REMOTE_CODE", "true")
    monkeypatch.setenv("MODEL_FILE", "model.gguf")
    monkeypatch.setenv("MODEL_FORMAT", "safetensors")
    monkeypatch.setenv("MODEL_REPO", "example/model-repo")
    monkeypatch.setenv("MODEL_REVISION", "abc123")
    monkeypatch.setenv("QDRANT_HOST", "qdrant.example")
    monkeypatch.setenv("QDRANT_PORT", "6334")
    monkeypatch.setenv("UPLOAD_MAX_FILE_SIZE_MB", "12")
    monkeypatch.setenv("UPLOAD_MAX_FILES", "3")

    assert get_collection_name() == "test-collection"
    assert get_embedding_model_name() == "test-embedding"
    assert get_embedding_model_revision() == "embed-abc123"
    assert get_embedding_model_device() == "cpu"
    assert get_embedding_model_cache_folder() == "/tmp/embed-cache"
    assert get_embedding_model_trust_remote_code() is True
    assert get_model_file() == "model.gguf"
    assert get_model_format() == "safetensors"
    assert get_model_repo() == "example/model-repo"
    assert get_model_revision() == "abc123"
    assert get_qdrant_host() == "qdrant.example"
    assert get_qdrant_port() == 6334
    assert get_upload_max_file_size_bytes() == 12 * 1024 * 1024
    assert get_upload_max_files() == 3


@pytest.mark.parametrize(
    ("env_var", "getter", "message"),
    [
        ("QDRANT_PORT", get_qdrant_port, "QDRANT_PORT must be an integer"),
        (
            "UPLOAD_MAX_FILE_SIZE_MB",
            get_upload_max_file_size_bytes,
            "UPLOAD_MAX_FILE_SIZE_MB must be an integer",
        ),
        (
            "UPLOAD_MAX_FILES",
            get_upload_max_files,
            "UPLOAD_MAX_FILES must be an integer",
        ),
    ],
)
def test_invalid_integer_config(monkeypatch, env_var, getter, message):
    monkeypatch.setenv(env_var, "not-a-number")

    with pytest.raises(ValueError, match=message):
        getter()


@pytest.mark.parametrize(
    ("env_var", "getter", "message"),
    [
        (
            "UPLOAD_MAX_FILE_SIZE_MB",
            get_upload_max_file_size_bytes,
            "UPLOAD_MAX_FILE_SIZE_MB must be greater than zero",
        ),
        (
            "UPLOAD_MAX_FILES",
            get_upload_max_files,
            "UPLOAD_MAX_FILES must be greater than zero",
        ),
    ],
)
@pytest.mark.parametrize("raw_value", ["0", "-5"])
def test_non_positive_upload_limit_config(
    monkeypatch, env_var, getter, message, raw_value
):
    monkeypatch.setenv(env_var, raw_value)

    with pytest.raises(ValueError, match=message):
        getter()


@pytest.mark.parametrize(
    ("raw_value", "expected"),
    [
        ("GGUF", "gguf"),
        ("SAFETENSORS", "safetensors"),
        ("SafeTensors", "safetensors"),
    ],
)
def test_model_format_case_insensitive(monkeypatch, raw_value, expected):
    monkeypatch.setenv("MODEL_FORMAT", raw_value)

    assert get_model_format() == expected


def test_invalid_model_format(monkeypatch):
    monkeypatch.setenv("MODEL_FORMAT", "pytorch")

    with pytest.raises(
        ValueError, match="MODEL_FORMAT must be 'gguf' or 'safetensors'"
    ):
        get_model_format()


@pytest.mark.parametrize(
    ("raw_value", "expected"),
    [
        ("1", True),
        ("true", True),
        ("TRUE", True),
        ("yes", True),
        ("on", True),
        ("0", False),
        ("false", False),
        ("FALSE", False),
        ("no", False),
        ("off", False),
    ],
)
def test_embedding_model_trust_remote_code_boolean_values(
    monkeypatch, raw_value, expected
):
    monkeypatch.setenv("EMBED_MODEL_TRUST_REMOTE_CODE", raw_value)

    assert get_embedding_model_trust_remote_code() is expected


@pytest.mark.parametrize("raw_value", ["maybe", ""])
def test_invalid_embedding_model_trust_remote_code(monkeypatch, raw_value):
    monkeypatch.setenv("EMBED_MODEL_TRUST_REMOTE_CODE", raw_value)

    with pytest.raises(
        ValueError,
        match="EMBED_MODEL_TRUST_REMOTE_CODE must be a boolean",
    ):
        get_embedding_model_trust_remote_code()
