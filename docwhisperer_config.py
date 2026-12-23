import os


DEFAULT_COLLECTION_NAME = "ASM"
DEFAULT_EMBEDDING_MODEL_NAME = "all-MiniLM-L12-v2"
DEFAULT_EMBEDDING_MODEL_TRUST_REMOTE_CODE = False
DEFAULT_MODEL_FILE = "Qwen3-14B-Q4_K_M.gguf"
DEFAULT_MODEL_FORMAT = "gguf"
DEFAULT_MODEL_REPO = "lm-kit/qwen-3-14b-instruct-gguf"
DEFAULT_MODEL_REVISION = "4eccf1e580285964adb7ecbeea13baed2eabad5e"
DEFAULT_QDRANT_HOST = "localhost"
DEFAULT_QDRANT_PORT = 6333
DEFAULT_UPLOAD_MAX_FILE_SIZE_MB = 50
DEFAULT_UPLOAD_MAX_FILES = 20


def get_collection_name() -> str:
    return os.getenv("QDRANT_COLLECTION", DEFAULT_COLLECTION_NAME)


def get_embedding_model_name() -> str:
    return os.getenv("EMBED_MODEL_NAME", DEFAULT_EMBEDDING_MODEL_NAME)


def get_embedding_model_revision() -> str | None:
    return os.getenv("EMBED_MODEL_REVISION")


def get_embedding_model_device() -> str | None:
    return os.getenv("EMBED_MODEL_DEVICE")


def get_embedding_model_cache_folder() -> str | None:
    return os.getenv("EMBED_MODEL_CACHE_FOLDER")


def get_embedding_model_trust_remote_code() -> bool:
    value = os.getenv("EMBED_MODEL_TRUST_REMOTE_CODE")
    if value is None:
        return DEFAULT_EMBEDDING_MODEL_TRUST_REMOTE_CODE

    normalized = value.lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False

    raise ValueError(
        "EMBED_MODEL_TRUST_REMOTE_CODE must be a boolean "
        "(true/false, yes/no, on/off, or 1/0)"
    )


def get_model_file() -> str:
    return os.getenv("MODEL_FILE", DEFAULT_MODEL_FILE)


def get_model_format() -> str:
    model_format = os.getenv("MODEL_FORMAT", DEFAULT_MODEL_FORMAT).lower()
    if model_format not in {"gguf", "safetensors"}:
        raise ValueError("MODEL_FORMAT must be 'gguf' or 'safetensors'")
    return model_format


def get_model_repo() -> str:
    return os.getenv("MODEL_REPO", DEFAULT_MODEL_REPO)


def get_model_revision() -> str:
    return os.getenv("MODEL_REVISION", DEFAULT_MODEL_REVISION)


def get_qdrant_host() -> str:
    return os.getenv("QDRANT_HOST", DEFAULT_QDRANT_HOST)


def get_qdrant_port() -> int:
    value = os.getenv("QDRANT_PORT")
    if value is None:
        return DEFAULT_QDRANT_PORT

    try:
        return int(value)
    except ValueError as exc:
        raise ValueError("QDRANT_PORT must be an integer") from exc


def get_upload_max_file_size_bytes() -> int:
    value = os.getenv("UPLOAD_MAX_FILE_SIZE_MB")
    if value is None:
        return DEFAULT_UPLOAD_MAX_FILE_SIZE_MB * 1024 * 1024

    try:
        max_size_mb = int(value)
    except ValueError as exc:
        raise ValueError("UPLOAD_MAX_FILE_SIZE_MB must be an integer") from exc

    if max_size_mb <= 0:
        raise ValueError("UPLOAD_MAX_FILE_SIZE_MB must be greater than zero")

    return max_size_mb * 1024 * 1024


def get_upload_max_files() -> int:
    value = os.getenv("UPLOAD_MAX_FILES")
    if value is None:
        return DEFAULT_UPLOAD_MAX_FILES

    try:
        max_files = int(value)
    except ValueError as exc:
        raise ValueError("UPLOAD_MAX_FILES must be an integer") from exc

    if max_files <= 0:
        raise ValueError("UPLOAD_MAX_FILES must be greater than zero")

    return max_files
