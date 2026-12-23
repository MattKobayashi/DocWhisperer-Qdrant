from llama_index.embeddings.huggingface import HuggingFaceEmbedding

from docwhisperer_config import (
    get_embedding_model_cache_folder,
    get_embedding_model_device,
    get_embedding_model_name,
    get_embedding_model_revision,
    get_embedding_model_trust_remote_code,
)


def build_embedding_model():
    revision = get_embedding_model_revision()
    model_kwargs = {"revision": revision} if revision else {}

    kwargs = {
        "model_name": get_embedding_model_name(),
        "trust_remote_code": get_embedding_model_trust_remote_code(),
    }

    device = get_embedding_model_device()
    if device:
        kwargs["device"] = device

    cache_folder = get_embedding_model_cache_folder()
    if cache_folder:
        kwargs["cache_folder"] = cache_folder

    if model_kwargs:
        kwargs["model_kwargs"] = model_kwargs
        kwargs["tokenizer_kwargs"] = model_kwargs

    return HuggingFaceEmbedding(**kwargs)
