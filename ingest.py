import os
import tempfile
from pathlib import Path

from llama_index.core import StorageContext, VectorStoreIndex
from llama_index.core.node_parser import SentenceSplitter
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.readers.file import PDFReader, FlatReader
from llama_index.vector_stores.qdrant import QdrantVectorStore

from docwhisperer_config import get_embedding_model_name
from upload_utils import get_uploaded_file_bytes


def ingest_documents(uploaded_files, client, collection_name, namespace: str):
    documents = []
    pdf_reader = PDFReader()
    flat_reader = FlatReader()
    for uploaded_file in uploaded_files:
        filename = getattr(uploaded_file, "name", "uploaded-file")
        suffix = Path(filename).suffix.lower() if filename else ".pdf"
        if not suffix:
            suffix = ".pdf"

        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp_file:
            tmp_file.write(get_uploaded_file_bytes(uploaded_file))
            tmp_path = tmp_file.name

        try:
            if suffix == ".pdf":
                docs = pdf_reader.load_data(file=Path(tmp_path))
            else:
                docs = flat_reader.load_data(Path(tmp_path))
            for doc in docs:
                doc.metadata["namespace"] = namespace
            documents.extend(docs)
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    if not documents:
        return None

    embed_model = HuggingFaceEmbedding(model_name=get_embedding_model_name())
    vector_store = QdrantVectorStore(client=client, collection_name=collection_name)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)

    index = VectorStoreIndex.from_documents(
        documents,
        embed_model=embed_model,
        transformations=[SentenceSplitter(chunk_size=700, chunk_overlap=50)],
        storage_context=storage_context,
    )

    print("Vector DB Successfully Created!")
    return index
