from io import BytesIO
from unittest.mock import MagicMock


from ingest import ingest_documents


class UploadedFile(BytesIO):
    def __init__(self, name: str, data: bytes):
        super().__init__(data)
        self.name = name
        self.size = len(data)


def test_ingest_documents_txt(monkeypatch):
    client_mock = MagicMock()
    # Mock VectorStoreIndex.from_documents to avoid calling external models/vector DBs
    mock_from_documents = MagicMock()
    monkeypatch.setattr("ingest.VectorStoreIndex.from_documents", mock_from_documents)

    # Mock HuggingFaceEmbedding to avoid loading standard and expensive embedding models
    monkeypatch.setattr("ingest.HuggingFaceEmbedding", MagicMock())

    # Mock QdrantVectorStore and StorageContext
    monkeypatch.setattr("ingest.QdrantVectorStore", MagicMock())
    monkeypatch.setattr("ingest.StorageContext.from_defaults", MagicMock())

    uploaded_files = [UploadedFile("sample.txt", b"Hello text file content!")]
    ingest_documents(uploaded_files, client_mock, "test-collection", "test-namespace")

    # Verify VectorStoreIndex.from_documents was called with the ingested text document
    assert mock_from_documents.called
    called_args, called_kwargs = mock_from_documents.call_args
    documents = called_args[0]
    assert len(documents) == 1
    assert documents[0].text == "Hello text file content!"
    assert documents[0].metadata["namespace"] == "test-namespace"
