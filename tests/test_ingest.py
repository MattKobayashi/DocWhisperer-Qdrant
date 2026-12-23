from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from llama_index.core.node_parser import SentenceSplitter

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

    # Mock embedding loading to avoid external models
    monkeypatch.setattr("ingest.build_embedding_model", MagicMock())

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


@pytest.mark.parametrize(
    "uploaded_file",
    [
        UploadedFile("report.pdf", b"%PDF-1.4"),
        UploadedFile("REPORT.PDF", b"%PDF-1.4"),
        UploadedFile("extensionless", b"%PDF-1.4"),
        BytesIO(b"%PDF-1.4"),
    ],
)
def test_ingest_documents_dispatches_pdf_and_default_extension_to_pdf_reader(
    monkeypatch, uploaded_file
):
    temp_paths = []
    docs = [
        SimpleNamespace(text="page 1", metadata={}),
        SimpleNamespace(text="page 2", metadata={}),
    ]
    pdf_reader = MagicMock()

    def load_data(file):
        assert isinstance(file, Path)
        assert file.suffix == ".pdf"
        assert file.exists()
        temp_paths.append(file)
        return docs

    pdf_reader.load_data.side_effect = load_data
    flat_reader = MagicMock()

    monkeypatch.setattr("ingest.PDFReader", lambda: pdf_reader)
    monkeypatch.setattr("ingest.FlatReader", lambda: flat_reader)
    monkeypatch.setattr("ingest.build_embedding_model", MagicMock())
    monkeypatch.setattr("ingest.QdrantVectorStore", MagicMock())
    monkeypatch.setattr("ingest.StorageContext.from_defaults", MagicMock())
    mock_from_documents = MagicMock()
    monkeypatch.setattr("ingest.VectorStoreIndex.from_documents", mock_from_documents)

    ingest_documents([uploaded_file], MagicMock(), "col", "ns-pdf")

    pdf_reader.load_data.assert_called_once()
    flat_reader.load_data.assert_not_called()
    assert len(temp_paths) == 1
    assert not temp_paths[0].exists()
    passed_docs = mock_from_documents.call_args.args[0]
    assert [d.metadata["namespace"] for d in passed_docs] == ["ns-pdf", "ns-pdf"]


def test_ingest_documents_cleans_up_temp_file_when_reader_raises(monkeypatch):
    temp_paths = []
    pdf_reader = MagicMock()

    def fail_load(file):
        temp_paths.append(file)
        raise RuntimeError("corrupt PDF")

    pdf_reader.load_data.side_effect = fail_load
    monkeypatch.setattr("ingest.PDFReader", lambda: pdf_reader)
    monkeypatch.setattr("ingest.FlatReader", MagicMock)
    mock_from_documents = MagicMock()
    monkeypatch.setattr("ingest.VectorStoreIndex.from_documents", mock_from_documents)

    with pytest.raises(RuntimeError, match="corrupt PDF"):
        ingest_documents(
            [UploadedFile("broken.pdf", b"bad")], MagicMock(), "col", "ns-1"
        )

    assert len(temp_paths) == 1
    assert not temp_paths[0].exists()
    mock_from_documents.assert_not_called()


@pytest.mark.parametrize("uploaded_files", [[], [UploadedFile("empty.txt", b"")]])
def test_ingest_documents_returns_none_when_no_documents_extracted(
    monkeypatch, uploaded_files
):
    flat_reader = MagicMock()
    flat_reader.load_data.return_value = []
    embed_mock = MagicMock()
    vector_store_mock = MagicMock()
    from_docs_mock = MagicMock()

    monkeypatch.setattr("ingest.FlatReader", lambda: flat_reader)
    monkeypatch.setattr("ingest.build_embedding_model", embed_mock)
    monkeypatch.setattr("ingest.QdrantVectorStore", vector_store_mock)
    monkeypatch.setattr("ingest.VectorStoreIndex.from_documents", from_docs_mock)

    result = ingest_documents(uploaded_files, MagicMock(), "col", "ns-1")

    assert result is None
    embed_mock.assert_not_called()
    vector_store_mock.assert_not_called()
    from_docs_mock.assert_not_called()


def test_ingest_documents_wires_qdrant_splitter_and_returns_index(monkeypatch):
    client = MagicMock()
    embed_model = object()
    vector_store = object()
    storage_context = object()
    expected_index = object()

    mock_embed = MagicMock(return_value=embed_model)
    mock_vector_store = MagicMock(return_value=vector_store)
    mock_storage_context = MagicMock(return_value=storage_context)
    mock_from_documents = MagicMock(return_value=expected_index)

    monkeypatch.setattr("ingest.build_embedding_model", mock_embed)
    monkeypatch.setattr("ingest.QdrantVectorStore", mock_vector_store)
    monkeypatch.setattr("ingest.StorageContext.from_defaults", mock_storage_context)
    monkeypatch.setattr("ingest.VectorStoreIndex.from_documents", mock_from_documents)

    result = ingest_documents(
        [UploadedFile("note.txt", b"hello world")],
        client,
        "my-collection",
        "my-namespace",
    )

    assert result is expected_index
    mock_vector_store.assert_called_once_with(
        client=client, collection_name="my-collection"
    )
    mock_storage_context.assert_called_once_with(vector_store=vector_store)
    kwargs = mock_from_documents.call_args.kwargs
    assert kwargs["embed_model"] is embed_model
    assert kwargs["storage_context"] is storage_context
    assert len(kwargs["transformations"]) == 1
    splitter = kwargs["transformations"][0]
    assert isinstance(splitter, SentenceSplitter)
    assert splitter.chunk_size == 700
    assert splitter.chunk_overlap == 50
