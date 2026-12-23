from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from llama_index.core.base.llms.types import MessageRole
from llama_index.core.vector_stores import ExactMatchFilter
from qdrant_client.models import FieldCondition, MatchValue

import app
from upload_utils import UploadValidationError, get_upload_signature


class SessionState(dict):
    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc

    def __setattr__(self, name, value):
        self[name] = value


class DummyUpload:
    def __init__(self, name: str, data: bytes):
        self.name = name
        self._data = data
        self.size = len(data)

    def getvalue(self) -> bytes:
        return self._data


class StopExecution(Exception):
    pass


def _make_fake_st(
    *,
    uploaded_files=None,
    clear_chat=False,
    prompt=None,
    messages=None,
    processed_signatures=None,
    namespace="session-ns",
):
    session_state = SessionState(
        messages=list(messages or []),
        processed_upload_signatures=set(processed_signatures or ()),
        document_namespace=namespace,
    )
    sidebar = MagicMock()
    sidebar.file_uploader.return_value = uploaded_files
    sidebar.button.return_value = clear_chat

    fake_st = MagicMock()
    fake_st.session_state = session_state
    fake_st.sidebar = sidebar
    fake_st.chat_input.return_value = prompt
    fake_st.chat_message.side_effect = lambda _role: nullcontext()
    fake_st.spinner.side_effect = lambda _label: nullcontext()
    fake_st.stop.side_effect = StopExecution
    fake_st.write_stream.side_effect = lambda gen: "".join(gen)
    return fake_st


def test_namespace_and_metadata_filters_match_ingest_key():
    qdrant_filter = app.namespace_filter("ns-1")
    assert qdrant_filter.must == [
        FieldCondition(key="namespace", match=MatchValue(value="ns-1"))
    ]

    llama_filters = app.metadata_filters("ns-1")
    assert llama_filters.filters == [ExactMatchFilter(key="namespace", value="ns-1")]


def test_qdrant_collection_has_documents_missing_collection():
    client = MagicMock()
    client.get_collections.return_value = SimpleNamespace(
        collections=[SimpleNamespace(name="other")]
    )

    assert app.qdrant_collection_has_documents(client, "ASM", "ns-1") is False
    client.count.assert_not_called()


@pytest.mark.parametrize(
    ("count", "expected"),
    [
        (0, False),
        (3, True),
    ],
)
def test_qdrant_collection_has_documents_empty_and_populated_namespace(count, expected):
    client = MagicMock()
    client.get_collections.return_value = SimpleNamespace(
        collections=[SimpleNamespace(name="ASM")]
    )
    client.count.return_value = SimpleNamespace(count=count)

    result = app.qdrant_collection_has_documents(client, "ASM", "ns-1")

    assert result is expected
    client.count.assert_called_once_with(
        collection_name="ASM",
        count_filter=app.namespace_filter("ns-1"),
        exact=True,
    )


def test_chat_history_from_session_maps_known_roles_and_skips_unknown(monkeypatch):
    fake_st = _make_fake_st(
        messages=[
            {"role": "user", "content": "Hello"},
            {"role": "system", "content": "Ignored"},
            {"role": "assistant", "content": "Hi there"},
        ]
    )
    monkeypatch.setattr(app, "st", fake_st)

    history = app.chat_history_from_session()

    assert [(msg.role, msg.content) for msg in history] == [
        (MessageRole.USER, "Hello"),
        (MessageRole.ASSISTANT, "Hi there"),
    ]


def test_process_new_uploads_returns_early_when_empty(monkeypatch):
    fake_st = _make_fake_st()
    monkeypatch.setattr(app, "st", fake_st)
    ingest_mock = MagicMock()
    monkeypatch.setattr(app.ingest, "ingest_documents", ingest_mock)

    app.process_new_uploads([], MagicMock(), "ASM", "ns-1")

    ingest_mock.assert_not_called()
    fake_st.error.assert_not_called()
    fake_st.success.assert_not_called()


def test_process_new_uploads_shows_error_on_validation_failure(monkeypatch):
    fake_st = _make_fake_st()
    monkeypatch.setattr(app, "st", fake_st)
    ingest_mock = MagicMock()
    monkeypatch.setattr(app.ingest, "ingest_documents", ingest_mock)
    monkeypatch.setattr(
        app,
        "validate_uploads",
        MagicMock(side_effect=UploadValidationError("Too many files")),
    )

    app.process_new_uploads([DummyUpload("a.txt", b"hi")], MagicMock(), "ASM", "ns-1")

    fake_st.error.assert_called_once_with("Too many files")
    ingest_mock.assert_not_called()
    assert fake_st.session_state.processed_upload_signatures == set()


def test_process_new_uploads_skips_already_processed_files(monkeypatch):
    uploaded = DummyUpload("a.txt", b"hi")
    signature = get_upload_signature(uploaded)
    fake_st = _make_fake_st(processed_signatures={signature})
    monkeypatch.setattr(app, "st", fake_st)
    ingest_mock = MagicMock()
    monkeypatch.setattr(app.ingest, "ingest_documents", ingest_mock)

    app.process_new_uploads([uploaded], MagicMock(), "ASM", "ns-1")

    fake_st.sidebar.info.assert_called_once_with(
        "These documents have already been processed in this session."
    )
    ingest_mock.assert_not_called()


def test_process_new_uploads_does_not_mark_signatures_on_ingest_failure(monkeypatch):
    uploaded = DummyUpload("a.txt", b"hi")
    fake_st = _make_fake_st()
    monkeypatch.setattr(app, "st", fake_st)
    ingest_mock = MagicMock(side_effect=RuntimeError("Qdrant write failed"))
    monkeypatch.setattr(app.ingest, "ingest_documents", ingest_mock)

    app.process_new_uploads([uploaded], MagicMock(), "ASM", "ns-1")

    fake_st.error.assert_called_once_with(
        "Error processing documents: Qdrant write failed"
    )
    fake_st.success.assert_not_called()
    assert fake_st.session_state.processed_upload_signatures == set()


def test_process_new_uploads_marks_signatures_on_success(monkeypatch):
    uploaded = DummyUpload("a.txt", b"hi")
    client = MagicMock()
    fake_st = _make_fake_st()
    monkeypatch.setattr(app, "st", fake_st)
    ingest_mock = MagicMock()
    monkeypatch.setattr(app.ingest, "ingest_documents", ingest_mock)

    app.process_new_uploads([uploaded], client, "ASM", "ns-1")

    ingest_mock.assert_called_once_with([uploaded], client, "ASM", "ns-1")
    assert fake_st.session_state.processed_upload_signatures == {
        get_upload_signature(uploaded)
    }
    fake_st.success.assert_called_once_with("✨ Documents successfully processed!")


def test_main_stops_on_qdrant_error_without_loading_models(monkeypatch):
    fake_st = _make_fake_st()
    monkeypatch.setattr(app, "st", fake_st)
    monkeypatch.setattr(
        app, "create_qdrant_client", MagicMock(side_effect=ConnectionError("down"))
    )
    load_models_mock = MagicMock()
    monkeypatch.setattr(app, "load_cached_models", load_models_mock)

    with pytest.raises(StopExecution):
        app.main()

    fake_st.error.assert_called_once()
    load_models_mock.assert_not_called()


def test_main_stops_on_empty_collection_without_loading_models(monkeypatch):
    fake_st = _make_fake_st()
    monkeypatch.setattr(app, "st", fake_st)
    monkeypatch.setattr(app, "create_qdrant_client", MagicMock(return_value=MagicMock()))
    monkeypatch.setattr(app, "qdrant_collection_has_documents", MagicMock(return_value=False))
    load_models_mock = MagicMock()
    monkeypatch.setattr(app, "load_cached_models", load_models_mock)

    with pytest.raises(StopExecution):
        app.main()

    fake_st.info.assert_called_once()
    load_models_mock.assert_not_called()


def test_main_clear_chat_resets_messages_and_reruns(monkeypatch):
    fake_st = _make_fake_st(
        clear_chat=True,
        messages=[{"role": "user", "content": "old"}],
    )
    fake_st.rerun.side_effect = StopExecution
    monkeypatch.setattr(app, "st", fake_st)
    monkeypatch.setattr(app, "create_qdrant_client", MagicMock(return_value=MagicMock()))
    monkeypatch.setattr(app, "qdrant_collection_has_documents", MagicMock(return_value=True))

    with pytest.raises(StopExecution):
        app.main()

    assert fake_st.session_state.messages == []
    fake_st.rerun.assert_called_once()


def test_main_streaming_chat_filters_by_namespace_and_appends_history(monkeypatch):
    prior_messages = [{"role": "user", "content": "earlier"}]
    fake_st = _make_fake_st(
        prompt="What is in the PDF?",
        messages=prior_messages,
        namespace="ns-42",
    )
    monkeypatch.setattr(app, "st", fake_st)
    monkeypatch.setattr(app, "create_qdrant_client", MagicMock(return_value=MagicMock()))
    monkeypatch.setattr(app, "qdrant_collection_has_documents", MagicMock(return_value=True))
    monkeypatch.setattr(app, "load_cached_models", MagicMock(return_value=("emb", "llm")))
    monkeypatch.setattr(app, "Settings", SimpleNamespace())

    chat_engine = MagicMock()
    chat_engine.stream_chat.return_value = SimpleNamespace(
        response_gen=iter(["Hello ", "world"])
    )
    index = MagicMock()
    index.as_chat_engine.return_value = chat_engine
    monkeypatch.setattr(app, "load_data", MagicMock(return_value=index))

    app.main()

    index.as_chat_engine.assert_called_once()
    _, kwargs = index.as_chat_engine.call_args
    assert kwargs["streaming"] is True
    assert kwargs["filters"] == app.metadata_filters("ns-42")
    assert [(m.role, m.content) for m in kwargs["chat_history"]] == [
        (MessageRole.USER, "earlier")
    ]
    chat_engine.stream_chat.assert_called_once_with("What is in the PDF?")
    assert fake_st.session_state.messages == [
        {"role": "user", "content": "earlier"},
        {"role": "user", "content": "What is in the PDF?"},
        {"role": "assistant", "content": "Hello world"},
    ]


def test_main_streaming_chat_handles_stream_errors(monkeypatch):
    fake_st = _make_fake_st(prompt="Trigger error", namespace="ns-42")
    monkeypatch.setattr(app, "st", fake_st)
    monkeypatch.setattr(app, "create_qdrant_client", MagicMock(return_value=MagicMock()))
    monkeypatch.setattr(app, "qdrant_collection_has_documents", MagicMock(return_value=True))
    monkeypatch.setattr(app, "load_cached_models", MagicMock(return_value=("emb", "llm")))
    monkeypatch.setattr(app, "Settings", SimpleNamespace())

    chat_engine = MagicMock()
    chat_engine.stream_chat.side_effect = RuntimeError("LLM crashed")
    index = MagicMock()
    index.as_chat_engine.return_value = chat_engine
    monkeypatch.setattr(app, "load_data", MagicMock(return_value=index))

    app.main()

    fake_st.error.assert_called_once()
    fake_st.caption.assert_called_once_with("Details: LLM crashed")
    assert fake_st.session_state.messages == [
        {"role": "user", "content": "Trigger error"}
    ]
