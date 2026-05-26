import logging
import uuid

import streamlit as st
from llama_index.core import VectorStoreIndex
from llama_index.core.base.llms.types import ChatMessage, MessageRole
from llama_index.core.settings import Settings
from llama_index.core.vector_stores import ExactMatchFilter, MetadataFilters
from llama_index.vector_stores.qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.models import FieldCondition, Filter, MatchValue

import ingest
from docwhisperer_config import (
    get_collection_name,
    get_qdrant_host,
    get_qdrant_port,
    get_upload_max_file_size_bytes,
    get_upload_max_files,
)
from load_model import load_models
from upload_utils import (
    UploadValidationError,
    get_unprocessed_uploads,
    validate_uploads,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

st.set_page_config(
    page_title="DocWhisperer",
    page_icon="🧙‍♂️",
    layout="wide",
    initial_sidebar_state="auto",
)

st.markdown(
    """
    <style>
    .main { padding: 2rem; }
    .stButton>button {
        width: 100%;
        border-radius: 5px;
        height: 3em;
        background-color: #9933FF;
        color: white;
    }
    .stTextInput>div>div>input { border-radius: 5px; }
    .css-1d391kg { padding: 2rem 1rem; }
    .stAlert { padding: 1rem; border-radius: 5px; }
    </style>
""",
    unsafe_allow_html=True,
)

if "messages" not in st.session_state:
    st.session_state.messages = []

if "processed_upload_signatures" not in st.session_state:
    st.session_state.processed_upload_signatures = set()

if "document_namespace" not in st.session_state:
    st.session_state.document_namespace = uuid.uuid4().hex


@st.cache_resource
def initialise_vector_store(host: str, port: int, collection_name: str):
    client = QdrantClient(host=host, port=port)
    return QdrantVectorStore(client=client, collection_name=collection_name)


@st.cache_resource
def load_cached_models():
    return load_models()


@st.cache_resource
def load_data(host: str, port: int, collection_name: str, _embed_model, _llm):
    vector_store = initialise_vector_store(host, port, collection_name)
    index = VectorStoreIndex.from_vector_store(
        vector_store,
        embed_model=_embed_model,
        llm=_llm,
    )
    return index


def create_qdrant_client() -> QdrantClient:
    return QdrantClient(host=get_qdrant_host(), port=get_qdrant_port())


def namespace_filter(namespace: str) -> Filter:
    return Filter(
        must=[
            FieldCondition(
                key="namespace",
                match=MatchValue(value=namespace),
            )
        ]
    )


def metadata_filters(namespace: str) -> MetadataFilters:
    return MetadataFilters(
        filters=[ExactMatchFilter(key="namespace", value=namespace)],
    )


def qdrant_collection_has_documents(
    client: QdrantClient,
    collection_name: str,
    namespace: str,
) -> bool:
    collections = client.get_collections().collections
    if not any(collection.name == collection_name for collection in collections):
        return False

    count_result = client.count(
        collection_name=collection_name,
        count_filter=namespace_filter(namespace),
        exact=True,
    )
    return count_result.count > 0


def chat_history_from_session() -> list[ChatMessage]:
    role_map = {
        "assistant": MessageRole.ASSISTANT,
        "user": MessageRole.USER,
    }
    return [
        ChatMessage(role=role_map[message["role"]], content=message["content"])
        for message in st.session_state.messages
        if message["role"] in role_map
    ]


def show_welcome_message():
    st.markdown("""
    ### 👋 Welcome to DocWhisperer!

    I'm your magical document assistant. Here's how to get started:
    1. Upload your PDF or TXT documents using the sidebar
    2. Ask me anything about your documents
    3. I'll search through them and provide detailed answers

    Let's begin our journey through your documents! ✨
    """)


def process_new_uploads(
    uploaded_files,
    client: QdrantClient,
    collection_name: str,
    namespace: str,
):
    if not uploaded_files:
        return

    try:
        uploaded_files = validate_uploads(
            uploaded_files,
            max_files=get_upload_max_files(),
            max_file_size_bytes=get_upload_max_file_size_bytes(),
        )
    except UploadValidationError as exc:
        st.error(str(exc))
        return

    processed_signatures = st.session_state.processed_upload_signatures
    new_files, new_signatures = get_unprocessed_uploads(
        uploaded_files,
        processed_signatures,
    )

    if not new_files:
        st.sidebar.info("These documents have already been processed in this session.")
        return

    try:
        with st.spinner("Processing your documents... 📚"):
            ingest.ingest_documents(new_files, client, collection_name, namespace)
    except Exception as exc:
        logger.exception("Error processing uploaded documents")
        st.error(f"Error processing documents: {exc}")
        return

    processed_signatures.update(new_signatures)
    st.session_state.processed_upload_signatures = processed_signatures
    st.success("✨ Documents successfully processed!")


def main():
    st.sidebar.image("images/w1_noback.png", width=100)
    st.sidebar.title("DocWhisperer")
    st.sidebar.markdown("---")

    collection_name = get_collection_name()
    qdrant_host = get_qdrant_host()
    qdrant_port = get_qdrant_port()
    namespace = st.session_state.document_namespace

    uploaded_files = st.sidebar.file_uploader(
        "📄 Upload your documents",
        type=["pdf", "txt"],
        accept_multiple_files=True,
    )

    try:
        client = create_qdrant_client()
        process_new_uploads(uploaded_files, client, collection_name, namespace)
        collection_ready = qdrant_collection_has_documents(
            client,
            collection_name,
            namespace,
        )
    except Exception as exc:
        logger.exception("Qdrant is not reachable")
        st.error(
            f"Could not connect to Qdrant at {qdrant_host}:{qdrant_port}. "
            "Start Qdrant and check QDRANT_HOST/QDRANT_PORT."
        )
        st.caption(f"Details: {exc}")
        st.stop()

    if st.sidebar.button("🧹 Clear Chat"):
        st.session_state.messages = []
        st.rerun()

    st.title("DocWhisperer 🧙‍♂️")

    if not st.session_state.messages:
        show_welcome_message()

    if not collection_ready:
        st.info(
            f"No documents are available in Qdrant collection `{collection_name}` "
            "for this session yet. Upload one or more documents to start chatting."
        )
        st.stop()

    try:
        embed_model, llm = load_cached_models()
        Settings.embed_model = embed_model
        Settings.llm = llm
        index = load_data(qdrant_host, qdrant_port, collection_name, embed_model, llm)
        chat_engine = index.as_chat_engine(
            streaming=True,
            filters=metadata_filters(namespace),
            chat_history=chat_history_from_session(),
        )
    except Exception as exc:
        logger.exception("Error initialising models or chat engine")
        st.error("Could not initialise the chat engine. Check the application logs.")
        st.caption(f"Details: {exc}")
        st.stop()

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.write(message["content"])

    if prompt := st.chat_input("Ask me anything about your documents... 💭"):
        st.session_state.messages.append({"role": "user", "content": prompt})

        with st.chat_message("user"):
            st.write(prompt)

        with st.chat_message("assistant"), st.spinner("🤔 Thinking..."):
            try:
                response = chat_engine.stream_chat(prompt)
                response_text = st.write_stream(response.response_gen)
                st.session_state.messages.append(
                    {"role": "assistant", "content": response_text}
                )
            except Exception as exc:
                logger.exception("Error streaming chat response")
                st.error(
                    "I apologise, but I encountered an error. "
                    "Please try rephrasing your question."
                )
                st.caption(f"Details: {exc}")


if __name__ == "__main__":
    # Temporary workaround for https://github.com/ggml-org/llama.cpp/issues/22593
    import os

    os.environ["GGML_METAL_NO_RESIDENCY"] = "1"
    main()
