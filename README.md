<h1 align="center" style="font-family: 'Dancing Script', cursive; color: #9933FF;">DocWhisperer <img src="images/w1_noback.png" width=50 height=50/></h1>

<h4 align="center">A Retrieval-Augmented Generation (RAG) System for PDF Chat using Qdrant Vector Database.</h4><br>

<p align="center">
<img src="images/w3.png" width=500>
</p>

## Table of Contents

- [Overview](#overview)
- [Prerequisites](#prerequisites)
- [Getting Started](#getting-started)
  - [Installation](#installation)
  - [Usage](#usage)
- [Instructions for Chatting](#instructions-for-chatting)
- [System Workflow](#system-workflow)
- [Contributing](#contributing)

## Overview

Imagine unlocking the hidden conversations within your dusty PDFs. DocWhisperer is your digital alchemist, transforming dry documents into vibrant dialogues. Ask anything, and DocWhisperer conjures insightful answers, pulling knowledge from the depths of your files like a magical quill. Powered by the alchemy of Qdrant's vector magic and the nimble chatbot, DocWhisperer makes them sing with meaning and ready to answer your every inquisitory whim. Step into the enchanted library of your PDFs, unleash DocWhisperer, and unlock the secrets whispered within!

## Prerequisites

- Python 3.11
- GPU support for LLM
- Docker

## Getting Started

### Installation

- Run Qdrant using Docker:

  ```shell
  docker run -p 6333:6333 -p 6334:6334 qdrant/qdrant:latest

  ```

- Clone this repo:

  ```shell
  git clone https://github.com/Ashish-Abraham/DocWhisperer-Qdrant.git
  cd DocWhisperer-Qdrant
  ```

- Install dependencies

  ```shell
  uv sync --dev
  ```

### Usage

The app defaults to Qdrant at `localhost:6333`, matching the Docker command above:

```shell
 export HF_TOKEN=<your-hugging-face-token>
 uv run streamlit run app.py

```

Use `QDRANT_HOST` and `QDRANT_PORT` if your Qdrant server runs elsewhere. Use `MODEL_REPO`, `MODEL_FILE`, and `MODEL_REVISION` to override the pinned default GGUF model downloaded from Hugging Face.

The text embedding model is also loaded from Hugging Face and is configurable independently from the chat LLM. The same embedding model must be used for both ingestion and retrieval, and existing Qdrant collections should be re-created when switching to a model with a different vector size.

| Environment variable            | Purpose                                                                           |
| ------------------------------- | --------------------------------------------------------------------------------- |
| `EMBED_MODEL_NAME`              | Hugging Face embedding model name or local path. Defaults to `all-MiniLM-L12-v2`. |
| `EMBED_MODEL_REVISION`          | Optional branch, tag, or commit SHA for the embedding model.                      |
| `EMBED_MODEL_DEVICE`            | Optional device override such as `cpu`, `cuda`, or `mps`.                         |
| `EMBED_MODEL_CACHE_FOLDER`      | Optional local cache directory for embedding model files.                         |
| `EMBED_MODEL_TRUST_REMOTE_CODE` | Set to `true` only for trusted embedding repos that require custom model code.    |

For example:

```shell
export EMBED_MODEL_NAME=BAAI/bge-small-en-v1.5
export EMBED_MODEL_REVISION=<commit-or-tag>
uv run streamlit run app.py
```

To load a Hugging Face safetensors model instead of a GGUF file, set `MODEL_FORMAT=safetensors` and point `MODEL_REPO` at the Transformers-compatible model repo. In safetensors mode, `MODEL_FILE` is ignored because Transformers loads the model files from the repo directly.

Uploaded PDFs are isolated to the current Streamlit session before retrieval. Upload limits default to 5 PDFs and 50 MB per file; override with `UPLOAD_MAX_FILES` and `UPLOAD_MAX_FILE_SIZE_MB`.

## Instructions for Chatting

Follow the prompts in the app to initiate conversations and ask questions.
The chatbot will retrieve relevant information from the ingested PDFs and generate responses.

## System Workflow

<p align="center">
  <img src="images/Coming Soon-cropped.png" width=600>
</p>

## Contributing

- Create a branch for your changes.
- Open a pull request.
