# Architecture Overview

> **Status:** Foundation template. Ingestion, retrieval, storage, and LLM generation components are not yet implemented.

## 1. System Purpose

ML Compass is designed as an AI-powered Machine Learning Knowledge Assistant using Retrieval-Augmented Generation (RAG).

## 2. Current Foundation Architecture

At this stage, the repository contains only the foundational application shell and project scaffolding:

- **Presentation Layer (`app.py`)**: Minimal Streamlit interface displaying project overview, planned capabilities, and an empty knowledge-base status.
- **Core Package (`src/ml_compass/`)**: Package placeholder holding shared application metadata (`APP_TITLE`, `APP_SUBTITLE`, `APP_VERSION`).
- **Configuration (`.env.example`)**: Template defining `GEMINI_API_KEY` and `GEMINI_MODEL`.
- **Data & Storage Directories (`data/uploads/`, `storage/`)**: Reserved directories for future document uploads and persistent index artifacts.

## 3. Planned Component Breakdown

_To be documented as components are designed and implemented._

### 3.1 Document Ingestion & Preprocessing

- Status: **Planned**
- Notes: `[TBD — PDF loading, text extraction, cleaning, and chunking strategy]`

### 3.2 Embeddings & Vector Store

- Status: **Planned**
- Notes: `[TBD — Embedding model selection, ChromaDB collection schema, persistence in storage/]`

### 3.3 Retrieval Pipeline

- Status: **Planned**
- Notes: `[TBD — Dense retrieval, hybrid retrieval, ranking, and metadata filtering]`

### 3.4 Generation & Grounded Citations

- Status: **Planned**
- Notes: `[TBD — Gemini API client, prompt templates, citation formatting]`

### 3.5 Evaluation & Study Workflows

- Status: **Planned**
- Notes: `[TBD — Interview quiz generation and RAG evaluation metrics]`

## 4. Data Flow

_To be added once ingestion and query pipelines are implemented._
