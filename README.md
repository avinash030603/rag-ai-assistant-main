# RAG AI Assistant

![Python](https://img.shields.io/badge/Python-3.12-blue?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.124-009688?logo=fastapi&logoColor=white)
![React](https://img.shields.io/badge/React-19-61DAFB?logo=react&logoColor=black)
![FAISS](https://img.shields.io/badge/Vector%20DB-FAISS%20CPU-0467DF)
![HuggingFace](https://img.shields.io/badge/LLM-FLAN--T5--base-FFD21E?logo=huggingface&logoColor=black)
![SQLite](https://img.shields.io/badge/Database-SQLite-003B57?logo=sqlite&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?logo=docker&logoColor=white)

An end-to-end **Retrieval-Augmented Generation (RAG)** document question-answering assistant using **FastAPI**, **React**, **SentenceTransformers**, **FAISS**, and **Hugging Face FLAN-T5**.

All AI models and vector storage run **100% locally and free** on CPU—no paid API keys required.

---

## Project Overview

The **RAG AI Assistant** lets users upload PDF documents and ask natural-language questions about their contents. Instead of relying on a model's memorized knowledge—or sending private documents to paid third-party APIs—the system indexes document chunks into a local FAISS vector database, retrieves the most semantically relevant passages, and generates grounded answers with page-level citations.

---

## Problem Statement

Traditional keyword search often misses relevant information when users phrase questions differently from the document text, while standalone LLMs tend to hallucinate or cannot answer questions about private or newly uploaded PDFs without paid external APIs. There is a need for an open-source, locally runnable system that retrieves accurate document context and answers questions strictly based on uploaded files.

---

## Objectives

- Build a complete document question-answering assistant without paid APIs or API keys.
- Extract, clean, and chunk PDF text while preserving filename and page-number metadata.
- Generate semantic embeddings and store/retrieve them efficiently using **FAISS**.
- Generate grounded answers using an open-source Hugging Face model (**FLAN-T5-base**) and decline to guess when context is insufficient.
- Persist chat history in **SQLite** and provide a clean, responsive **React** interface.
- Package the full stack with **Docker**, **Docker Compose**, and **Nginx**.

---

## Key Features

- **PDF Upload & Validation**: Validates `.pdf` extension, `%PDF-` header bytes, file size limits, encrypted/corrupted PDFs, and empty/scanned PDFs.
- **Page-Aware Extraction & Chunking**: Extracts text page by page using `PyPDF`, normalizes whitespace, and splits into overlapping chunks while tracking filename, page number, and chunk ID.
- **Semantic Embeddings**: Generates L2-normalized 384-dimensional vectors using `sentence-transformers/all-MiniLM-L6-v2` on CPU.
- **Persistent FAISS Vector Database**: Uses `faiss-cpu` (`IndexFlatIP` for cosine similarity) with safe JSON metadata (`index.faiss` + `metadata.json`, avoiding `pickle` deserialization). Supports multiple PDFs, SHA-256 duplicate detection, document deletion, and index rebuilding.
- **Grounded Answer Generation**: Uses `google/flan-t5-base` on CPU with token-budgeted context packing and similarity-threshold filtering so unrelated questions do not trigger fabricated answers.
- **SQLite Chat History**: Automatically initializes SQLite via SQLAlchemy and saves every question, answer, cited sources, and timestamp.
- **Modern React Chat UI**: Upload progress indicator, indexed document manager, persistent chat history loaded from SQLite, source citations with page numbers and similarity scores, and inline error feedback.
- **Docker & Nginx Ready**: Multi-stage frontend Dockerfile, backend Dockerfile, `nginx.conf`, and `docker-compose.yml`.

---

## System Architecture

```text
Browser (React + Vite + Tailwind CSS)
   │  Axios (/api/*)
   ▼
Vite Dev Proxy (local) / Nginx Reverse Proxy (Docker)
   │
   ▼
FastAPI Backend (Uvicorn)
   ├── /api/upload     ──► PyPDF Loader ──► Page Chunker ──► SentenceTransformer ──► FAISS (index.faiss + metadata.json)
   ├── /api/chat       ──► Query Embedding ──► FAISS Cosine Search ──► FLAN-T5-base ──► SQLite (chat_history.db)
   ├── /api/history    ──► SQLite ChatHistory
   └── /api/documents  ──► List / Delete / Rebuild FAISS Index
```

---

## RAG Workflow

1. **Ingestion Pipeline**
   `PDF Upload` → `Validation & Text Extraction (PyPDF)` → `Text Cleaning` → `Overlapping Page-Aware Chunking` → `Embedding Generation (all-MiniLM-L6-v2)` → `FAISS Vector Index + JSON Metadata Persistence`
2. **Query Pipeline**
   `User Question` → `Query Embedding (all-MiniLM-L6-v2)` → `FAISS Cosine Similarity Search (Top-K + Threshold)` → `Token-Budgeted Prompt Construction` → `Answer Generation (FLAN-T5-base)` → `Save to SQLite & Return with Citations`

---

## Technology Stack

### Backend
- **Python 3.12**
- **FastAPI** & **Uvicorn**
- **PyPDF** (`pypdf`)
- **SentenceTransformers** (`sentence-transformers/all-MiniLM-L6-v2`)
- **Hugging Face Transformers** (`google/flan-t5-base` on PyTorch CPU)
- **FAISS CPU** (`faiss-cpu`)
- **SQLAlchemy** + **SQLite**
- **Pydantic** & **pydantic-settings**

### Frontend
- **React 19** + **Vite**
- **Tailwind CSS**
- **Axios**

### Deployment (Optional)
- **Docker** & **Docker Compose**
- **Nginx**

---

## Project Folder Structure

```text
rag-ai-assistant/
├── backend/
│   ├── app/
│   │   ├── api/            # FastAPI routes (health, upload, chat, history, documents)
│   │   ├── core/           # Settings & storage directory initialization
│   │   ├── data/           # SQLite database (ignored in Git)
│   │   ├── db/             # SQLAlchemy engine, session, models
│   │   ├── models/         # Pydantic request/response schemas
│   │   ├── rag/            # PDF loader, chunker, embeddings, FAISS store, FLAN-T5 chain
│   │   ├── tests/          # Automated unit & API tests
│   │   ├── utils/          # Application logger
│   │   └── main.py         # FastAPI entry point & lifespan
│   ├── storage/
│   │   ├── uploads/        # Persisted uploaded PDF files (ignored in Git)
│   │   └── faiss_index/    # Persisted index.faiss and metadata.json (ignored in Git)
│   ├── Dockerfile
│   └── requirements.txt
├── frontend/
│   ├── src/
│   │   ├── api/client.js   # Axios client & API helpers
│   │   ├── components/     # Upload.jsx, ChatBox.jsx, Message.jsx
│   │   ├── pages/Home.jsx  # Main application layout
│   │   └── App.jsx
│   ├── Dockerfile
│   ├── package.json
│   └── vite.config.js      # Proxies /api -> http://127.0.0.1:8000
├── nginx/
│   └── nginx.conf
├── docker-compose.yml
├── .env.example
├── .gitignore
└── README.md
```

---

## Installation Requirements

- **Python 3.12** (64-bit)
- **Node.js 20+** (includes `npm`)
- **Git**
- Internet connection on first run to download `sentence-transformers/all-MiniLM-L6-v2` and `google/flan-t5-base` into the local Hugging Face cache.

---

## Windows Setup Instructions

### 1. Clone the Repository

```cmd
git clone <your-repository-url>
cd rag-ai-assistant
```

### 2. Backend Setup & Execution

> **Note for Windows Device Guard / AppLocker Users:**
> Run pip via `python -m pip ...` instead of calling `pip.exe` directly.

#### Windows Command Prompt (`cmd.exe`)
```cmd
cd backend
python -m venv venv
venv\Scripts\activate.bat
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

#### Windows PowerShell
```powershell
Set-Location backend
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

If PowerShell blocks `Activate.ps1` or `npm.ps1`, run commands with `venv\Scripts\python.exe -m uvicorn ...` and `npm.cmd`, or run `Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned`.

Backend endpoints:
- API Base: `http://127.0.0.1:8000/api`
- Swagger Docs: `http://127.0.0.1:8000/docs`

### 3. Frontend Setup & Execution

Open a second terminal:

#### Windows Command Prompt (`cmd.exe`)
```cmd
cd frontend
npm install
npm run dev
```

#### Windows PowerShell
```powershell
Set-Location frontend
npm.cmd install
npm.cmd run dev
```

Open **http://localhost:5173** in your browser.

---

## FAISS Vector Database & AI Models

### FAISS Vector Database
- **Index Type**: `faiss.IndexFlatIP` (inner product on L2-normalized vectors = exact cosine similarity).
- **Persistence**: Stored in `backend/storage/faiss_index/` as `index.faiss` and `metadata.json` (no unsafe `pickle` deserialization).
- **Restart Behavior**: Automatically reloaded on FastAPI startup. Supports rebuilding via `POST /api/documents/rebuild` or the **Rebuild Index** button in the UI.

### Embedding Model
- **Model**: `sentence-transformers/all-MiniLM-L6-v2`
- **Embedding Dimension**: `384`
- **Usage**: Used identically for both document chunks and user questions on CPU, with vector normalization enabled.

### Hugging Face LLM
- **Model**: `google/flan-t5-base`
- **Type**: Sequence-to-Sequence Transformer (`AutoTokenizer` + `AutoModelForSeq2SeqLM`)
- **Execution**: Runs locally on CPU with deterministic beam search (`do_sample=False`, `num_beams=2`) and a 480-token input budget so retrieved chunks fit cleanly within the model's 512-token limit.

---

## API Endpoints

Base URL: `/api`

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/api/health` | Health status, indexed document count, and FAISS vector count |
| `POST` | `/api/upload` | Upload PDF (`file` form field), extract text, chunk, embed, and store in FAISS |
| `POST` | `/api/chat` | Retrieve top-K FAISS chunks, generate grounded FLAN-T5 answer, save to SQLite |
| `GET` | `/api/history` | Retrieve saved chat history from SQLite (`?limit=50`) |
| `GET` | `/api/documents` | List indexed PDFs and FAISS index metadata |
| `GET` | `/api/vector-status` | Vector database status alias |
| `DELETE` | `/api/documents/{filename}` | Delete PDF and remove its vectors from FAISS |
| `POST` | `/api/documents/rebuild` | Rebuild FAISS index from all PDFs in `backend/storage/uploads/` |

---

## Docker Setup (Optional)

> Requires Docker Desktop (on Windows, Virtual Machine Platform / WSL2 must be enabled).

```cmd
docker compose up --build
```

The application is served at `http://localhost` via Nginx reverse proxy (`/` → React build, `/api/` → FastAPI backend).

---

## Testing Instructions

Run the backend test suite from the `backend/` folder:

```cmd
python -m unittest discover -s app\tests -v
```

Frontend linting and build checks from `frontend/`:

```cmd
npm run lint
npm run build
```

---

## Screenshots

- *Upload PDF & Knowledge Base Panel* — Add screenshot at `docs/screenshots/upload.png`
- *Document Q&A & Source Citations* — Add screenshot at `docs/screenshots/chat.png`

---

## Future Enhancements

- OCR support (e.g., Tesseract) for scanned image-only PDFs
- Streaming token-by-token responses
- Support for `.docx`, `.txt`, and Markdown documents
- User authentication and per-user document workspaces
- Optional PostgreSQL + pgvector backend for multi-user deployments

---

## Author

- **Name:** `[Your Name]`
- **GitHub:** `[https://github.com/<your-username>]`
- **LinkedIn:** `[https://linkedin.com/in/<your-profile>]`
- **Email:** `[your.email@example.com]`
