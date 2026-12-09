<div align="center">

# Knowledge Hub

### PDF-Based Retrieval-Augmented Generation (RAG) Application

*Turning documents into intelligent, searchable knowledge.*

<br>

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white)
![Sentence Transformers](https://img.shields.io/badge/Sentence--Transformers-Embeddings-F58220?style=flat-square)
![Ollama](https://img.shields.io/badge/Ollama-Local%20LLM-1F1F1F?style=flat-square)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=flat-square&logo=numpy&logoColor=white)
![PyPDF](https://img.shields.io/badge/PyPDF-PDF%20Processing-E34F26?style=flat-square)
![Status](https://img.shields.io/badge/Status-Core%20Pipeline%20Complete-2EA44F?style=flat-square)

<br>

[Overview](#-overview) · [Features](#-features) · [Tech Stack](#-tech-stack) · [Setup](#-installation--setup) · [Pipeline](#-how-the-rag-pipeline-works) · [API](#-api-documentation) · [Roadmap](#-development-roadmap)

</div>

<br>

---

## ✨ Overview

**Knowledge Hub** is a Python-based document processing and Retrieval-Augmented Generation (RAG) application. It lets you retrieve relevant information from your documents and generate context-aware answers using a Large Language Model (LLM).

The project combines **document extraction**, **text chunking**, **semantic embeddings**, **similarity-based retrieval**, and **local AI-powered answer generation**.

Instead of relying only on an LLM's pre-trained knowledge, Knowledge Hub first retrieves relevant information from the documents you supply, and only then generates an answer.

> [!TIP]
> **The goal:** make information stored in documents searchable, accessible, and useful through natural-language questions.

<br>

---

## 🚀 Features

| | Feature | Description |
|:-:|---|---|
| 📤 | **PDF Upload** | Upload PDF documents through a REST API |
| 📄 | **Text Extraction** | Extract embedded PDF text with PyPDF and OCR scanned pages locally |
| 💾 | **Local Storage** | Store uploaded and extracted documents locally |
| 🧩 | **Smart Chunking** | Split documents into smaller, overlapping text chunks |
| 🔢 | **Semantic Embeddings** | Generate embeddings using Sentence Transformers |
| 🔍 | **Semantic Retrieval** | Retrieve relevant chunks using cosine similarity |
| 🤖 | **Local LLM Answers** | Generate context-aware answers through Ollama |
| 📚 | **Source Attribution** | Display source document names and chunk IDs |
| 🎯 | **Relevance Filtering** | Filter irrelevant results using a similarity threshold |
| 🛡️ | **Safe Handling** | Handle errors and out-of-scope questions gracefully |
| ⚡ | **FastAPI Backend** | Interactive Swagger documentation included |
| 📂 | **Multi-Document** | Process multiple text documents from a single data folder |

<br>

---

## 🛠️ Tech Stack

| Category | Technology |
|---|---|
| **Language** | Python |
| **Backend** | FastAPI |
| **PDF Processing** | PyPDF |
| **Scanned PDF OCR** | PyMuPDF, Tesseract OCR, RapidOCR |
| **Text Embeddings** | Sentence Transformers |
| **Embedding Model** | `all-MiniLM-L6-v2` |
| **Numerical Operations** | NumPy |
| **Similarity Search** | Cosine Similarity |
| **Large Language Model** | Qwen 2.5 (1.5B) |
| **LLM Runtime** | Ollama |
| **API Server** | Uvicorn |
| **API Testing** | Swagger UI |
| **File Handling** | Python `pathlib` |

<br>

---

## 📁 Project Structure

```text
Knowledge-Hub/
│
├── app/
│   ├── app.py
│   ├── auth.py
│   └── main_app.py
│
├── data/
│   ├── input.txt
│   ├── Saleem.txt
│   └── RAG_chunks.txt
│
├── make_chunks.py
├── make_embeddings.py
├── retrieve.py
│
├── chunks.json
├── embeddings.npy
│
├── requirements.txt
├── .gitignore
└── README.md
```

> [!NOTE]
> The `data/` folder contains local documents and extracted text. It is excluded from Git tracking to avoid uploading private or personal documents.

> [!IMPORTANT]
> The current chunking script processes `.txt` files inside `data/`. PDF text extraction is supported through the document-processing API, but direct PDF ingestion into the RAG chunking pipeline is a planned improvement.

<br>

---

## ⚙️ Installation & Setup

**1. Clone the repository**

```bash
git clone https://github.com/saleemshabir/Knowledge-Hub-RAG.git
cd Knowledge-Hub-RAG
```

**2. Create a virtual environment**

```bash
python -m venv venv
```

**3. Activate the environment**

```bash
# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

**4. Install dependencies**

```bash
pip install -r requirements.txt
```

**5. Install and configure Ollama**

Install [Ollama](https://ollama.com/) and download the model:

```bash
ollama pull qwen2.5:1.5b
```

> [!NOTE]
> Make sure Ollama is running before using the RAG question-answering pipeline.

<br>

---

## 🔄 How the RAG Pipeline Works

Knowledge Hub follows a classic Retrieval-Augmented Generation workflow.

```mermaid
flowchart LR
    A["📄 PDF / Text<br>Document"] --> B["🧩 Chunking"]
    B --> C["🔢 Embeddings"]
    C --> D["🔍 Semantic<br>Retrieval"]
    Q["❓ User<br>Question"] --> D
    D --> E["🤖 LLM Answer<br>(Ollama)"]
    E --> F["📚 Answer +<br>Sources"]
```

### 1 · Document Extraction

PDF documents are uploaded through the FastAPI backend. PyPDF extracts embedded
text; pages without an extractable text layer are rendered with PyMuPDF and
processed locally by Tesseract OCR. Extracted text is stored locally for further
processing. Scanned PDFs require Tesseract to be installed on the API host.

### 2 · Text Chunking

Large text documents are divided into smaller, manageable pieces.

| Parameter | Value |
|---|:-:|
| Chunk size | 500 characters |
| Chunk overlap | 50 characters |

Overlapping chunks help preserve context between consecutive pieces of text. Each chunk also stores metadata such as its unique ID and original source filename.

### 3 · Embedding Generation

The `all-MiniLM-L6-v2` model converts each text chunk into a numerical vector. These embeddings represent the semantic meaning of the text and allow the system to compare questions with document content.

### 4 · Semantic Retrieval

When a user submits a question:

1. The question is converted into an embedding.
2. Cosine similarity measures how closely each document chunk matches the question.
3. The system ranks the results and retrieves the most relevant chunks.
4. A similarity threshold filters out irrelevant results.

### 5 · Answer Generation

The retrieved information is passed as context to the Qwen 2.5 model through Ollama. The model generates an answer based on the retrieved document content.

### 6 · Source Attribution

The application displays the source filenames and chunk IDs used to generate the answer, making the retrieved information easy to trace.

<br>

---

## ▶️ Running the Project

**Step 1: Generate text chunks**

```bash
python make_chunks.py
```

Reads all `.txt` files in the `data/` directory and generates `chunks.json`.

**Step 2: Generate embeddings**

```bash
python make_embeddings.py
```

Converts the generated chunks into embeddings and saves them in `embeddings.npy`.

**Step 3: Run the RAG application**

```bash
python retrieve.py
```

Enter a question when prompted:

```text
Enter your question: What is the purpose of text chunking in a RAG system?
```

The application retrieves relevant chunks and generates an answer using Ollama.

<br>

---

## 📖 API Documentation

The FastAPI backend provides an interface for document uploading and text extraction.

### Scanned PDF OCR

Scanned PDF pages are processed locally. The API uses Tesseract when it is
installed and automatically falls back to RapidOCR otherwise. RapidOCR is
installed with `requirements.txt`; no separate OCR executable is needed.
Its OCR models are downloaded and cached locally on first use, so internet
access is needed once to fetch them. Uploaded documents are not sent to an
external OCR service.

Create a local environment file and set a unique JWT signing secret before
starting the backend:

```powershell
Copy-Item .env.example .env
python -c "import secrets; print(secrets.token_urlsafe(48))"
```

Put the generated value in `KNOWLEDGEHUB_SECRET_KEY` in `.env`. Keep the
configured `FRONTEND_ORIGINS` set to the exact browser origin in use (by default,
`http://localhost:5173`; `127.0.0.1` is a different origin). Start the backend
from the project root:

```powershell
uvicorn app.app:app --reload
```

Once the API is running, open Swagger UI at **http://127.0.0.1:8000/docs**.
Start the frontend in a second terminal:

```powershell
cd frontend
npm install
npm run dev
```

Registration and login are available in the frontend and through
`POST /auth/register` and `POST /auth/login`. Use the returned bearer token for
document, upload, and Q&A requests. User documents and vector indexes are kept
under `data/users/<user_id>/`; account history and ownership are filtered in
SQLite.

Existing files and records under the old shared `data/workspace/` are not
automatically assigned to an account. Back up `data/workspace/` first, register
the account that should own each document, then upload those original files
again through that account's frontend. Keep the old directory and database
untouched until the re-upload and Q&A results have been verified. This avoids
silently granting one account ownership of documents whose owner is unknown.
Legacy Q&A history is also left unassigned and is not shown to newly registered
accounts.

### Deploy the frontend on Vercel

The root `vercel.json` builds and serves the Vite frontend from `frontend/`.
Import the repository into Vercel with the repository root as the **Root
Directory**; the install, build, and output settings are read from that file.
Add `VITE_API_URL` in the Vercel project's environment variables, using the
base URL of your separately hosted API (for example,
`https://your-api.example.com`, without a trailing slash), then redeploy.

The API is not included in the Vercel deployment. It uses local SQLite and
document files, loads a sentence-transformer model, and calls Ollama; Vercel's
static frontend deployment does not provide those backend services or
persistent application storage. Host the API on a service that supports a
long-running Python app and persistent storage. Configure that service with:

- `KNOWLEDGEHUB_SECRET_KEY`: a unique secret (generate with
  `python -c "import secrets; print(secrets.token_urlsafe(48))"`).
- `FRONTEND_ORIGINS`: the exact deployed Vercel origin, including `https://`
  and any custom domain users will visit.
- `KNOWLEDGEHUB_DATA_DIR` and `KNOWLEDGEHUB_DATABASE_PATH`: paths on persistent
  storage.
- `OLLAMA_URL` and `OLLAMA_MODEL`: a reachable Ollama service and model.

Start the API with `uvicorn app.app:app --host 0.0.0.0 --port $PORT` (adapt
`$PORT` to the host's runtime syntax). Do not use Vercel's temporary filesystem
for user documents or the SQLite database.

| Method | Endpoint | Description |
|:-:|---|---|
| `GET` | `/health` | Check application status (bearer token required) |
| `POST` | `/auth/register` | Register an account |
| `POST` | `/auth/login` | Log in and receive a bearer token |
| `GET` | `/documents` | List the authenticated user's documents |
| `POST` | `/upload` | Upload multiple supported document files |
| `DELETE` | `/documents/{document_id}` | Remove an owned document |
| `GET` | `/history` | List the authenticated user's Q&A history |
| `POST` | `/ask` | Ask a question across the user's indexed documents |
| `POST` | `/ask/stream` | Stream an answer from the user's indexed documents |

<br>

---

## 🧪 Testing & Validation

The core RAG pipeline has been tested with multiple documents and different types of questions.

| Test | Expected Behaviour | Result |
|---|---|:-:|
| Multiple document processing | Process all `.txt` files | ✅ Passed |
| Relevant question | Retrieve matching chunks | ✅ Passed |
| Cross-document retrieval | Retrieve information from different source files | ✅ Passed |
| Source attribution | Display source filename and chunk ID | ✅ Passed |
| Out-of-scope question | Reject irrelevant queries | ✅ Passed |
| Answer generation | Generate answers using retrieved context | ✅ Passed |

### Example Questions

**Relevant question**

```text
Who is Saleem, and what is he currently doing?
```

The system retrieves information from `Saleem.txt` and generates an answer using its content.

**Another relevant question**

```text
What is the purpose of text chunking in a RAG system?
```

The system retrieves information from `RAG_chunks.txt`.

**Out-of-scope question**

```text
What is the capital of Japan?
```

If no relevant chunks meet the similarity threshold, the application responds:

> *I don't know based on the information provided.*

<br>

---

## 🗺️ Development Roadmap

<table>
<tr>
<td valign="top" width="50%">

### ✅ Completed

- [x] FastAPI backend setup
- [x] PDF upload functionality
- [x] PDF text extraction
- [x] Local text storage
- [x] Multi-document text processing
- [x] Text chunking with overlap
- [x] Unique chunk IDs and source metadata
- [x] Embedding generation
- [x] Semantic similarity retrieval
- [x] Top-K relevant chunk selection
- [x] Similarity threshold filtering
- [x] Local LLM integration using Ollama
- [x] Context-aware answer generation
- [x] Source citations
- [x] Out-of-scope query handling
- [x] Basic error handling and validation

</td>
<td valign="top" width="50%">

### 🔮 Future Improvements

- [ ] Direct PDF ingestion into the RAG pipeline
- [ ] Vector database integration
- [ ] Web-based user interface
- [ ] Conversational chat history
- [ ] Improved retrieval and ranking
- [ ] Additional document format support
- [ ] Deployment and cloud hosting

</td>
</tr>
</table>

<br>

---

## 🎯 Future Goals

The next stage of Knowledge Hub is to transform the current backend into a complete **document intelligence application**.

Future development will focus on a user-friendly interface, improved document management, scalable vector storage, and more advanced retrieval techniques.

The long-term goal is to create a system where users can upload their own documents and interact with their knowledge through natural-language conversations.

<br>

---

<div align="center">

### Knowledge Hub

*From documents to knowledge. From questions to answers.*

⭐ If you find this project interesting, consider giving it a star!

</div>
