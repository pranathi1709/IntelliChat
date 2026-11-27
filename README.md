# IntelliChat – Claude-Powered Intelligent Conversational AI Assistant

IntelliChat is a Streamlit chatbot with two modes in one app:

* **💬 General Chat**: a ChatGPT-style assistant powered by Anthropic Claude, with conversation memory and streaming Markdown answers.
* **🦙 Free local option**: set `LLM_PROVIDER=ollama` to run an open-source model on your own PC through [Ollama](https://ollama.com). No API key, no cost.
* **📄 Document Chat (RAG)**: upload PDFs and ask questions about them. Answers come from hybrid search (FAISS + BM25 + Reciprocal Rank Fusion), cite the document name and page, are checked against the source text, and can compare several documents in a table.

---

## Objectives

1. Show a complete, production-style Retrieval-Augmented Generation (RAG) system built from standard open-source parts.
2. Combine semantic and keyword retrieval to get better recall than either one alone.
3. Ground answers in evidence: citations are checked, invented sources are removed, and each claim is verified against the excerpts.
4. Keep the code modular and tested, with every Claude call mocked in unit tests so they cost nothing to run.

## Features

| Area | What you get |
|---|---|
| Two AI backends | Anthropic Claude (paid, best quality) or Ollama (free, local), switched with one `.env` setting; the whole app works with either |
| Attach & ask | Attach PDFs with the 📎 button in the message bar and send a prompt with them (for example *"give a summary of this document"*); the answer focuses on the attached files |
| Summaries | Summary requests read excerpts spread across the whole document in reading order, instead of only the top search hits |
| Accounts | Sign up / log in page; each account has private chats and documents. Passwords are hashed with scrypt, login tokens are stored only as hashes, accounts lock briefly after repeated wrong passwords. Turn off with `AUTH_ENABLED=false` |
| Interface | Warm, minimal design: sidebar with New chat, chat search, Recents and Documents; Chat / Documents switch; greeting home screen with quick-start cards |
| General chat | Streaming answers, Markdown and code blocks, follow-up questions using conversation history, system prompt, friendly error messages |
| Conversation memory | Conversations and messages stored in SQLite and scoped to a session; New Chat, chat history, delete and clear conversation |
| PDF pipeline | Upload several PDFs; checks extension, size, signature, encryption and page count; PyMuPDF extracts text page by page; text cleaning; detects scanned pages that need OCR |
| Chunking | LangChain `RecursiveCharacterTextSplitter` (1000 / 200), each chunk keeps its document name and page number |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` through `langchain-huggingface`, normalised vectors |
| Vector store | FAISS per session, saved to disk without pickle and loaded again on restart; removing a document rebuilds the index from stored vectors without re-embedding |
| Keyword search | BM25 (`rank-bm25`, BM25+ variant) with stop-word filtering |
| Hybrid search | FAISS + BM25 combined with Reciprocal Rank Fusion, a semantic relevance threshold, removal of duplicate text, and configurable top-k |
| Query rewriting | Follow-up questions become standalone search queries (“What are its types?” becomes “What are the different types of machine learning?”) |
| Grounded answers | Context labelled `[S1]…[Sn]`; the prompt requires citations and says what is missing; citation labels the model invents are removed |
| Verification | A second Claude call returns structured JSON (validated with Pydantic) that rates each claim *Supported*, *Partially Supported* or *Not Supported*; unsupported claims are flagged |
| Multi-document comparison | Detected automatically; retrieval runs per document, the answer is a Markdown table with citations, and documents with no relevant content are named |
| Security | Keys in `.env` only, secrets masked in logs, per-session isolation of SQLite rows, vectors and uploads, path-traversal protection, no pickle loading, PDFs never executed |

## Technology Stack

Python 3.11+ · Anthropic Python SDK (Claude) · Ollama (optional free local models) · Streamlit · LangChain (core, text splitters, Hugging Face) · Sentence-Transformers · FAISS · rank-bm25 · PyMuPDF · SQLite · Pydantic · python-dotenv · Pytest

## Architecture

```
                ┌──────────────────────── app.py (Streamlit UI) ───────────────────────┐
                │ sidebar: new chat · mode · history · documents · clear · about        │
                │ main: welcome · upload panel · chat · sources · verification         │
                └──────────────────────────────┬───────────────────────────────────────┘
                                               │
                                   modules/services.py  (wires one session)
                                               │
                 ┌─────────────────────────────┼──────────────────────────────┐
                 ▼                             ▼                              ▼
        chat_router.py                document_service.py            conversation_memory.py
   (general vs. document,          (validate → extract → chunk       (history ⇄ SQLite)
    comparison detection)            → embed → FAISS + metadata)              │
         │          │                     │         │                         ▼
         │          ▼                     ▼         ▼                 database/db_manager.py
         │    rag_pipeline.py      pdf_processor  text_chunker        (conversations, messages,
         │     │   │    │   │                                            documents)
         │     │   │    │   └─ answer_verifier.py ──┐
         │     │   │    └───── hybrid_retriever.py ─┼─ vector_store.py (FAISS)
         │     │   │                                ├─ keyword_search.py (BM25)
         │     │   └────────── query_rewriter.py    └─ embedding_manager.py (MiniLM)
         ▼     ▼
      claude_client.py  ──►  Anthropic Messages API      (LLM_PROVIDER=claude)
      ollama_client.py  ──►  local Ollama server         (LLM_PROVIDER=ollama)
```

## RAG Workflow

```
User question
  → Conversation-aware query rewriting          (query_rewriter.py, only when there is history)
  → Query embedding                             (embedding_manager.py)
  → FAISS semantic retrieval  ┐                 (vector_store.py)
  → BM25 keyword retrieval    ┴→ Reciprocal Rank Fusion, dedupe, top-k   (hybrid_retriever.py)
       (comparison questions: retrieval runs separately inside each document)
  → Context prompt with [S#] labels, document names and pages   (rag_pipeline.py, prompts/rag_prompt.txt)
  → Claude answer → citation validation (invented labels removed)
  → Evidence verification (structured JSON → Pydantic)          (answer_verifier.py)
  → Final answer + cited sources + verification badge in the UI
```

**Reciprocal Rank Fusion:** `score(chunk) = Σ 1 / (k + rank)` over the semantic and keyword rankings (`k = 60`). A chunk that ranks well in both lists rises to the top.

## Project Structure

```
IntelliChat/
├── app.py                      # Streamlit UI
├── requirements.txt
├── .env.example                # configuration template (copy to .env)
├── .gitignore
├── README.md
├── .streamlit/config.toml      # theme + upload limit
├── config/settings.py          # Pydantic-validated settings from .env
├── modules/
│   ├── claude_client.py        # Anthropic SDK wrapper (streaming, JSON output, errors, fallbacks)
│   ├── ollama_client.py        # free local backend with the same interface
│   ├── chat_router.py          # routes general/document chat, comparison detection
│   ├── conversation_memory.py  # session-scoped history
│   ├── pdf_processor.py        # validation, PyMuPDF extraction, cleaning, OCR detection
│   ├── text_chunker.py         # RecursiveCharacterTextSplitter + metadata
│   ├── embedding_manager.py    # Sentence-Transformers embeddings
│   ├── vector_store.py         # per-session FAISS store (safe persistence)
│   ├── keyword_search.py       # BM25
│   ├── hybrid_retriever.py     # hybrid search + RRF
│   ├── query_rewriter.py       # follow-up → standalone question
│   ├── rag_pipeline.py         # end-to-end RAG + citation validation
│   ├── answer_verifier.py      # claim-level evidence verification
│   ├── document_service.py     # ingest/remove documents for a session
│   └── services.py             # dependency wiring per session
├── database/
│   ├── db_manager.py           # SQLite schema + queries
│   └── models.py               # Pydantic row models
├── prompts/                    # editable prompt templates
│   ├── general_chat.txt
│   ├── rag_prompt.txt
│   ├── comparison_instructions.txt
│   ├── query_rewrite.txt
│   └── verification_prompt.txt
├── data/uploads/               # uploaded PDFs, one folder per session (git-ignored)
├── vector_db/                  # FAISS indexes, one folder per session (git-ignored)
├── tests/                      # pytest suite (Claude mocked)
│   ├── conftest.py
│   ├── test_chat.py
│   ├── test_pdf.py
│   ├── test_retrieval.py
│   ├── test_rag.py
│   └── test_ollama.py
└── utils/
    ├── helpers.py              # ids, hashing, safe paths, logging with secret masking
    └── exceptions.py           # user-friendly error hierarchy
```

## Installation

Requires **Python 3.11, 3.12 or 3.13** (developed and tested on 3.13). On Windows with several Pythons installed, use `py -3.13` in place of `python` below.

**macOS / Linux**
```bash
cd IntelliChat
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

**Windows (PowerShell)**
```powershell
cd IntelliChat
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

The first install downloads PyTorch (CPU) for Sentence-Transformers, which can take a few minutes. The first time you process a PDF, the app downloads the embedding model (about 90 MB) and caches it.

## Environment Setup

Copy the template and edit it:

```bash
cp .env.example .env          # macOS / Linux
copy .env.example .env        # Windows
```

```dotenv
ANTHROPIC_API_KEY=sk-ant-...           # your key
CLAUDE_MODEL=claude-sonnet-5-5         # any Claude model ID your key can use
```

Optional settings are listed in `.env.example`: effort level, retrieval top-k, chunk size, upload limits, and turning verification on or off. Every value is validated at startup. `.env` is git-ignored, so never commit it.

**Model notes:** The default is `claude-sonnet-5-5` (Claude Sonnet 5.5). The client sends `output_config.effort` (default `medium` for answers and `low` for helper calls) and opts into Anthropic's server-side refusal fallback. If a model you configure doesn't support one of these options, the client turns it off automatically and retries. You can also set `CLAUDE_EFFORT=` (empty) or `ENABLE_REFUSAL_FALLBACK=false`.

### Free option: run a local model with Ollama

If you don't want to pay for an API, IntelliChat can use a free open-source model on your own computer.

1. Download and install Ollama from <https://ollama.com/download> (Windows, macOS or Linux). After installing, it runs in the background; on Windows it shows a llama icon in the system tray.
2. Download a model once (about 2 GB for the default):
   ```bash
   ollama pull llama3.2:3b
   ```
3. In `.env`, set:
   ```dotenv
   LLM_PROVIDER=ollama
   OLLAMA_MODEL=llama3.2:3b
   ```
4. Save the file and refresh the app. The **About IntelliChat** panel in the sidebar shows whether Ollama is running and the model is downloaded.

**Choosing a model:** `llama3.2:3b` runs on most laptops without a graphics card. If your PC has 16 GB+ RAM or a GPU, larger models answer noticeably better, for example `qwen2.5:7b` or `llama3.1:8b` (`ollama pull qwen2.5:7b`, then set `OLLAMA_MODEL=qwen2.5:7b`).

**What to expect:** local models are free and private (nothing leaves your PC), but they are slower and less accurate than Claude, especially on a CPU. Answer verification is less reliable with small models, and if it fails the answer is still shown, with a note. To switch back, set `LLM_PROVIDER=claude` and add your API key.

### Getting a Claude API key

1. Create an account at <https://console.anthropic.com/> (the Claude Developer Platform).
2. Add billing or credits under **Billing**. API usage is billed separately from claude.ai subscriptions.
3. Open **API Keys** → **Create Key**, copy the key (it starts with `sk-ant-`), and paste it into `.env`.
4. Restart the app. The sidebar's **About** panel shows whether the key is configured.

Without a key the app still starts. You can upload and index documents, and chat requests show a clear "API key not configured" message.

## Running the Application

```bash
streamlit run app.py
```

Open <http://localhost:8501>. On first launch the app creates the `data/`, `data/uploads/` and `vector_db/` folders and the SQLite database (`data/intellichat.db`) with all of its tables.

**Using it:**
1. **General Chat:** type a question, then ask follow-ups.
2. **Document Chat:** click the 📎 (+) button in the message bar, pick one or more PDFs, type a question such as *"give a summary of the document"* and press Enter. The files are read, indexed and answered in one step. Later questions in the same chat can use them too, and the **Documents** switch at the top asks about all uploaded files. Expand **Sources** for document/page references and **Claim-by-claim verification** for the evidence check.
3. **Comparison:** with two or more documents uploaded, ask something like *"Compare the annual revenue of both companies"*.

The session ID is kept in the page URL (`?sid=...`), so a refresh keeps your chats and documents. Opening the app without it starts a new, separate session.

## Running Tests

```bash
pytest -q
```

The suite has 71 tests. It mocks every Claude API and Ollama call, so it needs no API key and no Ollama installation, and it costs nothing. It covers general chat with mocked responses, conversation history, follow-ups, PDF extraction, empty/scanned/corrupted PDFs, chunking, embeddings, FAISS retrieval and persistence, BM25, RRF, hybrid search, RAG answers, citation metadata, evidence verification, multi-document comparison, query rewriting, session isolation, document removal and database operations.

One test loads the real `all-MiniLM-L6-v2` model and is skipped automatically when the model can't be downloaded. To skip it on purpose:

```bash
SKIP_MODEL_TESTS=1 pytest -q          # macOS / Linux
$env:SKIP_MODEL_TESTS=1; pytest -q    # Windows PowerShell
```

## Screenshots

Add your own screenshots to `docs/screenshots/` and link them here, for example:

| General Chat | Document Chat with sources and verification |
|---|---|
| `docs/screenshots/general-chat.png` | `docs/screenshots/document-chat.png` |

## Limitations

* **Verification is not a guarantee.** A model judges claims against the retrieved excerpts. This lowers the risk of unsupported statements but cannot rule them out, and it can't see information that was never retrieved.
* **Local models (Ollama)** are much smaller than Claude: expect simpler answers, occasional missing citations, and less reliable verification. Speed depends on your hardware.
* **Scanned PDFs** are detected and reported, but no OCR is performed.
* **Accounts are local.** They live in this computer's SQLite database and there is no password reset or e-mail verification. The login token is kept in the page address (`?auth=...`) so a refresh keeps you logged in: anyone who gets that full link can use the account until you log out or it expires (7 days). Use HTTPS and a proper identity provider before putting the app on the internet.
* The FAISS index is an exact (flat) index. That suits personal and portfolio-scale collections (thousands of chunks); much larger collections would need an approximate index.
* Comparison detection is keyword-based (for example *compare*, *vs*, *difference*).

## Future Enhancements

* OCR for scanned pages (for example Tesseract or a vision model)
* User authentication and per-user workspaces
* Cross-encoder re-ranking after RRF
* Streaming RAG answers, and answers with page-anchored PDF previews
* Native Claude citations through document content blocks
* Prompt caching for long document contexts
* Docker image and CI workflow
