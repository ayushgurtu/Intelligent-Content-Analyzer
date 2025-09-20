# Copilot Instructions for Mini-Project

## Project Overview
- This project implements a Retrieval-Augmented Generation (RAG) pipeline using FAISS for vector search, Google Generative AI for embeddings, and LangChain for document management.
- Main entrypoint: `app.py` (not shown here, but typically orchestrates API or app logic).
- Core logic is modularized in `utils/`:
  - `vector_store.py`: Handles FAISS index management, embedding, and search.
  - `document_loader.py`, `text_preprocessor.py`: Document ingestion and chunking.
  - `qa_engine.py`: Likely handles question answering logic.
  - `analytics.py`, `response_scorer.py`: Support analytics and scoring.

## Data Flow
- Documents (PDFs, etc.) are loaded from `data/` and processed into chunks.
- Chunks are embedded using Google Generative AI (API key required in env).
- Embeddings and metadata are stored in a FAISS index (`faiss_index/`).
- Search queries are run against the FAISS index; results are scored and returned.

## Key Patterns & Conventions
- All vector store operations (add/search/reset) are encapsulated in the `VectorStore` class (`utils/vector_store.py`).
- Metadata for each chunk is tracked in a pickle file (`index.pkl`) alongside the FAISS index.
- Environment variables (e.g., `GOOGLE_API_KEY`) are required for embedding; see `env.example` for setup.
- Use `reset()` on `VectorStore` when changing embedding models to avoid dimension mismatches.
- All document metadata includes `text`, `source`, and `chunk_id` fields.

## Developer Workflows
- **Install dependencies:** `pip install -r requirements.txt`
- **Run the app:** (see `app.py` or Docker setup)
- **Docker:** Use `Dockerfile` and `docker-compose.yaml` for containerized runs.
- **Testing:** Notebooks in `test/` (e.g., `rag.ipynb`) are used for interactive testing and prototyping.
- **Logs:** Output and errors are stored in `logs/`.

## Integration Points
- Uses `langchain_community.vectorstores.FAISS` and `langchain_google_genai.GoogleGenerativeAIEmbeddings`.
- External API key required for Google Generative AI.
- Nginx config (`nginx.conf`) may be used for reverse proxying in production.

## Examples
- To add documents: use `VectorStore.add_documents([Document(...)])`.
- To search: use `VectorStore.search(query)` or `similarity_search_with_relevance_scores()`.
- To reset index: `VectorStore.reset()`.

## File/Directory Reference
- `utils/`: Core logic modules
- `data/`: Input documents
- `faiss_index/`: Vector index and metadata
- `logs/`: Log files
- `test/`: Notebooks for testing

---

For questions or unclear workflows, check `app.py` and the relevant module in `utils/`.
