# Intelligent Content Analyzer

## 1. Project Overview & Setup Instructions

A Retrieval-Augmented Generation (RAG) pipeline for question answering over user-uploaded documents. Designed for students, researchers, and educators, this system enables interactive Q&A, document summarization, and analytics on educational materials(PDF, DOCX, PPTX, TXT, HTML, CSV, JPG, PNG, JPEG, BMP, TIF, TIFF, WEBP, GIF, HEIC, HEIF).

Deployed WebApp URL: https://mini-project-xc87hpbqtazmnthpxcabgt.streamlit.app/

**Key Features:**
- Multi-format document ingestion (PDF, Word, PowerPoint, HTML, TXT, CSV, JPG, PNG, JPEG, BMP, TIF, TIFF, WEBP, GIF, HEIC, HEIF)
- Advanced text chunking and preprocessing
- Embedding with Google Generative AI (Gemini)
- Fast vector search using FAISS
- LLM-powered answer generation (Groq Llama 3.3 70B, Gemini 2.5 Flash)
- Response quality scoring and analytics dashboard
- Document summarization and knowledge graph visualization
- Streamlit web UI for easy interaction

**Setup Instructions:**
1. **Clone the repository:**
   ```sh
   git clone <repo-url>
   cd Mini-Project
   ```
2. **Install dependencies:**
   ```sh
   pip install -r requirements.txt
   ```
3. **Configure environment variables:**
   - Copy `env.example` to `.env` and `.streamlit\secrets.toml` and add your API keys:
     ```
     GROQ_API_KEY=your_groq_api_key
     GOOGLE_API_KEY=your_google_api_key
     ```
4. **Run the app:**
   ```sh
   streamlit run app.py
   ```
   Or use Docker:
   ```sh
   docker-compose up --build
   ```
   After building and running the docker container, click on http://localhost:8501/ to access the containerised streamlit application.
6. **Usage:**
   - Upload documents, process & index them, then ask questions via the web UI.

---

## 2. Architecture Overview

![System Flow Diagram](images/architecture_diagram.png)

**System Flow:**
1. **Document Upload:** User uploads files via Streamlit UI.
2. **Preprocessing:** Documents are cleaned and chunked (Recursive, Token, or Spacy splitter).
3. **Embedding:** Chunks are embedded using Google Gemini and stored in a FAISS vector index.
4. **Retrieval:** User queries are embedded and matched to relevant chunks via FAISS.
5. **LLM QA:** Retrieved context is passed to an LLM (Groq or Gemini) for answer generation.
6. **Scoring & Analytics:** Answers are scored for quality; analytics and visualizations are provided.

**Architecture Decisions:**
- **Document Types:** Supports PDF, DOCX, PPTX, TXT, HTML, CSV, JPG, PNG, JPEG, BMP, TIF, TIFF, WEBP, GIF, HEIC, HEIF via modular loaders (`utils/document_loader.py`).
- **Chunking & Retrieval:** Uses configurable text splitters and FAISS for efficient similarity search.
- **Modularity:** Separate modules for document loading, preprocessing, vector storage, QA, and analytics.

---

## 3. Technology Choices

- **Streamlit:** Rapid UI prototyping and deployment.
- **LangChain:** Unified interface for document loaders, text splitters, and LLM orchestration.
- **FAISS:** High-performance vector search for scalable retrieval.
- **Google Generative AI (Gemini):** Chosen for high-quality, multilingual embeddings and LLM support.
- **Groq Llama 3.3 70B:** Fast, cost-effective LLM alternative.
- **Alternatives Considered:**
  ### Alternatives Considered

| Option | Examples | Pros | Cons | Decision |
|--------|----------|------|------|----------|
| **OpenAI GPT-4** | API | High accuracy, strong reasoning | High cost, API latency, rate limits | ❌ Not chosen — too costly for production |
| **Google Gemini 2.5** | API | Strong multimodal capabilities, good reasoning, integrates well with Google ecosystem | Early-stage availability, evolving API, cost considerations | ❌ Not chosen — evaluated but not used due to API stability and cost |
| **Local LLMs** | LLaMA-2, Falcon, MPT | Fully private, no API dependency, lower variable cost once deployed | GPU hosting required, infra complexity, weaker multi-doc reasoning | ❌ Not chosen — infra overhead + lower accuracy |
| **Alternative Embedding Models** | SentenceTransformers (`all-MiniLM-L6-v2`, `multi-qa-mpnet-base-dot-v1`), Cohere (`embed-multilingual-light`) | Fast, lightweight, multilingual options, good for semantic search | Limited context length, lower accuracy for domain-specific text, API costs (Cohere) | ❌ Not chosen — performance weaker vs. chosen embedding model |

- **Trade-offs:** Gemini offers strong accuracy and context length; Groq provides speed and cost savings. Both are selectable in the UI.

---

## 4. AI Optimization Strategy

- **Response Quality Measurement:** Uses custom scoring (relevance, coherence, completeness, confidence) and analytics dashboard.
- **Accuracy Techniques:** RAG pipeline, prompt engineering, context filtering, and reranking.
- **Handling Wrong Answers:** Fallback messages, user feedback, and session memory for follow-up questions.
- **Continuous Improvement:** Human-in-the-loop feedback and analytics for iterative tuning.

---

## 5. Critical Analysis

**Strengths:**
- Modular, extensible architecture
- Multi-format document support
- Fast, accurate retrieval and QA
- Built-in analytics and scoring

**Known Limitations:**
- Scalability limited by FAISS and Streamlit session state
- LLM hallucinations possible on ambiguous queries
- No hybrid (sparse+dense) retrieval yet
- Limited support for very large files or datasets

**Next Steps:**
- Add hybrid retrieval (BM25 + dense)
- Support for more LLMs and embedding models
- Improved caching and batch processing
- Enhanced user feedback and active learning

---

> For more details, see `app.py` and the `utils/` directory.  
> Contributions and feedback are welcome!
