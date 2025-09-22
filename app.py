import os
from dotenv import load_dotenv
import streamlit as st
from typing import List, Dict, Any
import matplotlib.pyplot as plt
from datetime import datetime

from utils.document_loader import load_documents_from_files
from utils.text_preprocessor import preprocess_documents, chunk_documents, create_metadata_summary
from utils.vector_store import VectorStore
from utils.qa_engine import QASystem
from utils.analytics import ResponseAnalytics


st.set_page_config(page_title="RAG QA for Students", page_icon="📚", layout="wide")
load_dotenv()  # Load .env for API keys


@st.cache_resource(show_spinner=False)
def get_vector_store() -> VectorStore:
    index_dir = os.path.join("faiss_index")
    os.makedirs(index_dir, exist_ok=True)
    return VectorStore(index_dir=index_dir)


@st.cache_resource(show_spinner=False)
def get_qa_system() -> QASystem:
    return QASystem()


@st.cache_resource(show_spinner=False)
def get_analytics() -> ResponseAnalytics:
    return ResponseAnalytics()


def sidebar_settings() -> Dict[str, Any]:
    st.sidebar.header("Settings")
    
    # # Embedding model selection
    # embed_model = st.sidebar.selectbox(
    #     "Embedding Model (Google)",
    #     ["models/gemini-embedding-001"],
    #     index=0,
    # )
    
    # LLM backend selection
    llm_backend = st.sidebar.selectbox(
        "LLM Backend",
        ["Groq (Llama 3.3 70B)", "Google (Gemini 2.5 Flash)"]
    )
    
    # RAG parameters
    top_k = st.sidebar.slider("Top-k Context Passages", 2, 10, 5)
    chunk_size = st.sidebar.slider("Chunk size (tokens)", 300, 2000, 1000, step=50)
    chunk_overlap = st.sidebar.slider("Chunk overlap (tokens)", 50, 500, 200, step=10)
    
    # Scoring and ranking options
    enable_scoring = st.sidebar.checkbox("Enable Response Scoring", value=True)
    show_multiple_responses = st.sidebar.checkbox("Generate Multiple Responses", value=False)
    num_responses = st.sidebar.slider("Number of Responses", 2, 5, 3) if show_multiple_responses else 3
    
    # Text splitter selection
    splitter_type = st.sidebar.selectbox(
        "Text Splitter",
        ["recursive", "token", "spacy"],
        index=0
    )
    
    # Difficulty level
    difficulty = st.sidebar.selectbox(
        "Explanation Level", 
        ["Beginner", "Intermediate", "Expert"], 
        index=0
    )

    return {
        "embed_model": "models/gemini-embedding-001",
        "llm_backend": llm_backend,
        "top_k": top_k,
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
        "splitter_type": splitter_type,
        "difficulty": difficulty,
        "enable_scoring": enable_scoring,
        "show_multiple_responses": show_multiple_responses,
        "num_responses": num_responses,
    }


def render_header():
    st.title("📚 RAG QA System for Learning")
    st.caption("Upload educational documents, ask questions, and get clear, contextual answers powered by LangChain.")
    
    # Display API key status
    col1, col2, col3 = st.columns(3)
    with col1:
        groq_status = "✅" if st.secrets["GROQ_API_KEY"] or os.environ.get("GROQ_API_KEY") else "❌"
        st.caption(f"Groq API: {groq_status}")
    with col2:
        google_status = "✅" if st.secrets["GOOGLE_API_KEY"] or os.environ.get("GOOGLE_API_KEY") else "❌"
        st.caption(f"Google API: {google_status}")
    with col3:
        st.caption("LangChain: ✅")


def main():
    settings = sidebar_settings()
    render_header()

    vs = get_vector_store()
    # vs.reset()
    qa = get_qa_system()
    analytics = get_analytics()
    # analytics.clear_session_data()

    # API Keys section
    # with st.expander("API Keys & Options", expanded=False):
    #     st.caption("Loaded automatically from .env. You can override below if needed.")
    #     groq_key = st.text_input("Groq API Key", type="password", value=os.environ.get("GROQ_API_KEY", ""))
    #     google_key = st.text_input("Google API Key (for embeddings)", type="password", value=os.environ.get("GOOGLE_API_KEY", ""))
        
    #     if groq_key:
    #         os.environ["GROQ_API_KEY"] = groq_key
    #     if google_key:
    #         os.environ["GOOGLE_API_KEY"] = google_key

    # Document upload section
    st.markdown("### 1) Upload Documents")
    uploaded_files = st.file_uploader(
        "Upload Documents (PDF, DOCX, PPTX, TXT, HTML, CSV) or Images (JPG, PNG, JPEG, BMP, TIF, TIFF, WEBP, GIF, HEIC, HEIF)",
        type=["pdf", "docx", "pptx", "txt", "html", "htm", "csv",".png",".jpg",".jpeg",".bmp",".tif",".tiff",".webp",".gif",".heic",".heif"],
        accept_multiple_files=True,
    )

    col_proc1, col_proc2 = st.columns([1, 1])
    with col_proc1:
        embed_btn = st.button("Process & Index Documents", type="primary")
    with col_proc2:
        clear_btn = st.button("Clear Vector Index", type="secondary")

    if clear_btn:
        vs.reset()
        st.success("Vector index cleared.")

    if embed_btn and uploaded_files:
        with st.spinner("Loading and processing documents with LangChain..."):
            # Load documents using LangChain loaders
            documents = load_documents_from_files(uploaded_files)
            st.info(f"Loaded {len(documents)} documents")
            
            # Preprocess documents
            cleaned_docs = preprocess_documents(documents)
            st.info(f"Preprocessed {len(cleaned_docs)} documents")
            
            # Chunk documents
            chunks = chunk_documents(
                cleaned_docs, 
                chunk_size=settings["chunk_size"], 
                chunk_overlap=settings["chunk_overlap"],
                splitter_type=settings["splitter_type"]
            )
            st.info(f"Created {len(chunks)} chunks")
            
            # Show metadata summary
            metadata = create_metadata_summary(chunks)
            with st.expander("Document Statistics", expanded=False):
                st.json(metadata)

        with st.spinner("Computing embeddings and updating vector store..."):
            vs.configure(embed_model_name=settings["embed_model"])
            num_new = vs.add_documents(chunks)
        st.success(f"Indexed {num_new} new chunks using LangChain and FAISS.")

    # Question answering section
    st.markdown("---")
    st.markdown("### 2) Ask Questions")
    query = st.text_input("Enter your question")
    
    ask_col1, ask_col2, ask_col3, ask_col4 = st.columns([1, 1, 1, 1])
    with ask_col1:
        ask_btn = st.button("Answer with RAG", type="primary")
    with ask_col2:
        sum_btn = st.button("Summarize All Documents")
    with ask_col3:
        graph_btn = st.button("Build Concept Graph")
    with ask_col4:
        rank_btn = st.button("Ranked Responses") if settings["show_multiple_responses"] else None

    # Dynamic tabs based on settings
    tab_names = ["Answer", "Retrieved Context", "Summary", "Knowledge Graph"]
    if settings["enable_scoring"]:
        tab_names.insert(1, "Response Scores")
        tab_names.append("Analytics Dashboard")
    if settings["show_multiple_responses"]:
        tab_names.insert(-1, "Ranked Responses")
    
    tabs = st.tabs(tab_names)

    if ask_btn and query:
        with st.spinner("Retrieving and generating answer..."):
            vs.configure(embed_model_name=settings["embed_model"])
            
            # Determine LLM backend
            backend_map = {
                "Groq (Llama 3.3 70B)": "Llama 3.3 70B",
                "Google (Gemini 2.5 Flash)": "Gemini 2.5 Flash"
            }

            backend = backend_map.get(settings["llm_backend"], "Llama 3.3 70B")
            try:
                contexts = vs.search(query, top_k=settings["top_k"])
                if contexts:
                    if settings["enable_scoring"]:
                        answer, thoughts, response_score = qa.answer_question(
                            query,
                            contexts=contexts,
                            difficulty=settings["difficulty"],
                            backend=backend,
                        )
                    else:
                        # Fallback to old method without scoring
                        answer, thoughts = qa.answer_question(
                            query,
                            contexts=contexts,
                            difficulty=settings["difficulty"],
                            backend=backend,
                        )[:2]  # Only get first two values
                        response_score = None
                else:
                    answer, thoughts, response_score = "No relevant context found. Please ensure documents are indexed.", None, None
            except Exception as e:
                st.error(f"Error during search: {str(e)}")
                answer, thoughts, response_score = "Search failed. Please try again.", None, None
            
            # Track analytics if scoring is enabled and we have a valid response
            if settings["enable_scoring"] and response_score and answer != "No relevant context found. Please ensure documents are indexed." and answer != "Search failed. Please try again.":
                analytics.add_response(query, response_score, contexts)

        # Answer tab
        answer_tab_idx = 0
        with tabs[answer_tab_idx]:
            st.markdown("### Answer")
            st.markdown(answer)
            if thoughts:
                with st.expander("Reasoning & Insights"):
                    st.markdown(thoughts)

        # Response Scores tab
        if settings["enable_scoring"] and response_score:
            scores_tab_idx = 1
            with tabs[scores_tab_idx]:
                st.markdown("### Response Quality Scores")
                
                # Overall score with color coding
                overall_score = response_score.overall_score
                if overall_score >= 0.8:
                    score_color = "🟢"
                    score_text = "Excellent"
                elif overall_score >= 0.6:
                    score_color = "🟡"
                    score_text = "Good"
                elif overall_score >= 0.4:
                    score_color = "🟠"
                    score_text = "Fair"
                else:
                    score_color = "🔴"
                    score_text = "Poor"
                
                st.metric("Overall Quality", f"{overall_score:.2f}", f"{score_color} {score_text}")
                
                # Individual scores
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.metric("Relevance", f"{response_score.relevance_score:.2f}")
                with col2:
                    st.metric("Coherence", f"{response_score.coherence_score:.2f}")
                with col3:
                    st.metric("Completeness", f"{response_score.completeness_score:.2f}")
                with col4:
                    st.metric("Confidence", f"{response_score.confidence_score:.2f}")
                
                # Score explanation
                from utils.response_scorer import ResponseScorer
                scorer = ResponseScorer()
                explanation = scorer.get_score_explanation(response_score)
                with st.expander("Score Explanation"):
                    st.markdown(explanation)
                
                # Detailed metrics
                with st.expander("Detailed Metrics"):
                    st.json(response_score.detailed_metrics)

        # Retrieved Context tab
        context_tab_idx = 2 if settings["enable_scoring"] else 1
        with tabs[context_tab_idx]:
            st.markdown("### Retrieved Context")
            for i, ctx in enumerate(contexts):
                with st.container(border=True):
                    st.markdown(f"**Chunk {i+1} — Source:** {ctx.get('source','unknown')}")
                    st.markdown(f"**Relevance Score:** {ctx.get('score', 0):.3f}")
                    st.write(ctx["text"])

    # Ranked Responses functionality
    if rank_btn and query and settings["show_multiple_responses"]:
        with st.spinner(f"Generating {settings['num_responses']} ranked responses..."):
            try:
                contexts = vs.search(query, top_k=settings["top_k"])
                # Determine LLM backend
                backend_map = {
                    "Groq (Llama 3.3 70B)": "Llama 3.3 70B",
                    "Google (Gemini 2.5 Flash)": "Gemini 2.5 Flash"
                }
                backend = backend_map.get(settings["llm_backend"], "Llama 3.3 70B")
                if contexts:
                    ranked_responses = qa.generate_multiple_responses(
                        query,
                        contexts=contexts,
                        difficulty=settings["difficulty"],
                        backend=backend,
                        num_responses=settings["num_responses"]
                    )
                else:
                    ranked_responses = []
            except Exception as e:
                st.error(f"Error generating ranked responses: {str(e)}")
                ranked_responses = []
        
        # Find the ranked responses tab
        ranked_tab_idx = None
        for i, tab_name in enumerate(tab_names):
            if "Ranked Responses" in tab_name:
                ranked_tab_idx = i
                break
        
        if ranked_tab_idx is not None and ranked_responses:
            with tabs[ranked_tab_idx]:
                st.markdown("### Ranked Responses")
                for i, (response, score) in enumerate(ranked_responses):
                    with st.expander(f"Response {i+1} - Score: {score.overall_score:.2f}", expanded=(i==0)):
                        st.markdown(f"**Overall Quality:** {score.overall_score:.2f}")
                        col1, col2, col3, col4 = st.columns(4)
                        with col1:
                            st.metric("Relevance", f"{score.relevance_score:.2f}")
                        with col2:
                            st.metric("Coherence", f"{score.coherence_score:.2f}")
                        with col3:
                            st.metric("Completeness", f"{score.completeness_score:.2f}")
                        with col4:
                            st.metric("Confidence", f"{score.confidence_score:.2f}")
                        st.markdown("**Response:**")
                        st.markdown(response)

    if sum_btn:
        with st.spinner("Generating document summary..."):
            all_chunks = vs.get_all_documents()
            if not all_chunks:
                st.info("No documents indexed yet. Index some documents first.")
                summary = ""
            else:
                summary = qa.summarize_documents(all_chunks)
        
        # Find the summary tab
        summary_tab_idx = None
        for i, tab_name in enumerate(tab_names):
            if "Summary" in tab_name:
                summary_tab_idx = i
                break
        
        if summary_tab_idx is not None:
            with tabs[summary_tab_idx]:
                st.markdown("### Document Summary")
                st.markdown(summary)

    if graph_btn:
        with st.spinner("Building concept graph..."):
            chunks = vs.get_all_documents()
            fig = qa.build_concept_graph(chunks)
        
        # Find the knowledge graph tab
        graph_tab_idx = None
        for i, tab_name in enumerate(tab_names):
            if "Knowledge Graph" in tab_name:
                graph_tab_idx = i
                break
        
        if graph_tab_idx is not None:
            with tabs[graph_tab_idx]:
                st.markdown("### Knowledge Graph")
                if fig is not None:
                    st.pyplot(fig)
                else:
                    st.info("Not enough content to build a graph yet. Add documents first.")

    # Session memory for follow-up questions
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    
    if st.checkbox("Enable Session Memory"):
        st.markdown("### Chat History")
        for i, (q, a) in enumerate(st.session_state.chat_history[-5:]):  # Show last 5
            with st.expander(f"Q{i+1}: {q[:50]}..."):
                st.markdown(f"**Question:** {q}")
                st.markdown(f"**Answer:** {a}")
        
        if ask_btn and query and 'answer' in locals():
            st.session_state.chat_history.append((query, answer))
    
    # Analytics Dashboard tab
    if settings["enable_scoring"]:
        analytics_tab_idx = None
        for i, tab_name in enumerate(tab_names):
            if "Analytics Dashboard" in tab_name:
                analytics_tab_idx = i
                break
        
        if analytics_tab_idx is not None:
            with tabs[analytics_tab_idx]:
                analytics.render_analytics_dashboard()
                
                # Analytics controls
                col1, col2, col3 = st.columns(3)
                with col1:
                    if st.button("Export Session Data"):
                        session_data = analytics.export_session_data()
                        st.download_button(
                            label="Download Analytics Data",
                            data=str(session_data),
                            file_name=f"rag_analytics_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                            mime="application/json"
                        )
                with col2:
                    if st.button("Clear Session Data"):
                        analytics.clear_session_data()
                        st.success("Session data cleared!")
                        st.rerun()
                with col3:
                    st.info(f"Total Queries: {len(analytics.session_scores)}")


if __name__ == "__main__":
    main()