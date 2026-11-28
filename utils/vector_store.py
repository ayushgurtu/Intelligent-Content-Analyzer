from utils.response_scorer import Reranker
from utils.config import get_secret
import os
import pickle
from typing import List, Dict, Any, Optional
import numpy as np
from langchain_community.vectorstores import FAISS
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_core.documents import Document


class VectorStore:
    def __init__(self, index_dir: str = "faiss_index") -> None:
        self.index_dir = index_dir
        os.makedirs(self.index_dir, exist_ok=True)
        self.index_path = os.path.join(self.index_dir, "index.faiss")
        self.pkl_path = os.path.join(self.index_dir, "index.pkl")
        self.embed_model_name: Optional[str] = None
        self._vectorstore: Optional[FAISS] = None
        self._embeddings: Optional[GoogleGenerativeAIEmbeddings] = None
        self._metadata: List[Dict[str, str]] = []
        self._dim: Optional[int] = None
        self._load()

    def _get_embeddings(self):
        """Get or create Google Generative AI embeddings."""
        if self._embeddings is not None:
            return self._embeddings
        
        api_key = get_secret("GOOGLE_API_KEY")
        if not api_key:
            raise RuntimeError("GOOGLE_API_KEY not set for embeddings.")
        
        self._embeddings = GoogleGenerativeAIEmbeddings(
            model="models/gemini-embedding-001",
            google_api_key=api_key
        )
        return self._embeddings

    def configure(self, embed_model_name: Optional[str] = None) -> None:
        """Configure embedding model."""
        if embed_model_name and embed_model_name != self.embed_model_name:
            # If switching model, reset index because dimensions may differ
            self.reset()
            self.embed_model_name = embed_model_name
            self._embeddings = None  # reload lazily

    def _load(self) -> None:
        """Load existing FAISS index if available."""
        if os.path.exists(self.index_path) and os.path.exists(self.pkl_path):
            try:
                embeddings = self._get_embeddings()
                self._vectorstore = FAISS.load_local(
                    self.index_dir, 
                    embeddings=embeddings,
                    allow_dangerous_deserialization=True
                )
                # Load metadata
                with open(self.pkl_path, "rb") as f:
                    meta = pickle.load(f)
                self._metadata = meta.get("metadata", [])
                self._dim = meta.get("dim")
            except Exception as e:
                print(f"Error loading existing index: {e}")
                self._vectorstore = None
                self._metadata = []
                self._dim = None

    def _save_metadata(self, dim: int) -> None:
        """Save metadata to pickle file."""
        with open(self.pkl_path, "wb") as f:
            pickle.dump({
                "dim": dim, 
                "metadata": self._metadata
            }, f)
        self._dim = dim

    def reset(self) -> None:
        """Reset the vector store."""
        self._vectorstore = None
        self._metadata = []
        self._dim = None
        if os.path.exists(self.index_path):
            try:
                os.remove(self.index_path)
            except Exception:
                pass
        if os.path.exists(self.pkl_path):
            try:
                os.remove(self.pkl_path)
            except Exception:
                pass

    def add_documents(self, documents: List[Document]) -> int:
        """Add documents to the vector store."""
        if not documents:
            return 0
        
        embeddings = self._get_embeddings()
        
        if self._vectorstore is None:
            # Create new vectorstore
            self._vectorstore = FAISS.from_documents(documents, embedding = embeddings)
            self._metadata = []
        else:
            # Add to existing vectorstore
            self._vectorstore.add_documents(documents)
        
        # Update metadata
        for doc in documents:
            self._metadata.append({
                "text": doc.page_content,
                "source": doc.metadata.get("source", "unknown"),
                "chunk_id": doc.metadata.get("chunk_id", 0)
            })
        
        # Save the index
        self._vectorstore.save_local(self.index_dir)
        self._save_metadata(len(documents[0].page_content) if documents else 0)
        
        return len(documents)

    def search(self, query: str, top_k: int = 5, rerank: bool = True) -> List[Dict[str, Any]]:
        """Search for similar documents, with optional reranking."""
        if self._vectorstore is None:
            return []
        try:
            docs = self._vectorstore.similarity_search_with_score(query, k=top_k)
            results = []
            for doc, score in docs:
                results.append({
                    "text": doc.page_content,
                    "source": doc.metadata.get("source", "unknown"),
                    "score": float(score)
                })
            if rerank and results:
                reranker = Reranker()
                results = reranker.rerank(query, results, top_k=top_k)
            return results
        except Exception as e:
            print(f"Search error: {e}")
            return []

    def get_all_documents(self) -> List[Dict[str, str]]:
        """Get all stored documents."""
        return list(self._metadata)

    def get_vectorstore(self) -> Optional[FAISS]:
        """Get the underlying FAISS vectorstore."""
        return self._vectorstore

    def similarity_search_with_relevance_scores(self, query: str, k: int = 5, score_threshold: float = 0.0) -> List[Document]:
        """Search with relevance score filtering."""
        if self._vectorstore is None:
            return []
        
        try:
            docs_with_scores = self._vectorstore.similarity_search_with_score(query, k=k)
            filtered_docs = []
            for doc, score in docs_with_scores:
                if score >= score_threshold:
                    filtered_docs.append(doc)
            return filtered_docs
        except Exception as e:
            print(f"Search error: {e}")
            return []