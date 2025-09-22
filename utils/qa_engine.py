import os
from typing import List, Dict, Tuple, Optional
from langchain_groq import ChatGroq
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_core.documents import Document
from langchain.chains import RetrievalQA
from langchain.chains.summarize import load_summarize_chain
from langchain.text_splitter import RecursiveCharacterTextSplitter
import matplotlib.pyplot as plt
import networkx as nx
import re
import itertools
from .response_scorer import ResponseScorer, ResponseScore
import streamlit as st

def _use_groq() -> bool:
    return bool(st.secrets["GROQ_API_KEY"] or os.environ.get("GROQ_API_KEY"))


def _use_google() -> bool:
    return bool(st.secrets["GOOGLE_API_KEY"] or os.environ.get("GOOGLE_API_KEY"))


class QASystem:
    def __init__(self) -> None:
        self._groq_llm = None
        self._google_llm = None
        self._local_model = None
        self._response_scorer = ResponseScorer()
    
    def _get_secret(key: str) -> str:
        """Get secret from st.secrets or environment variables."""
        if key in st.secrets:
            return st.secrets[key]
        return os.environ.get(key)

    def _get_llm(self, backend: str = "Llama 3.3 70B"):
        """Get LLM based on backend preference."""
        if backend == "Llama 3.3 70B" and _use_groq():
            if self._groq_llm is None:
                self._groq_llm = ChatGroq(
                    model="llama-3.3-70b-versatile",
                    temperature=0,
                    groq_api_key=self._get_secret("GROQ_API_KEY")
                )
            return self._groq_llm
        if backend == "Gemini 2.5 Flash" and _use_google():
            if self._google_llm is None:
                self._google_llm = ChatGoogleGenerativeAI(
                    model="gemini-2.5-flash",
                    temperature=0,
                    google_api_key=self._get_secret("GOOGLE_API_KEY")
                )
            return self._google_llm

    def _format_context(self, contexts: List[Dict[str, str]], limit_chars: int = 3000) -> str:
        """Format context for the prompt."""
        joined = []
        total = 0
        for i, ctx in enumerate(contexts):
            txt = ctx["text"].strip()
            if not txt:
                continue
            part = f"[Chunk {i+1} | Source: {ctx.get('source','unknown')}]\n{txt}\n"
            if total + len(part) > limit_chars:
                break
            joined.append(part)
            total += len(part)
        return "\n---\n".join(joined)

    def _difficulty_prefix(self, difficulty: str) -> str:
        """Get difficulty-specific instruction prefix."""
        if difficulty.lower().startswith("beginner"):
            return "Explain simply with examples and analogies. Use everyday language."
        if difficulty.lower().startswith("intermediate"):
            return "Explain with moderate detail and key definitions. Include some technical terms."
        return "Provide a concise expert-level explanation with precise terminology."

    def _create_qa_prompt(self, difficulty: str) -> ChatPromptTemplate:
        """Create a QA prompt template."""
        system_message = f"""You are a helpful educational tutor. {self._difficulty_prefix(difficulty)}

Use only the provided context to answer the question. If the context doesn't contain enough information, say so clearly.

Structure your response with:
- A clear, direct answer
- Key points as bullet points
- Important definitions
- Examples when helpful
- Reasoning for "why" and "how" questions

Context:
{{context}}

Question: {{question}}

Answer:"""

        return ChatPromptTemplate.from_messages([
            ("system", system_message),
            ("human", "{question}")
        ])

    def answer_question(
        self, 
        question: str, 
        contexts: List[Dict[str, str]], 
        difficulty: str = "Beginner", 
        backend: str = "Llama 3.3 70B"
    ) -> Tuple[str, Optional[str], Optional[ResponseScore]]:
        """Answer a question using RAG with scoring."""
        if not contexts:
            return "No relevant context found. Please ensure documents are indexed.", None, None

        context_text = self._format_context(contexts)
        llm = self._get_llm(backend)
        
        if llm is None:
            return "No LLM available. Please set API keys or install transformers.", None, None

        try:
            if hasattr(llm, 'invoke'):  # LangChain LLM
                prompt = self._create_qa_prompt(difficulty)
                chain = prompt | llm | StrOutputParser()
                
                response = chain.invoke({
                    "context": context_text,
                    "question": question
                })
                
                thoughts = f"Retrieved {len(contexts)} chunks from sources: {', '.join(set(c.get('source', '?') for c in contexts[:5]))}"
                
                # Score the response
                response_score = self._response_scorer.score_response(question, response, contexts)
                
                return response, thoughts, response_score
            else:  # Local transformers model
                prompt = f"""Context: {context_text}
                
Question: {question}
Answer:"""
                result = llm(prompt, max_new_tokens=512)
                response = result[0]["generated_text"]
                
                # Score the response
                response_score = self._response_scorer.score_response(question, response, contexts)
                
                return response, None, response_score
                
        except Exception as e:
            return f"Error generating answer: {str(e)}", None, None

    def summarize_documents(self, documents: List[Dict[str, str]]) -> str:
        """Summarize a collection of documents."""
        if not documents:
            return "No documents available to summarize."

        # Convert to LangChain documents
        docs = [Document(page_content=doc["text"], metadata={"source": doc.get("source", "unknown")}) 
                for doc in documents[:50]]  # Limit to first 50 for performance
        
        llm = self._get_llm("Llama 3.3 70B" if _use_groq() else "Gemini 2.5 Flash" if _use_google() else "local")
        
        if llm is None or not hasattr(llm, 'invoke'):
            return "No LLM available for summarization."

        try:
            # Use LangChain's summarization chain
            chain = load_summarize_chain(llm, chain_type="map_reduce")
            summary = chain.invoke(docs)
            return summary["output_text"]
        except Exception as e:
            return f"Error generating summary: {str(e)}"

    def build_concept_graph(self, documents: List[Dict[str, str]]) -> Optional[plt.Figure]:
        """Build a simple concept graph from documents."""
        try:
            import matplotlib.pyplot as plt
            import networkx as nx
        except ImportError:
            return None

        if not documents:
            return None

        # Extract text content
        text = "\n".join([doc["text"] for doc in documents[:50]])
        
        # Simple concept extraction: capitalized terms
        concepts = re.findall(r'\b([A-Z][a-zA-Z]+(?:\s+[A-Z][a-zA-Z]+){0,2})\b', text)
        concepts = [c for c in concepts if len(c) >= 4 and c not in ['The', 'This', 'That', 'These', 'Those']]
        
        if len(concepts) < 4:
            return None

        # Build co-occurrence graph
        sentences = re.split(r'(?<=[.!?])\s+', text)
        window = 3
        G = nx.Graph()
        
        for i in range(len(sentences)):
            window_text = " " + " ".join(sentences[i:i+window])
            present = {c for c in concepts if c in window_text}
            
            for a, b in itertools.combinations(sorted(present), 2):
                if G.has_edge(a, b):
                    G[a][b]['weight'] += 1
                else:
                    G.add_edge(a, b, weight=1)

        # Draw the graph
        plt.figure(figsize=(12, 8))
        pos = nx.spring_layout(G, seed=42, k=1, iterations=50)
        
        # Draw nodes
        nx.draw_networkx_nodes(G, pos, node_color='lightblue', 
                              node_size=600, alpha=0.9)
        
        # Draw edges with thickness based on weight
        edges = G.edges()
        weights = [G[u][v]['weight'] for u, v in edges]
        nx.draw_networkx_edges(G, pos, width=weights, alpha=0.6, edge_color='gray')
        
        # Draw labels
        nx.draw_networkx_labels(G, pos, font_size=8, font_weight='bold')
        
        plt.title("Concept Graph", fontsize=16, fontweight='bold')
        plt.axis('off')
        plt.tight_layout()
        
        return plt.gcf()

    def create_retrieval_qa_chain(self, vectorstore, llm_backend: str = "Llama 3.3 70B"):
        """Create a LangChain RetrievalQA chain."""
        llm = self._get_llm(llm_backend)
        if llm is None:
            return None
        
        return RetrievalQA.from_chain_type(
            llm=llm,
            chain_type="stuff",
            retriever=vectorstore.as_retriever(search_kwargs={"k": 5}),
            return_source_documents=True
        )
    
    def generate_multiple_responses(
        self, 
        question: str, 
        contexts: List[Dict[str, str]], 
        difficulty: str = "Beginner", 
        backend: str = "Llama 3.3 70B",
        num_responses: int = 3
    ) -> List[Tuple[str, ResponseScore]]:
        """Generate multiple responses and rank them by quality."""
        if not contexts:
            return []
        
        responses = []
        
        # Generate responses with different temperature settings for variety
        llm = self._get_llm(backend)
        if llm is None:
            return []
        
        try:
            for i in range(num_responses):
                # Vary temperature slightly for different response styles
                if hasattr(llm, 'temperature'):
                    original_temp = getattr(llm, 'temperature', 0)
                    llm.temperature = 0.1 + (i * 0.1)  # 0.1, 0.2, 0.3
                
                prompt = self._create_qa_prompt(difficulty)
                chain = prompt | llm | StrOutputParser()
                
                response = chain.invoke({
                    "context": self._format_context(contexts),
                    "question": question
                })
                
                # Score the response
                response_score = self._response_scorer.score_response(question, response, contexts)
                responses.append((response, response_score))
                
                # Reset temperature
                if hasattr(llm, 'temperature'):
                    llm.temperature = original_temp
                    
        except Exception as e:
            print(f"Error generating multiple responses: {e}")
            return []
        
        # Rank responses by overall score
        return self._response_scorer.rank_responses(question, [(resp, contexts) for resp, _ in responses])