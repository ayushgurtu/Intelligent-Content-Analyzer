import re
from typing import List, Dict
from langchain.text_splitter import (
    RecursiveCharacterTextSplitter,
    TokenTextSplitter,
    SpacyTextSplitter
)
from langchain_core.documents import Document
from typing import List, Dict, Any


def clean_text(text: str) -> str:
    """Clean and normalize text content."""
    # Remove extra whitespace and normalize line breaks
    text = re.sub(r'\r\n|\r', '\n', text)
    text = re.sub(r'[ \t]+', ' ', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    
    # Remove special characters but preserve structure
    text = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f]', ' ', text)
    text = text.replace('\u00a0', ' ')  # Non-breaking space
    
    return text.strip()


def preprocess_documents(documents: List[Document]) -> List[Document]:
    """Clean and preprocess documents."""
    cleaned_docs = []
    
    for doc in documents:
        if doc.page_content:
            cleaned_text = clean_text(doc.page_content)
            if cleaned_text:
                # Create new document with cleaned content
                cleaned_doc = Document(
                    page_content=cleaned_text,
                    metadata=doc.metadata.copy()
                )
                cleaned_docs.append(cleaned_doc)
    
    return cleaned_docs


def chunk_documents(
    documents: List[Document], 
    chunk_size: int = 1000, 
    chunk_overlap: int = 200,
    splitter_type: str = "recursive"
) -> List[Document]:
    """
    Split documents into chunks using LangChain text splitters.
    
    Args:
        documents: List of LangChain Document objects
        chunk_size: Maximum size of each chunk
        chunk_overlap: Overlap between chunks
        splitter_type: Type of splitter to use ("recursive", "token", "spacy")
    """
    if splitter_type == "recursive":
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", " ", ""]
        )
    elif splitter_type == "token":
        text_splitter = TokenTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap
        )
    elif splitter_type == "spacy":
        try:
            text_splitter = SpacyTextSplitter(
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap
            )
        except ImportError:
            print("spaCy not available, falling back to recursive splitter")
            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                length_function=len,
                separators=["\n\n", "\n", " ", ""]
            )
    else:
        raise ValueError(f"Unknown splitter type: {splitter_type}")
    
    # Split documents
    chunks = text_splitter.split_documents(documents)
    
    # Add chunk metadata
    for i, chunk in enumerate(chunks):
        chunk.metadata["chunk_id"] = i
        chunk.metadata["chunk_size"] = len(chunk.page_content)
    
    return chunks


def create_metadata_summary(documents: List[Document]) -> Dict[str, Any]:
    """Create a summary of document metadata."""
    sources = set()
    file_types = {}
    total_chunks = len(documents)
    total_chars = sum(len(doc.page_content) for doc in documents)
    
    for doc in documents:
        source = doc.metadata.get("source", "unknown")
        file_type = doc.metadata.get("file_type", "unknown")
        sources.add(source)
        file_types[file_type] = file_types.get(file_type, 0) + 1
    
    return {
        "total_documents": len(sources),
        "total_chunks": total_chunks,
        "total_characters": total_chars,
        "sources": list(sources),
        "file_types": file_types,
        "average_chunk_size": total_chars // total_chunks if total_chunks > 0 else 0
    }