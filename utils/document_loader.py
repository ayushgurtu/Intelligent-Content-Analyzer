import io
import os
from typing import List, Dict, Any
from langchain_community.document_loaders import (
    PyPDFLoader, 
    UnstructuredWordDocumentLoader,
    UnstructuredPowerPointLoader,
    TextLoader,
    UnstructuredHTMLLoader,
    CSVLoader,
    UnstructuredImageLoader,
)
from langchain_core.documents import Document

# Common image extensions
IMAGE_EXTENSIONS = {
    ".png",
    ".jpg",
    ".jpeg",
    ".bmp",
    ".tif",
    ".tiff",
    ".webp",
    ".gif",
    ".heic",
    ".heif",
}


def load_documents_from_files(files: List[Any]) -> List[Document]:
    """
    Load documents using LangChain loaders for multiple file formats.
    Returns a list of LangChain Document objects.
    """
    documents = []
    
    for file in files:
        name = getattr(file, "name", "uploaded")
        suffix = os.path.splitext(name)[1].lower()
        
        # Save uploaded file temporarily for LangChain loaders
        temp_path = f"temp_{name}"
        with open(temp_path, "wb") as f:
            f.write(file.read())
        
        try:
            if suffix == ".pdf":
                loader = PyPDFLoader(temp_path)
                docs = loader.load()
            elif suffix == ".docx":
                loader = UnstructuredWordDocumentLoader(temp_path)
                docs = loader.load()
            elif suffix == ".pptx":
                loader = UnstructuredPowerPointLoader(temp_path)
                docs = loader.load()
            elif suffix in [".txt"]:
                loader = TextLoader(temp_path, encoding="utf-8")
                docs = loader.load()
            elif suffix in [".html", ".htm"]:
                loader = UnstructuredHTMLLoader(temp_path)
                docs = loader.load()
            elif suffix == ".csv":
                loader = CSVLoader(temp_path)
                docs = loader.load()
            elif suffix in IMAGE_EXTENSIONS:
                loader = UnstructuredImageLoader(temp_path)
                docs = loader.load()
            else:
                print(f"Skipping unsupported file type: {name}")
                continue
                
            # Add source metadata to each document
            for doc in docs:
                doc.metadata["source"] = name
                doc.metadata["file_type"] = suffix
                
            documents.extend(docs)
            
        except Exception as e:
            print(f"Error loading {name}: {e}")
            continue
        finally:
            # Clean up temporary file
            if os.path.exists(temp_path):
                os.remove(temp_path)
    
    return documents


def load_documents_from_directory(directory_path: str) -> List[Document]:
    """
    Load all supported documents from a directory.
    """
    documents = []
    supported_extensions = [".pdf", ".docx", ".pptx", ".txt", ".html", ".htm", ".csv"] + list(IMAGE_EXTENSIONS)
    
    for filename in os.listdir(directory_path):
        if any(filename.lower().endswith(ext) for ext in supported_extensions):
            file_path = os.path.join(directory_path, filename)
            try:
                suffix = os.path.splitext(filename)[1].lower()
                
                if suffix == ".pdf":
                    loader = PyPDFLoader(file_path)
                elif suffix == ".docx":
                    loader = UnstructuredWordDocumentLoader(file_path)
                elif suffix == ".pptx":
                    loader = UnstructuredPowerPointLoader(file_path)
                elif suffix in [".txt"]:
                    loader = TextLoader(file_path, encoding="utf-8")
                elif suffix in [".html", ".htm"]:
                    loader = UnstructuredHTMLLoader(file_path)
                elif suffix == ".csv":
                    loader = CSVLoader(file_path)
                elif suffix in IMAGE_EXTENSIONS:
                    loader = UnstructuredImageLoader(file_path)
                else:
                    continue
                
                docs = loader.load()
                for doc in docs:
                    doc.metadata["source"] = filename
                    doc.metadata["file_type"] = suffix
                    
                documents.extend(docs)
                
            except Exception as e:
                print(f"Error loading {filename}: {e}")
                continue
    
    return documents