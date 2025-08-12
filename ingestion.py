"""
Document ingestion module for the RAG pipeline.

This module handles PDF parsing, text chunking (character-based and semantic),
embedding generation, and storage in ChromaDB.
"""

import os
import uuid
from typing import List, Dict, Any, Optional
from pathlib import Path

import google.generativeai as genai
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
import chromadb
from chromadb.config import Settings

from config import (
    GEMINI_API_KEY,
    GEMINI_EMBEDDING_MODEL,
    CHUNKING_METHOD,
    CHARACTER_CHUNK_SIZE,
    CHARACTER_CHUNK_OVERLAP,
    CHROMA_PERSIST_DIRECTORY,
    COLLECTION_NAME,
)


class DocumentIngestion:
    """Handles document ingestion, chunking, and storage in ChromaDB."""
    
    def __init__(self):
        """Initialize the ingestion system with Gemini API and ChromaDB."""
        # Configure Gemini API
        genai.configure(api_key=GEMINI_API_KEY)
        
        # Initialize ChromaDB client with persistence
        self.chroma_client = chromadb.PersistentClient(
            path=CHROMA_PERSIST_DIRECTORY,
            settings=Settings(
                anonymized_telemetry=False,
                allow_reset=True
            )
        )
        
        # Get or create collection
        try:
            self.collection = self.chroma_client.get_collection(name=COLLECTION_NAME)
        except (ValueError, Exception):
            # Collection doesn't exist, create it
            self.collection = self.chroma_client.create_collection(
                name=COLLECTION_NAME,
                metadata={"hnsw:space": "cosine"}
            )
    
    def extract_text_from_pdf(self, file_path: str) -> List[Document]:
        """
        Extract text from PDF using LangChain's PyPDFLoader.
        
        Args:
            file_path: Path to the PDF file
            
        Returns:
            List of Document objects with page content and metadata
        """
        try:
            loader = PyPDFLoader(file_path)
            documents = loader.load()
            
            # Add file name to metadata
            filename = Path(file_path).name
            for doc in documents:
                doc.metadata.update({
                    "filename": filename,
                    "file_path": file_path,
                    "source": filename
                })
            
            return documents
        except Exception as e:
            raise Exception(f"Error extracting text from PDF: {str(e)}")
    
    def chunk_documents_character(self, documents: List[Document]) -> List[Document]:
        """
        Split documents using character-based chunking.
        
        Args:
            documents: List of Document objects
            
        Returns:
            List of chunked Document objects
        """
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHARACTER_CHUNK_SIZE,
            chunk_overlap=CHARACTER_CHUNK_OVERLAP,
            length_function=len,
            separators=["\n\n", "\n", " ", ""]
        )
        
        chunked_docs = text_splitter.split_documents(documents)
        
        # Add chunk metadata
        for i, chunk in enumerate(chunked_docs):
            chunk.metadata.update({
                "chunk_id": str(uuid.uuid4()),
                "chunk_index": i,
                "chunking_method": "character"
            })
        
        return chunked_docs
    
    def chunk_documents_semantic(self, documents: List[Document]) -> List[Document]:
        """
        Split documents using semantic chunking (placeholder for future implementation).
        
        Args:
            documents: List of Document objects
            
        Returns:
            List of semantically chunked Document objects
        """
        # For now, implement a simple semantic chunking using sentence boundaries
        # This is a basic implementation - can be enhanced with more sophisticated methods
        chunks = []
        
        for doc in documents:
            text = doc.page_content
            # Simple sentence-based splitting
            sentences = text.split('. ')
            
            current_chunk = ""
            chunk_index = 0
            
            for sentence in sentences:
                if len(current_chunk + sentence) < CHARACTER_CHUNK_SIZE:
                    current_chunk += sentence + ". "
                else:
                    if current_chunk:
                        chunk_doc = Document(
                            page_content=current_chunk.strip(),
                            metadata={
                                **doc.metadata,
                                "chunk_id": str(uuid.uuid4()),
                                "chunk_index": chunk_index,
                                "chunking_method": "semantic"
                            }
                        )
                        chunks.append(chunk_doc)
                        chunk_index += 1
                    current_chunk = sentence + ". "
            
            # Add the last chunk
            if current_chunk:
                chunk_doc = Document(
                    page_content=current_chunk.strip(),
                    metadata={
                        **doc.metadata,
                        "chunk_id": str(uuid.uuid4()),
                        "chunk_index": chunk_index,
                        "chunking_method": "semantic"
                    }
                )
                chunks.append(chunk_doc)
        
        return chunks
    
    def chunk_documents(self, documents: List[Document]) -> List[Document]:
        """
        Chunk documents based on the configured chunking method.
        
        Args:
            documents: List of Document objects
            
        Returns:
            List of chunked Document objects
        """
        if CHUNKING_METHOD == "character":
            return self.chunk_documents_character(documents)
        elif CHUNKING_METHOD == "semantic":
            return self.chunk_documents_semantic(documents)
        else:
            raise ValueError(f"Unsupported chunking method: {CHUNKING_METHOD}")
    
    def generate_embeddings(self, texts: List[str]) -> List[List[float]]:
        """
        Generate embeddings for text chunks using Gemini embeddings API.
        
        Args:
            texts: List of text chunks
            
        Returns:
            List of embedding vectors
        """
        try:
            embeddings = []
            
            for text in texts:
                result = genai.embed_content(
                    model=GEMINI_EMBEDDING_MODEL,
                    content=text,
                    task_type="retrieval_document"
                )
                embeddings.append(result['embedding'])
            
            return embeddings
        except Exception as e:
            raise Exception(f"Error generating embeddings: {str(e)}")
    
    def store_in_chromadb(self, chunks: List[Document], embeddings: List[List[float]]) -> int:
        """
        Store document chunks and embeddings in ChromaDB.
        
        Args:
            chunks: List of document chunks
            embeddings: List of embedding vectors
            
        Returns:
            Number of chunks stored
        """
        try:
            documents = [chunk.page_content for chunk in chunks]
            metadatas = [chunk.metadata for chunk in chunks]
            ids = [chunk.metadata["chunk_id"] for chunk in chunks]
            
            self.collection.add(
                documents=documents,
                embeddings=embeddings,
                metadatas=metadatas,
                ids=ids
            )
            
            return len(chunks)
        except Exception as e:
            raise Exception(f"Error storing in ChromaDB: {str(e)}")
    
    def process_pdf(self, file_path: str) -> Dict[str, Any]:
        """
        Complete pipeline to process a PDF file: extract, chunk, embed, and store.
        
        Args:
            file_path: Path to the PDF file
            
        Returns:
            Dictionary with processing results including chunk count
        """
        try:
            # Step 1: Extract text from PDF
            documents = self.extract_text_from_pdf(file_path)
            
            # Step 2: Chunk documents
            chunks = self.chunk_documents(documents)
            
            # Step 3: Generate embeddings
            texts = [chunk.page_content for chunk in chunks]
            embeddings = self.generate_embeddings(texts)
            
            # Step 4: Store in ChromaDB
            stored_count = self.store_in_chromadb(chunks, embeddings)
            
            return {
                "status": "success",
                "chunks": stored_count,
                "chunking_method": CHUNKING_METHOD,
                "filename": Path(file_path).name
            }
            
        except Exception as e:
            return {
                "status": "error",
                "error": str(e),
                "chunks": 0
            }
    
    def get_collection_stats(self) -> Dict[str, Any]:
        """
        Get statistics about the ChromaDB collection.
        
        Returns:
            Dictionary with collection statistics
        """
        try:
            count = self.collection.count()
            return {
                "total_chunks": count,
                "collection_name": COLLECTION_NAME
            }
        except Exception as e:
            return {
                "error": str(e),
                "total_chunks": 0
            }


# Global instance for use in FastAPI endpoints (lazy initialization)
document_ingestion = None

def get_document_ingestion():
    """Get or create the global document ingestion instance."""
    global document_ingestion
    if document_ingestion is None:
        document_ingestion = DocumentIngestion()
    return document_ingestion