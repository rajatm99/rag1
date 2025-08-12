"""
Retrieval and RAG pipeline module.

This module handles vector search, context retrieval, and answer generation
using Gemini LLM for the RAG pipeline.
"""

from typing import List, Dict, Any, Optional
import google.generativeai as genai
import chromadb
from chromadb.config import Settings

from config import (
    GEMINI_API_KEY,
    GEMINI_MODEL_NAME,
    GEMINI_EMBEDDING_MODEL,
    CHROMA_PERSIST_DIRECTORY,
    COLLECTION_NAME,
    TOP_K_RETRIEVAL,
    RAG_PROMPT_TEMPLATE,
)


class RetrievalSystem:
    """Handles vector search and RAG pipeline for question answering."""
    
    def __init__(self):
        """Initialize the retrieval system with Gemini API and ChromaDB."""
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
        
        # Get or create the collection
        try:
            self.collection = self.chroma_client.get_collection(name=COLLECTION_NAME)
        except (ValueError, Exception):
            # Collection doesn't exist, create it (will be empty until documents are uploaded)
            self.collection = self.chroma_client.create_collection(
                name=COLLECTION_NAME,
                metadata={"hnsw:space": "cosine"}
            )
        
        # Initialize Gemini model
        self.model = genai.GenerativeModel(GEMINI_MODEL_NAME)
    
    def generate_query_embedding(self, query: str) -> List[float]:
        """
        Generate embedding for the user query.
        
        Args:
            query: User's question/query
            
        Returns:
            Query embedding vector
        """
        try:
            result = genai.embed_content(
                model=GEMINI_EMBEDDING_MODEL,
                content=query,
                task_type="retrieval_query"
            )
            return result['embedding']
        except Exception as e:
            raise Exception(f"Error generating query embedding: {str(e)}")
    
    def search_similar_chunks(
        self, 
        query_embedding: List[float], 
        top_k: Optional[int] = None
    ) -> Dict[str, Any]:
        """
        Search for similar chunks in ChromaDB using vector similarity.
        
        Args:
            query_embedding: Query embedding vector
            top_k: Number of top results to retrieve (defaults to TOP_K_RETRIEVAL)
            
        Returns:
            Dictionary containing retrieved chunks and metadata
        """
        try:
            k = top_k or TOP_K_RETRIEVAL
            
            results = self.collection.query(
                query_embeddings=[query_embedding],
                n_results=k,
                include=['documents', 'metadatas', 'distances']
            )
            
            return {
                "documents": results['documents'][0] if results['documents'] else [],
                "metadatas": results['metadatas'][0] if results['metadatas'] else [],
                "distances": results['distances'][0] if results['distances'] else [],
                "count": len(results['documents'][0]) if results['documents'] else 0
            }
        except Exception as e:
            raise Exception(f"Error searching similar chunks: {str(e)}")
    
    def format_context(self, retrieved_chunks: Dict[str, Any]) -> str:
        """
        Format retrieved chunks into context for the LLM.
        
        Args:
            retrieved_chunks: Dictionary containing retrieved documents and metadata
            
        Returns:
            Formatted context string
        """
        context_parts = []
        
        for i, (doc, metadata) in enumerate(zip(
            retrieved_chunks['documents'], 
            retrieved_chunks['metadatas']
        )):
            source_info = f"Source: {metadata.get('filename', 'Unknown')}"
            if 'page' in metadata:
                source_info += f", Page: {metadata['page']}"
            
            context_part = f"[Context {i+1}]\n{source_info}\n{doc}\n"
            context_parts.append(context_part)
        
        return "\n".join(context_parts)
    
    def generate_answer(self, query: str, context: str) -> str:
        """
        Generate answer using Gemini LLM with query and context.
        
        Args:
            query: User's question
            context: Retrieved context from vector search
            
        Returns:
            Generated answer
        """
        try:
            prompt = RAG_PROMPT_TEMPLATE.format(
                context=context,
                question=query
            )
            
            response = self.model.generate_content(prompt)
            return response.text
        except Exception as e:
            raise Exception(f"Error generating answer: {str(e)}")
    
    def format_sources(self, retrieved_chunks: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        Format source information for the response.
        
        Args:
            retrieved_chunks: Dictionary containing retrieved documents and metadata
            
        Returns:
            List of source dictionaries
        """
        sources = []
        
        for i, (doc, metadata, distance) in enumerate(zip(
            retrieved_chunks['documents'],
            retrieved_chunks['metadatas'],
            retrieved_chunks['distances']
        )):
            source = {
                "chunk_id": metadata.get('chunk_id', f'chunk_{i}'),
                "text": doc[:200] + "..." if len(doc) > 200 else doc,  # Truncate for readability
                "filename": metadata.get('filename', 'Unknown'),
                "similarity_score": round(1 - distance, 4),  # Convert distance to similarity
            }
            
            # Add page number if available
            if 'page' in metadata:
                source['page'] = metadata['page']
            
            # Add chunk index if available
            if 'chunk_index' in metadata:
                source['chunk_index'] = metadata['chunk_index']
            
            sources.append(source)
        
        return sources
    
    def query(self, user_query: str, top_k: Optional[int] = None) -> Dict[str, Any]:
        """
        Complete RAG pipeline: retrieve relevant chunks and generate answer.
        
        Args:
            user_query: User's question
            top_k: Number of top chunks to retrieve (optional)
            
        Returns:
            Dictionary containing answer and sources
        """
        try:
            # Step 1: Generate query embedding
            query_embedding = self.generate_query_embedding(user_query)
            
            # Step 2: Search for similar chunks
            retrieved_chunks = self.search_similar_chunks(query_embedding, top_k)
            
            if retrieved_chunks['count'] == 0:
                return {
                    "answer": "I couldn't find any relevant information in the knowledge base to answer your question.",
                    "sources": [],
                    "status": "no_results"
                }
            
            # Step 3: Format context
            context = self.format_context(retrieved_chunks)
            
            # Step 4: Generate answer
            answer = self.generate_answer(user_query, context)
            
            # Step 5: Format sources
            sources = self.format_sources(retrieved_chunks)
            
            return {
                "answer": answer,
                "sources": sources,
                "status": "success",
                "retrieved_chunks": retrieved_chunks['count']
            }
            
        except Exception as e:
            return {
                "answer": f"An error occurred while processing your query: {str(e)}",
                "sources": [],
                "status": "error"
            }
    
    def get_collection_info(self) -> Dict[str, Any]:
        """
        Get information about the ChromaDB collection.
        
        Returns:
            Dictionary with collection information
        """
        try:
            count = self.collection.count()
            return {
                "collection_name": COLLECTION_NAME,
                "total_chunks": count,
                "status": "available" if count > 0 else "empty"
            }
        except Exception as e:
            return {
                "error": str(e),
                "status": "error"
            }


# Global instance for use in FastAPI endpoints (lazy initialization)
retrieval_system = None

def get_retrieval_system():
    """Get or create the global retrieval system instance."""
    global retrieval_system
    if retrieval_system is None:
        retrieval_system = RetrievalSystem()
    return retrieval_system