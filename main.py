"""
FastAPI application for RAG pipeline.

This module provides REST API endpoints for document upload and question answering
using the RAG pipeline with ChromaDB and Gemini models.
"""

import os
import shutil
from pathlib import Path
from typing import Dict, Any, Optional

from fastapi import FastAPI, File, UploadFile, HTTPException, status
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
import uvicorn

from config import UPLOAD_DIRECTORY, ALLOWED_FILE_EXTENSIONS, MAX_FILE_SIZE_MB
from ingestion import get_document_ingestion
from retrieval import get_retrieval_system

# FastAPI app initialization
app = FastAPI(
    title="RAG Pipeline API",
    description="A simple RAG pipeline using LangChain, Gemini models, and ChromaDB",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# Pydantic models for request/response
class QueryRequest(BaseModel):
    """Request model for the /generate endpoint."""
    query: str = Field(..., description="The question to ask the knowledge base", min_length=1)

class QueryResponse(BaseModel):
    """Response model for the /generate endpoint."""
    answer: str = Field(..., description="Generated answer")
    sources: list = Field(..., description="Source chunks used for answer generation")

class UploadResponse(BaseModel):
    """Response model for the /upload endpoint."""
    status: str = Field(..., description="Status of the upload operation")
    chunks: int = Field(..., description="Number of chunks created")

class HealthResponse(BaseModel):
    """Response model for the /health endpoint."""
    status: str = Field(..., description="Health status")
    collection_info: dict = Field(..., description="Information about the knowledge base")


@app.get("/", response_model=Dict[str, str])
async def root() -> Dict[str, str]:
    """Root endpoint with basic API information."""
    return {
        "message": "RAG Pipeline API",
        "docs": "/docs",
        "health": "/health",
        "upload": "/upload",
        "generate": "/generate"
    }


@app.get("/health", response_model=HealthResponse)
async def health_check() -> HealthResponse:
    """Health check endpoint with collection information."""
    try:
        retrieval_system = get_retrieval_system()
        collection_info = retrieval_system.get_collection_info()
        return HealthResponse(
            status="healthy",
            collection_info=collection_info
        )
    except Exception as e:
        return HealthResponse(
            status="unhealthy",
            collection_info={"error": str(e)}
        )


def validate_pdf_file(file: UploadFile) -> None:
    """
    Validate uploaded file is a PDF and meets requirements.
    
    Args:
        file: Uploaded file object
        
    Raises:
        HTTPException: If file validation fails
    """
    # Check file extension
    file_extension = Path(file.filename).suffix.lower()
    if file_extension not in ALLOWED_FILE_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Only PDF files are allowed. Received: {file_extension}"
        )
    
    # Check content type
    if file.content_type != "application/pdf":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid content type. Expected 'application/pdf', got '{file.content_type}'"
        )
    
    # Check file size if specified
    if hasattr(file, 'size') and file.size:
        max_size_bytes = MAX_FILE_SIZE_MB * 1024 * 1024
        if file.size > max_size_bytes:
            raise HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail=f"File size ({file.size} bytes) exceeds maximum allowed size ({max_size_bytes} bytes)"
            )


async def save_uploaded_file(file: UploadFile) -> str:
    """
    Save uploaded file to local storage.
    
    Args:
        file: Uploaded file object
        
    Returns:
        Path to saved file
        
    Raises:
        HTTPException: If file saving fails
    """
    try:
        # Create unique filename to avoid conflicts
        file_path = os.path.join(UPLOAD_DIRECTORY, file.filename)
        
        # If file exists, add a number suffix
        counter = 1
        original_path = file_path
        while os.path.exists(file_path):
            name, ext = os.path.splitext(original_path)
            file_path = f"{name}_{counter}{ext}"
            counter += 1
        
        # Save file
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        
        return file_path
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to save file: {str(e)}"
        )


@app.post("/upload", response_model=UploadResponse)
async def upload_document(file: UploadFile = File(...)) -> UploadResponse:
    """
    Upload and process a PDF document.
    
    This endpoint accepts PDF files, extracts text, chunks the content,
    generates embeddings, and stores them in ChromaDB.
    
    Args:
        file: PDF file to upload
        
    Returns:
        UploadResponse with processing status and chunk count
        
    Raises:
        HTTPException: For various upload/processing errors
    """
    # Validate file
    validate_pdf_file(file)
    
    try:
        # Save file locally
        file_path = await save_uploaded_file(file)
        
        # Process the PDF through the ingestion pipeline
        document_ingestion = get_document_ingestion()
        result = document_ingestion.process_pdf(file_path)
        
        # Clean up uploaded file (optional - keep if you want to retain originals)
        # os.remove(file_path)
        
        if result["status"] == "success":
            return UploadResponse(
                status="success",
                chunks=result["chunks"]
            )
        else:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Processing failed: {result.get('error', 'Unknown error')}"
            )
    
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Upload processing failed: {str(e)}"
        )


@app.post("/generate", response_model=QueryResponse)
async def generate_answer(request: QueryRequest) -> QueryResponse:
    """
    Generate an answer to a query using the RAG pipeline.
    
    This endpoint retrieves relevant chunks from ChromaDB and uses
    Gemini LLM to generate contextual answers.
    
    Args:
        request: Query request containing the question
        
    Returns:
        QueryResponse with generated answer and sources
        
    Raises:
        HTTPException: For query processing errors
    """
    try:
        # Get retrieval system instance
        retrieval_system = get_retrieval_system()
        
        # Check if knowledge base has content
        collection_info = retrieval_system.get_collection_info()
        if collection_info.get("total_chunks", 0) == 0:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Knowledge base is empty. Please upload documents first."
            )
        
        # Process query through RAG pipeline
        result = retrieval_system.query(request.query)
        
        if result["status"] == "error":
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=result["answer"]
            )
        
        return QueryResponse(
            answer=result["answer"],
            sources=result["sources"]
        )
    
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Query processing failed: {str(e)}"
        )


@app.get("/collection/stats")
async def get_collection_stats() -> Dict[str, Any]:
    """Get statistics about the document collection."""
    try:
        document_ingestion = get_document_ingestion()
        retrieval_system = get_retrieval_system()
        
        ingestion_stats = document_ingestion.get_collection_stats()
        retrieval_stats = retrieval_system.get_collection_info()
        
        return {
            "ingestion": ingestion_stats,
            "retrieval": retrieval_stats
        }
    except Exception as e:
        return {"error": str(e)}


# Error handlers
@app.exception_handler(404)
async def not_found_handler(request, exc):
    """Handle 404 errors."""
    return JSONResponse(
        status_code=404,
        content={"detail": "Endpoint not found"}
    )


@app.exception_handler(500)
async def internal_error_handler(request, exc):
    """Handle 500 errors."""
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error"}
    )


if __name__ == "__main__":
    # Run the application
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )