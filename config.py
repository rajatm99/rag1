"""
Configuration settings for the RAG pipeline application.

This module contains all configurable parameters for the FastAPI RAG application
including chunking methods, embedding models, retrieval settings, and file paths.
"""

import os
from typing import Literal
from pathlib import Path

# Load environment variables from .env file
try:
    from dotenv import load_dotenv
    # Look for .env file in the current directory
    env_path = Path('.') / '.env'
    if env_path.exists():
        load_dotenv(env_path)
        print(f"Loaded environment variables from {env_path}")
    else:
        print("No .env file found, using system environment variables")
except ImportError:
    print("python-dotenv not installed, using system environment variables only")

# Gemini API Configuration
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
if not GEMINI_API_KEY:
    raise ValueError(
        "GEMINI_API_KEY environment variable is required. "
        "Please set it in your .env file or as an environment variable."
    )

# LLM Configuration
GEMINI_MODEL_NAME = "gemini-1.5-flash"
GEMINI_EMBEDDING_MODEL = "models/embedding-001"

# Chunking Configuration
CHUNKING_METHOD: Literal["character", "semantic"] = "semantic"

# Character-based chunking settings
CHARACTER_CHUNK_SIZE = 1000
CHARACTER_CHUNK_OVERLAP = 200

# Semantic chunking settings (for future implementation)
SEMANTIC_BREAKPOINT_THRESHOLD_TYPE = "percentile"
SEMANTIC_BREAKPOINT_THRESHOLD = 95

# ChromaDB Configuration
CHROMA_PERSIST_DIRECTORY = "./chroma_db"
COLLECTION_NAME = "knowledge_base"

# Retrieval Configuration
TOP_K_RETRIEVAL = 5

# File Upload Configuration
UPLOAD_DIRECTORY = "./uploads"
MAX_FILE_SIZE_MB = 100  # Optional limit, can be adjusted
ALLOWED_FILE_EXTENSIONS = [".pdf"]

# Ensure required directories exist
os.makedirs(UPLOAD_DIRECTORY, exist_ok=True)
os.makedirs(CHROMA_PERSIST_DIRECTORY, exist_ok=True)

# RAG Prompt Template
RAG_PROMPT_TEMPLATE = """You are a helpful assistant that answers questions based on the provided context. 
Use only the information from the context to answer the question. If the context doesn't contain enough information to answer the question, say so.

Context:
{context}

Question: {question}

Answer:"""