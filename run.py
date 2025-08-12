#!/usr/bin/env python3
"""
Convenience script to run the RAG pipeline application.

This script provides an easy way to start the FastAPI server with
appropriate settings for development.
"""

import os
import sys
from pathlib import Path

try:
    import uvicorn
except ImportError:
    print("uvicorn not found. Please install dependencies first:")
    print("pip install -r requirements.txt")
    sys.exit(1)

def main():
    """Run the FastAPI application."""
    # Load .env file if it exists
    env_file = Path(".env")
    if env_file.exists():
        try:
            from dotenv import load_dotenv
            load_dotenv(env_file)
            print(f"✓ Loaded environment variables from {env_file}")
        except ImportError:
            print("Warning: python-dotenv not installed, cannot load .env file")
    
    # Check if GEMINI_API_KEY is set
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        print("❌ ERROR: GEMINI_API_KEY environment variable is not set.")
        print("\nPlease choose one of these options:")
        print("1. Create a .env file with: GEMINI_API_KEY=your_api_key_here")
        print("2. Set environment variable: export GEMINI_API_KEY='your_api_key_here'")
        print("3. Run with: GEMINI_API_KEY='your_api_key_here' python main.py")
        print("\nGet your API key from: https://makersuite.google.com/app/apikey")
        sys.exit(1)
    
    print("Starting RAG Pipeline API...")
    print(f"API Documentation: http://localhost:8000/docs")
    print(f"Alternative docs: http://localhost:8000/redoc")
    print(f"Health check: http://localhost:8000/health")
    print("Press Ctrl+C to stop the server")
    print("-" * 50)
    
    # Run the application
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )

if __name__ == "__main__":
    main()