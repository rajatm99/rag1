# RAG Pipeline with FastAPI, LangChain, and Gemini

A simple yet powerful Retrieval-Augmented Generation (RAG) pipeline built with FastAPI, LangChain, ChromaDB, and Google's Gemini models. This application allows you to upload PDF documents, process them into a searchable knowledge base, and ask questions that are answered using the retrieved context.

## Features

- **Document Upload**: Upload PDF files and automatically extract, chunk, and embed text
- **Multiple Chunking Methods**: Character-based and semantic chunking strategies
- **Vector Search**: Efficient similarity search using ChromaDB
- **RAG Pipeline**: Complete retrieval-augmented generation with Gemini models
- **RESTful API**: Clean FastAPI endpoints with automatic documentation
- **Persistent Storage**: Local ChromaDB storage with persistence
- **Configurable**: Easy configuration management for all parameters

## Architecture

```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   PDF Upload    │───▶│   Text Chunking │───▶│   Embeddings    │
│   (PyPDFLoader) │    │   (LangChain)   │    │   (Gemini API)  │
└─────────────────┘    └─────────────────┘    └─────────────────┘
                                                        │
                                                        ▼
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   Answer Gen    │◀───│   Vector Search │◀───│   ChromaDB      │
│   (Gemini LLM)  │    │   (Similarity)  │    │   (Persistent)  │
└─────────────────┘    └─────────────────┘    └─────────────────┘
```

## Prerequisites

- Python 3.11 or higher
- Google API key for Gemini models
- Git (for cloning the repository)

## Installation

1. **Clone or create the project directory:**
   ```bash
   mkdir rag-pipeline
   cd rag-pipeline
   ```

2. **Create a virtual environment:**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Set up environment variables:**
   
   Create a `.env` file in the project root:
   ```bash
   echo "GEMINI_API_KEY=your_gemini_api_key_here" > .env
   ```
   
   Or set the environment variable directly:
   ```bash
   export GEMINI_API_KEY="your_gemini_api_key_here"
   ```

   **Getting a Gemini API Key:**
   - Visit [Google AI Studio](https://makersuite.google.com/app/apikey)
   - Sign in with your Google account
   - Create a new API key
   - Copy and paste it into your `.env` file

## Configuration

Edit `config.py` to customize the application behavior:

```python
# Chunking method: "character" or "semantic"
CHUNKING_METHOD = "character"

# Character-based chunking settings
CHARACTER_CHUNK_SIZE = 1000
CHARACTER_CHUNK_OVERLAP = 200

# Retrieval settings
TOP_K_RETRIEVAL = 5

# Model settings
GEMINI_MODEL_NAME = "gemini-1.5-flash"
GEMINI_EMBEDDING_MODEL = "models/embedding-001"
```

## Running the Application

1. **Start the FastAPI server:**
   ```bash
   python main.py
   ```
   
   Or using uvicorn directly:
   ```bash
   uvicorn main:app --reload --host 0.0.0.0 --port 8000
   ```

2. **Access the application:**
   - API docs: http://localhost:8000/docs
   - ReDoc: http://localhost:8000/redoc
   - Health check: http://localhost:8000/health

## API Usage

### 1. Upload a PDF Document

Upload a PDF file to build the knowledge base:

```bash
curl -X POST "http://localhost:8000/upload" \
  -H "accept: application/json" \
  -H "Content-Type: multipart/form-data" \
  -F "file=@your_document.pdf"
```

**Response:**
```json
{
  "status": "success",
  "chunks": 45
}
```

### 2. Ask Questions

Query the knowledge base with natural language questions:

```bash
curl -X POST "http://localhost:8000/generate" \
  -H "accept: application/json" \
  -H "Content-Type: application/json" \
  -d '{
    "query": "What are the main benefits of renewable energy?"
  }'
```

**Response:**
```json
{
  "answer": "Based on the provided context, the main benefits of renewable energy include...",
  "sources": [
    {
      "chunk_id": "uuid-string",
      "text": "Renewable energy sources offer several advantages...",
      "filename": "energy_report.pdf",
      "page": 3,
      "similarity_score": 0.8945
    }
  ]
}
```

### 3. Check System Health

```bash
curl -X GET "http://localhost:8000/health"
```

**Response:**
```json
{
  "status": "healthy",
  "collection_info": {
    "collection_name": "knowledge_base",
    "total_chunks": 150,
    "status": "available"
  }
}
```

### 4. Get Collection Statistics

```bash
curl -X GET "http://localhost:8000/collection/stats"
```

## File Structure

```
rag-pipeline/
├── main.py              # FastAPI endpoints and application entry point
├── config.py            # Configuration settings and parameters
├── ingestion.py         # PDF processing, chunking, and embedding
├── retrieval.py         # Vector search and RAG pipeline
├── requirements.txt     # Python dependencies
├── README.md           # This file
├── .env                # Environment variables (create this)
├── uploads/            # Directory for uploaded PDF files (auto-created)
└── chroma_db/          # ChromaDB persistence directory (auto-created)
```

## Example Workflow

1. **Start the server:**
   ```bash
   python main.py
   ```

2. **Upload a PDF document:**
   ```bash
   curl -X POST "http://localhost:8000/upload" \
     -H "Content-Type: multipart/form-data" \
     -F "file=@research_paper.pdf"
   ```

3. **Ask a question:**
   ```bash
   curl -X POST "http://localhost:8000/generate" \
     -H "Content-Type: application/json" \
     -d '{"query": "What methodology was used in this research?"}'
   ```

4. **Review the answer and sources in the response**

## Chunking Strategies

### Character-based Chunking
- Splits text into fixed-size chunks with overlap
- Configurable chunk size and overlap
- Fast and predictable
- Good for most use cases

### Semantic Chunking
- Splits text based on semantic boundaries
- Uses sentence boundaries with size constraints
- Better context preservation
- Slightly slower processing

## Troubleshooting

### Common Issues

1. **"GEMINI_API_KEY environment variable is required"**
   - Make sure you've set the `GEMINI_API_KEY` environment variable
   - Check that your API key is valid

2. **"Collection 'knowledge_base' not found"**
   - Upload at least one PDF document first using the `/upload` endpoint

3. **"Only PDF files are allowed"**
   - Ensure you're uploading files with `.pdf` extension
   - Check that the content type is `application/pdf`

4. **Import errors:**
   - Make sure all dependencies are installed: `pip install -r requirements.txt`
   - Activate your virtual environment

5. **ChromaDB errors:**
   - Delete the `chroma_db` directory and restart the application
   - Check file permissions in the project directory

### Debugging

Enable debug logging by setting the environment variable:
```bash
export LOG_LEVEL=debug
```

Or check the application logs in the terminal where you started the server.

## Development

### Adding New Chunking Methods

To add a new chunking method:

1. Add the method name to the `CHUNKING_METHOD` type in `config.py`
2. Implement the chunking function in `ingestion.py`
3. Update the `chunk_documents` method to handle the new method

### Extending the API

The FastAPI application uses automatic documentation. After adding new endpoints:
- Visit http://localhost:8000/docs to see the updated API documentation
- Use Pydantic models for request/response validation

## Performance Notes

- **First upload**: Takes longer due to model initialization
- **Embedding generation**: Scales with document size and chunk count
- **Vector search**: Sub-second response times for most queries
- **ChromaDB**: Efficient for datasets up to millions of chunks

## Security Considerations

- This is a development/demo application
- No authentication or authorization
- Files are stored locally without encryption
- Suitable for local development and testing

## License

This project is open source and available under the MIT License.

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## Support

For issues and questions:
- Check the troubleshooting section above
- Review the API documentation at `/docs`
- Create an issue in the project repository