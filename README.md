# RAG Q&A Application

This is a Retrieval Augmented Generation (RAG) application that allows you to ask questions about your PDF documents using AI.

## Project Structure

```
rag/
├── rag.ipynb           # Jupyter notebook with RAG pipeline setup
├── app.py              # FastAPI backend server
├── index.html          # Frontend web interface
├── requirements.txt    # Python dependencies
├── chroma_db/          # Persisted vector database
└── data/               # PDF documents directory
```

## Prerequisites

- Python 3.8+ installed
- Ollama installed and running (for LLM)
- PDF files in the `data/` directory

## Setup Instructions

### 1. Install Dependencies

First, install all required Python packages:

```bash
pip install -r requirements.txt
```

### 2. Ensure Ollama is Running

Make sure Ollama is installed and the llama3 model is running:

```bash
ollama run llama3
```

Keep this terminal open as the application needs it running in the background.

### 3. Start the FastAPI Backend

In a new terminal, run:

```bash
python app.py
```

You should see output like:
```
INFO:     Uvicorn running on http://0.0.0.0:8000 (Press CTRL+C to quit)
```

### 4. Access the Frontend

Open your web browser and navigate to:

```
http://localhost:8000/index.html
```

Or simply open the `index.html` file directly in your browser (file:// protocol).

## API Endpoints

### Health Check
- **Endpoint**: `GET /health`
- **Response**: `{"status": "healthy"}`

### Query RAG
- **Endpoint**: `POST /query`
- **Request Body**:
  ```json
  {
    "question": "What is machine learning?"
  }
  ```
- **Response**:
  ```json
  {
    "answer": "Machine learning is...",
    "sources": ["path/to/document.pdf"]
  }
  ```

### API Documentation
- **Endpoint**: `GET /docs`
- **Description**: Interactive Swagger UI for testing API endpoints

## Features

✨ **Key Features:**
- **PDF Processing**: Automatically loads and processes PDF documents
- **Semantic Search**: Uses embeddings to find relevant document chunks
- **AI-Powered Answers**: Generates accurate answers using LLama 3 LLM
- **Source Attribution**: Shows which documents were used to answer
- **Web Interface**: Clean, responsive UI for asking questions
- **CORS Enabled**: Supports frontend requests from any origin

## How It Works

1. **Data Ingestion**: PDF files are loaded from the `data/` directory
2. **Chunking**: Documents are split into 800-character chunks with 100-character overlap
3. **Embeddings**: Text chunks are converted to vector embeddings using HuggingFace model
4. **Vector Store**: Embeddings are stored in ChromaDB for fast retrieval
5. **Query Processing**: User questions are embedded and matched with document chunks
6. **Answer Generation**: The LLM generates answers based on retrieved context

## Technologies Used

- **FastAPI**: Modern web framework for building APIs
- **Langchain**: Framework for working with LLMs
- **ChromaDB**: Vector database for semantic search
- **Ollama**: Local LLM running interface
- **HuggingFace**: Embeddings model provider

## Frontend Features

- **Question Input**: Clean textarea for entering questions
- **Real-time Feedback**: Loading states and error handling
- **Answer Display**: Formatted answer with source attribution
- **Responsive Design**: Works on desktop and mobile devices
- **Keyboard Support**: Press Enter+Shift for new line, Enter alone to submit
- **Auto-connection Check**: Verifies backend is running on load

## Troubleshooting

### Backend won't start
- Ensure Python 3.8+ is installed
- Check that all dependencies are installed: `pip install -r requirements.txt`
- Make sure port 8000 is not in use

### No connection to backend
- Verify the FastAPI server is running
- Check that CORS is properly configured
- Look at browser console for error messages

### Ollama errors
- Ensure Ollama is installed and running
- Run `ollama run llama3` to start the model
- Check Ollama system settings

### No results from queries
- Ensure PDF files are in the `data/` directory
- Run the Jupyter notebook to regenerate the vector database
- Check that ChromaDB files exist in `chroma_db/` directory

## Development Notes

- The backend uses CORS middleware to allow cross-origin requests
- The frontend communicates with backend via REST API
- All queries are processed sequentially (no concurrent requests)
- Embeddings are cached in ChromaDB for faster subsequent queries

## Future Enhancements

- Add support for different document formats (Word, Excel, etc.)
- Implement conversation history/context
- Add document upload functionality
- Support for multiple LLM models
- Rate limiting and authentication
- Query caching for improved performance

## License

This project is provided as-is for educational and commercial use.
