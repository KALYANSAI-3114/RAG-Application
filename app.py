# Import FastAPI framework for creating the web API
from fastapi import FastAPI
from fastapi.responses import JSONResponse

# Import CORS middleware to allow frontend requests from different origins
from fastapi.middleware.cors import CORSMiddleware

# Import BaseModel for request/response data validation and documentation
from pydantic import BaseModel

# Import the chat prompt template for structuring LLM prompts
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough

# Import the Chroma vector store to load persisted embeddings
from langchain_community.vectorstores import Chroma

# Import HuggingFace embeddings to encode user queries
from langchain_community.embeddings import HuggingFaceEmbeddings

# Import Ollama LLM for generating answers
from langchain_community.llms import Ollama

# Import os for checking directory paths
import os

# Import lifespan for startup/shutdown events
from contextlib import asynccontextmanager

# Initialize variables for RAG components (will be set during startup)
embedding_model = None
vectorstore = None
retriever = None
llm = None
retrieval_chain = None

# Function to initialize RAG components with error handling
def initialize_rag_components():
    global embedding_model, vectorstore, retriever, llm
    
    try:
        # Initialize the HuggingFace embeddings model with the same settings as the notebook
        # This model will encode text queries into vector embeddings for similarity search
        print("Initializing embeddings model...")
        embedding_model = HuggingFaceEmbeddings(
            model_name="BAAI/bge-small-en-v1.5",  # Using smaller model for 5-10x faster inference & smaller download
            model_kwargs={"device": "cpu"},  # Use CPU for processing (can use "cuda" for GPU)
        )
        print("✓ Embeddings model initialized")
        
        # Check if chroma_db directory exists
        if not os.path.exists("./chroma_db"):
            print("⚠ Warning: chroma_db directory not found. Run the Jupyter notebook first to create the vector database.")
            return False
        
        # Load the previously persisted ChromaDB vector store from the chroma_db directory
        # This retrieves all the embeddings from the PDF documents stored during ingestion
        print("Loading ChromaDB vector store...")
        vectorstore = Chroma(
            persist_directory="./chroma_db",  # Path to the saved database
            embedding_function=embedding_model,  # Use the same embeddings model
        )
        print("✓ Vector store loaded")
        
        # Create a retriever that searches for k=3 most relevant documents for each query
        # This means each query will return the top 3 most similar chunks from the vector store
        retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
        print("✓ Retriever initialized")
        
        # Initialize the Ollama LLM with the phi3:mini model
        # This model will generate answers based on the retrieved context and user query
        print("Initializing Ollama LLM...")
        llm = Ollama(model="phi3:mini")
        print("✓ LLM initialized")
        
        return True
    except Exception as e:
        print(f"✗ Error during initialization: {str(e)}")
        import traceback
        traceback.print_exc()
        return False

# Function to create the RAG chain with error handling
def create_rag_chain():
    global retrieval_chain, llm, retriever
    
    try:
        # Create a chat prompt template for structuring the LLM prompt
        # The template ensures the LLM only answers based on the provided context
        prompt = ChatPromptTemplate.from_template("""
You are an expert AI assistant helping analyze and answer questions about documents.

Instructions:
- Answer ONLY using the provided context
- Do NOT use outside knowledge
- If information is missing, say clearly it is not available
- Keep answers concise and helpful

Context:
{context}

Question: {input}
Answer:""")
        
        # Create a helper function to format retrieved documents
        # This combines document content with newlines for readability
        def format_docs(docs):
            return "\n\n".join([doc.page_content for doc in docs])
        
        # Compose the RAG chain using LangChain's runnable pattern
        # This chain: retrieves docs -> formats them -> adds to prompt -> sends to LLM
        retrieval_chain = (
            {
                "context": (lambda x: x["input"]) | retriever | (lambda docs: format_docs(docs)),
                "input": RunnablePassthrough()
            }
            | prompt
            | llm
        )
        print("✓ RAG chain created")
        return True
    except Exception as e:
        print(f"✗ Error creating RAG chain: {str(e)}")
        import traceback
        traceback.print_exc()
        return False

# Define lifespan context manager for startup/shutdown events
@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup code - runs when server starts
    print("\n" + "="*50)
    print("Starting RAG API Server...")
    print("="*50)
    
    # Initialize RAG components
    if initialize_rag_components():
        # If initialization succeeded, create the RAG chain
        if create_rag_chain():
            print("\n✓ RAG System Ready!")
            print("You can now ask questions at http://localhost:8000")
        else:
            print("\n✗ Failed to create RAG chain")
    else:
        print("\n✗ Failed to initialize RAG components")
    
    print("="*50 + "\n")
    
    yield
    
    # Shutdown code - runs when server stops
    print("\nShutting down RAG API Server...")

# Initialize FastAPI application instance with lifespan handler
app = FastAPI(lifespan=lifespan)

# Configure CORS (Cross-Origin Resource Sharing) to allow frontend requests
# This allows the frontend to make requests from any origin during development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allow requests from all origins (for development only)
    allow_credentials=True,  # Allow credentials like cookies to be sent
    allow_methods=["*"],  # Allow all HTTP methods (GET, POST, PUT, DELETE, etc.)
    allow_headers=["*"],  # Allow all request headers
    allow_origin_regex=".*",  # Allow any origin using regex pattern
)

# Define a Pydantic model for incoming query requests
# This ensures type validation and automatic API documentation
class QueryRequest(BaseModel):
    question: str  # The user's question to be answered by the RAG system

# Define a Pydantic model for API responses
# This structures the response data returned to the frontend
class QueryResponse(BaseModel):
    answer: str  # The generated answer from the RAG system
    sources: list  # List of source documents that were used to generate the answer

# Health check endpoint to verify the API is running
@app.get("/health")
async def health_check():
    # Check if RAG chain is initialized before returning health status
    if retrieval_chain is None:
        # Return error status if RAG components aren't initialized
        return JSONResponse(
            status_code=503,
            content={"status": "unhealthy", "error": "RAG components not initialized"}
        )
    
    # Return success status if everything is ready
    return {"status": "healthy", "rag_initialized": True}

# Endpoint to check system status and debug information
@app.get("/status")
async def status():
    # Return detailed information about system status for debugging
    return {
        "api": "running",
        "embeddings_ready": embedding_model is not None,
        "vectorstore_ready": vectorstore is not None,
        "retriever_ready": retriever is not None,
        "llm_ready": llm is not None,
        "rag_chain_ready": retrieval_chain is not None,
        "chroma_db_exists": os.path.exists("./chroma_db")
    }

# Main RAG query endpoint to answer user questions
@app.post("/query")
async def query_rag(request: QueryRequest):
    # Check if RAG chain is initialized before processing query
    if retrieval_chain is None:
        # Return error if components aren't ready
        return JSONResponse(
            status_code=503,
            content={
                "error": "RAG system not ready. Check /status endpoint for details.",
                "answer": "System initializing...",
                "sources": []
            }
        )
    
    try:
        # Invoke the retrieval chain with the user's question
        # This retrieves relevant documents and generates an answer using the LLM
        answer = retrieval_chain.invoke({"input": request.question})
        
        # Retrieve the source documents to show where the answer came from
        # This provides transparency about which documents informed the answer
        source_docs = retriever.invoke(request.question)
        sources = [doc.metadata.get("source", "Unknown") for doc in source_docs]
        
        # Return the answer and sources in a structured format
        return QueryResponse(answer=str(answer), sources=sources)
    except Exception as e:
        # Handle any errors during query processing
        print(f"Error processing query: {str(e)}")
        import traceback
        traceback.print_exc()
        return JSONResponse(
            status_code=500,
            content={
                "error": f"Error processing query: {str(e)}",
                "answer": "An error occurred while processing your query.",
                "sources": []
            }
        )

# Root endpoint that provides API information
@app.get("/")
async def root():
    # Return a welcome message with API instructions
    return {
        "message": "Welcome to RAG API",
        "status": "running",
        "endpoints": {
            "health": "/health",
            "status": "/status",
            "query": "/query",
            "docs": "/docs"
        },
        "initialization": {
            "rag_ready": retrieval_chain is not None,
            "message": "RAG system initializing..." if retrieval_chain is None else "Ready to answer questions"
        }
    }

# Run the FastAPI application if this script is executed directly
if __name__ == "__main__":
    # Import uvicorn to run the FastAPI server
    import uvicorn
    
    # Start the development server
    # host="0.0.0.0" allows access from any network interface
    # port=8000 sets the server to listen on port 8000
    # reload=False disables auto-reload to avoid deprecation warning
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=False)
