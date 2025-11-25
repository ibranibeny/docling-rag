# Simple RAG System with Docling, LangChain, and ChromaDB

A simple Retrieval-Augmented Generation (RAG) system using Docling for PDF parsing, LangChain for document processing, and ChromaDB for vector storage.

## Features

- **Docling Integration**: Parse and extract content from PDF documents
- **LangChain**: Process and manage documents
- **ChromaDB**: Vector storage for efficient similarity search
- **Sentence Transformers**: Generate embeddings for semantic search

## Setup

### 1. Activate the virtual environment:

```bash
source docling_env/bin/activate
```

### 2. The environment already has all dependencies installed:
- docling
- langchain
- langchain-community
- langchain-chroma
- chromadb
- sentence-transformers
- requests

## Usage

### Run the interactive RAG system:

```bash
# Option 1: Use the quick-start script
./run_rag.sh

# Option 2: Run directly
python simple_rag.py
```

This will:
1. Parse the PDF document (`paper.pdf`)
2. Create text chunks
3. Generate embeddings and store in ChromaDB
4. Start an interactive Q&A session

### Interactive Commands:

- **Ask questions**: Type your question and press Enter
- **quit** or **exit**: Exit the program
- **help**: Show available commands
- **stats**: Show document statistics
- **examples**: Show example questions

### Custom Usage:

```python
from simple_rag import SimpleRAG

# Initialize RAG system
rag = SimpleRAG("your_document.pdf")

# Process document
documents = rag.process_document()

# Build vectorstore
rag.build_vectorstore(documents)

# Query the system
results = rag.query("Your question here", k=3)

# Query with similarity scores
results_with_scores = rag.query_with_scores("Your question here", k=3)
```

## How It Works

1. **Document Processing**: Docling converts PDF to a structured format and exports to Markdown
2. **Chunking**: Text is split into manageable chunks with overlap
3. **Embedding**: Sentence transformers create vector embeddings for each chunk
4. **Storage**: ChromaDB stores embeddings for efficient retrieval
5. **Query**: User questions are embedded and matched against stored chunks

## Advanced Chatbot with Llama3 8B & Re-ranking

### Features:
- **Llama3.1 8B**: Powerful language model for natural responses
- **Re-ranking**: Cross-encoder re-ranks top 10 candidates to find the best 5
- **Interactive**: Conversational interface with context awareness

### Prerequisites:
1. Install Ollama:
   ```bash
   # Linux
   curl -fsSL https://ollama.com/install.sh | sh
   
   # macOS
   brew install ollama
   ```

2. Download Llama3.1 8B model:
   ```bash
   ollama pull llama3.1:8b
   ```

### Run the Chatbot:

```bash
# Option 1: Use the setup script (recommended)
./run_chatbot.sh

# Option 2: Manual
ollama serve &  # Start Ollama in background
python chatbot_rag.py
```

### Chatbot Commands:
- Ask natural language questions
- **`context`** - Toggle showing retrieved context
- **`stats`** - Show system information
- **`examples`** - See example questions
- **`quit`** - Exit

## Files

- `simple_rag.py`: Basic RAG implementation with interactive mode
- `chatbot_rag.py`: Advanced chatbot with Llama3 8B and re-ranking
- `requirements.txt`: Python dependencies
- `paper.pdf`: Example ArXiv paper (2408.09869)
- `run_rag.sh`: Quick start script for simple RAG
- `run_chatbot.sh`: Setup and run script for chatbot
- `chroma_db/`: ChromaDB persistent storage (created on first run)
- `docling_env/`: Python virtual environment

## Notes

- The system uses `sentence-transformers/all-MiniLM-L6-v2` for embeddings (lightweight and fast)
- Chunks are created with 500 character size and 50 character overlap
- ChromaDB data is persisted in the `chroma_db/` directory
- You can modify chunk size, overlap, and embedding model in the `SimpleRAG` class
