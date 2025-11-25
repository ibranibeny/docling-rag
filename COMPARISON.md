# RAG System Comparison

## Two RAG Implementations

### 1. Simple RAG (`simple_rag.py`)

**Use this when:**
- You want quick similarity search
- You don't need LLM-generated answers
- You want to see raw document chunks
- You're exploring the document structure

**Features:**
- Fast and lightweight
- Direct similarity search
- Shows relevance scores
- Interactive Q&A
- No external LLM needed

**How it works:**
```
Question → Embedding → Vector Search → Top 3 chunks → Display
```

**Run:**
```bash
./run_rag.sh
# or
python simple_rag.py
```

---

### 2. Advanced Chatbot (`chatbot_rag.py`)

**Use this when:**
- You want natural language answers
- You need contextual understanding
- You want the best possible results
- You're building a production chatbot

**Features:**
- Llama3.1 8B for natural responses
- Re-ranking with cross-encoder (10 → 5 best)
- Context-aware answers
- Interactive chatbot interface
- Toggle context display

**How it works:**
```
Question → Embedding → Vector Search (top 10) 
       → Re-rank (top 5) → Llama3 8B → Natural Answer
```

**Requirements:**
- Ollama installed
- Llama3.1 8B model (~4.7GB)
- More RAM/GPU recommended

**Run:**
```bash
./run_chatbot.sh
# or
ollama serve &
python chatbot_rag.py
```

---

## Performance Comparison

| Feature | Simple RAG | Advanced Chatbot |
|---------|-----------|------------------|
| Speed | ⚡⚡⚡ Fast | ⚡⚡ Moderate |
| Accuracy | ⭐⭐⭐ Good | ⭐⭐⭐⭐⭐ Excellent |
| Answer Quality | Raw chunks | Natural language |
| Re-ranking | ❌ No | ✅ Yes (10→5) |
| LLM | ❌ No | ✅ Llama3.1 8B |
| RAM Usage | ~2GB | ~8GB |
| Setup | Simple | Needs Ollama |

---

## Example Outputs

### Simple RAG Output:
```
Question: What is Docling?

Chunk 1 (Score: 0.7750):
Content: Docling is designed as a simple, self-contained python 
library with permissive license, running entirely locally on 
commodity hardware...
```

### Chatbot Output:
```
Question: What is Docling?

💡 Answer:
Docling is a powerful Python library designed for document 
processing and conversion. It's self-contained with a permissive 
license and runs locally on commodity hardware. The library 
converts PDF documents to JSON or Markdown format efficiently, 
understands page layout, reading order, and can locate figures 
and recover table structures...
```

---

## Which Should You Use?

**Start with Simple RAG if:**
- You're testing or exploring
- You want to understand RAG basics
- You have limited resources
- You just need document search

**Upgrade to Chatbot if:**
- You need production-quality answers
- You want conversational interaction
- You have the hardware (8GB+ RAM)
- You've installed Ollama + Llama3

**Use Both:**
- Simple RAG for quick lookups
- Chatbot for detailed explanations
