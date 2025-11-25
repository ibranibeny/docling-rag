#!/bin/bash

# Setup and run the chatbot with Llama3 8B

echo "====================================="
echo "RAG Chatbot Setup"
echo "====================================="
echo ""

# Check if Ollama is installed
if ! command -v ollama &> /dev/null; then
    echo "❌ Ollama is not installed!"
    echo ""
    echo "Please install Ollama first:"
    echo "  Linux: curl -fsSL https://ollama.com/install.sh | sh"
    echo "  macOS: brew install ollama"
    echo ""
    echo "Then run: ollama pull llama3.1:8b"
    exit 1
fi

# Check if Llama3 model is available
echo "🔍 Checking for Llama3.1 8B model..."
if ! ollama list | grep -q "llama3.1:8b"; then
    echo "📥 Llama3.1 8B not found. Downloading..."
    echo "   This may take a while (around 4.7GB)..."
    ollama pull llama3.1:8b
    
    if [ $? -ne 0 ]; then
        echo "❌ Failed to download Llama3.1 8B"
        exit 1
    fi
else
    echo "✓ Llama3.1 8B model found"
fi

# Start Ollama service if not running
echo ""
echo "🚀 Starting Ollama service..."
ollama serve > /dev/null 2>&1 &
OLLAMA_PID=$!
sleep 3

echo ""
echo "====================================="
echo "Starting Chatbot..."
echo "====================================="
echo ""

# Activate virtual environment and run chatbot
source docling_env/bin/activate
python chatbot_rag.py

# Cleanup
if [ ! -z "$OLLAMA_PID" ]; then
    kill $OLLAMA_PID 2>/dev/null
fi

echo ""
echo "====================================="
echo "Done!"
echo "====================================="
