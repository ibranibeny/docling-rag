"""
Advanced RAG Chatbot with Llama3 8B and Re-ranking

This script:
1. Uses Docling to parse and extract content from a PDF
2. Chunks the content and stores in ChromaDB
3. Retrieves top candidates and re-ranks them
4. Uses Llama3 8B to generate contextual answers
"""

from docling.document_converter import DocumentConverter
from docling_core.types.doc import DoclingDocument
from docling.chunking import HybridChunker
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.llms import Ollama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_community.vectorstores.utils import filter_complex_metadata
from sentence_transformers import CrossEncoder
import os


class ChatbotRAG:
    def __init__(self, pdf_path: str, collection_name: str = "chatbot_rag"):
        self.pdf_path = pdf_path
        self.collection_name = collection_name
        self.vectorstore = None
        
        # Initialize embeddings
        print("Loading embedding model...")
        self.embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )
        
        # Initialize Docling's HybridChunker
        print("Loading HybridChunker...")
        self.chunker = HybridChunker(tokenizer="sentence-transformers/all-MiniLM-L6-v2")
        
        # Initialize re-ranker
        print("Loading re-ranking model...")
        self.reranker = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')
        
        # Initialize Llama3 8B via Ollama
        print("Connecting to Llama3 8B...")
        self.llm = Ollama(model="llama3.1:8b", temperature=0.7)
        
        # Create prompt template
        self.prompt = ChatPromptTemplate.from_template("""
You are a helpful AI assistant that answers questions based on the provided context.
Use the context below to answer the question. If you cannot find the answer in the context, say so.

Context:
{context}

Question: {question}

Answer: Provide a clear, concise, and accurate answer based on the context above.
""")
        
        self.chain = None
        
    def process_document(self):
        """Process PDF using Docling and extract chunks with HybridChunker"""
        print(f"\nProcessing document: {self.pdf_path}")
        
        # Initialize Docling converter
        converter = DocumentConverter()
        
        # Convert PDF to DoclingDocument
        result = converter.convert(self.pdf_path)
        doc: DoclingDocument = result.document
        
        print(f"Document converted. Title: {doc.name}")
        
        # Use Docling's HybridChunker for intelligent chunking
        print("Chunking document with HybridChunker...")
        chunk_iter = self.chunker.chunk(doc)
        chunks_list = list(chunk_iter)
        
        print(f"Created {len(chunks_list)} chunks")
        
        # Convert to LangChain documents with basic metadata
        documents = [
            Document(
                page_content=self.chunker.contextualize(chunk),
                metadata={
                    "source": self.pdf_path,
                    "chunk_id": i,
                    # Convert lists to strings for ChromaDB compatibility
                    "headings": str(chunk.meta.headings) if hasattr(chunk.meta, 'headings') else "",
                    "num_doc_items": len(chunk.meta.doc_items) if hasattr(chunk.meta, 'doc_items') else 0
                }
            )
            for i, chunk in enumerate(chunks_list)
        ]
        
        # Filter complex metadata to ensure ChromaDB compatibility
        documents = filter_complex_metadata(documents)
        
        return documents
    
    def build_vectorstore(self, documents):
        """Build ChromaDB vectorstore from documents"""
        print("\nBuilding vectorstore...")
        
        self.vectorstore = Chroma.from_documents(
            documents=documents,
            embedding=self.embeddings,
            collection_name=self.collection_name,
            persist_directory="./chroma_db"
        )
        
        print(f"Vectorstore created with {len(documents)} documents")
        
    def rerank_results(self, query: str, documents, top_k: int = 5):
        """Re-rank retrieved documents using cross-encoder"""
        if not documents:
            return []
        
        # Prepare pairs for re-ranking
        pairs = [[query, doc.page_content] for doc in documents]
        
        # Get scores from cross-encoder
        scores = self.reranker.predict(pairs)
        
        # Sort documents by score
        doc_score_pairs = list(zip(documents, scores))
        doc_score_pairs.sort(key=lambda x: x[1], reverse=True)
        
        # Return top_k documents
        return doc_score_pairs[:top_k]
    
    def setup_chain(self):
        """Setup the RAG chain"""
        def format_docs(docs):
            return "\n\n".join([doc.page_content for doc in docs])
        
        # Create the chain
        self.chain = (
            {"context": lambda x: format_docs(x["documents"]), "question": lambda x: x["question"]}
            | self.prompt
            | self.llm
            | StrOutputParser()
        )
    
    def query(self, question: str, k: int = 10, top_k_rerank: int = 5, show_context: bool = False):
        """Query the chatbot with re-ranking"""
        if not self.vectorstore:
            raise ValueError("Vectorstore not initialized. Run build_vectorstore first.")
        
        if not self.chain:
            self.setup_chain()
        
        print(f"\n{'='*80}")
        print(f"Question: {question}")
        print(f"{'='*80}")
        
        # Step 1: Initial retrieval (retrieve more candidates)
        print(f"\nRetrieving top {k} candidates...")
        initial_results = self.vectorstore.similarity_search(question, k=k)
        
        # Step 2: Re-rank using cross-encoder
        print(f"Re-ranking to top {top_k_rerank} most relevant...")
        reranked_results = self.rerank_results(question, initial_results, top_k=top_k_rerank)
        
        # Show re-ranked results
        if show_context:
            print(f"\nTop {top_k_rerank} Re-ranked Context:")
            print("-" * 80)
            for i, (doc, score) in enumerate(reranked_results, 1):
                print(f"\n[{i}] Relevance Score: {score:.4f}")
                print(f"    {doc.page_content[:200]}...")
            print("-" * 80)
        
        # Step 3: Generate answer using Llama3
        print(f"\nGenerating answer with Llama3 8B...")
        
        # Extract just the documents for the chain
        top_docs = [doc for doc, score in reranked_results]
        
        # Generate response
        response = self.chain.invoke({
            "documents": top_docs,
            "question": question
        })
        
        print(f"\nAnswer:")
        print("-" * 80)
        print(response)
        print("-" * 80)
        
        return response, reranked_results


def interactive_mode(chatbot):
    """Interactive chatbot mode"""
    print("\n" + "=" * 80)
    print("Interactive Chatbot with Llama3 8B & Re-ranking")
    print("=" * 80)
    print("\nCommands:")
    print("  - Type your question and press Enter")
    print("  - Type 'quit' or 'exit' to leave")
    print("  - Type 'help' for more options")
    print("  - Type 'context' to toggle context display")
    print("=" * 80 + "\n")
    
    show_context = False
    
    while True:
        try:
            question = input("Ask me anything: ").strip()
            
            if not question:
                continue
            
            if question.lower() in ['quit', 'exit', 'q']:
                print("\nThanks for chatting! Goodbye!")
                break
            
            if question.lower() == 'help':
                print("\nAvailable commands:")
                print("  - Ask any question about the document")
                print("  - 'quit' or 'exit' - Exit the chatbot")
                print("  - 'help' - Show this help message")
                print("  - 'context' - Toggle context display")
                print("  - 'stats' - Show system statistics")
                print("  - 'examples' - Show example questions\n")
                continue
            
            if question.lower() == 'context':
                show_context = not show_context
                status = "ON" if show_context else "OFF"
                print(f"\nContext display: {status}\n")
                continue
            
            if question.lower() == 'stats':
                print(f"\nSystem Statistics:")
                print(f"  - PDF: {chatbot.pdf_path}")
                print(f"  - Total chunks: {chatbot.vectorstore._collection.count()}")
                print(f"  - Embedding model: sentence-transformers/all-MiniLM-L6-v2")
                print(f"  - Re-ranker: cross-encoder/ms-marco-MiniLM-L-6-v2")
                print(f"  - LLM: Llama3.1 8B")
                print(f"  - Initial retrieval: 10 candidates")
                print(f"  - Re-ranked top: 5 documents\n")
                continue
            
            if question.lower() == 'examples':
                print("\nExample questions:")
                print("  - What is Docling and what does it do?")
                print("  - How does the document processing pipeline work?")
                print("  - What AI models are used in Docling?")
                print("  - What are the performance benchmarks?")
                print("  - How do I install and use Docling?\n")
                continue
            
            # Process the question
            chatbot.query(question, k=10, top_k_rerank=5, show_context=show_context)
            print()
            
        except KeyboardInterrupt:
            print("\n\nInterrupted. Goodbye!")
            break
        except Exception as e:
            print(f"\nError: {e}\n")
            import traceback
            traceback.print_exc()


def main():
    # Path to the PDF
    pdf_path = "paper.pdf"
    
    if not os.path.exists(pdf_path):
        print(f"Error: PDF file not found at {pdf_path}")
        return
    
    print("=" * 80)
    print("Advanced RAG Chatbot with Llama3 8B & Re-ranking")
    print("=" * 80)
    
    # Check if Ollama is available
    try:
        from langchain_community.llms import Ollama
        test_llm = Ollama(model="llama3.1:8b")
        print("\nLlama3 8B model detected")
    except Exception as e:
        print(f"\nWarning: Could not connect to Ollama/Llama3")
        print(f"    Make sure Ollama is running and llama3.1:8b is installed")
        print(f"    Install: ollama pull llama3.1:8b")
        print(f"    Error: {e}\n")
        return
    
    # Initialize chatbot
    chatbot = ChatbotRAG(pdf_path)
    
    # Process document
    documents = chatbot.process_document()
    
    # Build vectorstore
    chatbot.build_vectorstore(documents)
    
    # Setup chain
    chatbot.setup_chain()
    
    print("\n" + "=" * 80)
    print("Chatbot Ready!")
    print("=" * 80)
    
    # Start interactive mode
    interactive_mode(chatbot)


if __name__ == "__main__":
    main()
