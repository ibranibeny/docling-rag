"""
Simple RAG system using Docling, LangChain, and ChromaDB

This script:
1. Uses Docling to parse and extract content from a PDF
2. Chunks the content using Docling's chunking capabilities
3. Stores chunks in ChromaDB with embeddings
4. Performs similarity search for questions
"""

from docling.document_converter import DocumentConverter
from docling_core.types.doc import DoclingDocument
from docling.chunking import HybridChunker
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores.utils import filter_complex_metadata
import os


class SimpleRAG:
    def __init__(self, pdf_path: str, collection_name: str = "docling_rag"):
        self.pdf_path = pdf_path
        self.collection_name = collection_name
        self.vectorstore = None
        self.embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )
        # Initialize Docling's HybridChunker
        self.chunker = HybridChunker(tokenizer="sentence-transformers/all-MiniLM-L6-v2")
        
    def process_document(self):
        """Process PDF using Docling and extract chunks with HybridChunker"""
        print(f"Processing document: {self.pdf_path}")
        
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
        print("Building vectorstore...")
        
        # Create ChromaDB collection
        self.vectorstore = Chroma.from_documents(
            documents=documents,
            embedding=self.embeddings,
            collection_name=self.collection_name,
            persist_directory="./chroma_db"
        )
        
        print(f"Vectorstore created with {len(documents)} documents")
        
    def query(self, question: str, k: int = 3):
        """Query the RAG system"""
        if not self.vectorstore:
            raise ValueError("Vectorstore not initialized. Run build_vectorstore first.")
        
        print(f"\nQuestion: {question}")
        print("-" * 80)
        
        # Perform similarity search
        results = self.vectorstore.similarity_search(question, k=k)
        
        print(f"\nFound {len(results)} relevant chunks:\n")
        
        for i, doc in enumerate(results, 1):
            print(f"Chunk {i}:")
            print(f"Source: {doc.metadata.get('source', 'Unknown')}")
            print(f"Chunk ID: {doc.metadata.get('chunk_id', 'N/A')}")
            print(f"Content: {doc.page_content[:300]}...")
            print("-" * 80)
        
        return results
    
    def query_with_scores(self, question: str, k: int = 3):
        """Query with similarity scores"""
        if not self.vectorstore:
            raise ValueError("Vectorstore not initialized. Run build_vectorstore first.")
        
        print(f"\nQuestion: {question}")
        print("-" * 80)
        
        # Perform similarity search with scores
        results = self.vectorstore.similarity_search_with_score(question, k=k)
        
        print(f"\nFound {len(results)} relevant chunks:\n")
        
        for i, (doc, score) in enumerate(results, 1):
            print(f"Chunk {i} (Score: {score:.4f}):")
            print(f"Content: {doc.page_content[:300]}...")
            print("-" * 80)
        
        return results


def interactive_mode(rag):
    """Interactive query mode"""
    print("\n" + "=" * 80)
    print("Interactive Mode - Ask questions about the document!")
    print("=" * 80)
    print("\nCommands:")
    print("  - Type your question and press Enter")
    print("  - Type 'quit' or 'exit' to leave")
    print("  - Type 'help' for more options")
    print("=" * 80 + "\n")
    
    while True:
        try:
            # Get user input
            question = input("Your question: ").strip()
            
            # Handle empty input
            if not question:
                continue
            
            # Handle commands
            if question.lower() in ['quit', 'exit', 'q']:
                print("\nThanks for using the RAG system! Goodbye!")
                break
            
            if question.lower() == 'help':
                print("\nAvailable commands:")
                print("  - Ask any question about the document")
                print("  - 'quit' or 'exit' - Exit the program")
                print("  - 'help' - Show this help message")
                print("  - 'stats' - Show document statistics")
                print("  - 'examples' - Show example questions\n")
                continue
            
            if question.lower() == 'stats':
                print(f"\nDocument Statistics:")
                print(f"  - PDF: {rag.pdf_path}")
                print(f"  - Total chunks: {rag.vectorstore._collection.count() if rag.vectorstore else 0}")
                print(f"  - Embedding model: sentence-transformers/all-MiniLM-L6-v2\n")
                continue
            
            if question.lower() == 'examples':
                print("\nExample questions:")
                print("  - What is Docling?")
                print("  - How does document processing work?")
                print("  - What are the main features?")
                print("  - What AI models are used?")
                print("  - How fast is the conversion?\n")
                continue
            
            # Process the question
            print()
            results = rag.query_with_scores(question, k=3)
            
            # Show condensed answer
            print("\nSummary of relevant information:")
            for i, (doc, score) in enumerate(results, 1):
                if score < 1.0:  # Only show relevant results
                    print(f"\n[{i}] (Relevance: {(1-score)*100:.1f}%)")
                    print(f"    {doc.page_content[:250]}...")
            
            print("\n" + "-" * 80 + "\n")
            
        except KeyboardInterrupt:
            print("\n\nInterrupted. Goodbye!")
            break
        except Exception as e:
            print(f"\nError: {e}\n")


def main():
    # Path to the PDF
    pdf_path = "paper.pdf"
    
    if not os.path.exists(pdf_path):
        print(f"Error: PDF file not found at {pdf_path}")
        return
    
    # Initialize RAG system
    print("=" * 80)
    print("Simple RAG System with Docling, LangChain, and ChromaDB")
    print("=" * 80)
    
    rag = SimpleRAG(pdf_path)
    
    # Process document
    documents = rag.process_document()
    
    # Build vectorstore
    rag.build_vectorstore(documents)
    
    print("\n" + "=" * 80)
    print("RAG System Ready!")
    print("=" * 80)
    
    # Start interactive mode
    interactive_mode(rag)


if __name__ == "__main__":
    main()
