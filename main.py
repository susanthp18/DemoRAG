"""Main application file for the RAG system."""

import os
import sys
from pathlib import Path
from document_loader import DocumentProcessor
from weaviate_store import WeaviateManager
from rag_engine import AdvancedRAGEngine


def print_banner():
    """Print application banner."""
    banner = """
╔══════════════════════════════════════════════════════════════╗
║           Advanced RAG System with Weaviate                  ║
║              Powered by Azure OpenAI & LangChain             ║
╚══════════════════════════════════════════════════════════════╝
    """
    print(banner)


def print_menu():
    """Print main menu."""
    menu = """
┌──────────────────────────────────────────────────────────────┐
│ Main Menu:                                                   │
├──────────────────────────────────────────────────────────────┤
│ 1. Index a document file                                     │
│ 2. Index sample documents (default folder)                   │
│ 3. Index custom directory                                    │
│ 4. Query (Basic RAG)                                         │
│ 5. Query (Conversational RAG with history)                   │
│ 6. Query (MMR - Maximum Marginal Relevance)                  │
│ 7. View collection statistics                                │
│ 8. Clear chat history                                        │
│ 9. Exit                                                      │
└──────────────────────────────────────────────────────────────┘
    """
    print(menu)


def index_file(doc_processor, weaviate_manager):
    """Index a single file."""
    file_path = input("\nEnter the path to the document file: ").strip()
    
    if not os.path.exists(file_path):
        print(f"❌ File not found: {file_path}")
        return
    
    print(f"\n📄 Processing file: {file_path}")
    chunks = doc_processor.process_file(file_path)
    
    if chunks:
        print(f"\n🔄 Indexing {len(chunks)} chunks into Weaviate...")
        weaviate_manager.index_documents(chunks)
        print("✅ Indexing complete!")
    else:
        print("❌ No chunks created. Check if the file is valid.")


def index_sample_documents(doc_processor, weaviate_manager):
    """Index sample documents from the default folder."""
    # Get the directory where this script is located
    script_dir = os.path.dirname(os.path.abspath(__file__))
    sample_dir = os.path.join(script_dir, "sample_documents")
    
    if not os.path.isdir(sample_dir):
        print(f"❌ Sample documents directory not found: {sample_dir}")
        print("Please create the 'sample_documents' folder and add some documents.")
        return
    
    print(f"\n📁 Processing sample documents from: {sample_dir}")
    chunks = doc_processor.process_directory(sample_dir)
    
    if chunks:
        print(f"\n🔄 Indexing {len(chunks)} chunks into Weaviate...")
        weaviate_manager.index_documents(chunks)
        print("✅ Indexing complete!")
    else:
        print("❌ No chunks created. Check if the directory contains valid files.")


def index_custom_directory(doc_processor, weaviate_manager):
    """Index all files in a custom directory."""
    dir_path = input("\nEnter the path to the directory: ").strip()
    
    if not os.path.isdir(dir_path):
        print(f"❌ Directory not found: {dir_path}")
        return
    
    print(f"\n📁 Processing directory: {dir_path}")
    chunks = doc_processor.process_directory(dir_path)
    
    if chunks:
        print(f"\n🔄 Indexing {len(chunks)} chunks into Weaviate...")
        weaviate_manager.index_documents(chunks)
        print("✅ Indexing complete!")
    else:
        print("❌ No chunks created. Check if the directory contains valid files.")


def query_basic(rag_engine):
    """Perform basic RAG query."""
    question = input("\n💬 Enter your question: ").strip()
    
    if not question:
        print("❌ Question cannot be empty.")
        return
    
    k = input("Number of documents to retrieve (default 4): ").strip()
    k = int(k) if k.isdigit() else 4
    
    print("\n🔍 Searching and generating answer...")
    result = rag_engine.query(question, mode="basic", k=k)
    print(rag_engine.format_response(result))


def query_conversational(rag_engine):
    """Perform conversational RAG query."""
    question = input("\n💬 Enter your question: ").strip()
    
    if not question:
        print("❌ Question cannot be empty.")
        return
    
    k = input("Number of documents to retrieve (default 4): ").strip()
    k = int(k) if k.isdigit() else 4
    
    print("\n🔍 Searching and generating answer (with chat history)...")
    result = rag_engine.query(question, mode="conversational", k=k)
    print(rag_engine.format_response(result))
    
    if result.get('chat_history_length'):
        print(f"\n📝 Chat history: {result['chat_history_length']} messages")


def query_mmr(rag_engine):
    """Perform MMR-based RAG query."""
    question = input("\n💬 Enter your question: ").strip()
    
    if not question:
        print("❌ Question cannot be empty.")
        return
    
    k = input("Number of documents to retrieve (default 4): ").strip()
    k = int(k) if k.isdigit() else 4
    
    fetch_k = input("Number of documents to fetch before MMR (default 20): ").strip()
    fetch_k = int(fetch_k) if fetch_k.isdigit() else 20
    
    lambda_mult = input("Diversity parameter 0-1 (0=max diversity, 1=max relevance, default 0.5): ").strip()
    try:
        lambda_mult = float(lambda_mult) if lambda_mult else 0.5
        lambda_mult = max(0.0, min(1.0, lambda_mult))
    except ValueError:
        lambda_mult = 0.5
    
    print("\n🔍 Searching with MMR and generating answer...")
    result = rag_engine.query(question, mode="mmr", k=k, fetch_k=fetch_k, lambda_mult=lambda_mult)
    print(rag_engine.format_response(result))


def view_stats(weaviate_manager):
    """View collection statistics."""
    print("\n📊 Collection Statistics:")
    print("─" * 60)
    stats = weaviate_manager.get_collection_stats()
    
    if stats:
        for key, value in stats.items():
            print(f"  {key}: {value}")
    else:
        print("  No statistics available.")
    print("─" * 60)


def main():
    """Main application loop."""
    print_banner()
    
    # Initialize components
    print("🔧 Initializing components...")
    doc_processor = DocumentProcessor()
    weaviate_manager = WeaviateManager()
    
    # Connect to Weaviate
    if not weaviate_manager.connect():
        print("❌ Failed to connect to Weaviate. Make sure it's running on localhost:8080")
        sys.exit(1)
    
    # Create/verify collection
    weaviate_manager.create_collection(delete_existing=False)
    weaviate_manager.initialize_vector_store()
    
    # Initialize RAG engine
    rag_engine = AdvancedRAGEngine(weaviate_manager)
    
    print("✅ System ready!\n")
    
    # Main loop
    try:
        while True:
            print_menu()
            choice = input("Enter your choice (1-9): ").strip()
            
            if choice == "1":
                index_file(doc_processor, weaviate_manager)
            
            elif choice == "2":
                index_sample_documents(doc_processor, weaviate_manager)
            
            elif choice == "3":
                index_custom_directory(doc_processor, weaviate_manager)
            
            elif choice == "4":
                query_basic(rag_engine)
            
            elif choice == "5":
                query_conversational(rag_engine)
            
            elif choice == "6":
                query_mmr(rag_engine)
            
            elif choice == "7":
                view_stats(weaviate_manager)
            
            elif choice == "8":
                rag_engine.clear_chat_history()
            
            elif choice == "9":
                print("\n👋 Closing connections and exiting...")
                weaviate_manager.close()
                print("Goodbye!")
                break
            
            else:
                print("❌ Invalid choice. Please enter a number between 1 and 9.")
            
            input("\nPress Enter to continue...")
            print("\n" * 2)
    
    except KeyboardInterrupt:
        print("\n\n👋 Interrupted by user. Closing connections...")
        weaviate_manager.close()
        print("Goodbye!")
    
    except Exception as e:
        print(f"\n❌ An error occurred: {str(e)}")
        weaviate_manager.close()
        sys.exit(1)


if __name__ == "__main__":
    main()
