"""Document loading and chunking module with overlapping chunks."""

import os
from typing import List
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import (
    TextLoader,
    PyPDFLoader,
    Docx2txtLoader,
    DirectoryLoader
)
from langchain.schema import Document
import config


class DocumentProcessor:
    """Handles document loading and chunking with overlap."""
    
    def __init__(self, chunk_size: int = config.CHUNK_SIZE, chunk_overlap: int = config.CHUNK_OVERLAP):
        """
        Initialize the document processor.
        
        Args:
            chunk_size: Size of each chunk in characters
            chunk_overlap: Number of overlapping characters between chunks
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", ". ", " ", ""]
        )
    
    def load_document(self, file_path: str) -> List[Document]:
        """
        Load a single document based on file extension.
        
        Args:
            file_path: Path to the document file
            
        Returns:
            List of Document objects
        """
        file_extension = os.path.splitext(file_path)[1].lower()
        
        try:
            if file_extension == '.txt':
                loader = TextLoader(file_path, encoding='utf-8')
            elif file_extension == '.pdf':
                loader = PyPDFLoader(file_path)
            elif file_extension in ['.docx', '.doc']:
                loader = Docx2txtLoader(file_path)
            else:
                raise ValueError(f"Unsupported file type: {file_extension}")
            
            documents = loader.load()
            print(f"✓ Loaded {len(documents)} page(s) from {os.path.basename(file_path)}")
            return documents
        except Exception as e:
            print(f"✗ Error loading {file_path}: {str(e)}")
            return []
    
    def load_directory(self, directory_path: str) -> List[Document]:
        """
        Load all supported documents from a directory.
        
        Args:
            directory_path: Path to the directory containing documents
            
        Returns:
            List of Document objects
        """
        all_documents = []
        
        # Manually iterate through files in directory
        if not os.path.exists(directory_path):
            print(f"✗ Directory not found: {directory_path}")
            return all_documents
        
        supported_extensions = {'.txt', '.pdf', '.docx', '.doc'}
        files_found = []
        
        # Walk through directory
        for root, dirs, files in os.walk(directory_path):
            for file in files:
                file_ext = os.path.splitext(file)[1].lower()
                if file_ext in supported_extensions:
                    files_found.append(os.path.join(root, file))
        
        print(f"Found {len(files_found)} supported file(s)")
        
        # Load each file individually
        for file_path in files_found:
            docs = self.load_document(file_path)
            all_documents.extend(docs)
        
        print(f"✓ Loaded total {len(all_documents)} document(s) from directory")
        return all_documents
    
    def chunk_documents(self, documents: List[Document]) -> List[Document]:
        """
        Split documents into overlapping chunks.
        
        Args:
            documents: List of Document objects to chunk
            
        Returns:
            List of chunked Document objects
        """
        chunks = self.text_splitter.split_documents(documents)
        
        # Add chunk metadata
        for i, chunk in enumerate(chunks):
            chunk.metadata['chunk_id'] = i
            chunk.metadata['chunk_size'] = len(chunk.page_content)
        
        print(f"✓ Created {len(chunks)} chunks with {self.chunk_overlap} character overlap")
        return chunks
    
    def process_file(self, file_path: str) -> List[Document]:
        """
        Load and chunk a single file.
        
        Args:
            file_path: Path to the file
            
        Returns:
            List of chunked Document objects
        """
        documents = self.load_document(file_path)
        if documents:
            return self.chunk_documents(documents)
        return []
    
    def process_directory(self, directory_path: str) -> List[Document]:
        """
        Load and chunk all files in a directory.
        
        Args:
            directory_path: Path to the directory
            
        Returns:
            List of chunked Document objects
        """
        documents = self.load_directory(directory_path)
        if documents:
            return self.chunk_documents(documents)
        return []
