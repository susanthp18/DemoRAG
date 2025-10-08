"""Weaviate vector store management module."""

import weaviate
from weaviate.classes.config import Configure, Property, DataType
from langchain_weaviate import WeaviateVectorStore
from langchain_openai import AzureOpenAIEmbeddings
from langchain.schema import Document
from typing import List, Optional
import config


class WeaviateManager:
    """Manages Weaviate vector store operations."""
    
    def __init__(self):
        """Initialize Weaviate client and embeddings."""
        self.client = None
        self.vector_store = None
        self.embeddings = self._initialize_embeddings()
        self.collection_name = config.WEAVIATE_COLLECTION_NAME
    
    def _initialize_embeddings(self) -> AzureOpenAIEmbeddings:
        """
        Initialize Azure OpenAI embeddings.
        
        Returns:
            AzureOpenAIEmbeddings instance
        """
        return AzureOpenAIEmbeddings(
            azure_endpoint=config.AZURE_OPENAI_ENDPOINT,
            api_key=config.AZURE_OPENAI_API_KEY,
            api_version=config.AZURE_OPENAI_API_VERSION,
            azure_deployment=config.AZURE_OPENAI_EMBEDDING_DEPLOYMENT_NAME,
        )
    
    def connect(self):
        """Connect to Weaviate instance."""
        try:
            self.client = weaviate.connect_to_local(
                host="localhost",
                port=8080
            )
            print(f"✓ Connected to Weaviate at {config.WEAVIATE_URL}")
            return True
        except Exception as e:
            print(f"✗ Failed to connect to Weaviate: {str(e)}")
            return False
    
    def create_collection(self, delete_existing: bool = False):
        """
        Create a new collection in Weaviate.
        
        Args:
            delete_existing: If True, delete existing collection before creating
        """
        try:
            # Delete existing collection if requested
            if delete_existing and self.client.collections.exists(self.collection_name):
                self.client.collections.delete(self.collection_name)
                print(f"✓ Deleted existing collection: {self.collection_name}")
            
            # Create collection if it doesn't exist
            if not self.client.collections.exists(self.collection_name):
                self.client.collections.create(
                    name=self.collection_name,
                    vectorizer_config=Configure.Vectorizer.none(),
                    properties=[
                        Property(name="text", data_type=DataType.TEXT),
                        Property(name="source", data_type=DataType.TEXT),
                        Property(name="chunk_id", data_type=DataType.INT),
                        Property(name="chunk_size", data_type=DataType.INT),
                    ]
                )
                print(f"✓ Created collection: {self.collection_name}")
            else:
                print(f"✓ Collection already exists: {self.collection_name}")
        except Exception as e:
            print(f"✗ Error creating collection: {str(e)}")
            raise
    
    def initialize_vector_store(self):
        """Initialize LangChain vector store with Weaviate."""
        try:
            self.vector_store = WeaviateVectorStore(
                client=self.client,
                index_name=self.collection_name,
                text_key="text",
                embedding=self.embeddings
            )
            print(f"✓ Initialized vector store for collection: {self.collection_name}")
        except Exception as e:
            print(f"✗ Error initializing vector store: {str(e)}")
            raise
    
    def index_documents(self, documents: List[Document], batch_size: int = 100) -> List[str]:
        """
        Index documents into Weaviate with embeddings.
        
        Args:
            documents: List of Document objects to index
            batch_size: Number of documents to process in each batch
            
        Returns:
            List of document IDs
        """
        if not self.vector_store:
            raise ValueError("Vector store not initialized. Call initialize_vector_store() first.")
        
        try:
            print(f"Indexing {len(documents)} documents...")
            
            # Add documents in batches
            doc_ids = []
            for i in range(0, len(documents), batch_size):
                batch = documents[i:i + batch_size]
                batch_ids = self.vector_store.add_documents(batch)
                doc_ids.extend(batch_ids)
                print(f"  Indexed batch {i//batch_size + 1}: {len(batch)} documents")
            
            print(f"✓ Successfully indexed {len(doc_ids)} documents")
            return doc_ids
        except Exception as e:
            print(f"✗ Error indexing documents: {str(e)}")
            raise
    
    def get_retriever(self, search_type: str = "similarity", k: int = 4, **kwargs):
        """
        Get a retriever for querying the vector store.
        
        Args:
            search_type: Type of search ("similarity", "mmr", "similarity_score_threshold")
            k: Number of documents to retrieve
            **kwargs: Additional arguments for the retriever
            
        Returns:
            VectorStoreRetriever instance
        """
        if not self.vector_store:
            raise ValueError("Vector store not initialized. Call initialize_vector_store() first.")
        
        search_kwargs = {"k": k}
        search_kwargs.update(kwargs)
        
        return self.vector_store.as_retriever(
            search_type=search_type,
            search_kwargs=search_kwargs
        )
    
    def similarity_search(self, query: str, k: int = 4) -> List[Document]:
        """
        Perform similarity search.
        
        Args:
            query: Search query
            k: Number of results to return
            
        Returns:
            List of similar documents
        """
        if not self.vector_store:
            raise ValueError("Vector store not initialized. Call initialize_vector_store() first.")
        
        return self.vector_store.similarity_search(query, k=k)
    
    def get_collection_stats(self) -> dict:
        """
        Get statistics about the collection.
        
        Returns:
            Dictionary with collection statistics
        """
        try:
            collection = self.client.collections.get(self.collection_name)
            response = collection.aggregate.over_all(total_count=True)
            
            stats = {
                "collection_name": self.collection_name,
                "total_objects": response.total_count
            }
            return stats
        except Exception as e:
            print(f"✗ Error getting collection stats: {str(e)}")
            return {}
    
    def close(self):
        """Close Weaviate connection."""
        if self.client:
            self.client.close()
            print("✓ Closed Weaviate connection")
