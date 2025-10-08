"""Advanced RAG engine using LangChain with multiple retrieval strategies."""

from typing import List, Dict, Any, Optional
from langchain_openai import AzureChatOpenAI
from langchain.chains import RetrievalQA
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains.retrieval import create_retrieval_chain
from langchain.chains.history_aware_retriever import create_history_aware_retriever
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
import config


class AdvancedRAGEngine:
    """Advanced RAG engine with multiple retrieval strategies and prompt engineering."""
    
    def __init__(self, weaviate_manager):
        """
        Initialize the RAG engine.
        
        Args:
            weaviate_manager: WeaviateManager instance
        """
        self.weaviate_manager = weaviate_manager
        self.llm = self._initialize_llm()
        self.chat_history = []
    
    def _initialize_llm(self) -> AzureChatOpenAI:
        """
        Initialize Azure OpenAI LLM.
        
        Returns:
            AzureChatOpenAI instance
        """
        return AzureChatOpenAI(
            azure_endpoint=config.AZURE_OPENAI_ENDPOINT,
            api_key=config.AZURE_OPENAI_API_KEY,
            api_version=config.AZURE_OPENAI_API_VERSION,
            azure_deployment=config.AZURE_OPENAI_CHAT_DEPLOYMENT_NAME,
            temperature=config.AZURE_OPENAI_TEMPERATURE,
        )
    
    def create_basic_rag_chain(self, k: int = 4):
        """
        Create a basic RAG chain with custom prompt.
        
        Args:
            k: Number of documents to retrieve
            
        Returns:
            RAG chain
        """
        # Get retriever
        retriever = self.weaviate_manager.get_retriever(
            search_type="similarity",
            k=k
        )
        
        # Custom prompt template
        template = """You are an AI assistant helping users answer questions based on provided context.
Use the following pieces of context to answer the question at the end.
If you don't know the answer based on the context, just say that you don't know, don't try to make up an answer.
Always cite which part of the context you used to answer the question.

Context:
{context}

Question: {question}

Helpful Answer:"""
        
        prompt = ChatPromptTemplate.from_template(template)
        
        # Create chain
        chain = (
            {"context": retriever, "question": RunnablePassthrough()}
            | prompt
            | self.llm
            | StrOutputParser()
        )
        
        return chain
    
    def create_conversational_rag_chain(self, k: int = 4):
        """
        Create a conversational RAG chain with chat history.
        
        Args:
            k: Number of documents to retrieve
            
        Returns:
            Conversational RAG chain
        """
        # Get base retriever
        retriever = self.weaviate_manager.get_retriever(
            search_type="similarity",
            k=k
        )
        
        # Contextualize question prompt
        contextualize_q_system_prompt = """Given a chat history and the latest user question \
which might reference context in the chat history, formulate a standalone question \
which can be understood without the chat history. Do NOT answer the question, \
just reformulate it if needed and otherwise return it as is."""
        
        contextualize_q_prompt = ChatPromptTemplate.from_messages([
            ("system", contextualize_q_system_prompt),
            MessagesPlaceholder("chat_history"),
            ("human", "{input}"),
        ])
        
        # Create history-aware retriever
        history_aware_retriever = create_history_aware_retriever(
            self.llm, retriever, contextualize_q_prompt
        )
        
        # Answer question prompt
        qa_system_prompt = """You are an AI assistant for question-answering tasks. \
Use the following pieces of retrieved context to answer the question. \
If you don't know the answer, just say that you don't know. \
Use three sentences maximum and keep the answer concise.

Context:
{context}"""
        
        qa_prompt = ChatPromptTemplate.from_messages([
            ("system", qa_system_prompt),
            MessagesPlaceholder("chat_history"),
            ("human", "{input}"),
        ])
        
        # Create question answer chain
        question_answer_chain = create_stuff_documents_chain(self.llm, qa_prompt)
        
        # Create retrieval chain
        rag_chain = create_retrieval_chain(history_aware_retriever, question_answer_chain)
        
        return rag_chain
    
    def create_mmr_rag_chain(self, k: int = 4, fetch_k: int = 20, lambda_mult: float = 0.5):
        """
        Create a RAG chain using Maximum Marginal Relevance (MMR) for diverse results.
        
        Args:
            k: Number of documents to return
            fetch_k: Number of documents to fetch before MMR
            lambda_mult: Diversity parameter (0=max diversity, 1=max relevance)
            
        Returns:
            MMR-based RAG chain
        """
        # Get MMR retriever
        retriever = self.weaviate_manager.get_retriever(
            search_type="mmr",
            k=k,
            fetch_k=fetch_k,
            lambda_mult=lambda_mult
        )
        
        # Custom prompt for diverse sources
        template = """You are an AI assistant that provides comprehensive answers by synthesizing information from diverse sources.
Use the following pieces of context to answer the question. The context has been selected to provide diverse perspectives.
Synthesize the information and provide a well-rounded answer.

Context:
{context}

Question: {question}

Comprehensive Answer:"""
        
        prompt = ChatPromptTemplate.from_template(template)
        
        # Create chain
        chain = (
            {"context": retriever, "question": RunnablePassthrough()}
            | prompt
            | self.llm
            | StrOutputParser()
        )
        
        return chain
    
    def query(self, question: str, mode: str = "basic", k: int = 4, **kwargs) -> Dict[str, Any]:
        """
        Query the RAG system.
        
        Args:
            question: User question
            mode: RAG mode ("basic", "conversational", "mmr")
            k: Number of documents to retrieve
            **kwargs: Additional arguments for specific modes
            
        Returns:
            Dictionary with answer and metadata
        """
        try:
            if mode == "basic":
                chain = self.create_basic_rag_chain(k=k)
                answer = chain.invoke(question)
                
                # Get source documents
                retriever = self.weaviate_manager.get_retriever(search_type="similarity", k=k)
                source_docs = retriever.get_relevant_documents(question)
                
                return {
                    "answer": answer,
                    "source_documents": source_docs,
                    "mode": mode
                }
            
            elif mode == "conversational":
                chain = self.create_conversational_rag_chain(k=k)
                result = chain.invoke({
                    "input": question,
                    "chat_history": self.chat_history
                })
                
                # Update chat history
                self.chat_history.append(HumanMessage(content=question))
                self.chat_history.append(AIMessage(content=result["answer"]))
                
                return {
                    "answer": result["answer"],
                    "source_documents": result.get("context", []),
                    "mode": mode,
                    "chat_history_length": len(self.chat_history)
                }
            
            elif mode == "mmr":
                fetch_k = kwargs.get("fetch_k", 20)
                lambda_mult = kwargs.get("lambda_mult", 0.5)
                
                chain = self.create_mmr_rag_chain(k=k, fetch_k=fetch_k, lambda_mult=lambda_mult)
                answer = chain.invoke(question)
                
                # Get source documents
                retriever = self.weaviate_manager.get_retriever(
                    search_type="mmr",
                    k=k,
                    fetch_k=fetch_k,
                    lambda_mult=lambda_mult
                )
                source_docs = retriever.get_relevant_documents(question)
                
                return {
                    "answer": answer,
                    "source_documents": source_docs,
                    "mode": mode,
                    "mmr_params": {
                        "fetch_k": fetch_k,
                        "lambda_mult": lambda_mult
                    }
                }
            
            else:
                raise ValueError(f"Unknown mode: {mode}. Choose from 'basic', 'conversational', or 'mmr'")
        
        except Exception as e:
            return {
                "error": str(e),
                "answer": None,
                "source_documents": []
            }
    
    def clear_chat_history(self):
        """Clear the chat history for conversational mode."""
        self.chat_history = []
        print("✓ Chat history cleared")
    
    def get_chat_history(self) -> List:
        """Get the current chat history."""
        return self.chat_history
    
    def format_response(self, result: Dict[str, Any], show_sources: bool = True) -> str:
        """
        Format the RAG response for display.
        
        Args:
            result: Result dictionary from query()
            show_sources: Whether to show source documents
            
        Returns:
            Formatted response string
        """
        if "error" in result:
            return f"❌ Error: {result['error']}"
        
        output = []
        output.append(f"\n{'='*80}")
        output.append(f"Mode: {result.get('mode', 'unknown').upper()}")
        output.append(f"{'='*80}\n")
        output.append(f"Answer:\n{result['answer']}\n")
        
        if show_sources and result.get('source_documents'):
            output.append(f"\n{'-'*80}")
            output.append(f"Sources ({len(result['source_documents'])} documents):")
            output.append(f"{'-'*80}")
            
            for i, doc in enumerate(result['source_documents'], 1):
                source = doc.metadata.get('source', 'Unknown')
                chunk_id = doc.metadata.get('chunk_id', 'N/A')
                preview = doc.page_content[:200] + "..." if len(doc.page_content) > 200 else doc.page_content
                
                output.append(f"\n[{i}] Source: {source} (Chunk {chunk_id})")
                output.append(f"    Preview: {preview}\n")
        
        return "\n".join(output)
