# Advanced RAG System with Weaviate and Azure OpenAI

A production-ready Retrieval-Augmented Generation (RAG) application built with LangChain, Weaviate vector database, and Azure OpenAI. Features advanced retrieval strategies including conversational RAG and Maximum Marginal Relevance (MMR).

## 🌟 Features

- **Multiple Retrieval Strategies**:
  - Basic similarity search
  - Conversational RAG with chat history
  - MMR (Maximum Marginal Relevance) for diverse results

- **Advanced Document Processing**:
  - Overlapping chunking for better context preservation
  - Support for multiple file formats (TXT, PDF, DOCX)
  - Batch processing for directories

- **Vector Database**:
  - Weaviate integration for efficient similarity search
  - Azure OpenAI embeddings (text-embedding-3-large)

- **LLM Integration**:
  - Azure OpenAI GPT-4.1-mini for answer generation
  - Custom prompt engineering for better responses
  - Source citation and metadata tracking

## 📋 Prerequisites

- Python 3.8+
- Docker with Weaviate running on `localhost:8080`
- Azure OpenAI API access

## 🚀 Installation

1. **Navigate to the project directory**:
   ```bash
   cd d:\democode\rag_app
   ```

2. **Create a virtual environment** (recommended):
   ```bash
   python -m venv venv
   venv\Scripts\activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Configure environment variables**:
   - Copy `.env.example` to `.env`:
     ```bash
     copy .env.example .env
     ```
   - Edit `.env` and add your Azure OpenAI credentials:
     ```
     AZURE_OPENAI_ENDPOINT=your_azure_openai_endpoint
     AZURE_OPENAI_API_KEY=your_api_key
     AZURE_OPENAI_CHAT_DEPLOYMENT_NAME=your_chat_deployment
     AZURE_OPENAI_EMBEDDING_DEPLOYMENT_NAME=your_embedding_deployment
     ```

5. **Verify Weaviate is running**:
   ```bash
   docker ps
   ```
   You should see the Weaviate container running on port 8080.

## 🎯 Usage

### Running the Application

```bash
python main.py
```

### Main Menu Options

1. **Index a document file**: Upload and index a single document (TXT, PDF, DOCX)
2. **Index all documents in a directory**: Batch process all supported files in a folder
3. **Query (Basic RAG)**: Simple question-answering with source citations
4. **Query (Conversational RAG)**: Context-aware queries with chat history
5. **Query (MMR)**: Diverse results using Maximum Marginal Relevance
6. **View collection statistics**: Check indexed document count
7. **Clear chat history**: Reset conversational context
8. **Exit**: Close connections and quit

### Example Workflow

1. Start the application:
   ```bash
   python main.py
   ```

2. Index your documents:
   - Choose option `1` or `2`
   - Provide the file/directory path
   - Wait for indexing to complete

3. Ask questions:
   - Choose option `3`, `4`, or `5` depending on your needs
   - Enter your question
   - Configure retrieval parameters (k, fetch_k, lambda_mult)
   - View the answer with source citations

## 📁 Project Structure

```
rag_app/
├── main.py                 # Main application with CLI interface
├── config.py              # Configuration (Azure credentials, Weaviate settings)
├── document_loader.py     # Document loading and chunking
├── weaviate_store.py      # Weaviate vector store management
├── rag_engine.py          # Advanced RAG engine with multiple strategies
├── requirements.txt       # Python dependencies
├── README.md             # This file
└── sample_documents/     # Place your documents here (optional)
```

## 🔧 Configuration

All configuration is in `config.py`:

### Azure OpenAI Settings
- **Endpoint**: `https://hlasdemoapillm.openai.azure.com/`
- **Chat Model**: `gpt-4.1-mini`
- **Embedding Model**: `text-embedding-3-large`
- **Temperature**: `0.2`

### Weaviate Settings
- **URL**: `http://localhost:8080`
- **Collection**: `DocumentChunks`

### Chunking Settings
- **Chunk Size**: `1000` characters
- **Chunk Overlap**: `200` characters

## 🧠 Advanced Features

### 1. Overlapping Chunking
Documents are split into chunks with configurable overlap to preserve context across chunk boundaries.

### 2. Conversational RAG
Maintains chat history to handle follow-up questions and context-dependent queries.

### 3. MMR (Maximum Marginal Relevance)
Balances relevance and diversity in retrieved documents to provide comprehensive answers.

### 4. Custom Prompt Engineering
Tailored prompts for different retrieval strategies to optimize answer quality.

### 5. Source Citation
All answers include references to source documents and chunk IDs for verification.

## 📊 Supported File Formats

- **Text files**: `.txt`
- **PDF documents**: `.pdf`
- **Word documents**: `.docx`, `.doc`

## 🛠️ Troubleshooting

### Weaviate Connection Error
- Ensure Weaviate is running: `docker ps`
- Check if port 8080 is accessible
- Restart Weaviate if needed: `docker restart weaviate`

### Import Errors
- Ensure all dependencies are installed: `pip install -r requirements.txt`
- Activate virtual environment if using one

### Azure OpenAI Errors
- Verify API key and endpoint in `config.py`
- Check deployment names match your Azure OpenAI setup
- Ensure API version is compatible

## 📝 Example Questions

After indexing documents, try these types of questions:

- **Basic**: "What is the main topic of the document?"
- **Specific**: "What are the key features mentioned?"
- **Conversational**: "Tell me more about that" (after a previous question)
- **Analytical**: "Compare the different approaches discussed"

## 🔒 Security Notes

- API credentials are hardcoded in `config.py` for demo purposes
- For production, use environment variables or Azure Key Vault
- Never commit sensitive credentials to version control

## 📚 Technologies Used

- **LangChain**: Advanced RAG orchestration
- **Weaviate**: Vector database
- **Azure OpenAI**: LLM and embeddings
- **Python**: Core application logic

## 🤝 Contributing

This is a demo application. Feel free to extend it with:
- Additional file format support
- More retrieval strategies
- Web interface (Streamlit/Gradio)
- API endpoints (FastAPI)
- Advanced filtering and metadata search

## 📄 License

This project is for demonstration purposes.

---

**Happy RAG-ing! 🚀**
