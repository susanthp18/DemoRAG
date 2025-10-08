# Quick Start Guide

## 🚀 Get Started in 3 Steps

### Step 1: Install Dependencies

```bash
cd d:\democode\rag_app
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

### Step 2: Verify Weaviate is Running

```bash
docker ps
```

You should see:
```
CONTAINER ID   IMAGE                                              STATUS
d1f050be23f5   cr.weaviate.io/semitechnologies/weaviate:1.33.0   Up About a minute
```

### Step 3: Run the Application

```bash
python main.py
```

## 📝 Quick Test Workflow

1. **Index Sample Documents**
   - Choose option `2` (Index all documents in a directory)
   - Enter path: `d:\democode\rag_app\sample_documents`
   - Wait for indexing to complete

2. **Ask a Question (Basic RAG)**
   - Choose option `3`
   - Example question: "What is machine learning?"
   - Press Enter to see the answer with sources

3. **Try Conversational RAG**
   - Choose option `4`
   - First question: "What are the types of AI?"
   - Follow-up: "Tell me more about the first type"
   - The system remembers context!

4. **Try MMR for Diverse Results**
   - Choose option `5`
   - Question: "What are the applications of AI?"
   - Use default parameters (k=4, fetch_k=20, lambda_mult=0.5)

## 🎯 Example Questions to Try

After indexing the sample documents:

- "What is the difference between supervised and unsupervised learning?"
- "What are the ethical considerations of AI?"
- "Explain overfitting and how to prevent it"
- "What is deep learning?"
- "What are the challenges in machine learning?"

## 🔧 Troubleshooting

**Error: "Failed to connect to Weaviate"**
- Make sure Weaviate container is running: `docker ps`
- If not running: `docker start weaviate`

**Error: "Module not found"**
- Make sure virtual environment is activated: `venv\Scripts\activate`
- Reinstall dependencies: `pip install -r requirements.txt`

**Error: Azure OpenAI API errors**
- Check credentials in `config.py`
- Verify your Azure OpenAI deployment names

## 📊 Understanding the Output

Each answer includes:
- **Mode**: The RAG strategy used (BASIC, CONVERSATIONAL, MMR)
- **Answer**: The generated response
- **Sources**: Referenced document chunks with previews
- **Metadata**: Chunk IDs and source files

## 🎓 Advanced Usage

### Custom Chunking
Edit `config.py`:
```python
CHUNK_SIZE = 1500  # Larger chunks
CHUNK_OVERLAP = 300  # More overlap
```

### Adjust Retrieval
When querying, you can specify:
- `k`: Number of documents to retrieve (default: 4)
- `fetch_k`: For MMR, documents to fetch before filtering (default: 20)
- `lambda_mult`: For MMR, diversity vs relevance (0-1, default: 0.5)

### Clear and Restart
To start fresh:
1. Choose option `7` to clear chat history
2. Restart the application to recreate the collection

---

**Need help? Check README.md for detailed documentation!**
