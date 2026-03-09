# DomainMind: Local LLM with RAG on Your Own Documents

DomainMind is a RAG (Retrieval-Augmented Generation) system that lets you chat with your own documents using a local LLM. Upload your PDFs, create a knowledge base, and ask questions!

---

## 🚀 Quick Start

### Step 1: Install Prerequisites

**1. Install Python 3.10+**
- Download from [python.org](https://www.python.org/downloads/)

**2. Install Ollama**
- Download from [ollama.com](https://ollama.com/)
- After installation, pull the model:
```powershell
ollama pull qwen3:8b
```

**3. Clone/Download this project**
```powershell
cd f:\projectss\personal\DomainMind-master
```

---

### Step 2: Setup Python Environment

```powershell
# Create virtual environment
python -m venv .venv

# Activate it (PowerShell)
.\.venv\Scripts\Activate.ps1

# Install dependencies
pip install -r requirements.txt
```

---

### Step 3: Add Your Own Documents

**Option A: Use the sample document (for testing)**
- The project includes a sample PDF in `data/sample/`
- Skip to Step 4 if you want to test with the sample first

**Option B: Add your own PDFs**
1. Place your PDF files in `data/sample/` folder (or create a new folder)
2. Open `create_vectordb.py` and update the path:
```python
pdf_loader = PDFLoad(dir="data/sample", chunk_size=1500, chunk_overlap=50)
# Change "data/sample" to your folder path if different
```
3. Update the output path (optional):
```python
vector_db.create_vectorstore(split_docs, persist_directory="data/sampledoc_vectordb")
# Change "data/sampledoc_vectordb" to your preferred name
```

---

### Step 4: Create Vector Database

```powershell
python create_vectordb.py
```

**What this does:**
- Loads all PDFs from your specified folder
- Splits them into chunks (1500 characters each)
- Creates embeddings using `intfloat/e5-base-v2` model
- Saves to ChromaDB vector database

**Note:** First run downloads the embedding model (~500MB) - this may take a few minutes.

---

### Step 5: Configure the App

**Update the vector database path** (if you changed it in Step 3):

Open `DomainMind/RetrieverConfig.py`:
```python
vectordb.load_vectorstore(persist_directory="data/sampledoc_vectordb")
# Change to match your vector database path
```

**Optional: Change LLM model** (if you want a different model):

Open `DomainMind/LLMConfig.py`:
```python
llm = ChatOllama(model="qwen3:8b", base_url="http://localhost:11434", streaming=True)
# Change "qwen3:8b" to your preferred model (e.g., "llama3:8b")
# Don't forget: ollama pull <model-name> first!
```

---

### Step 6: Run the App

**Option A: Using the batch file (easiest)**
- Double-click `run.bat`

**Option B: Using PowerShell**
```powershell
.\.venv\Scripts\python.exe main.py
```

**Option C: One-line command**
```powershell
Set-Location "F:\projectss\personal\DomainMind-master"; .\.venv\Scripts\python.exe main.py
```

The app will open at **http://127.0.0.1:7860** (or another port if 7860 is busy).

---

## 📝 Using the App

1. **Open** http://127.0.0.1:7860 in your browser
2. **Ask questions** about your documents
3. **Get answers** based on your knowledge base!

**Example questions:**
- "What is [topic from your documents]?"
- "Explain [concept]"
- "Summarize [section]"

---

## 🔧 Customization Guide

### Change Document Chunk Size

In `create_vectordb.py`:
```python
pdf_loader = PDFLoad(dir="data/sample", chunk_size=2000, chunk_overlap=100)
# chunk_size: characters per chunk (default: 1500)
# chunk_overlap: overlap between chunks (default: 50)
```

**When to change:**
- **Larger chunks** (2000-3000): Better for long-form content, fewer chunks
- **Smaller chunks** (500-1000): Better for precise retrieval, more chunks

### Change Number of Retrieved Documents

In `DomainMind/RetrieverConfig.py`:
```python
retriever = vectordb.create_retriever(k=5)  # Default is 5
# Increase k for more context (slower but more comprehensive)
# Decrease k for faster responses (less context)
```

### Change the Prompt

Edit `prompts/main_v1.txt` to customize how the LLM responds:
```
You are a helpful assistant. Answer questions using the context provided...
```

### Add More Document Types

Currently supports PDFs. To add other formats, modify `DomainMind/DataLoad.py`:
- Add support for `.docx`, `.txt`, `.md` files
- Use appropriate LangChain loaders (e.g., `UnstructuredWordDocumentLoader`)

---

## 📁 Project Structure

```
DomainMind-master/
├── main.py                    # Run this to start the app
├── create_vectordb.py          # Create vector DB from PDFs
├── run.bat / run.ps1          # Quick launch scripts
│
├── DomainMind/                # Core code
│   ├── Interface.py           # Gradio web UI
│   ├── RAGChain.py            # Main RAG pipeline
│   ├── RetrieverConfig.py     # Vector DB configuration
│   ├── LLMConfig.py           # LLM settings
│   ├── VectorDB.py            # Vector database management
│   └── DataLoad.py            # PDF loading & chunking
│
├── data/                      # Your documents go here
│   ├── sample/                # Put PDFs here
│   └── sampledoc_vectordb/    # Generated vector database
│
└── prompts/                   # Prompt templates
    └── main_v1.txt            # Main RAG prompt
```

---

## 🐛 Troubleshooting

| Problem | Solution |
|---------|----------|
| **"Connection refused" to Ollama** | Make sure Ollama is running: `ollama list` |
| **"Vector DB not found"** | Run `python create_vectordb.py` first |
| **"qwen3:8b not found"** | Run `ollama pull qwen3:8b` |
| **Import errors** | Activate venv: `.\.venv\Scripts\Activate.ps1` then `pip install -r requirements.txt` |
| **Port already in use** | Check terminal output for the actual URL (might be 7861, 7862, etc.) |
| **App says "I don't know"** | Check that your vector DB was created successfully and path in `RetrieverConfig.py` is correct |
| **Second question gives error** | Make sure you're using the latest code (history handling was fixed) |

---

## 💡 Tips

1. **First run is slow** - The embedding model downloads on first use (~500MB)
2. **More documents = better answers** - Add multiple PDFs for comprehensive knowledge
3. **Chunk size matters** - Experiment with different sizes for your document type
4. **Keep Ollama running** - The LLM runs through Ollama, keep it active
5. **Check your documents** - Make sure PDFs are readable (not scanned images without OCR)

---

## 🎯 Example: Adding Your Own Documents

**Scenario:** You want to add your company's documentation PDFs.

1. **Create folder:**
```powershell
mkdir data\company_docs
```

2. **Copy PDFs:**
```powershell
copy "C:\Documents\*.pdf" data\company_docs\
```

3. **Update create_vectordb.py:**
```python
pdf_loader = PDFLoad(dir="data/company_docs", chunk_size=1500, chunk_overlap=50)
vector_db.create_vectorstore(split_docs, persist_directory="data/company_vectordb")
```

4. **Create vector DB:**
```powershell
python create_vectordb.py
```

5. **Update RetrieverConfig.py:**
```python
vectordb.load_vectorstore(persist_directory="data/company_vectordb")
```

6. **Run the app:**
```powershell
python main.py
```

7. **Ask questions** about your company docs!

---

## 📚 How It Works

1. **Document Processing**: PDFs → Text chunks → Embeddings → Vector DB
2. **Question Processing**: User question → Multiple query variations → Semantic search
3. **Answer Generation**: Retrieved context + Question → LLM → Answer

---

## 🛑 Stopping the App

Press **Ctrl + C** in the terminal where the app is running.

---

## 📖 Learn More

- **RAG Paper**: [Retrieval-Augmented Generation](https://arxiv.org/abs/2005.11401)
- **ChromaDB**: [Documentation](https://docs.trychroma.com/)
- **LangChain**: [Documentation](https://python.langchain.com/)
- **Ollama**: [Documentation](https://ollama.com/)

---

## ⚙️ Requirements

- Python 3.10+ (works with 3.10, 3.11, 3.12, 3.13)
- Ollama with qwen3:8b model (or compatible model)
- ~2GB RAM for embeddings
- ~6GB disk space for models and vector DB

---

**Ready to chat with your documents? Follow the steps above and you'll be up and running in minutes!** 🚀
