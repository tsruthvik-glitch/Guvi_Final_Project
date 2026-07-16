# 📄 Intelligent Document Assistant

## AI-Powered Document Q&A using Retrieval-Augmented Generation (RAG)

An enterprise-grade document assistant that allows users to upload PDF documents and ask natural language questions. The system retrieves relevant document sections and generates context-aware answers using Large Language Models.

---

## 🏗️ Architecture

```
User → Streamlit UI → Document Ingestion → Text Extraction → Chunking
                                                                  ↓
User Query → Embedding → FAISS Similarity Search → Retrieval & Ranking
                                                                  ↓
                                              Prompt Construction → LLM → Answer
```

### Pipeline Modes

| Mode | Description | Best For |
|------|-------------|----------|
| **LangChain** | Standard RAG with retrieval + generation | General Q&A |
| **LangGraph** | Self-corrective RAG with document grading & hallucination checking | High-accuracy needs |
| **CrewAI** | Multi-agent system (Researcher → Writer → Reviewer) | Complex analysis |

---

## 🚀 Quick Start

### Prerequisites

- Python 3.10+
- pip

### Installation

```bash
# Clone the repository
git clone <repository-url>
cd rag-document-assistant

# Create virtual environment
python -m venv venv

# Activate virtual environment
# Windows:
venv\Scripts\activate
# Linux/Mac:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### Configuration

```bash
# Copy environment template
cp .env.example .env

# Edit .env with your settings (optional - works without API keys)
```

### Run the Application

```bash
streamlit run app.py
```

The application will open at `http://localhost:8501`.

---

## 📖 Usage Guide

### 1. Upload Documents

- Click the **📁 Document Upload** section in the sidebar
- Upload one or more PDF files
- Click **🚀 Process Documents** to start the ingestion pipeline

### 2. Configure Settings

- **LLM Backend**: Choose between HuggingFace (free, local), OpenAI, or Google Gemini
- **Chunk Size**: Select 256, 512, or 1024 characters
- **Chunk Overlap**: Select 50, 100, or 200 characters
- **Top-K Retrieval**: Number of chunks to retrieve (1-20)
- **Pipeline Mode**: LangChain, LangGraph, or CrewAI

### 3. Ask Questions

- Type your question in the chat input
- The system will retrieve relevant chunks and generate an answer
- View source documents in the expandable **📚 Source Documents** section
- Performance metrics are shown below each answer

---

## 🏛️ Project Structure

```
rag-document-assistant/
├── app.py                          # Streamlit application
├── config.py                       # Central configuration
├── requirements.txt                # Python dependencies
├── .env.example                    # Environment variable template
│
├── src/                            # Core source code
│   ├── document_loader.py          # PDF ingestion & text extraction
│   ├── text_preprocessor.py        # Text cleaning & preprocessing
│   ├── chunker.py                  # Document chunking strategies
│   ├── embeddings.py               # Embedding model management
│   ├── vector_store.py             # FAISS vector store operations
│   ├── retriever.py                # Retrieval pipeline with ranking
│   ├── generator.py                # LLM answer generation
│   ├── prompt_templates.py         # Prompt engineering templates
│   ├── rag_chain.py                # LangChain RAG chain
│   ├── rag_graph.py                # LangGraph RAG workflow
│   ├── crew.py                     # CrewAI document analysis crew
│   └── observability.py            # Langfuse integration
│
├── utils/                          # Utility modules
│   └── helpers.py                  # Common helper functions
│
├── data/                           # Data directory
│   ├── raw/                        # Uploaded PDFs
│   ├── processed/                  # Extracted text
│   └── vectorstore/                # FAISS index files
│
├── notebooks/                      # Jupyter notebooks
│   └── rag_pipeline_demo.ipynb     # Complete RAG pipeline walkthrough
│
├── evaluation/                     # Evaluation framework
│   ├── evaluator.py                # Response quality metrics
│   └── chunk_size_comparison.py    # Chunk size experiment
│
├── docs/                           # Documentation
│   ├── architecture_diagram.md     # Architecture diagrams
│   └── evaluation_report.md        # Evaluation results
│
└── tests/                          # Unit tests
    ├── test_chunker.py
    ├── test_retriever.py
    └── test_generator.py
```

---

## ⚙️ Technology Stack

| Component | Technology | Purpose |
|-----------|-----------|---------|
| Vector Database | FAISS | Fast similarity search |
| Embeddings | sentence-transformers/all-MiniLM-L6-v2 | Text-to-vector conversion |
| LLM (Free) | google/flan-t5-base | Local answer generation |
| LLM (Premium) | OpenAI GPT / Google Gemini | API-based generation |
| Orchestration | LangChain + LangGraph | Pipeline management |
| Multi-Agent | CrewAI | Complex analysis |
| Observability | Langfuse | Pipeline tracing |
| PDF Extraction | PyMuPDF (fitz) | Text extraction |
| UI | Streamlit | Web interface |

---

## 🧪 Running Tests

```bash
# Run all tests
python -m pytest tests/ -v

# Run specific test file
python -m pytest tests/test_chunker.py -v

# Run with coverage
python -m pytest tests/ -v --cov=src
```

---

## 📊 Evaluation

### Run Chunk Size Comparison

```python
from evaluation.chunk_size_comparison import compare_chunk_sizes

df = compare_chunk_sizes(
    documents=your_documents,
    test_queries=["What is the revenue?", "Describe the strategy"],
    chunk_sizes=[256, 512, 1024],
)
print(df)
```

### Evaluation Metrics

| Metric | Description |
|--------|-------------|
| Context Relevance | Cosine similarity between query and retrieved chunks |
| Answer Groundedness | Term overlap between answer and source context |
| Response Completeness | Semantic similarity between query and answer |
| Latency | End-to-end pipeline execution time |

---

## 🔑 API Keys (Optional)

The application works out of the box with the free HuggingFace model. For better quality answers, you can provide API keys:

### OpenAI
1. Get an API key from [OpenAI Platform](https://platform.openai.com/api-keys)
2. Enter in the sidebar or add to `.env`: `OPENAI_API_KEY=sk-...`

### Google Gemini
1. Get an API key from [Google AI Studio](https://aistudio.google.com/app/apikey)
2. Enter in the sidebar or add to `.env`: `GOOGLE_API_KEY=AI...`

### Langfuse (Observability)
1. Sign up at [Langfuse Cloud](https://langfuse.com) or self-host
2. Add keys to `.env`: `LANGFUSE_PUBLIC_KEY=...` and `LANGFUSE_SECRET_KEY=...`

---

## 📝 License

This project is created for educational purposes as part of a Generative AI project.

---

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Run tests: `python -m pytest tests/ -v`
5. Submit a pull request
