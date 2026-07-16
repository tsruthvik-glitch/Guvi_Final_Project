"""
Intelligent Document Assistant — Streamlit Application

A premium AI-powered document Q&A system using Retrieval-Augmented Generation (RAG).
Supports PDF upload, multiple pipeline modes, and configurable settings.
"""

import time
import logging
import streamlit as st
import numpy as np

from src.document_loader import DocumentLoader
from src.text_preprocessor import TextPreprocessor
from src.chunker import DocumentChunker
from src.embeddings import EmbeddingManager
from src.vector_store import VectorStoreManager
from src.retriever import DocumentRetriever
from src.generator import AnswerGenerator
from src.rag_chain import RAGChain
from src.rag_graph import RAGGraph
from src.crew import DocumentAnalysisCrew
from src.prompt_templates import PromptTemplates
from src.observability import MetricsCollector
from evaluation.evaluator import RAGEvaluator
import config

# ============================================
# Page Configuration
# ============================================
st.set_page_config(
    page_title="Intelligent Document Assistant",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============================================
# Custom CSS — Premium Dark Theme
# ============================================
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    /* Global Styles */
    .stApp {
        font-family: 'Inter', sans-serif;
    }

    /* Main Header */
    .main-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem 2.5rem;
        border-radius: 16px;
        margin-bottom: 2rem;
        box-shadow: 0 10px 40px rgba(102, 126, 234, 0.3);
    }

    .main-header h1 {
        color: white;
        font-size: 2rem;
        font-weight: 700;
        margin: 0;
        letter-spacing: -0.02em;
    }

    .main-header p {
        color: rgba(255, 255, 255, 0.85);
        font-size: 1rem;
        margin: 0.5rem 0 0 0;
        font-weight: 300;
    }

    /* Stat Cards */
    .stat-card {
        background: linear-gradient(135deg, rgba(102, 126, 234, 0.1), rgba(118, 75, 162, 0.1));
        border: 1px solid rgba(102, 126, 234, 0.2);
        border-radius: 12px;
        padding: 1.2rem;
        text-align: center;
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }

    .stat-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 25px rgba(102, 126, 234, 0.15);
    }

    .stat-number {
        font-size: 1.8rem;
        font-weight: 700;
        background: linear-gradient(135deg, #667eea, #764ba2);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
    }

    .stat-label {
        font-size: 0.8rem;
        color: #888;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-top: 0.3rem;
    }

    /* Chat Messages */
    .user-message {
        background: linear-gradient(135deg, #667eea, #764ba2);
        color: white;
        padding: 1rem 1.5rem;
        border-radius: 16px 16px 4px 16px;
        margin: 0.8rem 0;
        font-size: 0.95rem;
        line-height: 1.6;
        box-shadow: 0 4px 15px rgba(102, 126, 234, 0.3);
    }

    .assistant-message {
        background: rgba(255, 255, 255, 0.05);
        border: 1px solid rgba(255, 255, 255, 0.1);
        padding: 1rem 1.5rem;
        border-radius: 16px 16px 16px 4px;
        margin: 0.8rem 0;
        font-size: 0.95rem;
        line-height: 1.6;
        backdrop-filter: blur(10px);
    }

    /* Source Badge */
    .source-badge {
        display: inline-block;
        background: linear-gradient(135deg, rgba(102, 126, 234, 0.15), rgba(118, 75, 162, 0.15));
        border: 1px solid rgba(102, 126, 234, 0.3);
        color: #667eea;
        padding: 0.25rem 0.75rem;
        border-radius: 20px;
        font-size: 0.75rem;
        font-weight: 500;
        margin: 0.2rem;
    }

    /* Pipeline Badge */
    .pipeline-badge {
        display: inline-block;
        padding: 0.3rem 0.8rem;
        border-radius: 20px;
        font-size: 0.75rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }

    .pipeline-langchain {
        background: rgba(46, 204, 113, 0.15);
        color: #2ecc71;
        border: 1px solid rgba(46, 204, 113, 0.3);
    }

    .pipeline-langgraph {
        background: rgba(52, 152, 219, 0.15);
        color: #3498db;
        border: 1px solid rgba(52, 152, 219, 0.3);
    }

    .pipeline-crewai {
        background: rgba(231, 76, 60, 0.15);
        color: #e74c3c;
        border: 1px solid rgba(231, 76, 60, 0.3);
    }

    /* Status Indicator */
    .status-dot {
        display: inline-block;
        width: 8px;
        height: 8px;
        border-radius: 50%;
        margin-right: 6px;
        animation: pulse 2s infinite;
    }

    .status-ready { background: #2ecc71; }
    .status-processing { background: #f39c12; }
    .status-error { background: #e74c3c; }

    @keyframes pulse {
        0%, 100% { opacity: 1; }
        50% { opacity: 0.5; }
    }

    /* Info Card */
    .info-card {
        background: rgba(255, 255, 255, 0.03);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 12px;
        padding: 1.5rem;
        margin: 1rem 0;
        backdrop-filter: blur(10px);
    }

    /* Sidebar Enhancements */
    .sidebar-section {
        background: rgba(255, 255, 255, 0.03);
        border-radius: 10px;
        padding: 1rem;
        margin: 0.5rem 0;
        border: 1px solid rgba(255, 255, 255, 0.06);
    }

    /* Metric Display */
    .metric-row {
        display: flex;
        justify-content: space-between;
        padding: 0.4rem 0;
        border-bottom: 1px solid rgba(255, 255, 255, 0.05);
        font-size: 0.85rem;
    }

    .metric-label { color: #aaa; }
    .metric-value { font-weight: 600; color: #667eea; }

    /* Hide streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}

    /* Scrollbar */
    ::-webkit-scrollbar { width: 6px; }
    ::-webkit-scrollbar-track { background: transparent; }
    ::-webkit-scrollbar-thumb { background: rgba(102, 126, 234, 0.3); border-radius: 3px; }
    ::-webkit-scrollbar-thumb:hover { background: rgba(102, 126, 234, 0.5); }
</style>
""", unsafe_allow_html=True)


# ============================================
# Session State Initialization
# ============================================
def init_session_state():
    """Initialize all session state variables."""
    defaults = {
        "messages": [],
        "documents_loaded": False,
        "vector_store_ready": False,
        "total_chunks": 0,
        "total_pages": 0,
        "uploaded_files": [],
        "processing_complete": False,
        "embedding_manager": None,
        "vector_store": None,
        "rag_chain": None,
        "rag_graph": None,
        "crew": None,
        "metrics_collector": MetricsCollector(),
        "evaluator": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


init_session_state()


# ============================================
# Sidebar
# ============================================
def render_sidebar():
    """Render the sidebar with configuration controls."""
    with st.sidebar:
        st.markdown("## ⚙️ Configuration")

        # --- Document Upload ---
        st.markdown("### 📁 Document Upload")
        uploaded_files = st.file_uploader(
            "Upload PDF documents",
            type=["pdf"],
            accept_multiple_files=True,
            help="Upload one or more PDF files to query.",
            key="pdf_uploader",
        )

        if uploaded_files:
            if st.button("🚀 Process Documents", use_container_width=True, type="primary"):
                process_documents(uploaded_files)

        # --- API Keys (Optional) ---
        st.markdown("---")
        st.markdown("### 🔑 LLM Configuration")

        llm_backend = st.selectbox(
            "LLM Backend",
            options=["HuggingFace (Free)", "OpenAI", "Google Gemini"],
            index=0,
            help="Select the LLM backend. HuggingFace is free and runs locally.",
        )

        api_key = ""
        if "OpenAI" in llm_backend:
            api_key = st.text_input(
                "OpenAI API Key",
                type="password",
                placeholder="sk-...",
            )
        elif "Google" in llm_backend:
            api_key = st.text_input(
                "Google API Key",
                type="password",
                placeholder="AI...",
            )

        # --- RAG Settings ---
        st.markdown("---")
        st.markdown("### 🎛️ RAG Settings")

        chunk_size = st.select_slider(
            "Chunk Size",
            options=[256, 512, 1024],
            value=512,
            help="Size of text chunks for document splitting.",
        )

        chunk_overlap = st.select_slider(
            "Chunk Overlap",
            options=[50, 100, 200],
            value=100,
            help="Overlap between consecutive chunks.",
        )

        top_k = st.slider(
            "Top-K Retrieval",
            min_value=1,
            max_value=20,
            value=5,
            help="Number of chunks to retrieve for each query.",
        )

        # --- Pipeline Mode ---
        st.markdown("---")
        st.markdown("### 🔄 Pipeline Mode")

        pipeline_mode = st.radio(
            "Select Pipeline",
            options=["LangChain", "LangGraph", "CrewAI"],
            index=0,
            help="LangChain: Standard RAG | LangGraph: Self-corrective RAG | CrewAI: Multi-agent",
        )

        pipeline_classes = {
            "LangChain": "pipeline-langchain",
            "LangGraph": "pipeline-langgraph",
            "CrewAI": "pipeline-crewai",
        }
        st.markdown(
            f'<span class="pipeline-badge {pipeline_classes[pipeline_mode]}">'
            f"● {pipeline_mode} Active</span>",
            unsafe_allow_html=True,
        )

        # --- Actions ---
        st.markdown("---")
        col1, col2 = st.columns(2)
        with col1:
            if st.button("🗑️ Clear Store", use_container_width=True):
                clear_vector_store()
        with col2:
            if st.button("🔄 Clear Chat", use_container_width=True):
                st.session_state.messages = []
                st.rerun()

        # --- System Status ---
        st.markdown("---")
        st.markdown("### 📊 System Status")

        if st.session_state.vector_store_ready:
            st.markdown(
                '<span class="status-dot status-ready"></span> Vector store ready',
                unsafe_allow_html=True,
            )
            vs = st.session_state.vector_store
            if vs:
                stats = vs.get_stats()
                st.markdown(f"**Vectors:** {stats.get('total_vectors', 0)}")
                st.markdown(f"**Documents:** {st.session_state.total_pages} pages")
                st.markdown(f"**Chunks:** {st.session_state.total_chunks}")
        else:
            st.markdown(
                '<span class="status-dot status-error"></span> No documents loaded',
                unsafe_allow_html=True,
            )

    return {
        "llm_backend": llm_backend,
        "api_key": api_key,
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
        "top_k": top_k,
        "pipeline_mode": pipeline_mode,
    }


# ============================================
# Document Processing
# ============================================
def process_documents(uploaded_files):
    """Process uploaded PDF documents through the RAG pipeline."""
    progress = st.sidebar.progress(0, text="Starting document processing...")

    try:
        # Step 1: Load documents
        progress.progress(10, text="📄 Extracting text from PDFs...")
        loader = DocumentLoader()
        all_pages = []

        for i, file in enumerate(uploaded_files):
            pages = loader.load_uploaded_file(file)
            all_pages.extend(pages)
            progress.progress(
                10 + int(20 * (i + 1) / len(uploaded_files)),
                text=f"📄 Loaded {file.name} ({len(pages)} pages)",
            )

        if not all_pages:
            st.sidebar.error("No text could be extracted from the uploaded files.")
            return

        # Step 2: Preprocess text
        progress.progress(35, text="🧹 Preprocessing text...")
        preprocessor = TextPreprocessor()
        preprocessed = preprocessor.preprocess_documents(all_pages)

        # Step 3: Chunk documents
        progress.progress(45, text="✂️ Chunking documents...")
        chunker = DocumentChunker(
            chunk_size=st.session_state.get("chunk_size", 512),
            chunk_overlap=st.session_state.get("chunk_overlap", 100),
        )
        chunks = chunker.chunk_documents(preprocessed)

        if not chunks:
            st.sidebar.error("No chunks were created. Documents may be empty.")
            return

        # Step 4: Generate embeddings
        progress.progress(55, text="🧮 Generating embeddings...")
        embedding_manager = EmbeddingManager(model_name=config.EMBEDDING_MODEL_NAME)
        embeddings = embedding_manager.embed_documents(chunks, show_progress=False)

        # Step 5: Create FAISS index
        progress.progress(80, text="📦 Building vector store...")
        vector_store = VectorStoreManager(dimension=embedding_manager.dimension)
        vector_store.create_index(embeddings, chunks)

        # Save to disk
        vector_store.save_index(config.VECTORSTORE_DIR)

        # Step 6: Update session state
        st.session_state.embedding_manager = embedding_manager
        st.session_state.vector_store = vector_store
        st.session_state.documents_loaded = True
        st.session_state.vector_store_ready = True
        st.session_state.total_chunks = len(chunks)
        st.session_state.total_pages = len(all_pages)
        st.session_state.uploaded_files = [f.name for f in uploaded_files]
        st.session_state.processing_complete = True
        st.session_state.evaluator = RAGEvaluator(embedding_manager=embedding_manager)

        progress.progress(100, text="✅ Processing complete!")
        st.sidebar.success(
            f"Processed {len(uploaded_files)} file(s): "
            f"{len(all_pages)} pages → {len(chunks)} chunks"
        )

    except Exception as e:
        st.sidebar.error(f"Processing failed: {str(e)}")
        logging.exception("Document processing error")


def clear_vector_store():
    """Clear the vector store and reset state."""
    if st.session_state.vector_store:
        st.session_state.vector_store.delete_index(config.VECTORSTORE_DIR)

    st.session_state.documents_loaded = False
    st.session_state.vector_store_ready = False
    st.session_state.vector_store = None
    st.session_state.embedding_manager = None
    st.session_state.rag_chain = None
    st.session_state.total_chunks = 0
    st.session_state.total_pages = 0
    st.session_state.messages = []
    st.rerun()


# ============================================
# Pipeline Execution
# ============================================
def get_or_create_pipeline(settings: dict):
    """Get or create the appropriate RAG pipeline based on settings."""
    em = st.session_state.embedding_manager
    vs = st.session_state.vector_store

    if not em or not vs or not vs.is_initialized:
        return None

    # Determine LLM backend
    backend_map = {
        "HuggingFace (Free)": "huggingface",
        "OpenAI": "openai",
        "Google Gemini": "google",
    }
    backend = backend_map.get(settings["llm_backend"], "huggingface")
    api_key = settings.get("api_key", "")

    generator = AnswerGenerator(
        backend=backend,
        api_key=api_key if api_key else None,
        temperature=config.TEMPERATURE,
        max_tokens=config.MAX_NEW_TOKENS,
    )

    mode = settings["pipeline_mode"]
    top_k = settings["top_k"]

    if mode == "LangChain":
        return RAGChain(
            embedding_manager=em,
            vector_store=vs,
            generator=generator,
            top_k=top_k,
        )
    elif mode == "LangGraph":
        return RAGGraph(
            embedding_manager=em,
            vector_store=vs,
            generator=generator,
            top_k=top_k,
        )
    elif mode == "CrewAI":
        retriever = DocumentRetriever(
            embedding_manager=em,
            vector_store=vs,
            top_k=top_k,
        )
        crew = DocumentAnalysisCrew(
            retriever=retriever,
            api_key=api_key if api_key else None,
            llm_backend="openai" if "OpenAI" in settings["llm_backend"] else "google",
        )
        return crew

    return None


def run_query(question: str, settings: dict) -> dict:
    """
    Run a query through the selected RAG pipeline.

    Returns a result dict with answer, sources, context, and metrics.
    """
    start_time = time.perf_counter()
    pipeline = get_or_create_pipeline(settings)

    if pipeline is None:
        return {
            "answer": "⚠️ Please upload and process documents first.",
            "sources": [],
            "context": "",
            "latency_ms": 0,
        }

    try:
        mode = settings["pipeline_mode"]

        if mode == "LangChain":
            result = pipeline.query(question)
        elif mode == "LangGraph":
            result = pipeline.query(question)
        elif mode == "CrewAI":
            if not pipeline.is_available:
                # Fallback to LangChain
                fallback = RAGChain(
                    embedding_manager=st.session_state.embedding_manager,
                    vector_store=st.session_state.vector_store,
                    generator=AnswerGenerator(
                        backend="huggingface",
                        temperature=config.TEMPERATURE,
                        max_tokens=config.MAX_NEW_TOKENS,
                    ),
                    top_k=settings["top_k"],
                )
                result = fallback.query(question)
                result["answer"] = (
                    "⚠️ *CrewAI requires an API key. Using LangChain fallback.*\n\n"
                    + result["answer"]
                )
            else:
                # Use CrewAI with context from retriever
                retriever = DocumentRetriever(
                    embedding_manager=st.session_state.embedding_manager,
                    vector_store=st.session_state.vector_store,
                    top_k=settings["top_k"],
                )
                retrieval_results = retriever.retrieve(question)
                context = DocumentRetriever.format_context(retrieval_results)
                sources = DocumentRetriever.get_source_citations(retrieval_results)
                crew_result = pipeline.query(question, context)
                result = {
                    "answer": crew_result["answer"],
                    "sources": sources,
                    "context": context,
                }
        else:
            result = {"answer": "Unknown pipeline mode.", "sources": [], "context": ""}

        latency = (time.perf_counter() - start_time) * 1000
        result["latency_ms"] = round(latency, 2)
        result["pipeline_mode"] = mode

        # Record metrics
        st.session_state.metrics_collector.record(
            event="query",
            latency_ms=latency,
            metadata={"pipeline": mode, "query_length": len(question)},
        )

        return result

    except Exception as e:
        latency = (time.perf_counter() - start_time) * 1000
        logging.exception("Query execution error")
        return {
            "answer": f"❌ Error: {str(e)}",
            "sources": [],
            "context": "",
            "latency_ms": round(latency, 2),
        }


# ============================================
# Main UI
# ============================================
def render_header():
    """Render the main header."""
    st.markdown("""
    <div class="main-header">
        <h1>📄 Intelligent Document Assistant</h1>
        <p>AI-Powered Document Q&A using Retrieval-Augmented Generation</p>
    </div>
    """, unsafe_allow_html=True)


def render_stats():
    """Render the stats row."""
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.markdown(f"""
        <div class="stat-card">
            <div class="stat-number">{len(st.session_state.uploaded_files)}</div>
            <div class="stat-label">Documents</div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown(f"""
        <div class="stat-card">
            <div class="stat-number">{st.session_state.total_pages}</div>
            <div class="stat-label">Pages</div>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown(f"""
        <div class="stat-card">
            <div class="stat-number">{st.session_state.total_chunks}</div>
            <div class="stat-label">Chunks</div>
        </div>
        """, unsafe_allow_html=True)

    with col4:
        metrics_summary = st.session_state.metrics_collector.get_summary()
        query_count = metrics_summary.get("query", {}).get("count", 0) if isinstance(
            metrics_summary.get("query"), dict
        ) else 0
        st.markdown(f"""
        <div class="stat-card">
            <div class="stat-number">{query_count}</div>
            <div class="stat-label">Queries</div>
        </div>
        """, unsafe_allow_html=True)


def render_chat(settings: dict):
    """Render the chat interface."""
    # Display existing messages
    for msg in st.session_state.messages:
        role = msg["role"]
        content = msg["content"]

        if role == "user":
            st.markdown(
                f'<div class="user-message">🧑 {content}</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f'<div class="assistant-message">🤖 {content}</div>',
                unsafe_allow_html=True,
            )

            # Show sources
            if msg.get("sources"):
                with st.expander("📚 Source Documents", expanded=False):
                    for source in msg["sources"]:
                        st.markdown(
                            f'<span class="source-badge">'
                            f"📄 {source['source']} | Page {source['page']} | "
                            f"Score: {source['relevance_score']:.3f}</span>",
                            unsafe_allow_html=True,
                        )

            # Show metrics
            if msg.get("latency_ms"):
                pipeline_mode = msg.get("pipeline_mode", "LangChain")
                pipeline_class = {
                    "LangChain": "pipeline-langchain",
                    "LangGraph": "pipeline-langgraph",
                    "CrewAI": "pipeline-crewai",
                }.get(pipeline_mode, "pipeline-langchain")

                st.caption(
                    f"⏱️ {msg['latency_ms']:.0f}ms · "
                    f"📦 {msg.get('num_chunks_retrieved', '?')} chunks · "
                    f"🔄 {pipeline_mode}"
                )

    # Chat input
    if not st.session_state.vector_store_ready:
        st.info("👆 Upload PDF documents in the sidebar and click **Process Documents** to get started.")
    else:
        question = st.chat_input(
            "Ask a question about your documents...",
            key="chat_input",
        )

        if question:
            # Add user message
            st.session_state.messages.append({"role": "user", "content": question})

            # Show user message immediately
            st.markdown(
                f'<div class="user-message">🧑 {question}</div>',
                unsafe_allow_html=True,
            )

            # Generate response
            with st.spinner("🔍 Searching documents and generating answer..."):
                result = run_query(question, settings)

            # Add assistant message
            assistant_msg = {
                "role": "assistant",
                "content": result["answer"],
                "sources": result.get("sources", []),
                "latency_ms": result.get("latency_ms", 0),
                "pipeline_mode": result.get("pipeline_mode", settings["pipeline_mode"]),
                "num_chunks_retrieved": result.get("num_chunks_retrieved", 0),
            }
            st.session_state.messages.append(assistant_msg)

            st.rerun()


def render_architecture_tab():
    """Render the architecture information tab."""
    st.markdown("### 🏗️ System Architecture")

    st.markdown("""
    ```
    ┌─────────────────────────────────────────────────────────────┐
    │                    Streamlit Frontend                        │
    │  ┌──────────┐  ┌──────────────┐  ┌───────────────────────┐ │
    │  │ PDF      │  │ Chat         │  │ Settings &            │ │
    │  │ Upload   │  │ Interface    │  │ Configuration         │ │
    │  └────┬─────┘  └──────┬───────┘  └───────────────────────┘ │
    └───────┼───────────────┼────────────────────────────────────┘
            │               │
    ┌───────▼───────┐ ┌─────▼──────────────────────────────────┐
    │  Document     │ │  RAG Pipeline                           │
    │  Ingestion    │ │  ┌──────────┐  ┌──────────┐  ┌───────┐│
    │ ┌───────────┐ │ │  │ Embed    │→ │ FAISS    │→ │ LLM   ││
    │ │ PyMuPDF   │ │ │  │ Query    │  │ Search   │  │ Gen   ││
    │ │ Extract   │ │ │  └──────────┘  └──────────┘  └───────┘│
    │ └─────┬─────┘ │ │                                        │
    │ ┌─────▼─────┐ │ │  Pipeline Modes:                       │
    │ │ Preprocess│ │ │  • LangChain (Standard RAG)            │
    │ │ & Clean   │ │ │  • LangGraph (Self-Corrective)         │
    │ └─────┬─────┘ │ │  • CrewAI (Multi-Agent)                │
    │ ┌─────▼─────┐ │ └────────────────────────────────────────┘
    │ │ Chunk &   │ │
    │ │ Embed     │ │ ┌────────────────────────────────────────┐
    │ └─────┬─────┘ │ │  Observability                         │
    │ ┌─────▼─────┐ │ │  • Langfuse Tracing                   │
    │ │ FAISS     │ │ │  • Metrics Collection                  │
    │ │ Index     │ │ │  • Evaluation Framework                │
    │ └───────────┘ │ └────────────────────────────────────────┘
    └───────────────┘
    ```
    """)

    st.markdown("### 📋 Pipeline Modes")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("""
        <div class="info-card">
            <h4>🔗 LangChain</h4>
            <p>Standard RAG pipeline with retrieval, context formatting, 
            and LLM generation. Supports conversation history.</p>
            <p><strong>Best for:</strong> General Q&A</p>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="info-card">
            <h4>🔄 LangGraph</h4>
            <p>Self-corrective RAG with document grading, hallucination 
            checking, and automatic re-retrieval on failure.</p>
            <p><strong>Best for:</strong> High-accuracy needs</p>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown("""
        <div class="info-card">
            <h4>🤖 CrewAI</h4>
            <p>Multi-agent system with Researcher, Writer, and Reviewer 
            agents for complex document analysis tasks.</p>
            <p><strong>Best for:</strong> Complex analysis</p>
        </div>
        """, unsafe_allow_html=True)


# ============================================
# Main Application
# ============================================
def main():
    """Main application entry point."""
    settings = render_sidebar()
    render_header()
    render_stats()

    # Main content tabs
    tab_chat, tab_arch = st.tabs(["💬 Chat", "🏗️ Architecture"])

    with tab_chat:
        render_chat(settings)

    with tab_arch:
        render_architecture_tab()


if __name__ == "__main__":
    main()
