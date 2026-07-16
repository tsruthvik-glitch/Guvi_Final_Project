"""
Central Configuration for the RAG Document Assistant.

All configurable parameters are defined here, with environment variable
overrides supported via python-dotenv.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# ============================================
# Directory Paths
# ============================================
BASE_DIR = Path(__file__).parent.resolve()
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
VECTORSTORE_DIR = DATA_DIR / "vectorstore"

# Ensure directories exist
for dir_path in [RAW_DATA_DIR, PROCESSED_DATA_DIR, VECTORSTORE_DIR]:
    dir_path.mkdir(parents=True, exist_ok=True)

# ============================================
# Embedding Model Configuration
# ============================================
EMBEDDING_MODEL_NAME = os.getenv(
    "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
)
EMBEDDING_DIMENSION = 384  # Dimension for all-MiniLM-L6-v2

# ============================================
# Chunking Configuration
# ============================================
DEFAULT_CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "512"))
DEFAULT_CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "100"))
AVAILABLE_CHUNK_SIZES = [256, 512, 1024]
AVAILABLE_CHUNK_OVERLAPS = [50, 100, 200]

# ============================================
# Retrieval Configuration
# ============================================
DEFAULT_TOP_K = int(os.getenv("TOP_K", "5"))
SIMILARITY_THRESHOLD = 0.3  # Minimum similarity score to include a result

# ============================================
# LLM Configuration
# ============================================
LOCAL_LLM_MODEL = os.getenv("LOCAL_LLM_MODEL", "google/flan-t5-base")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "")

# LLM Generation Parameters
MAX_NEW_TOKENS = 512
TEMPERATURE = 0.3
TOP_P = 0.9

# ============================================
# Langfuse Observability
# ============================================
LANGFUSE_PUBLIC_KEY = os.getenv("LANGFUSE_PUBLIC_KEY", "")
LANGFUSE_SECRET_KEY = os.getenv("LANGFUSE_SECRET_KEY", "")
LANGFUSE_HOST = os.getenv("LANGFUSE_HOST", "https://cloud.langfuse.com")
LANGFUSE_ENABLED = bool(LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY)

# ============================================
# FAISS Index Configuration
# ============================================
FAISS_INDEX_PATH = VECTORSTORE_DIR / "faiss_index"
FAISS_METADATA_PATH = VECTORSTORE_DIR / "metadata.pkl"

# ============================================
# Streamlit UI Configuration
# ============================================
APP_TITLE = "📄 Intelligent Document Assistant"
APP_SUBTITLE = "AI-Powered RAG System for Document Q&A"
MAX_UPLOAD_SIZE_MB = 200
ALLOWED_FILE_TYPES = ["pdf"]

# ============================================
# Pipeline Modes
# ============================================
PIPELINE_MODES = ["LangChain", "LangGraph", "CrewAI"]
DEFAULT_PIPELINE_MODE = "LangChain"
