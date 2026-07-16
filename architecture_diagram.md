# 🏗️ Architecture Diagram

## System Overview

```mermaid
graph TB
    subgraph UI["🖥️ Streamlit Frontend"]
        Upload["📁 PDF Upload"]
        Chat["💬 Chat Interface"]
        Settings["⚙️ Settings Panel"]
    end

    subgraph Ingestion["📄 Document Ingestion Pipeline"]
        Extract["PyMuPDF<br/>Text Extraction"]
        Preprocess["Text Preprocessor<br/>Clean & Normalize"]
        Chunk["Document Chunker<br/>Split into Segments"]
        Embed["Sentence Transformers<br/>Generate Embeddings"]
        Store["FAISS Index<br/>Store Vectors"]
    end

    subgraph RAG["🔄 RAG Pipeline"]
        QueryEmbed["Query Embedding"]
        Search["FAISS Search<br/>Similarity Matching"]
        Rerank["Reranking<br/>Score + Keywords"]
        Context["Context Formatter<br/>Prepare for LLM"]
    end

    subgraph Generation["🤖 Answer Generation"]
        LLM["LLM Backend<br/>HuggingFace / OpenAI / Gemini"]
        Prompt["Prompt Templates<br/>QA / Cite / Compare"]
    end

    subgraph Pipelines["🔀 Pipeline Modes"]
        LC["LangChain<br/>Standard RAG"]
        LG["LangGraph<br/>Self-Corrective"]
        CA["CrewAI<br/>Multi-Agent"]
    end

    subgraph Observability["📊 Observability"]
        Langfuse["Langfuse Tracing"]
        Metrics["Metrics Collector"]
        Eval["RAG Evaluator"]
    end

    Upload --> Extract
    Extract --> Preprocess
    Preprocess --> Chunk
    Chunk --> Embed
    Embed --> Store

    Chat --> QueryEmbed
    QueryEmbed --> Search
    Search --> Rerank
    Rerank --> Context
    Context --> LLM
    LLM --> Chat

    Prompt --> LLM

    LC --> RAG
    LG --> RAG
    CA --> RAG

    RAG --> Langfuse
    Generation --> Metrics
    Generation --> Eval

    Settings --> Pipelines
```

---

## LangGraph State Machine

```mermaid
stateDiagram-v2
    [*] --> Retrieve
    Retrieve --> GradeDocuments

    state grade_check <<choice>>
    GradeDocuments --> grade_check

    grade_check --> Generate : Documents Relevant
    grade_check --> Retrieve : Not Relevant (retry)
    grade_check --> Generate : Max Retries Reached

    Generate --> CheckHallucination

    state hallucination_check <<choice>>
    CheckHallucination --> hallucination_check

    hallucination_check --> [*] : Grounded ✅
    hallucination_check --> Generate : Hallucination Detected 🔄
```

---

## Data Flow Pipeline

```mermaid
flowchart LR
    A["📄 PDF Files"] --> B["🔍 Text Extraction"]
    B --> C["🧹 Preprocessing"]
    C --> D["✂️ Chunking"]
    D --> E["🧮 Embedding"]
    E --> F["📦 FAISS Index"]

    G["❓ User Query"] --> H["🧮 Query Embedding"]
    H --> I["🔍 FAISS Search"]
    F --> I
    I --> J["📋 Context Format"]
    J --> K["🤖 LLM Generation"]
    K --> L["💬 Answer"]
```

---

## CrewAI Multi-Agent Workflow

```mermaid
sequenceDiagram
    participant U as User
    participant R as Researcher Agent
    participant W as Writer Agent
    participant V as Reviewer Agent

    U->>R: Question + Context
    R->>R: Analyze document chunks
    R->>R: Extract key findings
    R->>W: Research findings
    W->>W: Synthesize into answer
    W->>W: Add citations
    W->>V: Draft answer
    V->>V: Fact-check vs sources
    V->>V: Flag unsupported claims
    V->>U: Verified final answer
```

---

## Component Dependencies

```mermaid
graph LR
    A["config.py"] --> B["document_loader.py"]
    A --> C["embeddings.py"]
    A --> D["vector_store.py"]
    
    B --> E["text_preprocessor.py"]
    E --> F["chunker.py"]
    F --> C
    C --> D
    D --> G["retriever.py"]
    C --> G
    G --> H["generator.py"]
    I["prompt_templates.py"] --> H
    
    G --> J["rag_chain.py"]
    H --> J
    I --> J
    
    G --> K["rag_graph.py"]
    H --> K
    I --> K
    
    G --> L["crew.py"]
    
    J --> M["app.py"]
    K --> M
    L --> M
    
    N["observability.py"] --> M
    O["evaluator.py"] --> M
```
