# DITA Knowledge Graph RAG Pipeline (Free Option)

A comprehensive end-to-end pipeline for building knowledge graphs and RAG (Retrieval-Augmented Generation) systems from DITA documents using Python, LangGraph, NetworkX, and Streamlit.

## Features

- **End-to-End Preprocessing**: Complete pipeline from DITA files to searchable knowledge graph
- **DITA Document Parsing**: Extract topics, maps, and relationships from DITA XML files
- **NetworkX Knowledge Graph**: Free graph library with JSON persistence (No database required)
- **ChromaDB Vector Store**: Semantic search with sentence transformers
- **LangGraph Workflow**: Orchestrated pipeline with state management
- **Mistral/OpenAI Integration**: Configurable LLM support
- **Streamlit Chat Interface**: Interactive web interface for querying
- **Advanced Query Processing**: Multi-strategy retrieval with query type detection
- **Hybrid Search**: Combines knowledge graph traversal and vector similarity
- **100% Free**: No Neo4j or other paid databases required

## Architecture

```
DITA Files → Preprocessing Pipeline → NetworkX KG + ChromaDB → Streamlit Chat → RAG Answers
```

## Installation

```bash
pip install -r requirements.txt
```

## Quick Start

### 1. Setup Environment
```bash
cp .env.example .env
# Edit .env with your API keys and Neo4j credentials
```

### 2. Run Complete Pipeline
```bash
# Full pipeline: preprocessing + chat interface
python run_chat.py

# Or run preprocessing only
python run_chat.py --preprocess-only

# Or launch chat only (after preprocessing)
python run_chat.py --chat-only
```

### 3. Use Streamlit Interface
```bash
streamlit run streamlit_chat.py
```

## Usage

### Command Line
```bash
# Run preprocessing pipeline with custom settings
python preprocess_pipeline.py --source ./examples/dita_demo_content --output ./output

# Launch chat interface
python run_chat.py --full
```

### Python API
```python
from src.mistral_workflow import DitaKnowledgeGraphRAG

# Initialize pipeline
pipeline = DitaKnowledgeGraphRAG()

# Process DITA documents
results = pipeline.run_pipeline(
    dita_directory="./examples/dita_demo_content",
    query="What is Thunderbird?"
)

print(results["answer"])
```

## Components

- **dita_parser.py**: XML parsing for DITA topics and maps
- **knowledge_graph.py**: NetworkX graph construction with entity extraction
- **vector_store.py**: ChromaDB integration for semantic search
- **langgraph_workflow.py**: Main pipeline orchestration
- **query_processor.py**: Advanced query analysis and retrieval strategies

## Configuration

Set environment variables:
```bash
export OPENAI_API_KEY="your-key-here"
```

## Sample DITA Files

The `examples/sample_dita/` directory contains example DITA documents demonstrating:
- Topic structure (concepts, tasks, references)
- Map hierarchies and relationships
- Metadata and keywords

## Output Artifacts

- Knowledge graph files (GraphML + JSON)
- Vector embeddings export
- Pipeline statistics and metadata
- Query results with sources

## Supported Query Types

- Factual: "What is X?"
- Procedural: "How to do X?"
- Comparison: "Compare X and Y"
- Relationship: "How are X and Y related?"
- Listing: "List all X"
- Troubleshooting: "Why is X happening?"
