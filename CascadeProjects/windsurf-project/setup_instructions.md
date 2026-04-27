# Setup Instructions for DITA Knowledge Graph RAG Chat Interface

## Prerequisites

1. **Python 3.8+** installed
2. **API Keys** for Mistral or OpenAI
3. **No database required** - uses NetworkX + JSON (completely free!)

## Installation Steps

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Optional: Install spaCy Model (for better entity extraction)
```bash
python -m spacy download en_core_web_sm
```

### 3. Setup Environment Variables
```bash
cp .env.example .env
# Edit .env with your API keys
```

## Why This is Free

- **NetworkX**: Free graph library for knowledge graph operations
- **JSON Persistence**: Local file storage (no database costs)
- **ChromaDB**: Free vector database for semantic search
- **No Neo4j**: Eliminated dependency on expensive graph database
- **Local Processing**: Everything runs on your machine

### 4. Configure Environment Variables

Edit `.env` file with your configuration:
```bash
# LLM Configuration (choose one)
MISTRAL_API_KEY=your_mistral_api_key_here
OPENAI_API_KEY=your_openai_api_key_here

# Graph Configuration (Free Option)
GRAPH_PERSIST_DIRECTORY=./graph_data
```

### 4. Download spaCy Model (Optional, for better entity extraction)
```bash
python -m spacy download en_core_web_sm
```

## Running the Chat Interface

### Method 1: Direct Streamlit
```bash
streamlit run streamlit_chat.py
```

### Method 2: Using the Launcher
```bash
python run_chat.py
```

## Usage

1. **Initialize System**: Click "🚀 Initialize System" in the sidebar
2. **Process Documents**: Click "📚 Process DITA Documents" to build the knowledge graph
3. **Chat**: Ask questions about your DITA documentation in the chat interface

## Sample DITA Documents

The system includes sample DITA files in `examples/dita_demo_content/` based on Thunderbird documentation:
- `c_FAQ.dita` - Frequently asked questions about Thunderbird
- `c_architecture_overview.dita` - Software architecture overview
- `t_setting_up_email.dita` - Step-by-step email account setup
- `r_keyboard_shortcuts.dita` - Comprehensive keyboard shortcuts reference
- `c_email_security.dita` - Security features and encryption
- `t_importing_messages.dita` - Import messages from other clients
- `User_Guide-resonly-all-topics.ditamap` - Main document map with relationships

A smaller sample set is available in `examples/dita_sample/` for quick testing.

## Troubleshooting

### Common Issues

1. **Neo4j Connection Failed**
   - Ensure Neo4j is running
   - Check URI, username, and password in configuration
   - Verify network connectivity

2. **LLM API Errors**
   - Check API key is correct and active
   - Verify you have sufficient credits/quota
   - Try switching between Mistral and OpenAI

3. **spaCy Model Not Found**
   - Install with: `python -m spacy download en_core_web_sm`
   - Or continue without it (entity extraction will be limited)

4. **Port Already in Use**
   - Change port in `run_chat.py` or stop other services on port 8501

### Debug Mode

For debugging, you can run the example usage script:
```bash
python examples/example_usage.py
```

## Configuration Options

### LLM Providers
- **Mistral**: `mistral-large-latest` (default)
- **OpenAI**: `gpt-3.5-turbo` (fallback)

### Neo4j Settings
- URI: `bolt://localhost:7687` (default)
- Username: `neo4j` (default)
- Password: Set during Neo4j setup

### Vector Store
- Embedding Model: `all-MiniLM-L6-v2`
- Persistence: `./chroma_db`

## Features

- **Hybrid Search**: Combines knowledge graph traversal with vector similarity
- **Query Type Detection**: Identifies factual, procedural, comparison queries
- **Entity Extraction**: Automatic entity recognition and relationship mapping
- **Source Attribution**: Shows sources for each answer
- **Real-time Chat**: Interactive web interface with Streamlit

## Performance Tips

1. **Large Document Sets**: Process in batches for better memory management
2. **Neo4j Optimization**: Use indexes for frequently queried properties
3. **Embedding Cache**: Vector store persists embeddings for faster reloads
4. **LLM Caching**: Consider caching responses for repeated queries
