You are a developer and need to build a python pipeline to format DITA documents into a knowledge graph and graph database.

The pipeline should be able to:
- Parse DITA documents
- Extract entities and relationships
- Store the knowledge graph in a graph database
- Query the knowledge graph
- Return the results in a structured format
- Use the knowledge graph to answer questions
- Combine the knowledge graph with a RAG
- create dummy data for testing. the topic is ancient rome
- use langchain for the pipeline
- use mistral as LLM but make it configurable
- use neo4j for the graph database
- create minimum chat interface for question in python leveraging the knowledge graph and RAG. Use streamlit