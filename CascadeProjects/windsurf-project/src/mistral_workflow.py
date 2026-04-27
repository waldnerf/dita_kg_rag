"""
LangGraph Workflow for DITA Knowledge Graph + RAG Integration with Mistral
Orchestrates the complete pipeline using LangGraph state management with Mistral LLM
"""

from typing import Dict, List, Any, Optional, TypedDict
from langgraph.graph import StateGraph, END
from langchain_mistral import ChatMistralAI
from langchain.schema import HumanMessage, SystemMessage
from dataclasses import dataclass
import json
from pathlib import Path
import os

from .dita_parser import DitaParser
from .neo4j_knowledge_graph import Neo4jKnowledgeGraphBuilder
from .vector_store import VectorStore


class PipelineState(TypedDict):
    """State for the LangGraph pipeline"""
    # Input
    dita_directory: str
    query: Optional[str]
    
    # Configuration
    llm_provider: str
    neo4j_uri: str
    neo4j_username: str
    neo4j_password: str
    
    # Intermediate
    dita_content: Optional[Dict[str, Any]]
    knowledge_graph: Optional[Any]
    vector_store: Optional[Any]
    
    # Search results
    graph_results: Optional[List[Dict[str, Any]]]
    vector_results: Optional[List[Dict[str, Any]]]
    
    # Final output
    answer: Optional[str]
    context: Optional[str]
    sources: Optional[List[str]]


class DitaKnowledgeGraphRAG:
    """Main pipeline class using LangGraph with Mistral LLM"""
    
    def __init__(self, 
                 llm_provider: str = "mistral",
                 llm_model: str = "mistral-large-latest",
                 embedding_model: str = "all-MiniLM-L6-v2",
                 persist_directory: str = "./chroma_db",
                 neo4j_uri: str = "bolt://localhost:7687",
                 neo4j_username: str = "neo4j",
                 neo4j_password: str = "password"):
        
        self.llm_provider = llm_provider
        self.neo4j_uri = neo4j_uri
        self.neo4j_username = neo4j_username
        self.neo4j_password = neo4j_password
        
        # Initialize LLM based on provider
        if llm_provider.lower() == "mistral":
            self.llm = ChatMistralAI(model=llm_model, temperature=0)
        else:
            # Fallback to OpenAI if Mistral key not available
            try:
                from langchain_openai import ChatOpenAI
                self.llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0)
                self.llm_provider = "openai"
            except ImportError:
                raise ValueError("Neither Mistral nor OpenAI LLM is available")
        
        # Initialize components
        self.dita_parser = DitaParser()
        self.kg_builder = Neo4jKnowledgeGraphBuilder(
            uri=neo4j_uri,
            username=neo4j_username,
            password=neo4j_password,
            llm_model=llm_model if llm_provider == "mistral" else "gpt-3.5-turbo"
        )
        self.vector_store = VectorStore(
            embedding_model=embedding_model,
            persist_directory=persist_directory
        )
        
        # Build the workflow graph
        self.workflow = self._build_workflow()
    
    def _build_workflow(self) -> StateGraph:
        """Build the LangGraph workflow"""
        workflow = StateGraph(PipelineState)
        
        # Add nodes
        workflow.add_node("parse_dita", self._parse_dita)
        workflow.add_node("build_knowledge_graph", self._build_knowledge_graph)
        workflow.add_node("build_vector_store", self._build_vector_store)
        workflow.add_node("search_knowledge_graph", self._search_knowledge_graph)
        workflow.add_node("search_vector_store", self._search_vector_store)
        workflow.add_node("generate_answer", self._generate_answer)
        
        # Add edges
        workflow.set_entry_point("parse_dita")
        workflow.add_edge("parse_dita", "build_knowledge_graph")
        workflow.add_edge("build_knowledge_graph", "build_vector_store")
        workflow.add_edge("build_vector_store", "search_knowledge_graph")
        workflow.add_edge("search_knowledge_graph", "search_vector_store")
        workflow.add_edge("search_vector_store", "generate_answer")
        workflow.add_edge("generate_answer", END)
        
        return workflow.compile()
    
    def _parse_dita(self, state: PipelineState) -> PipelineState:
        """Parse DITA documents"""
        print("Parsing DITA documents...")
        dita_path = Path(state["dita_directory"])
        
        if not dita_path.exists():
            raise ValueError(f"DITA directory does not exist: {dita_path}")
        
        dita_content = self.dita_parser.parse_directory(dita_path)
        state["dita_content"] = dita_content
        
        print(f"Parsed {dita_content['total_files']} DITA files")
        print(f"Found {len(dita_content['topics'])} topics and {len(dita_content['maps'])} maps")
        
        return state
    
    def _build_knowledge_graph(self, state: PipelineState) -> PipelineState:
        """Build knowledge graph from DITA content"""
        print("Building Neo4j knowledge graph...")
        
        stats = self.kg_builder.build_from_dita_content(state["dita_content"])
        state["knowledge_graph"] = self.kg_builder
        
        print(f"Knowledge graph built: {stats['total_nodes']} nodes, {stats['total_relationships']} relationships")
        
        return state
    
    def _build_vector_store(self, state: PipelineState) -> PipelineState:
        """Build vector store from DITA content"""
        print("Building vector store...")
        
        topics = state["dita_content"]["topics"]
        doc_ids = self.vector_store.add_dita_topics(topics)
        state["vector_store"] = self.vector_store
        
        stats = self.vector_store.get_statistics()
        print(f"Vector store built: {stats['total_documents']} documents indexed")
        
        return state
    
    def _search_knowledge_graph(self, state: PipelineState) -> PipelineState:
        """Search knowledge graph for relevant entities"""
        if not state.get("query"):
            state["graph_results"] = []
            return state
        
        print("Searching Neo4j knowledge graph...")
        
        query = state["query"]
        kg = state["knowledge_graph"]
        
        # Search entities using Neo4j
        results = kg.search_entities(query, limit=10)
        
        # Enhance results with neighbors
        enhanced_results = []
        for result in results:
            neighbors = kg.get_entity_neighbors(result['id'], depth=1)
            result['neighbors'] = neighbors.get('neighbors', [])
            result['relevance_score'] = self._calculate_relevance(query, result.get('name', ''), result.get('description', ''))
            enhanced_results.append(result)
        
        # Sort by relevance score
        enhanced_results.sort(key=lambda x: x['relevance_score'], reverse=True)
        state["graph_results"] = enhanced_results
        
        print(f"Found {len(state['graph_results'])} relevant entities in knowledge graph")
        
        return state
    
    def _search_vector_store(self, state: PipelineState) -> PipelineState:
        """Search vector store for relevant documents"""
        if not state.get("query"):
            state["vector_results"] = []
            return state
        
        print("Searching vector store...")
        
        query = state["query"]
        results = self.vector_store.similarity_search(query, k=10)
        
        state["vector_results"] = results
        print(f"Found {len(results)} relevant documents in vector store")
        
        return state
    
    def _generate_answer(self, state: PipelineState) -> PipelineState:
        """Generate final answer using both graph and vector results"""
        if not state.get("query"):
            state["answer"] = "No query provided"
            state["context"] = ""
            state["sources"] = []
            return state
        
        print("Generating answer with Mistral...")
        
        query = state["query"]
        graph_results = state.get("graph_results", [])
        vector_results = state.get("vector_results", [])
        
        # Build context from both sources
        context_parts = []
        sources = []
        
        # Add knowledge graph context
        if graph_results:
            context_parts.append("=== Knowledge Graph Results ===")
            for i, result in enumerate(graph_results[:5]):
                context_parts.append(f"Entity {i+1}: {result['name']} ({result['type']})")
                context_parts.append(f"Description: {result['description'][:300]}...")
                sources.append(f"KG: {result['name']}")
        
        # Add vector store context
        if vector_results:
            context_parts.append("\n=== Document Results ===")
            for i, result in enumerate(vector_results[:5]):
                context_parts.append(f"Document {i+1}:")
                context_parts.append(result['content'][:500] + "...")
                metadata = result['metadata']
                sources.append(f"Doc: {metadata.get('topic_title', 'Unknown')}")
        
        context = "\n\n".join(context_parts)
        
        # Generate answer using LLM (Mistral or OpenAI)
        if self.llm_provider == "mistral":
            system_prompt = """You are a helpful assistant that answers questions based on DITA documentation. 
            Use the provided context from both the knowledge graph and document search to answer the user's question.
            If the context doesn't contain enough information, say so clearly.
            Cite your sources when possible. Be concise and accurate."""
        else:
            system_prompt = """You are a helpful assistant that answers questions based on DITA documentation. 
            Use the provided context from both the knowledge graph and document search to answer the user's question.
            If the context doesn't contain enough information, say so clearly.
            Cite your sources when possible."""
        
        human_prompt = f"""Question: {query}

Context:
{context}

Please provide a comprehensive answer based on the above context."""
        
        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=human_prompt)
        ]
        
        response = self.llm.invoke(messages)
        answer = response.content
        
        state["answer"] = answer
        state["context"] = context
        state["sources"] = sources
        
        print("Answer generated successfully")
        
        return state
    
    def _calculate_relevance(self, query: str, name: str, description: str) -> float:
        """Calculate relevance score for graph search"""
        query_lower = query.lower()
        
        # Simple relevance calculation
        score = 0.0
        
        # Exact name match gets highest score
        if query_lower == name.lower():
            score += 10.0
        elif query_lower in name.lower():
            score += 5.0
        
        # Content matches
        content_matches = description.lower().count(query_lower)
        score += content_matches * 2.0
        
        return score
    
    def run_pipeline(self, dita_directory: str, query: str = None) -> Dict[str, Any]:
        """Run the complete pipeline"""
        initial_state = {
            "dita_directory": dita_directory,
            "query": query,
            "llm_provider": self.llm_provider,
            "neo4j_uri": self.neo4j_uri,
            "neo4j_username": self.neo4j_username,
            "neo4j_password": self.neo4j_password,
            "dita_content": None,
            "knowledge_graph": None,
            "vector_store": None,
            "graph_results": None,
            "vector_results": None,
            "answer": None,
            "context": None,
            "sources": None
        }
        
        # Execute the workflow
        final_state = self.workflow.invoke(initial_state)
        
        return {
            "answer": final_state.get("answer"),
            "context": final_state.get("context"),
            "sources": final_state.get("sources", []),
            "graph_results": final_state.get("graph_results", []),
            "vector_results": final_state.get("vector_results", [])
        }
    
    def query_only(self, query: str) -> Dict[str, Any]:
        """Query existing knowledge graph and vector store"""
        state = {
            "query": query,
            "knowledge_graph": self.kg_builder,
            "vector_store": self.vector_store,
            "graph_results": None,
            "vector_results": None,
            "answer": None,
            "context": None,
            "sources": None
        }
        
        # Run only the search and generation parts
        state = self._search_knowledge_graph(state)
        state = self._search_vector_store(state)
        state = self._generate_answer(state)
        
        return {
            "answer": state["answer"],
            "context": state["context"],
            "sources": state["sources"],
            "graph_results": state["graph_results"],
            "vector_results": state["vector_results"]
        }
    
    def save_artifacts(self, output_dir: str):
        """Save pipeline artifacts"""
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True)
        
        # Save knowledge graph
        if hasattr(self.kg_builder, 'export_graph'):
            self.kg_builder.export_graph(output_path / "knowledge_graph.json")
        
        # Export vector store embeddings
        self.vector_store.export_embeddings(output_path / "vector_embeddings.json")
        
        # Get statistics
        kg_stats = self.kg_builder.get_graph_statistics()
        vs_stats = self.vector_store.get_statistics()
        
        stats = {
            "knowledge_graph": kg_stats,
            "vector_store": vs_stats,
            "llm_provider": self.llm_provider
        }
        
        with open(output_path / "pipeline_stats.json", "w") as f:
            json.dump(stats, f, indent=2)
        
        print(f"Artifacts saved to {output_path}")
    
    def close(self):
        """Close connections"""
        if hasattr(self.kg_builder, 'close'):
            self.kg_builder.close()
