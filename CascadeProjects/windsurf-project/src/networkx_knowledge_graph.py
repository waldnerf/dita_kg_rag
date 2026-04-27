"""
NetworkX Knowledge Graph for DITA Documents (Free Option)
Builds and manages a knowledge graph using NetworkX with JSON persistence
"""

import networkx as nx
import json
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass
from pathlib import Path
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_mistral import ChatMistralAI
from langchain.schema import HumanMessage, SystemMessage
import spacy
from collections import defaultdict
import pickle


@dataclass
class Entity:
    """Represents an entity in the knowledge graph"""
    id: str
    type: str  # concept, task, reference, person, product, etc.
    name: str
    description: str
    properties: Dict[str, Any]


@dataclass
class Relationship:
    """Represents a relationship between entities"""
    source_id: str
    target_id: str
    type: str  # references, depends_on, contains, precedes, etc.
    properties: Dict[str, Any]


class NetworkXKnowledgeGraphBuilder:
    """Builds knowledge graph from DITA content using NetworkX (Free Option)"""
    
    def __init__(self, 
                 persist_directory: str = "./graph_data",
                 llm_model: str = "mistral-large-latest"):
        
        self.persist_directory = Path(persist_directory)
        self.persist_directory.mkdir(parents=True, exist_ok=True)
        
        self.llm = ChatMistralAI(model=llm_model, temperature=0)
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )
        
        # Load spaCy for NER (optional, can be disabled)
        try:
            self.nlp = spacy.load("en_core_web_sm")
        except OSError:
            print("Warning: spaCy model not found. Named entity extraction will be limited.")
            self.nlp = None
        
        # Initialize NetworkX graph
        self.graph = nx.DiGraph()
        self.entities = {}
        self.relationships = []
        
        # Load existing data if available
        self._load_graph()
    
    def _load_graph(self):
        """Load existing graph from disk"""
        graph_file = self.persist_directory / "knowledge_graph.pkl"
        entities_file = self.persist_directory / "entities.json"
        relationships_file = self.persist_directory / "relationships.json"
        
        try:
            if graph_file.exists():
                with open(graph_file, 'rb') as f:
                    self.graph = pickle.load(f)
            
            if entities_file.exists():
                with open(entities_file, 'r', encoding='utf-8') as f:
                    entities_data = json.load(f)
                    self.entities = {
                        eid: Entity(**e_data) for eid, e_data in entities_data.items()
                    }
            
            if relationships_file.exists():
                with open(relationships_file, 'r', encoding='utf-8') as f:
                    rels_data = json.load(f)
                    self.relationships = [
                        Relationship(**r_data) for r_data in rels_data
                    ]
            
            if self.graph.number_of_nodes() > 0:
                print(f"Loaded existing graph: {self.graph.number_of_nodes()} nodes, {self.graph.number_of_edges()} edges")
                
        except Exception as e:
            print(f"Warning: Could not load existing graph data: {e}")
            self.graph = nx.DiGraph()
            self.entities = {}
            self.relationships = []
    
    def _save_graph(self):
        """Save graph to disk"""
        graph_file = self.persist_directory / "knowledge_graph.pkl"
        entities_file = self.persist_directory / "entities.json"
        relationships_file = self.persist_directory / "relationships.json"
        
        try:
            # Save NetworkX graph
            with open(graph_file, 'wb') as f:
                pickle.dump(self.graph, f)
            
            # Save entities
            entities_data = {
                eid: {
                    'id': e.id,
                    'type': e.type,
                    'name': e.name,
                    'description': e.description,
                    'properties': e.properties
                } for eid, e in self.entities.items()
            }
            with open(entities_file, 'w', encoding='utf-8') as f:
                json.dump(entities_data, f, indent=2, ensure_ascii=False)
            
            # Save relationships
            relationships_data = [
                {
                    'source_id': r.source_id,
                    'target_id': r.target_id,
                    'type': r.type,
                    'properties': r.properties
                } for r in self.relationships
            ]
            with open(relationships_file, 'w', encoding='utf-8') as f:
                json.dump(relationships_data, f, indent=2, ensure_ascii=False)
                
        except Exception as e:
            print(f"Warning: Could not save graph data: {e}")
    
    def clear_graph(self):
        """Clear all data from the graph"""
        self.graph = nx.DiGraph()
        self.entities = {}
        self.relationships = []
        self._save_graph()
        print("Graph cleared successfully")
    
    def build_from_dita_content(self, dita_content: Dict[str, Any]) -> Dict[str, Any]:
        """Build knowledge graph from parsed DITA content"""
        topics = dita_content['topics']
        maps = dita_content['maps']
        
        # Clear existing data
        self.clear_graph()
        
        # Step 1: Create entities from topics
        self._create_topic_entities(topics)
        
        # Step 2: Extract additional entities using NLP
        self._extract_named_entities(topics)
        
        # Step 3: Create relationships from maps and references
        self._create_relationships_from_maps(maps)
        self._create_relationships_from_topics(topics)
        
        # Step 4: Build the NetworkX graph
        self._build_networkx_graph()
        
        # Save to disk
        self._save_graph()
        
        # Get statistics
        stats = self.get_graph_statistics()
        
        return stats
    
    def _create_topic_entities(self, topics: List[Any]):
        """Create entities from DITA topics"""
        for topic in topics:
            entity = Entity(
                id=topic.id,
                type=topic.topic_type,
                name=topic.title,
                description=topic.content,
                properties={
                    'metadata': topic.metadata,
                    'references': topic.references,
                    'content_length': len(topic.content)
                }
            )
            self.entities[topic.id] = entity
    
    def _extract_named_entities(self, topics: List[Any]):
        """Extract named entities from topic content using NLP"""
        if not self.nlp:
            return
        
        for topic in topics:
            # Split content into chunks for processing
            chunks = self.text_splitter.split_text(topic.content)
            
            for chunk in chunks:
                doc = self.nlp(chunk)
                
                for ent in doc.ents:
                    # Create entity for significant named entities
                    if ent.label_ in ['PERSON', 'ORG', 'PRODUCT', 'GPE', 'EVENT']:
                        entity_id = f"{ent.label_.lower()}_{ent.text.lower().replace(' ', '_')}"
                        
                        if entity_id not in self.entities:
                            entity = Entity(
                                id=entity_id,
                                type=ent.label_.lower(),
                                name=ent.text,
                                description=f"{ent.label_} mentioned in {topic.title}",
                                properties={
                                    'source_topic': topic.id,
                                    'confidence': ent.kb_id_ if ent.kb_id_ else 0.0,
                                    'context': chunk
                                }
                            )
                            self.entities[entity_id] = entity
                        
                        # Create relationship between topic and entity
                        relationship = Relationship(
                            source_id=topic.id,
                            target_id=entity_id,
                            type='mentions',
                            properties={'context': chunk}
                        )
                        self.relationships.append(relationship)
    
    def _create_relationships_from_maps(self, maps: List[Any]):
        """Create relationships from DITA maps"""
        for dita_map in maps:
            # Create map entity
            map_entity = Entity(
                id=dita_map.id,
                type='map',
                name=dita_map.title,
                description=f"DITA map: {dita_map.title}",
                properties={}
            )
            self.entities[dita_map.id] = map_entity
            
            # Create relationships from topicrefs
            for topicref in dita_map.topicrefs:
                href = topicref['href']
                # Extract topic ID from href
                topic_id = Path(href).stem
                
                # Create relationship from map to topic
                relationship = Relationship(
                    source_id=dita_map.id,
                    target_id=topic_id,
                    type='contains',
                    properties=topicref
                )
                self.relationships.append(relationship)
            
            # Create relationships from reltable
            for rel in dita_map.relationships:
                source_id = Path(rel['source']).stem
                target_id = Path(rel['target']).stem
                
                relationship = Relationship(
                    source_id=source_id,
                    target_id=target_id,
                    type=rel['type'],
                    properties={}
                )
                self.relationships.append(relationship)
    
    def _create_relationships_from_topics(self, topics: List[Any]):
        """Create relationships from topic references"""
        for topic in topics:
            for ref in topic.references:
                # Extract topic ID from reference
                ref_id = Path(ref).stem
                
                relationship = Relationship(
                    source_id=topic.id,
                    target_id=ref_id,
                    type='references',
                    properties={'href': ref}
                )
                self.relationships.append(relationship)
    
    def _build_networkx_graph(self):
        """Build the NetworkX graph from entities and relationships"""
        # Add nodes (entities)
        for entity_id, entity in self.entities.items():
            self.graph.add_node(
                entity_id,
                type=entity.type,
                name=entity.name,
                description=entity.description,
                **entity.properties
            )
        
        # Add edges (relationships)
        for rel in self.relationships:
            if rel.source_id in self.graph.nodes and rel.target_id in self.graph.nodes:
                self.graph.add_edge(
                    rel.source_id,
                    rel.target_id,
                    type=rel.type,
                    **rel.properties
                )
    
    def search_entities(self, query: str, limit: int = 10) -> List[Dict[str, Any]]:
        """Search for entities using text matching"""
        query_lower = query.lower()
        results = []
        
        for entity_id, entity in self.entities.items():
            name = entity.name.lower()
            description = entity.description.lower()
            
            # Calculate relevance score
            score = 0.0
            
            # Exact name match gets highest score
            if query_lower == name:
                score += 10.0
            elif query_lower in name:
                score += 5.0
            
            # Content matches
            content_matches = description.count(query_lower)
            score += content_matches * 2.0
            
            if score > 0:
                # Get neighbors for context
                neighbors = list(self.graph.neighbors(entity_id))
                
                results.append({
                    'id': entity_id,
                    'name': entity.name,
                    'type': entity.type,
                    'description': description[:300] + '...' if len(description) > 300 else description,
                    'neighbors': neighbors[:5],  # Limit neighbors
                    'relevance_score': score,
                    'metadata': entity.properties
                })
        
        # Sort by relevance score
        results.sort(key=lambda x: x['relevance_score'], reverse=True)
        return results[:limit]
    
    def get_entity_neighbors(self, entity_id: str, depth: int = 1) -> Dict[str, Any]:
        """Get neighbors of an entity in the knowledge graph"""
        if entity_id not in self.graph.nodes:
            return {}
        
        neighbors = {
            'entity': self.graph.nodes[entity_id],
            'neighbors': {}
        }
        
        # Get neighbors at specified depth
        for node in nx.single_source_shortest_path_length(
            self.graph, entity_id, cutoff=depth
        ).keys():
            if node != entity_id:
                neighbors['neighbors'][node] = {
                    'data': self.graph.nodes[node],
                    'relationship': self.graph[entity_id][node] if self.graph.has_edge(entity_id, node) else None
                }
        
        return neighbors
    
    def find_related_entities(self, entity_id: str, relationship_type: str = None) -> List[str]:
        """Find entities related to a given entity"""
        if entity_id not in self.graph.nodes:
            return []
        
        related = []
        
        for source, target, data in self.graph.edges(data=True):
            if source == entity_id:
                if relationship_type is None or data.get('type') == relationship_type:
                    related.append(target)
        
        return related
    
    def get_subgraph(self, entity_ids: List[str]) -> nx.DiGraph:
        """Extract a subgraph containing specified entities"""
        return self.graph.subgraph(entity_ids).copy()
    
    def get_graph_statistics(self) -> Dict[str, Any]:
        """Get statistics about the knowledge graph"""
        return {
            'total_nodes': self.graph.number_of_nodes(),
            'total_edges': self.graph.number_of_edges(),
            'entity_types': defaultdict(int, {
                data['type'] for _, data in self.graph.nodes(data=True)
            }),
            'relationship_types': defaultdict(int, {
                data['type'] for _, _, data in self.graph.edges(data=True)
            }),
            'density': nx.density(self.graph),
            'is_connected': nx.is_weakly_connected(self.graph)
        }
    
    def export_graph(self, file_path: Path):
        """Export graph data to file"""
        # Save as GraphML for NetworkX compatibility
        nx.write_graphml(self.graph, file_path.with_suffix('.graphml'))
        
        # Save entities and relationships as JSON
        graph_data = {
            'entities': {eid: {
                'id': e.id,
                'type': e.type,
                'name': e.name,
                'description': e.description,
                'properties': e.properties
            } for eid, e in self.entities.items()},
            'relationships': [{
                'source_id': r.source_id,
                'target_id': r.target_id,
                'type': r.type,
                'properties': r.properties
            } for r in self.relationships]
        }
        
        with open(file_path.with_suffix('.json'), 'w', encoding='utf-8') as f:
            json.dump(graph_data, f, indent=2, ensure_ascii=False)
    
    def visualize_graph(self, output_dir: str = "./visualizations"):
        """Create and save graph visualizations"""
        from .graph_visualization import GraphVisualizer
        
        visualizer = GraphVisualizer(self)
        return visualizer.export_visualizations(output_dir)
    
    def get_visualizer(self):
        """Get graph visualizer instance"""
        from .graph_visualization import GraphVisualizer
        return GraphVisualizer(self)
    
    def close(self):
        """Cleanup resources (no-op for NetworkX)"""
        self._save_graph()
