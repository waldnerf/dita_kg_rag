"""
Knowledge Graph Construction for DITA Documents
Builds and manages a knowledge graph from parsed DITA content
"""

import networkx as nx
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass
import json
from pathlib import Path
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import ChatOpenAI
from langchain.schema import HumanMessage, SystemMessage
import spacy
from collections import defaultdict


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


class KnowledgeGraphBuilder:
    """Builds knowledge graph from DITA content"""
    
    def __init__(self, llm_model: str = "gpt-3.5-turbo"):
        self.graph = nx.DiGraph()
        self.entities = {}
        self.relationships = []
        self.llm = ChatOpenAI(model=llm_model, temperature=0)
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
    
    def build_from_dita_content(self, dita_content: Dict[str, Any]) -> nx.DiGraph:
        """Build knowledge graph from parsed DITA content"""
        topics = dita_content['topics']
        maps = dita_content['maps']
        
        # Step 1: Create entities from topics
        self._create_topic_entities(topics)
        
        # Step 2: Extract additional entities using NLP
        self._extract_named_entities(topics)
        
        # Step 3: Create relationships from maps and references
        self._create_relationships_from_maps(maps)
        self._create_relationships_from_topics(topics)
        
        # Step 4: Build the NetworkX graph
        self._build_networkx_graph()
        
        return self.graph
    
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
                                    'confidence': ent.kb_id_,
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
            # Create relationships from topicrefs
            for topicref in dita_map.topicrefs:
                href = topicref['href']
                # Extract topic ID from href
                topic_id = Path(href).stem
                
                if topic_id in self.entities:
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
                
                if source_id in self.entities and target_id in self.entities:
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
                
                if ref_id in self.entities:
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
    
    def save_graph(self, file_path: Path):
        """Save knowledge graph to file"""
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
    
    def load_graph(self, file_path: Path):
        """Load knowledge graph from file"""
        # Load NetworkX graph
        self.graph = nx.read_graphml(file_path.with_suffix('.graphml'))
        
        # Load entities and relationships from JSON
        with open(file_path.with_suffix('.json'), 'r', encoding='utf-8') as f:
            graph_data = json.load(f)
        
        self.entities = {}
        for eid, e_data in graph_data['entities'].items():
            self.entities[eid] = Entity(
                id=e_data['id'],
                type=e_data['type'],
                name=e_data['name'],
                description=e_data['description'],
                properties=e_data['properties']
            )
        
        self.relationships = []
        for r_data in graph_data['relationships']:
            self.relationships.append(Relationship(
                source_id=r_data['source_id'],
                target_id=r_data['target_id'],
                type=r_data['type'],
                properties=r_data['properties']
            ))
    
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
