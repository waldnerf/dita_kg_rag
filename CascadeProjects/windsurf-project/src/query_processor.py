"""
Query Processing and Retrieval Pipeline
Advanced query processing for the DITA Knowledge Graph RAG system
"""

from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass
import re
from enum import Enum
from langchain_openai import ChatOpenAI
from langchain.schema import HumanMessage, SystemMessage
import networkx as nx


class QueryType(Enum):
    """Types of queries the system can handle"""
    FACTUAL = "factual"  # What is X?
    PROCEDURAL = "procedural"  # How to do X?
    COMPARISON = "comparison"  # Compare X and Y
    RELATIONSHIP = "relationship"  # How are X and Y related?
    LISTING = "listing"  # List all X
    TROUBLESHOOTING = "troubleshooting"  # Why is X happening?


@dataclass
class ProcessedQuery:
    """Processed query with metadata"""
    original_query: str
    query_type: QueryType
    entities: List[str]
    keywords: List[str]
    intent: str
    filters: Dict[str, Any]
    expanded_query: str


class QueryProcessor:
    """Advanced query processing for DITA RAG system"""
    
    def __init__(self, llm_model: str = "gpt-3.5-turbo"):
        self.llm = ChatOpenAI(model=llm_model, temperature=0)
        self.query_patterns = self._init_query_patterns()
    
    def _init_query_patterns(self) -> Dict[str, List[str]]:
        """Initialize regex patterns for query type detection"""
        return {
            QueryType.FACTUAL: [
                r'what is\s+',
                r'define\s+',
                r'explain\s+',
                r'describe\s+',
                r'tell me about\s+'
            ],
            QueryType.PROCEDURAL: [
                r'how to\s+',
                r'how do i\s+',
                r'steps to\s+',
                r'instructions for\s+',
                r'procedure for\s+'
            ],
            QueryType.COMPARISON: [
                r'compare\s+',
                r'difference between\s+',
                r'vs\s+',
                r'versus\s+',
                r'which is better\s+'
            ],
            QueryType.RELATIONSHIP: [
                r'how are\s+',
                r'relationship between\s+',
                r'connection between\s+',
                r'link between\s+'
            ],
            QueryType.LISTING: [
                r'list\s+',
                r'show me\s+',
                r'find all\s+',
                r'enumerate\s+'
            ],
            QueryType.TROUBLESHOOTING: [
                r'why is\s+',
                r'troubleshoot\s+',
                r'problem with\s+',
                r'issue with\s+',
                r'error\s+'
            ]
        }
    
    def process_query(self, query: str) -> ProcessedQuery:
        """Process and analyze the user query"""
        # Detect query type
        query_type = self._detect_query_type(query)
        
        # Extract entities and keywords
        entities, keywords = self._extract_entities_keywords(query)
        
        # Determine intent
        intent = self._determine_intent(query, query_type)
        
        # Generate filters
        filters = self._generate_filters(query, query_type, keywords)
        
        # Expand query
        expanded_query = self._expand_query(query, query_type, entities, keywords)
        
        return ProcessedQuery(
            original_query=query,
            query_type=query_type,
            entities=entities,
            keywords=keywords,
            intent=intent,
            filters=filters,
            expanded_query=expanded_query
        )
    
    def _detect_query_type(self, query: str) -> QueryType:
        """Detect the type of query using regex patterns"""
        query_lower = query.lower()
        
        for query_type, patterns in self.query_patterns.items():
            for pattern in patterns:
                if re.search(pattern, query_lower):
                    return query_type
        
        # Default to factual if no pattern matches
        return QueryType.FACTUAL
    
    def _extract_entities_keywords(self, query: str) -> Tuple[List[str], List[str]]:
        """Extract entities and keywords from query"""
        # Simple keyword extraction (can be enhanced with NER)
        words = re.findall(r'\b\w+\b', query.lower())
        
        # Filter out stop words
        stop_words = {
            'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for',
            'of', 'with', 'by', 'is', 'are', 'was', 'were', 'what', 'how', 'why',
            'when', 'where', 'who', 'which', 'that', 'this', 'these', 'those'
        }
        
        keywords = [word for word in words if word not in stop_words and len(word) > 2]
        
        # Extract potential entities (capitalized words, technical terms)
        entities = re.findall(r'\b[A-Z][a-zA-Z]+\b', query)
        
        return entities, keywords
    
    def _determine_intent(self, query: str, query_type: QueryType) -> str:
        """Determine the user's intent"""
        intent_descriptions = {
            QueryType.FACTUAL: "User wants factual information about a concept or topic",
            QueryType.PROCEDURAL: "User wants step-by-step instructions or procedures",
            QueryType.COMPARISON: "User wants to compare multiple concepts or options",
            QueryType.RELATIONSHIP: "User wants to understand relationships between concepts",
            QueryType.LISTING: "User wants a list of items or topics",
            QueryType.TROUBLESHOOTING: "User wants to solve a problem or understand an issue"
        }
        
        return intent_descriptions.get(query_type, "User is asking a general question")
    
    def _generate_filters(self, query: str, query_type: QueryType, keywords: List[str]) -> Dict[str, Any]:
        """Generate search filters based on query analysis"""
        filters = {}
        
        # Add topic type filters based on query type
        if query_type == QueryType.PROCEDURAL:
            filters['topic_type'] = 'task'
        elif query_type == QueryType.FACTUAL:
            filters['topic_type'] = ['concept', 'reference']
        elif query_type == QueryType.TROUBLESHOOTING:
            filters['keywords'] = ['troubleshooting', 'error', 'problem']
        
        # Add keyword filters
        if keywords:
            filters['keywords'] = keywords[:3]  # Limit to top 3 keywords
        
        return filters
    
    def _expand_query(self, query: str, query_type: QueryType, entities: List[str], keywords: List[str]) -> str:
        """Expand the query for better retrieval"""
        expanded_terms = []
        
        # Add synonyms based on query type
        synonyms = {
            QueryType.FACTUAL: ['definition', 'explanation', 'overview', 'introduction'],
            QueryType.PROCEDURAL: ['instructions', 'steps', 'guide', 'tutorial'],
            QueryType.COMPARISON: ['differences', 'similarities', 'pros', 'cons'],
            QueryType.RELATIONSHIP: ['connection', 'association', 'link', 'dependency'],
            QueryType.LISTING: ['examples', 'instances', 'cases', 'items'],
            QueryType.TROUBLESHOOTING: ['solution', 'fix', 'resolution', 'diagnosis']
        }
        
        if query_type in synonyms:
            expanded_terms.extend(synonyms[query_type][:2])
        
        # Add entities and keywords
        expanded_terms.extend(entities)
        expanded_terms.extend(keywords)
        
        # Combine original query with expanded terms
        if expanded_terms:
            expanded_query = f"{query} {' '.join(expanded_terms)}"
        else:
            expanded_query = query
        
        return expanded_query
    
    def reformulate_query(self, query: str, context: str = "") -> str:
        """Reformulate query based on context or previous results"""
        system_prompt = """You are a query reformulation expert. Given a user query and optional context, 
        reformulate the query to be more specific and effective for document retrieval.
        Keep the reformulated query concise but comprehensive."""
        
        human_prompt = f"""Original query: {query}
        
        Context: {context}
        
        Please reformulate this query to be more effective for searching technical documentation."""
        
        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=human_prompt)
        ]
        
        response = self.llm.invoke(messages)
        return response.content.strip()


class RetrievalPipeline:
    """Advanced retrieval pipeline combining multiple strategies"""
    
    def __init__(self, knowledge_graph, vector_store, query_processor: QueryProcessor):
        self.knowledge_graph = knowledge_graph
        self.vector_store = vector_store
        self.query_processor = query_processor
    
    def retrieve(self, query: str, strategy: str = "hybrid") -> Dict[str, Any]:
        """Retrieve relevant information using specified strategy"""
        processed_query = self.query_processor.process_query(query)
        
        if strategy == "hybrid":
            return self._hybrid_retrieval(processed_query)
        elif strategy == "graph_only":
            return self._graph_retrieval(processed_query)
        elif strategy == "vector_only":
            return self._vector_retrieval(processed_query)
        elif strategy == "adaptive":
            return self._adaptive_retrieval(processed_query)
        else:
            raise ValueError(f"Unknown retrieval strategy: {strategy}")
    
    def _hybrid_retrieval(self, processed_query: ProcessedQuery) -> Dict[str, Any]:
        """Combine graph and vector retrieval"""
        # Vector search with filters
        vector_results = self.vector_store.hybrid_search(
            query=processed_query.expanded_query,
            k=10,
            keyword_filter=processed_query.filters.get('keywords', [None])[0],
            topic_type_filter=processed_query.filters.get('topic_type', None)
        )
        
        # Graph search
        graph_results = self._search_graph(processed_query)
        
        # Combine and rank results
        combined_results = self._combine_results(vector_results, graph_results, processed_query)
        
        return {
            'results': combined_results,
            'vector_results': vector_results,
            'graph_results': graph_results,
            'query_analysis': processed_query
        }
    
    def _graph_retrieval(self, processed_query: ProcessedQuery) -> Dict[str, Any]:
        """Graph-only retrieval"""
        graph_results = self._search_graph(processed_query)
        
        return {
            'results': graph_results,
            'graph_results': graph_results,
            'vector_results': [],
            'query_analysis': processed_query
        }
    
    def _vector_retrieval(self, processed_query: ProcessedQuery) -> Dict[str, Any]:
        """Vector-only retrieval"""
        vector_results = self.vector_store.hybrid_search(
            query=processed_query.expanded_query,
            k=15,
            keyword_filter=processed_query.filters.get('keywords', [None])[0],
            topic_type_filter=processed_query.filters.get('topic_type', None)
        )
        
        return {
            'results': vector_results,
            'vector_results': vector_results,
            'graph_results': [],
            'query_analysis': processed_query
        }
    
    def _adaptive_retrieval(self, processed_query: ProcessedQuery) -> Dict[str, Any]:
        """Adaptive retrieval based on query type"""
        if processed_query.query_type in [QueryType.RELATIONSHIP, QueryType.COMPARISON]:
            # Prefer graph for relationship queries
            return self._hybrid_retrieval(processed_query)
        elif processed_query.query_type in [QueryType.FACTUAL, QueryType.PROCEDURAL]:
            # Prefer vector for factual and procedural queries
            return self._vector_retrieval(processed_query)
        else:
            # Default to hybrid
            return self._hybrid_retrieval(processed_query)
    
    def _search_graph(self, processed_query: ProcessedQuery) -> List[Dict[str, Any]]:
        """Search knowledge graph for relevant entities"""
        results = []
        query_lower = processed_query.original_query.lower()
        
        # Search for nodes matching entities and keywords
        for node_id, node_data in self.knowledge_graph.nodes(data=True):
            name = node_data.get('name', '').lower()
            description = node_data.get('description', '').lower()
            node_type = node_data.get('type', '').lower()
            
            # Calculate relevance score
            score = 0.0
            
            # Entity matching
            for entity in processed_query.entities:
                if entity.lower() in name:
                    score += 5.0
                if entity.lower() in description:
                    score += 2.0
            
            # Keyword matching
            for keyword in processed_query.keywords:
                if keyword in name:
                    score += 3.0
                if keyword in description:
                    score += 1.0
            
            # Query type matching
            if processed_query.query_type == QueryType.PROCEDURAL and 'task' in node_type:
                score += 2.0
            elif processed_query.query_type == QueryType.FACTUAL and 'concept' in node_type:
                score += 2.0
            
            if score > 0:
                # Get neighbors for context
                neighbors = list(self.knowledge_graph.neighbors(node_id))
                
                results.append({
                    'id': node_id,
                    'name': node_data.get('name', ''),
                    'type': node_data.get('type', ''),
                    'description': description[:300] + '...' if len(description) > 300 else description,
                    'neighbors': neighbors[:5],
                    'relevance_score': score,
                    'metadata': {k: v for k, v in node_data.items() if k not in ['name', 'type', 'description']}
                })
        
        # Sort by relevance score
        results.sort(key=lambda x: x['relevance_score'], reverse=True)
        return results[:10]
    
    def _combine_results(self, vector_results: List[Dict], graph_results: List[Dict], 
                        processed_query: ProcessedQuery) -> List[Dict[str, Any]]:
        """Combine and rank results from both sources"""
        combined = []
        
        # Add vector results with lower weight
        for i, result in enumerate(vector_results):
            combined.append({
                'content': result['content'],
                'source': 'vector',
                'score': 1.0 - (i * 0.1),  # Decreasing score
                'metadata': result['metadata'],
                'distance': result.get('distance', 0)
            })
        
        # Add graph results with higher weight for entity matches
        for i, result in enumerate(graph_results):
            combined.append({
                'content': f"{result['name']}: {result['description']}",
                'source': 'graph',
                'score': result['relevance_score'],
                'metadata': result['metadata'],
                'entity_id': result['id'],
                'entity_type': result['type']
            })
        
        # Sort by combined score
        combined.sort(key=lambda x: x['score'], reverse=True)
        
        return combined[:15]  # Return top 15 combined results
