"""
Vector Store and Embedding Pipeline for RAG
Manages document embeddings and vector similarity search
"""

import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
import numpy as np
from pathlib import Path
import json
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document
import uuid


@dataclass
class EmbeddedDocument:
    """Represents a document with its embedding"""
    id: str
    content: str
    metadata: Dict[str, Any]
    embedding: Optional[np.ndarray] = None


class VectorStore:
    """Vector store for RAG using ChromaDB and Sentence Transformers"""
    
    def __init__(self, 
                 collection_name: str = "dita_documents",
                 embedding_model: str = "all-MiniLM-L6-v2",
                 persist_directory: str = "./chroma_db"):
        
        self.collection_name = collection_name
        self.persist_directory = persist_directory
        
        # Initialize embedding model
        self.embedding_model = SentenceTransformer(embedding_model)
        self.embedding_dim = self.embedding_model.get_sentence_embedding_dimension()
        
        # Initialize ChromaDB
        self.client = chromadb.PersistentClient(path=persist_directory)
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"}
        )
        
        # Text splitter for chunking
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            length_function=len,
            separators=["\n\n", "\n", " ", ""]
        )
    
    def add_dita_topics(self, topics: List[Any]) -> List[str]:
        """Add DITA topics to vector store"""
        document_ids = []
        
        for topic in topics:
            # Create documents from topic
            documents = self._create_documents_from_topic(topic)
            
            for doc in documents:
                doc_id = self.add_document(doc)
                document_ids.append(doc_id)
        
        return document_ids
    
    def _create_documents_from_topic(self, topic: Any) -> List[EmbeddedDocument]:
        """Create embedded documents from a DITA topic"""
        documents = []
        
        # Split content into chunks
        chunks = self.text_splitter.split_text(topic.content)
        
        for i, chunk in enumerate(chunks):
            doc = EmbeddedDocument(
                id=f"{topic.id}_chunk_{i}",
                content=chunk,
                metadata={
                    'topic_id': topic.id,
                    'topic_title': topic.title,
                    'topic_type': topic.topic_type,
                    'chunk_index': i,
                    'total_chunks': len(chunks),
                    'keywords': topic.metadata.get('keywords', []),
                    'audience': topic.metadata.get('audience', ''),
                    'product': topic.metadata.get('product', ''),
                    'references': topic.references
                }
            )
            documents.append(doc)
        
        return documents
    
    def add_document(self, document: EmbeddedDocument) -> str:
        """Add a single document to the vector store"""
        # Generate embedding
        embedding = self.embedding_model.encode(document.content)
        
        # Add to ChromaDB
        self.collection.add(
            embeddings=[embedding.tolist()],
            documents=[document.content],
            metadatas=[document.metadata],
            ids=[document.id]
        )
        
        return document.id
    
    def similarity_search(self, 
                         query: str, 
                         k: int = 5,
                         filter_dict: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        """Perform similarity search"""
        # Generate query embedding
        query_embedding = self.embedding_model.encode(query)
        
        # Build where filter if provided
        where_clause = None
        if filter_dict:
            where_clause = filter_dict
        
        # Search in ChromaDB
        results = self.collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=k,
            where=where_clause
        )
        
        # Format results
        formatted_results = []
        for i in range(len(results['ids'][0])):
            formatted_results.append({
                'id': results['ids'][0][i],
                'content': results['documents'][0][i],
                'metadata': results['metadatas'][0][i],
                'distance': results['distances'][0][i]
            })
        
        return formatted_results
    
    def hybrid_search(self, 
                     query: str,
                     k: int = 5,
                     keyword_filter: Optional[str] = None,
                     topic_type_filter: Optional[str] = None) -> List[Dict[str, Any]]:
        """Hybrid search combining semantic and keyword matching"""
        # Build filter
        filter_dict = {}
        if keyword_filter:
            filter_dict['keywords'] = {'$contains': keyword_filter}
        if topic_type_filter:
            filter_dict['topic_type'] = topic_type_filter
        
        return self.similarity_search(query, k=k, filter_dict=filter_dict if filter_dict else None)
    
    def get_documents_by_topic(self, topic_id: str) -> List[Dict[str, Any]]:
        """Get all documents for a specific topic"""
        results = self.collection.get(
            where={'topic_id': topic_id}
        )
        
        formatted_results = []
        for i in range(len(results['ids'])):
            formatted_results.append({
                'id': results['ids'][i],
                'content': results['documents'][i],
                'metadata': results['metadatas'][i]
            })
        
        return formatted_results
    
    def get_relevant_context(self, 
                           query: str, 
                           k: int = 5,
                           include_metadata: bool = True) -> str:
        """Get formatted context for RAG"""
        results = self.similarity_search(query, k=k)
        
        context_parts = []
        for i, result in enumerate(results):
            context_part = f"[Document {i+1}]\n"
            context_part += f"Content: {result['content']}\n"
            
            if include_metadata:
                metadata = result['metadata']
                context_part += f"Source: {metadata.get('topic_title', 'Unknown')}\n"
                context_part += f"Type: {metadata.get('topic_type', 'Unknown')}\n"
                if metadata.get('keywords'):
                    context_part += f"Keywords: {', '.join(metadata['keywords'])}\n"
            
            context_parts.append(context_part)
        
        return "\n\n".join(context_parts)
    
    def update_document(self, document_id: str, new_content: str, new_metadata: Dict[str, Any]):
        """Update an existing document"""
        # Generate new embedding
        new_embedding = self.embedding_model.encode(new_content)
        
        # Update in ChromaDB
        self.collection.update(
            ids=[document_id],
            embeddings=[new_embedding.tolist()],
            documents=[new_content],
            metadatas=[new_metadata]
        )
    
    def delete_document(self, document_id: str):
        """Delete a document from the vector store"""
        self.collection.delete(ids=[document_id])
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get vector store statistics"""
        count = self.collection.count()
        
        return {
            'total_documents': count,
            'collection_name': self.collection_name,
            'embedding_model': self.embedding_model._modules['0'].auto_model.name,
            'embedding_dimension': self.embedding_dim,
            'persist_directory': self.persist_directory
        }
    
    def export_embeddings(self, file_path: Path):
        """Export embeddings to file"""
        # Get all data
        all_data = self.collection.get()
        
        export_data = {
            'ids': all_data['ids'],
            'documents': all_data['documents'],
            'metadatas': all_data['metadatas'],
            'statistics': self.get_statistics()
        }
        
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(export_data, f, indent=2, ensure_ascii=False)
    
    def clear_collection(self):
        """Clear all documents from the collection"""
        self.collection.delete(where={})
    
    def get_embedding(self, text: str) -> np.ndarray:
        """Get embedding for a single text"""
        return self.embedding_model.encode(text)
