"""
End-to-End DITA Preprocessing Pipeline
Processes DITA content from raw files to searchable knowledge graph and vector store
"""

import os
import sys
import json
import time
from pathlib import Path
from typing import Dict, List, Any, Optional
from dataclasses import dataclass
import shutil

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

from src.dita_parser import DitaParser
from src.networkx_knowledge_graph import NetworkXKnowledgeGraphBuilder
from src.vector_store import VectorStore
from src.free_workflow import DitaKnowledgeGraphRAG


@dataclass
class PipelineConfig:
    """Configuration for the preprocessing pipeline"""
    dita_source_dir: str = "./examples/dita_demo_content"
    graph_persist_directory: str = "./graph_data"
    llm_provider: str = "mistral"
    llm_model: str = "mistral-large-latest"
    embedding_model: str = "all-MiniLM-L6-v2"
    persist_directory: str = "./chroma_db"
    output_dir: str = "./output"
    clear_existing: bool = True


class DitaPreprocessingPipeline:
    """End-to-end pipeline for processing DITA content"""
    
    def __init__(self, config: PipelineConfig):
        self.config = config
        self.output_dir = Path(config.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize components
        self.dita_parser = DitaParser()
        self.kg_builder = None
        self.vector_store = None
        self.pipeline = None
        
        # Statistics
        self.stats = {
            'start_time': None,
            'end_time': None,
            'total_files': 0,
            'topics_processed': 0,
            'maps_processed': 0,
            'kg_nodes': 0,
            'kg_relationships': 0,
            'vector_documents': 0,
            'errors': []
        }
    
    def setup_components(self):
        """Initialize all pipeline components"""
        print("🔧 Setting up pipeline components...")
        
        try:
            # Initialize knowledge graph builder (NetworkX - Free Option)
            self.kg_builder = NetworkXKnowledgeGraphBuilder(
                persist_directory=self.config.graph_persist_directory,
                llm_model=self.config.llm_model
            )
            
            # Initialize vector store
            self.vector_store = VectorStore(
                embedding_model=self.config.embedding_model,
                persist_directory=self.config.persist_directory
            )
            
            # Initialize main pipeline
            self.pipeline = DitaKnowledgeGraphRAG(
                llm_provider=self.config.llm_provider,
                llm_model=self.config.llm_model,
                embedding_model=self.config.embedding_model,
                persist_directory=self.config.persist_directory,
                graph_persist_directory=self.config.graph_persist_directory
            )
            
            print("✅ Components initialized successfully")
            return True
            
        except Exception as e:
            error_msg = f"Failed to initialize components: {str(e)}"
            print(f"❌ {error_msg}")
            self.stats['errors'].append(error_msg)
            return False
    
    def clear_existing_data(self):
        """Clear existing data from databases"""
        if not self.config.clear_existing:
            print("⏭️  Skipping data clearing (clear_existing=False)")
            return True
        
        print("🧹 Clearing existing data...")
        
        try:
            # Clear NetworkX graph
            if self.kg_builder:
                self.kg_builder.clear_graph()
                print("✅ NetworkX graph cleared")
            
            # Clear ChromaDB
            if self.vector_store:
                self.vector_store.clear_collection()
                print("✅ Vector store cleared")
            
            # Clear local cache
            persist_path = Path(self.config.persist_directory)
            if persist_path.exists():
                shutil.rmtree(persist_path)
                print("✅ Local cache cleared")
            
            return True
            
        except Exception as e:
            error_msg = f"Failed to clear existing data: {str(e)}"
            print(f"❌ {error_msg}")
            self.stats['errors'].append(error_msg)
            return False
    
    def validate_dita_source(self) -> bool:
        """Validate DITA source directory"""
        source_path = Path(self.config.dita_source_dir)
        
        if not source_path.exists():
            error_msg = f"DITA source directory does not exist: {source_path}"
            print(f"❌ {error_msg}")
            self.stats['errors'].append(error_msg)
            return False
        
        # Find DITA files
        dita_files = list(source_path.rglob("*.dita")) + list(source_path.rglob("*.ditamap"))
        
        if not dita_files:
            error_msg = f"No DITA files found in: {source_path}"
            print(f"❌ {error_msg}")
            self.stats['errors'].append(error_msg)
            return False
        
        print(f"✅ Found {len(dita_files)} DITA files in source directory")
        self.stats['total_files'] = len(dita_files)
        return True
    
    def parse_dita_content(self) -> Optional[Dict[str, Any]]:
        """Parse DITA content from source directory"""
        print("📖 Parsing DITA content...")
        
        try:
            dita_content = self.dita_parser.parse_directory(Path(self.config.dita_source_dir))
            
            topics = dita_content.get('topics', [])
            maps = dita_content.get('maps', [])
            
            print(f"✅ Parsed {len(topics)} topics and {len(maps)} maps")
            self.stats['topics_processed'] = len(topics)
            self.stats['maps_processed'] = len(maps)
            
            return dita_content
            
        except Exception as e:
            error_msg = f"Failed to parse DITA content: {str(e)}"
            print(f"❌ {error_msg}")
            self.stats['errors'].append(error_msg)
            return None
    
    def build_knowledge_graph(self, dita_content: Dict[str, Any]) -> bool:
        """Build knowledge graph from parsed DITA content"""
        print("🕸️  Building knowledge graph...")
        
        try:
            stats = self.kg_builder.build_from_dita_content(dita_content)
            
            print(f"✅ Knowledge graph built: {stats['total_nodes']} nodes, {stats['total_relationships']} relationships")
            self.stats['kg_nodes'] = stats['total_nodes']
            self.stats['kg_relationships'] = stats['total_relationships']
            
            return True
            
        except Exception as e:
            error_msg = f"Failed to build knowledge graph: {str(e)}"
            print(f"❌ {error_msg}")
            self.stats['errors'].append(error_msg)
            return False
    
    def build_vector_store(self, dita_content: Dict[str, Any]) -> bool:
        """Build vector store from parsed DITA content"""
        print("🗄️  Building vector store...")
        
        try:
            topics = dita_content.get('topics', [])
            doc_ids = self.vector_store.add_dita_topics(topics)
            
            vs_stats = self.vector_store.get_statistics()
            print(f"✅ Vector store built: {vs_stats['total_documents']} documents indexed")
            self.stats['vector_documents'] = vs_stats['total_documents']
            
            return True
            
        except Exception as e:
            error_msg = f"Failed to build vector store: {str(e)}"
            print(f"❌ {error_msg}")
            self.stats['errors'].append(error_msg)
            return False
    
    def test_query_system(self) -> bool:
        """Test the query system with sample queries"""
        print("🧪 Testing query system...")
        
        if not self.pipeline:
            error_msg = "Pipeline not initialized"
            print(f"❌ {error_msg}")
            self.stats['errors'].append(error_msg)
            return False
        
        test_queries = [
            "What is Thunderbird?",
            "How do I set up email?",
            "What are the keyboard shortcuts?",
            "How does email security work?"
        ]
        
        results = []
        
        for query in test_queries:
            try:
                print(f"  🔍 Testing: {query}")
                result = self.pipeline.query_only(query)
                
                if result and result.get('answer'):
                    results.append({
                        'query': query,
                        'answer': result['answer'][:200] + '...' if len(result['answer']) > 200 else result['answer'],
                        'sources': result.get('sources', [])
                    })
                    print(f"    ✅ Success: {len(result['answer'])} chars, {len(result.get('sources', []))} sources")
                else:
                    print(f"    ⚠️  No answer returned")
                    
            except Exception as e:
                print(f"    ❌ Error: {str(e)}")
                self.stats['errors'].append(f"Query test failed for '{query}': {str(e)}")
        
        # Save test results
        test_results_file = self.output_dir / "query_test_results.json"
        with open(test_results_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        
        print(f"✅ Query system tested. Results saved to {test_results_file}")
        return len(results) > 0
    
    def save_artifacts(self):
        """Save pipeline artifacts and statistics"""
        print("💾 Saving artifacts...")
        
        try:
            # Export knowledge graph
            if self.kg_builder:
                kg_file = self.output_dir / "knowledge_graph.json"
                self.kg_builder.export_graph(kg_file)
                print(f"✅ Knowledge graph exported to {kg_file}")
            
            # Export vector embeddings
            if self.vector_store:
                vs_file = self.output_dir / "vector_embeddings.json"
                self.vector_store.export_embeddings(vs_file)
                print(f"✅ Vector embeddings exported to {vs_file}")
            
            # Save statistics
            stats_file = self.output_dir / "pipeline_statistics.json"
            with open(stats_file, 'w', encoding='utf-8') as f:
                json.dump(self.stats, f, indent=2, ensure_ascii=False)
            print(f"✅ Statistics saved to {stats_file}")
            
            # Save configuration
            config_file = self.output_dir / "pipeline_config.json"
            config_dict = {
                'dita_source_dir': self.config.dita_source_dir,
                'neo4j_uri': self.config.neo4j_uri,
                'llm_provider': self.config.llm_provider,
                'embedding_model': self.config.embedding_model,
                'persist_directory': self.config.persist_directory
            }
            with open(config_file, 'w', encoding='utf-8') as f:
                json.dump(config_dict, f, indent=2)
            print(f"✅ Configuration saved to {config_file}")
            
        except Exception as e:
            error_msg = f"Failed to save artifacts: {str(e)}"
            print(f"❌ {error_msg}")
            self.stats['errors'].append(error_msg)
    
    def run(self) -> bool:
        """Run the complete preprocessing pipeline"""
        print("🚀 Starting DITA Preprocessing Pipeline")
        print("=" * 50)
        
        self.stats['start_time'] = time.time()
        
        # Step 1: Validate source
        if not self.validate_dita_source():
            return False
        
        # Step 2: Setup components
        if not self.setup_components():
            return False
        
        # Step 3: Clear existing data
        if not self.clear_existing_data():
            return False
        
        # Step 4: Parse DITA content
        dita_content = self.parse_dita_content()
        if not dita_content:
            return False
        
        # Step 5: Build knowledge graph
        if not self.build_knowledge_graph(dita_content):
            return False
        
        # Step 6: Build vector store
        if not self.build_vector_store(dita_content):
            return False
        
        # Step 7: Test query system
        self.test_query_system()
        
        # Step 8: Save artifacts
        self.save_artifacts()
        
        self.stats['end_time'] = time.time()
        duration = self.stats['end_time'] - self.stats['start_time']
        
        print("\n" + "=" * 50)
        print("📊 Pipeline Summary")
        print("=" * 50)
        print(f"⏱️  Duration: {duration:.2f} seconds")
        print(f"📁 Total Files: {self.stats['total_files']}")
        print(f"📖 Topics Processed: {self.stats['topics_processed']}")
        print(f"🗺️  Maps Processed: {self.stats['maps_processed']}")
        print(f"🕸️  KG Nodes: {self.stats['kg_nodes']}")
        print(f"🔗 KG Relationships: {self.stats['kg_relationships']}")
        print(f"📄 Vector Documents: {self.stats['vector_documents']}")
        print(f"❌ Errors: {len(self.stats['errors'])}")
        
        if self.stats['errors']:
            print("\n⚠️  Errors encountered:")
            for error in self.stats['errors']:
                print(f"  • {error}")
        
        print(f"\n✅ Pipeline completed! Output saved to: {self.output_dir}")
        print("🎯 The system is now ready for chat queries!")
        
        return len(self.stats['errors']) == 0
    
    def cleanup(self):
        """Cleanup resources"""
        try:
            if self.kg_builder:
                self.kg_builder.close()
        except Exception as e:
            print(f"Warning: Failed to cleanup knowledge graph builder: {e}")


def main():
    """Main function to run the preprocessing pipeline"""
    import argparse
    
    parser = argparse.ArgumentParser(description="DITA Preprocessing Pipeline (Free Option)")
    parser.add_argument("--source", "-s", default="./examples/dita_demo_content",
                       help="DITA source directory")
    parser.add_argument("--output", "-o", default="./output",
                       help="Output directory")
    parser.add_argument("--graph-dir", default="./graph_data",
                       help="Graph data persistence directory")
    parser.add_argument("--llm-provider", default="mistral", choices=["mistral", "openai"],
                       help="LLM provider")
    parser.add_argument("--clear-existing", action="store_true", default=True,
                       help="Clear existing data before processing")
    parser.add_argument("--no-clear", dest="clear_existing", action="store_false",
                       help="Don't clear existing data")
    
    args = parser.parse_args()
    
    # Create configuration
    config = PipelineConfig(
        dita_source_dir=args.source,
        graph_persist_directory=args.graph_dir,
        llm_provider=args.llm_provider,
        output_dir=args.output,
        clear_existing=args.clear_existing
    )
    
    # Run pipeline
    pipeline = DitaPreprocessingPipeline(config)
    
    try:
        success = pipeline.run()
        sys.exit(0 if success else 1)
    except KeyboardInterrupt:
        print("\n⏹️  Pipeline interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n💥 Unexpected error: {e}")
        sys.exit(1)
    finally:
        pipeline.cleanup()


if __name__ == "__main__":
    main()
