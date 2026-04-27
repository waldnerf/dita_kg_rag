"""
Example Usage of DITA Knowledge Graph RAG Pipeline
Demonstrates how to use the system with sample DITA documents
"""

import os
import sys
from pathlib import Path

# Add the src directory to the path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from langgraph_workflow import DitaKnowledgeGraphRAG
from query_processor import QueryProcessor, RetrievalPipeline
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.progress import Progress, SpinnerColumn, TextColumn

console = Console()


def main():
    """Main example function"""
    console.print(Panel.fit("DITA Knowledge Graph RAG Pipeline Example", style="bold blue"))
    
    # Initialize the pipeline
    console.print("\n🚀 Initializing DITA Knowledge Graph RAG Pipeline...")
    
    pipeline = DitaKnowledgeGraphRAG(
        llm_model="gpt-3.5-turbo",
        embedding_model="all-MiniLM-L6-v2",
        persist_directory="./examples/chroma_db"
    )
    
    # Path to sample DITA documents
    dita_directory = Path(__file__).parent / "sample_dita"
    
    if not dita_directory.exists():
        console.print(f"❌ DITA directory not found: {dita_directory}")
        return
    
    # Run the complete pipeline
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console
    ) as progress:
        
        task = progress.add_task("Processing DITA documents...", total=None)
        
        try:
            # Build the knowledge graph and vector store
            results = pipeline.run_pipeline(
                dita_directory=str(dita_directory),
                query=None  # We'll query separately
            )
            
            progress.update(task, description="Pipeline completed successfully!")
            
        except Exception as e:
            console.print(f"❌ Error running pipeline: {e}")
            return
    
    # Save artifacts
    console.print("\n💾 Saving pipeline artifacts...")
    pipeline.save_artifacts("./examples/output")
    
    # Demonstrate querying
    console.print("\n🔍 Demonstrating Query Capabilities")
    console.print("=" * 50)
    
    # Example queries
    queries = [
        "What is DITA?",
        "How do I create DITA tasks?",
        "What are the benefits of DITA?",
        "Compare concepts and tasks in DITA",
        "List the key concepts of DITA"
    ]
    
    for query in queries:
        console.print(f"\n❓ Query: {query}")
        console.print("-" * 30)
        
        try:
            # Get answer
            result = pipeline.query_only(query)
            
            # Display answer
            console.print("💡 Answer:")
            console.print(Panel(result["answer"], title="Generated Answer", border_style="green"))
            
            # Display sources
            if result["sources"]:
                console.print("\n📚 Sources:")
                for source in result["sources"][:5]:
                    console.print(f"  • {source}")
            
            # Display retrieval results
            console.print("\n🔎 Retrieval Results:")
            
            # Graph results
            if result["graph_results"]:
                console.print("  📊 Knowledge Graph Results:")
                for i, gr in enumerate(result["graph_results"][:3]):
                    console.print(f"    {i+1}. {gr['name']} ({gr['type']}) - Score: {gr['relevance_score']:.2f}")
            
            # Vector results
            if result["vector_results"]:
                console.print("  📄 Vector Search Results:")
                for i, vr in enumerate(result["vector_results"][:3]):
                    metadata = vr['metadata']
                    console.print(f"    {i+1}. {metadata.get('topic_title', 'Unknown')} - Distance: {vr['distance']:.3f}")
            
        except Exception as e:
            console.print(f"❌ Error processing query: {e}")
    
    # Demonstrate advanced query processing
    console.print("\n🧠 Advanced Query Processing Demo")
    console.print("=" * 50)
    
    query_processor = QueryProcessor()
    
    advanced_queries = [
        "How can I create effective DITA tasks?",
        "What's the relationship between topics and maps?",
        "Troubleshoot common DITA authoring issues",
        "Compare concept topics vs task topics"
    ]
    
    for query in advanced_queries:
        console.print(f"\n🔍 Analyzing: {query}")
        
        processed = query_processor.process_query(query)
        
        # Create a table for query analysis
        table = Table(title="Query Analysis")
        table.add_column("Aspect", style="cyan")
        table.add_column("Value", style="white")
        
        table.add_row("Query Type", processed.query_type.value)
        table.add_row("Intent", processed.intent)
        table.add_row("Entities", ", ".join(processed.entities) if processed.entities else "None")
        table.add_row("Keywords", ", ".join(processed.keywords) if processed.keywords else "None")
        table.add_row("Expanded Query", processed.expanded_query[:100] + "..." if len(processed.expanded_query) > 100 else processed.expanded_query)
        
        console.print(table)
    
    # Display statistics
    console.print("\n📊 Pipeline Statistics")
    console.print("=" * 30)
    
    try:
        kg_stats = pipeline.kg_builder.get_graph_statistics()
        vs_stats = pipeline.vector_store.get_statistics()
        
        stats_table = Table(title="System Statistics")
        stats_table.add_column("Component", style="cyan")
        stats_table.add_column("Metric", style="white")
        stats_table.add_column("Value", style="green")
        
        # Knowledge graph stats
        stats_table.add_row("Knowledge Graph", "Total Nodes", str(kg_stats['total_nodes']))
        stats_table.add_row("Knowledge Graph", "Total Edges", str(kg_stats['total_edges']))
        stats_table.add_row("Knowledge Graph", "Density", f"{kg_stats['density']:.3f}")
        
        # Vector store stats
        stats_table.add_row("Vector Store", "Total Documents", str(vs_stats['total_documents']))
        stats_table.add_row("Vector Store", "Embedding Model", vs_stats['embedding_model'])
        stats_table.add_row("Vector Store", "Embedding Dimension", str(vs_stats['embedding_dimension']))
        
        console.print(stats_table)
        
    except Exception as e:
        console.print(f"❌ Error getting statistics: {e}")
    
    console.print("\n✅ Example completed successfully!")
    console.print("Check the './examples/output' directory for saved artifacts.")


def interactive_mode():
    """Interactive mode for testing queries"""
    console.print(Panel.fit("Interactive Query Mode", style="bold yellow"))
    
    # Initialize pipeline
    pipeline = DitaKnowledgeGraphRAG(
        persist_directory="./examples/chroma_db"
    )
    
    # Try to load existing data
    try:
        # Check if we have existing data
        if pipeline.kg_builder.graph.number_of_nodes() == 0:
            console.print("⚠️  No existing data found. Please run the main example first.")
            return
    except:
        console.print("⚠️  No existing data found. Please run the main example first.")
        return
    
    console.print("💬 Enter your questions about DITA (type 'quit' to exit):")
    
    while True:
        try:
            query = input("\n❓ ").strip()
            
            if query.lower() in ['quit', 'exit', 'q']:
                break
            
            if not query:
                continue
            
            console.print("🔄 Processing...")
            
            result = pipeline.query_only(query)
            
            console.print("\n💡 Answer:")
            console.print(Panel(result["answer"], border_style="green"))
            
            if result["sources"]:
                console.print("\n📚 Sources:")
                for source in result["sources"][:5]:
                    console.print(f"  • {source}")
        
        except KeyboardInterrupt:
            break
        except Exception as e:
            console.print(f"❌ Error: {e}")
    
    console.print("\n👋 Goodbye!")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="DITA Knowledge Graph RAG Example")
    parser.add_argument("--interactive", "-i", action="store_true", 
                       help="Run in interactive query mode")
    
    args = parser.parse_args()
    
    if args.interactive:
        interactive_mode()
    else:
        main()
