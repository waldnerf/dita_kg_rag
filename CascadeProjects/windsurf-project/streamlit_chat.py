"""
Streamlit Chat Interface for DITA Knowledge Graph RAG
Interactive web interface for querying the DITA knowledge graph and RAG system
"""

import streamlit as st
import sys
import os
from pathlib import Path
import json
from typing import Dict, List, Any
import time

# Add the src directory to the path
sys.path.append(str(Path(__file__).parent / "src"))

from src.mistral_workflow import DitaKnowledgeGraphRAG
from src.query_processor import QueryProcessor, RetrievalPipeline

# Page configuration
st.set_page_config(
    page_title="DITA Knowledge Graph RAG",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .chat-message {
        padding: 1rem;
        border-radius: 0.5rem;
        margin-bottom: 1rem;
        display: flex;
        flex-direction: column;
    }
    .user-message {
        background-color: #e3f2fd;
        border-left: 4px solid #2196f3;
    }
    .assistant-message {
        background-color: #f3e5f5;
        border-left: 4px solid #9c27b0;
    }
    .source-badge {
        display: inline-block;
        background-color: #e0e0e0;
        padding: 0.25rem 0.5rem;
        border-radius: 0.25rem;
        margin: 0.25rem;
        font-size: 0.875rem;
    }
    .metric-card {
        background-color: #f8f9fa;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 3px solid #007bff;
    }
</style>
""", unsafe_allow_html=True)

def initialize_session_state():
    """Initialize Streamlit session state"""
    if 'pipeline' not in st.session_state:
        st.session_state.pipeline = None
    if 'chat_history' not in st.session_state:
        st.session_state.chat_history = []
    if 'system_initialized' not in st.session_state:
        st.session_state.system_initialized = False
    if 'query_processor' not in st.session_state:
        st.session_state.query_processor = None
    if 'preprocessing_complete' not in st.session_state:
        st.session_state.preprocessing_complete = False

def load_environment_variables():
    """Load environment variables from .env file"""
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        st.warning("python-dotenv not installed. Please set environment variables manually.")

def initialize_pipeline():
    """Initialize the RAG pipeline with user configuration (Free Option)"""
    try:
        # Get configuration from sidebar
        llm_provider = st.session_state.get('llm_provider', 'mistral')
        graph_persist_directory = st.session_state.get('graph_persist_directory', './graph_data')
        
        # Initialize pipeline (NetworkX - Free Option)
        from src.free_workflow import DitaKnowledgeGraphRAG
        pipeline = DitaKnowledgeGraphRAG(
            llm_provider=llm_provider,
            graph_persist_directory=graph_persist_directory
        )
        
        # Initialize query processor
        query_processor = QueryProcessor()
        
        st.session_state.pipeline = pipeline
        st.session_state.query_processor = query_processor
        st.session_state.system_initialized = True
        
        return True
        
    except Exception as e:
        st.error(f"Failed to initialize pipeline: {str(e)}")
        return False

def run_preprocessing_pipeline():
    """Run the complete preprocessing pipeline (Free Option)"""
    try:
        with st.spinner("🚀 Running preprocessing pipeline... This may take several minutes."):
            # Import and run the preprocessing pipeline
            from preprocess_pipeline import DitaPreprocessingPipeline, PipelineConfig
            
            config = PipelineConfig(
                dita_source_dir=st.session_state.get('dita_directory', './examples/dita_demo_content'),
                graph_persist_directory=st.session_state.get('graph_persist_directory', './graph_data'),
                llm_provider=st.session_state.get('llm_provider', 'mistral'),
                clear_existing=True
            )
            
            pipeline = DitaPreprocessingPipeline(config)
            success = pipeline.run()
            
            if success:
                # Get statistics
                kg_stats = pipeline.kg_builder.get_graph_statistics()
                vs_stats = pipeline.vector_store.get_statistics()
                
                print(f"✅ Knowledge graph built: {kg_stats['total_nodes']} nodes, {kg_stats['total_relationships']} relationships")
                pipeline.stats['kg_nodes'] = kg_stats['total_nodes']
                pipeline.stats['kg_relationships'] = kg_stats['total_relationships']
                
                # Create visualizations
                try:
                    viz_paths = pipeline.kg_builder.visualize_graph(str(config.output_dir / "visualizations"))
                    print(f"✅ Graph visualizations created")
                    pipeline.stats['visualizations'] = viz_paths
                except Exception as e:
                    print(f"⚠️  Could not create visualizations: {e}")
                    pipeline.stats['visualizations'] = {}
                
                # Store results in session state
                st.session_state.preprocessing_complete = True
                st.session_state.kg_stats = pipeline.stats
                st.session_state.processed = True
                
                # Reinitialize the chat pipeline
                initialize_pipeline()
                
                st.success("✅ Preprocessing completed successfully!")
                
                # Display statistics
                st.subheader("📊 Processing Statistics")
                
                col1, col2 = st.columns(2)
                
                with col1:
                    st.markdown(f"""
                    <div class="metric-card">
                        <h4>Knowledge Graph</h4>
                        <p><strong>Nodes:</strong> {pipeline.stats['kg_nodes']}</p>
                        <p><strong>Relationships:</strong> {pipeline.stats['kg_relationships']}</p>
                        <p><strong>Topics Processed:</strong> {pipeline.stats['topics_processed']}</p>
                    </div>
                    """, unsafe_allow_html=True)
                
                with col2:
                    st.markdown(f"""
                    <div class="metric-card">
                        <h4>Vector Store</h4>
                        <p><strong>Documents:</strong> {pipeline.stats['vector_documents']}</p>
                        <p><strong>Maps Processed:</strong> {pipeline.stats['maps_processed']}</p>
                        <p><strong>Total Files:</strong> {pipeline.stats['total_files']}</p>
                    </div>
                    """, unsafe_allow_html=True)
                
                # Show test queries results if available
                output_dir = Path(config.output_dir)
                test_results_file = output_dir / "query_test_results.json"
                if test_results_file.exists():
                    with open(test_results_file, 'r', encoding='utf-8') as f:
                        test_results = json.load(f)
                    
                    if test_results:
                        st.subheader("🧪 Query Test Results")
                        for result in test_results[:3]:  # Show first 3 results
                            with st.expander(f"Query: {result['query']}"):
                                st.write(result['answer'])
                                if result['sources']:
                                    st.write("Sources:", result['sources'])
                
                # Show graph visualizations
                if pipeline.stats.get('visualizations'):
                    st.subheader("🕸️ Knowledge Graph Visualizations")
                    
                    viz_paths = pipeline.stats['visualizations']
                    
                    # Interactive graph
                    if 'interactive' in viz_paths and Path(viz_paths['interactive']).exists():
                        st.info("📊 Interactive Graph Visualization")
                        st.components.v1.html(open(viz_paths['interactive'], 'r').read(), height=600)
                    
                    # Statistics dashboard
                    if 'statistics' in viz_paths and Path(viz_paths['statistics']).exists():
                        st.info("📈 Graph Statistics Dashboard")
                        st.components.v1.html(open(viz_paths['statistics'], 'r').read(), height=600)
                    
                    # Entity distribution
                    if 'sunburst' in viz_paths and Path(viz_paths['sunburst']).exists():
                        st.info("🥧 Entity Type Distribution")
                        st.components.v1.html(open(viz_paths['sunburst'], 'r').read(), height=500)
                    
                    # Download visualizations
                    viz_files = [Path(p) for p in viz_paths.values() if Path(p).exists()]
                    if viz_files:
                        st.subheader("📥 Download Visualizations")
                        for viz_file in viz_files:
                            with open(viz_file, 'rb') as f:
                                st.download_button(
                                    label=f"Download {viz_file.name}",
                                    data=f.read(),
                                    file_name=viz_file.name,
                                    mime='application/octet-stream'
                                )
                
                return True
            else:
                st.error("❌ Preprocessing failed!")
                return False
                
    except Exception as e:
        st.error(f"Error running preprocessing pipeline: {str(e)}")
        return False
    finally:
        # Cleanup
        try:
            if 'pipeline' in locals():
                pipeline.cleanup()
        except:
            pass

def display_chat_message(message: Dict[str, Any], message_type: str):
    """Display a chat message"""
    if message_type == "user":
        st.markdown(f"""
        <div class="chat-message user-message">
            <strong>👤 You:</strong><br>
            {message['content']}
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div class="chat-message assistant-message">
            <strong>🤖 Assistant:</strong><br>
            {message['content']}
        </div>
        """, unsafe_allow_html=True)
        
        # Display sources if available
        if message.get('sources'):
            st.markdown("**📚 Sources:**")
            for source in message['sources']:
                st.markdown(f'<span class="source-badge">{source}</span>', unsafe_allow_html=True)
            st.markdown("<br>", unsafe_allow_html=True)

def process_query(query: str):
    """Process user query and display results"""
    if not st.session_state.pipeline or not st.session_state.get('processed', False):
        st.error("Please process DITA documents first!")
        return
    
    try:
        with st.spinner("🤔 Thinking..."):
            # Process query
            result = st.session_state.pipeline.query_only(query)
            
            # Add to chat history
            st.session_state.chat_history.append({
                'type': 'user',
                'content': query,
                'timestamp': time.time()
            })
            
            st.session_state.chat_history.append({
                'type': 'assistant',
                'content': result['answer'],
                'sources': result['sources'],
                'graph_results': result['graph_results'],
                'vector_results': result['vector_results'],
                'timestamp': time.time()
            })
            
    except Exception as e:
        st.error(f"Error processing query: {str(e)}")

def sidebar_configuration():
    """Render sidebar configuration"""
    st.sidebar.title("⚙️ Configuration")
    
    # LLM Provider
    llm_provider = st.sidebar.selectbox(
        "LLM Provider",
        ["mistral", "openai"],
        help="Choose the LLM provider for generating answers"
    )
    st.session_state.llm_provider = llm_provider
    
    # Graph Configuration (Free Option)
    st.sidebar.subheader("�️ Graph Configuration (Free)")
    st.session_state.graph_persist_directory = st.sidebar.text_input(
        "Graph Data Directory",
        value="./graph_data",
        help="Directory to store NetworkX graph data (Free Option)"
    )
    st.sidebar.info("💡 Using NetworkX + JSON persistence (Free - No database required)")
    
    # DITA Directory
    st.sidebar.subheader("📁 DITA Documents")
    dita_directory = st.sidebar.text_input(
        "DITA Directory",
        value="./examples/dita_demo_content",
        help="Path to directory containing DITA files"
    )
    st.session_state.dita_directory = dita_directory
    
    # Initialize button
    if st.sidebar.button("🚀 Initialize System", type="primary"):
        if initialize_pipeline():
            st.sidebar.success("✅ System initialized successfully!")
        else:
            st.sidebar.error("❌ Failed to initialize system")
    
    # Process documents button
    if st.sidebar.button("📚 Run Preprocessing Pipeline", type="secondary"):
        run_preprocessing_pipeline()
    
    # System status
    st.sidebar.subheader("📊 System Status")
    
    if st.session_state.system_initialized:
        st.sidebar.success("✅ System Initialized")
        if st.session_state.get('preprocessing_complete', False):
            st.sidebar.success("✅ Preprocessing Complete")
        else:
            st.sidebar.warning("⚠️ Preprocessing Required")
    else:
        st.sidebar.error("❌ System Not Initialized")

def show_graph_visualization():
    """Show graph visualization thumbnail and controls"""
    if not st.session_state.get('preprocessing_complete', False):
        st.info("📊 Run preprocessing pipeline to see graph visualizations")
        return
    
    st.subheader("🕸️ Knowledge Graph Visualization")
    
    # Create two columns for visualization options
    col1, col2 = st.columns([2, 1])
    
    with col1:
        # Generate or display visualizations
        if st.session_state.pipeline and st.session_state.pipeline.kg_builder:
            try:
                visualizer = st.session_state.pipeline.kg_builder.get_visualizer()
                
                # Layout selection
                layout = st.selectbox("Graph Layout", ["spring", "circular", "random", "shell"])
                
                # Create interactive plotly graph
                fig = visualizer.create_plotly_visualization(layout=layout, width=700, height=500)
                st.plotly_chart(fig, use_container_width=True)
                
                # Additional visualizations in expandable sections
                with st.expander("📈 Statistics Dashboard"):
                    stats_fig = visualizer.create_statistics_dashboard()
                    st.plotly_chart(stats_fig, use_container_width=True)
                
                with st.expander("🥧 Entity Distribution"):
                    sunburst_fig = visualizer.create_sunburst_visualization()
                    st.plotly_chart(sunburst_fig, use_container_width=True)
                
            except Exception as e:
                st.error(f"Error creating visualizations: {str(e)}")
    
    with col2:
        # Graph information panel
        st.markdown("### 📊 Graph Info")
        
        if st.session_state.get('kg_stats'):
            stats = st.session_state.kg_stats
            st.markdown(f"""
            <div class="metric-card">
                <p><strong>Nodes:</strong> {stats.get('kg_nodes', 0)}</p>
                <p><strong>Edges:</strong> {stats.get('kg_relationships', 0)}</p>
                <p><strong>Topics:</strong> {stats.get('topics_processed', 0)}</p>
                <p><strong>Maps:</strong> {stats.get('maps_processed', 0)}</p>
            </div>
            """, unsafe_allow_html=True)
        
        # Entity type legend
        st.markdown("### 🎨 Entity Types")
        entity_colors = {
            'concept': '🔴',
            'task': '🟢', 
            'reference': '🔵',
            'map': '🟣',
            'person': '🟡',
            'product': '🟪',
            'org': '🟦'
        }
        
        for entity_type, emoji in entity_colors.items():
            st.markdown(f"{emoji} {entity_type.title()}")
        
        # Export options
        st.markdown("### 💾 Export")
        if st.button("📥 Export All Visualizations"):
            try:
                viz_paths = st.session_state.pipeline.kg_builder.visualize_graph("./exported_visualizations")
                st.success(f"Visualizations exported to ./exported_visualizations")
                
                # Show download buttons
                for viz_type, path in viz_paths.items():
                    if Path(path).exists():
                        with open(path, 'rb') as f:
                            st.download_button(
                                label=f"Download {viz_type.title()}",
                                data=f.read(),
                                file_name=Path(path).name,
                                key=f"download_{viz_type}"
                            )
            except Exception as e:
                st.error(f"Export failed: {str(e)}")
        
        # Node exploration
        st.markdown("### 🔍 Explore Nodes")
        if st.session_state.pipeline and st.session_state.pipeline.kg_builder:
            kg = st.session_state.pipeline.kg_builder
            nodes = list(kg.graph.nodes())
            
            if nodes:
                selected_node = st.selectbox("Select Node to Explore", nodes)
                
                if selected_node:
                    node_info = visualizer.get_node_neighbors_info(selected_node)
                    if node_info:
                        st.markdown(f"**Node:** {node_info['node']['name']}")
                        st.markdown(f"**Type:** {node_info['node']['type']}")
                        st.markdown(f"**Degree:** {node_info['node']['degree']}")
                        
                        if node_info['neighbors']:
                            st.markdown("**Neighbors:**")
                            for neighbor in node_info['neighbors'][:5]:
                                st.markdown(f"• {neighbor['name']} ({neighbor['relationship_type']})")

def main_chat_interface():
    """Main chat interface"""
    st.title("🤖 DITA Knowledge Graph RAG Chat")
    st.markdown("Ask questions about your DITA documentation using AI-powered search and knowledge graph traversal.")
    
    # Create tabs for different views
    tab1, tab2 = st.tabs(["💬 Chat", "🕸️ Graph Visualization"])
    
    with tab1:
        # Display chat history
        if st.session_state.chat_history:
            for message in st.session_state.chat_history:
                display_chat_message(message, message['type'])
        
        # Chat input
        if prompt := st.chat_input("Ask a question about your DITA documentation..."):
            if not st.session_state.pipeline:
                st.error("Please initialize the system first!")
                return
            
            if not st.session_state.get('preprocessing_complete', False):
                st.error("Please run the preprocessing pipeline first!")
                return
            
            # Process the query
            process_query(prompt)
            
            # Rerun to display the new message
            st.rerun()
    
    with tab2:
        show_graph_visualization()

def main():
    """Main application"""
    # Load environment variables
    load_environment_variables()
    
    # Initialize session state
    initialize_session_state()
    
    # Render sidebar
    sidebar_configuration()
    
    # Main interface
    main_chat_interface()
    
    # Footer
    st.markdown("---")
    st.markdown("🚀 Powered by LangGraph, Neo4j, ChromaDB, and Mistral/OpenAI")

if __name__ == "__main__":
    main()
