"""
NetworkX Graph Visualization for DITA Knowledge Graph
Provides visualization capabilities for the knowledge graph using matplotlib and plotly
"""

import networkx as nx
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import numpy as np
from typing import Dict, List, Any, Optional, Tuple
from pathlib import Path
import json
import colorsys

class GraphVisualizer:
    """Visualizes NetworkX knowledge graphs with multiple visualization options"""
    
    def __init__(self, knowledge_graph):
        self.kg = knowledge_graph
        self.graph = knowledge_graph.graph
        
        # Color schemes for different entity types
        self.color_schemes = {
            'concept': '#FF6B6B',      # Red
            'task': '#4ECDC4',        # Teal
            'reference': '#45B7D1',    # Blue
            'map': '#96CEB4',         # Green
            'person': '#FECA57',      # Yellow
            'product': '#FF9FF3',     # Pink
            'org': '#54A0FF',         # Light Blue
            'gpe': '#48DBFB',         # Sky Blue
            'event': '#FD79A8',       # Rose
            'default': '#95A5A6'      # Gray
        }
    
    def get_node_color(self, node_type: str) -> str:
        """Get color for node type"""
        return self.color_schemes.get(node_type.lower(), self.color_schemes['default'])
    
    def create_matplotlib_visualization(self, 
                                      layout: str = 'spring',
                                      figsize: Tuple[int, int] = (12, 8),
                                      node_size: int = 800,
                                      font_size: int = 10,
                                      save_path: Optional[str] = None) -> plt.Figure:
        """Create matplotlib visualization of the knowledge graph"""
        plt.figure(figsize=figsize)
        
        # Choose layout
        if layout == 'spring':
            pos = nx.spring_layout(self.graph, k=1, iterations=50)
        elif layout == 'circular':
            pos = nx.circular_layout(self.graph)
        elif layout == 'random':
            pos = nx.random_layout(self.graph)
        elif layout == 'shell':
            pos = nx.shell_layout(self.graph)
        else:
            pos = nx.spring_layout(self.graph)
        
        # Get node colors based on type
        node_colors = []
        for node in self.graph.nodes():
            node_type = self.graph.nodes[node].get('type', 'default')
            node_colors.append(self.get_node_color(node_type))
        
        # Draw the graph
        nx.draw_networkx_nodes(
            self.graph, pos, 
            node_color=node_colors,
            node_size=node_size,
            alpha=0.8
        )
        
        nx.draw_networkx_edges(
            self.graph, pos,
            edge_color='gray',
            alpha=0.6,
            arrows=True,
            arrowsize=20,
            arrowstyle='->,head_width=0.4,head_length=0.8'
        )
        
        # Draw labels for important nodes (limit to avoid clutter)
        important_nodes = [n for n in self.graph.nodes() 
                          if self.graph.degree(n) > 1 or len(self.graph.nodes()) < 20]
        
        if important_nodes:
            labels = {node: self.graph.nodes[node].get('name', node)[:15] 
                     for node in important_nodes}
            nx.draw_networkx_labels(
                self.graph, pos, labels, 
                font_size=font_size,
                font_weight='bold'
            )
        
        plt.title("DITA Knowledge Graph Visualization", fontsize=16, fontweight='bold')
        plt.axis('off')
        
        # Add legend
        legend_elements = []
        for node_type, color in self.color_schemes.items():
            if node_type in set(self.graph.nodes[node].get('type', 'default') 
                              for node in self.graph.nodes()):
                legend_elements.append(plt.Line2D([0], [0], marker='o', color='w', 
                                               markerfacecolor=color, markersize=10, label=node_type))
        
        if legend_elements:
            plt.legend(handles=legend_elements, loc='upper right', bbox_to_anchor=(1.15, 1))
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return plt.gcf()
    
    def create_plotly_visualization(self, 
                                  layout: str = 'spring',
                                  width: int = 1000,
                                  height: int = 700) -> go.Figure:
        """Create interactive plotly visualization of the knowledge graph"""
        # Choose layout
        if layout == 'spring':
            pos = nx.spring_layout(self.graph, k=1, iterations=50)
        elif layout == 'circular':
            pos = nx.circular_layout(self.graph)
        elif layout == 'random':
            pos = nx.random_layout(self.graph)
        else:
            pos = nx.spring_layout(self.graph)
        
        # Prepare edge traces
        edge_x = []
        edge_y = []
        
        for edge in self.graph.edges():
            x0, y0 = pos[edge[0]]
            x1, y1 = pos[edge[1]]
            edge_x.extend([x0, x1, None])
            edge_y.extend([y0, y1, None])
        
        edge_trace = go.Scatter(
            x=edge_x, y=edge_y,
            line=dict(width=1, color='#888'),
            hoverinfo='none',
            mode='lines'
        )
        
        # Prepare node traces
        node_traces = {}
        
        for node in self.graph.nodes():
            node_data = self.graph.nodes[node]
            node_type = node_data.get('type', 'default')
            color = self.get_node_color(node_type)
            
            if node_type not in node_traces:
                node_traces[node_type] = {
                    'x': [], 'y': [], 'text': [], 'hoverinfo': 'text',
                    'mode': 'markers+text',
                    'marker': dict(
                        size=20,
                        color=color,
                        line=dict(width=2, color='white')
                    ),
                    'textposition': 'middle center',
                    'name': node_type
                }
            
            x, y = pos[node]
            node_traces[node_type]['x'].append(x)
            node_traces[node_type]['y'].append(y)
            
            # Create hover text
            name = node_data.get('name', node)
            description = node_data.get('description', '')
            hover_text = f"<b>{name}</b><br>Type: {node_type}<br>ID: {node}"
            if description:
                hover_text += f"<br>{description[:100]}..."
            
            node_traces[node_type]['hoverinfo'].append(hover_text)
            node_traces[node_type]['text'].append(name[:10] if len(name) > 10 else name)
        
        # Create figure
        fig = go.Figure(data=[edge_trace] + list(node_traces.values()))
        
        fig.update_layout(
            title="Interactive DITA Knowledge Graph",
            titlefont_size=16,
            showlegend=True,
            hovermode='closest',
            margin=dict(b=20,l=5,r=5,t=40),
            annotations=[ dict(
                text="Hover over nodes for details. Click and drag to pan.",
                showarrow=False,
                xref="paper", yref="paper",
                x=0.005, y=-0.002,
                xanchor='left', yanchor='bottom',
                font=dict(color="#888", size=12)
            )],
            xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            width=width,
            height=height
        )
        
        return fig
    
    def create_sunburst_visualization(self) -> go.Figure:
        """Create sunburst visualization showing entity type hierarchy"""
        # Count entities by type
        type_counts = {}
        for node in self.graph.nodes():
            node_type = self.graph.nodes[node].get('type', 'default')
            if node_type not in type_counts:
                type_counts[node_type] = []
            type_counts[node_type].append(node)
        
        # Prepare data for sunburst
        labels = ['All Entities']
        parents = ['']
        values = [len(self.graph.nodes())]
        colors = ['#1f77b4']
        
        for node_type, nodes in type_counts.items():
            labels.append(node_type)
            parents.append('All Entities')
            values.append(len(nodes))
            colors.append(self.get_node_color(node_type))
        
        fig = go.Figure(go.Sunburst(
            labels=labels,
            parents=parents,
            values=values,
            branchvalues="total",
            hovertemplate='<b>%{label}</b><br>Count: %{value}<extra></extra>',
            marker=dict(colors=colors)
        ))
        
        fig.update_layout(
            title="Entity Type Distribution",
            width=600,
            height=600
        )
        
        return fig
    
    def create_statistics_dashboard(self) -> go.Figure:
        """Create a dashboard with graph statistics"""
        stats = self.kg.get_graph_statistics()
        
        # Create subplots
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Entity Types', 'Relationship Types', 'Graph Metrics', 'Degree Distribution'),
            specs=[[{"type": "bar"}, {"type": "bar"}],
                   [{"type": "scatter"}, {"type": "histogram"}]]
        )
        
        # Entity types bar chart
        entity_types = list(stats['entity_types'].keys())
        entity_counts = list(stats['entity_types'].values())
        entity_colors = [self.get_node_color(t) for t in entity_types]
        
        fig.add_trace(
            go.Bar(x=entity_types, y=entity_counts, marker_color=entity_colors, name='Entities'),
            row=1, col=1
        )
        
        # Relationship types bar chart
        rel_types = list(stats['relationship_types'].keys())
        rel_counts = list(stats['relationship_types'].values())
        
        fig.add_trace(
            go.Bar(x=rel_types, y=rel_counts, marker_color='lightblue', name='Relationships'),
            row=1, col=2
        )
        
        # Graph metrics
        metrics = ['Nodes', 'Edges', 'Density']
        metric_values = [stats['total_nodes'], stats['total_edges'], stats['density']]
        
        fig.add_trace(
            go.Scatter(x=metrics, y=metric_values, mode='markers+lines', 
                      marker=dict(size=10), name='Metrics'),
            row=2, col=1
        )
        
        # Degree distribution
        degrees = [self.graph.degree(node) for node in self.graph.nodes()]
        
        fig.add_trace(
            go.Histogram(x=degrees, nbinsx=20, name='Degree Distribution'),
            row=2, col=2
        )
        
        fig.update_layout(
            title="Knowledge Graph Statistics Dashboard",
            height=600,
            showlegend=False
        )
        
        return fig
    
    def export_visualizations(self, output_dir: str = "./visualizations"):
        """Export all visualizations to files"""
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True)
        
        # Matplotlib visualization
        fig = self.create_matplotlib_visualization()
        fig.savefig(output_path / "knowledge_graph_matplotlib.png", dpi=300, bbox_inches='tight')
        plt.close(fig)
        
        # Plotly visualizations
        plotly_fig = self.create_plotly_visualization()
        plotly_fig.write_html(output_path / "knowledge_graph_interactive.html")
        
        sunburst_fig = self.create_sunburst_visualization()
        sunburst_fig.write_html(output_path / "entity_distribution.html")
        
        stats_fig = self.create_statistics_dashboard()
        stats_fig.write_html(output_path / "statistics_dashboard.html")
        
        print(f"Visualizations exported to {output_path}")
        
        return {
            'matplotlib': str(output_path / "knowledge_graph_matplotlib.png"),
            'interactive': str(output_path / "knowledge_graph_interactive.html"),
            'sunburst': str(output_path / "entity_distribution.html"),
            'statistics': str(output_path / "statistics_dashboard.html")
        }
    
    def get_node_neighbors_info(self, node_id: str) -> Dict[str, Any]:
        """Get detailed information about a node and its neighbors"""
        if node_id not in self.graph.nodes:
            return {}
        
        node_data = self.graph.nodes[node_id]
        neighbors = list(self.graph.neighbors(node_id))
        
        neighbor_info = []
        for neighbor in neighbors:
            neighbor_data = self.graph.nodes[neighbor]
            edge_data = self.graph.get_edge_data(node_id, neighbor)
            
            neighbor_info.append({
                'id': neighbor,
                'name': neighbor_data.get('name', neighbor),
                'type': neighbor_data.get('type', 'default'),
                'relationship_type': edge_data.get('type', 'unknown'),
                'properties': edge_data
            })
        
        return {
            'node': {
                'id': node_id,
                'name': node_data.get('name', node_id),
                'type': node_data.get('type', 'default'),
                'description': node_data.get('description', ''),
                'properties': {k: v for k, v in node_data.items() 
                            if k not in ['name', 'type', 'description']},
                'degree': self.graph.degree(node_id)
            },
            'neighbors': neighbor_info
        }
