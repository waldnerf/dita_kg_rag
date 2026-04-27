"""
DITA Document Parser for Knowledge Graph Construction
Parses DITA topics and maps to extract structured content and relationships
"""

import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List, Optional, Any
from dataclasses import dataclass
import re
from bs4 import BeautifulSoup


@dataclass
class DitaTopic:
    """Represents a DITA topic with metadata and content"""
    id: str
    title: str
    content: str
    topic_type: str  # topic, concept, task, reference
    metadata: Dict[str, Any]
    references: List[str]
    parent_topics: List[str]
    child_topics: List[str]


@dataclass
class DitaMap:
    """Represents a DITA map with hierarchy and relationships"""
    id: str
    title: str
    topicrefs: List[Dict[str, Any]]
    relationships: List[Dict[str, Any]]


class DitaParser:
    """Parser for DITA XML documents"""
    
    def __init__(self):
        self.namespaces = {
            'dita': 'http://dita.oasis-open.org/architecture/2005/'
        }
    
    def parse_topic(self, file_path: Path) -> Optional[DitaTopic]:
        """Parse a single DITA topic file"""
        try:
            tree = ET.parse(file_path)
            root = tree.getroot()
            
            # Remove namespace for easier parsing
            self._remove_namespaces(root)
            
            topic_id = root.get('id', file_path.stem)
            topic_type = root.tag.replace('topic', '').replace('concept', '').replace('task', '').replace('reference', '') or 'topic'
            
            # Extract title
            title_elem = root.find('.//title')
            title = title_elem.text if title_elem is not None else ""
            
            # Extract content (clean HTML)
            content = self._extract_content(root)
            
            # Extract metadata
            metadata = self._extract_metadata(root)
            
            # Extract references
            references = self._extract_references(root)
            
            return DitaTopic(
                id=topic_id,
                title=title,
                content=content,
                topic_type=topic_type,
                metadata=metadata,
                references=references,
                parent_topics=[],
                child_topics=[]
            )
            
        except Exception as e:
            print(f"Error parsing {file_path}: {e}")
            return None
    
    def parse_map(self, file_path: Path) -> Optional[DitaMap]:
        """Parse a DITA map file"""
        try:
            tree = ET.parse(file_path)
            root = tree.getroot()
            
            self._remove_namespaces(root)
            
            map_id = root.get('id', file_path.stem)
            
            # Extract title
            title_elem = root.find('.//title')
            title = title_elem.text if title_elem is not None else ""
            
            # Extract topicrefs
            topicrefs = self._extract_topicrefs(root)
            
            # Extract relationships
            relationships = self._extract_relationships(root)
            
            return DitaMap(
                id=map_id,
                title=title,
                topicrefs=topicrefs,
                relationships=relationships
            )
            
        except Exception as e:
            print(f"Error parsing map {file_path}: {e}")
            return None
    
    def _remove_namespaces(self, elem):
        """Remove XML namespaces for easier parsing"""
        for elem in elem.iter():
            if '}' in elem.tag:
                elem.tag = elem.tag.split('}')[1]
    
    def _extract_content(self, root) -> str:
        """Extract clean text content from topic"""
        # Remove title from content to avoid duplication
        for title in root.findall('.//title'):
            title.parent.remove(title)
        
        # Convert to string and clean HTML
        content_str = ET.tostring(root, encoding='unicode')
        soup = BeautifulSoup(content_str, 'html.parser')
        
        # Get text content
        text = soup.get_text(separator=' ', strip=True)
        
        # Clean up whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        return text
    
    def _extract_metadata(self, root) -> Dict[str, Any]:
        """Extract metadata from topic"""
        metadata = {}
        
        # Extract prolog metadata
        prolog = root.find('.//prolog')
        if prolog is not None:
            for child in prolog:
                if child.tag == 'metadata':
                    for meta in child:
                        if meta.tag == 'keywords':
                            keywords = []
                            for keyword in meta.findall('.//keyword'):
                                if keyword.text:
                                    keywords.append(keyword.text)
                            metadata['keywords'] = keywords
                        elif meta.tag == 'prodinfo':
                            metadata['product'] = meta.get('prodname', '')
                        elif meta.tag == 'audience':
                            metadata['audience'] = meta.get('type', '')
        
        # Extract other attributes
        for attr in ['class', 'outputclass', 'domains']:
            if attr in root.attrib:
                metadata[attr] = root.attrib[attr]
        
        return metadata
    
    def _extract_references(self, root) -> List[str]:
        """Extract references to other topics"""
        references = []
        
        # Find xref and link elements
        for elem in root.findall('.//xref'):
            href = elem.get('href')
            if href:
                references.append(href)
        
        for elem in root.findall('.//link'):
            href = elem.get('href')
            if href:
                references.append(href)
        
        return references
    
    def _extract_topicrefs(self, root) -> List[Dict[str, Any]]:
        """Extract topic references from map"""
        topicrefs = []
        
        for topicref in root.findall('.//topicref'):
            href = topicref.get('href')
            if href:
                topicref_data = {
                    'href': href,
                    'navtitle': topicref.get('navtitle', ''),
                    'type': topicref.get('type', 'topic'),
                    'scope': topicref.get('scope', 'local'),
                    'format': topicref.get('format', 'dita')
                }
                topicrefs.append(topicref_data)
        
        return topicrefs
    
    def _extract_relationships(self, root) -> List[Dict[str, Any]]:
        """Extract relationships from map"""
        relationships = []
        
        # Find reltable elements
        for reltable in root.findall('.//reltable'):
            for relrow in reltable.findall('.//relrow'):
                rel_cells = relrow.findall('.//relcell')
                if len(rel_cells) >= 2:
                    source = rel_cells[0].find('.//topicref')
                    targets = rel_cells[1].findall('.//topicref')
                    
                    if source is not None:
                        source_href = source.get('href', '')
                        for target in targets:
                            target_href = target.get('href', '')
                            if source_href and target_href:
                                relationships.append({
                                    'source': source_href,
                                    'target': target_href,
                                    'type': 'related'
                                })
        
        return relationships
    
    def parse_directory(self, directory: Path) -> Dict[str, Any]:
        """Parse all DITA files in a directory"""
        topics = []
        maps = []
        
        # Find all DITA files
        dita_files = list(directory.rglob('*.dita')) + list(directory.rglob('*.xml'))
        
        for file_path in dita_files:
            if file_path.name.endswith('.ditamap') or 'map' in file_path.name.lower():
                dita_map = self.parse_map(file_path)
                if dita_map:
                    maps.append(dita_map)
            else:
                topic = self.parse_topic(file_path)
                if topic:
                    topics.append(topic)
        
        return {
            'topics': topics,
            'maps': maps,
            'total_files': len(dita_files)
        }
