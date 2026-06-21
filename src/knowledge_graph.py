"""
Knowledge Graph Module
Extracts and manages a knowledge graph from Arabic text.
"""

import json
from pathlib import Path
from typing import List, Dict, Set, Optional
import re
from collections import defaultdict
import networkx as nx
from dataclasses import dataclass


@dataclass
class Concept:
    """Represents a concept in the knowledge graph."""
    id: str
    name: str
    description: str
    category: str
    source: str


class KnowledgeGraph:
    """Manages a knowledge graph of concepts and relationships."""
    
    def __init__(self):
        self.graph = nx.DiGraph()
        self.concepts: Dict[str, Concept] = {}
        self.concept_id_counter = 0
    
    def generate_concept_id(self) -> str:
        """Generate a unique concept ID."""
        self.concept_id_counter += 1
        return f"concept_{self.concept_id_counter}"
    
    def add_concept(self, name: str, description: str = "", 
                   category: str = "general", source: str = "") -> str:
        """
        Add a concept to the knowledge graph.
        
        Args:
            name: Concept name
            description: Concept description
            category: Concept category
            source: Source document
            
        Returns:
            Concept ID
        """
        concept_id = self.generate_concept_id()
        concept = Concept(
            id=concept_id,
            name=name,
            description=description,
            category=category,
            source=source
        )
        
        self.concepts[concept_id] = concept
        self.graph.add_node(concept_id, **concept.__dict__)
        
        return concept_id
    
    def add_relationship(self, source_id: str, target_id: str, 
                       relation_type: str = "related_to", weight: float = 1.0):
        """
        Add a relationship between two concepts.
        
        Args:
            source_id: Source concept ID
            target_id: Target concept ID
            relation_type: Type of relationship
            weight: Relationship weight
        """
        if source_id in self.graph and target_id in self.graph:
            self.graph.add_edge(source_id, target_id, 
                              relation=relation_type, weight=weight)
    
    def extract_concepts_from_text(self, text: str, source: str = "") -> List[str]:
        """
        Extract concepts from Arabic text using simple patterns.
        
        Args:
            text: Input text
            source: Source document
            
        Returns:
            List of concept IDs
        """
        # Simple pattern matching for Arabic concepts
        # This is a basic implementation - can be enhanced with NER
        
        # Patterns for common concept indicators
        patterns = [
            r'(?:ما هو|ما هي|مفهوم|تعريف)\s+([^\s،.]+)',
            r'([^\s،.]+)\s+(?:هو|هي|يعتبر|يُعرف)',
            r'([^\s،.]+)\s+(?:الفلسفة|العلم|المفهوم|النظرية)',
        ]
        
        extracted_concepts = []
        seen_concepts = set()
        
        for pattern in patterns:
            matches = re.finditer(pattern, text)
            for match in matches:
                concept_name = match.group(1).strip()
                if len(concept_name) > 2 and concept_name not in seen_concepts:
                    # Extract surrounding context for description
                    start = max(0, match.start() - 50)
                    end = min(len(text), match.end() + 100)
                    description = text[start:end].strip()
                    
                    concept_id = self.add_concept(
                        name=concept_name,
                        description=description,
                        category="extracted",
                        source=source
                    )
                    
                    extracted_concepts.append(concept_id)
                    seen_concepts.add(concept_name)
        
        return extracted_concepts
    
    def extract_relationships_from_text(self, text: str, 
                                       concept_ids: List[str]) -> List[tuple]:
        """
        Extract relationships between concepts from text.
        
        Args:
            text: Input text
            concept_ids: List of concept IDs in the text
            
        Returns:
            List of (source_id, target_id, relation_type) tuples
        """
        relationships = []
        
        # Simple co-occurrence based relationships
        # Concepts appearing in the same sentence are likely related
        sentences = re.split(r'[.!?،]', text)
        
        for sentence in sentences:
            sentence = sentence.strip()
            if len(sentence) < 10:
                continue
            
            # Find which concepts appear in this sentence
            concepts_in_sentence = []
            for concept_id in concept_ids:
                concept = self.concepts[concept_id]
                if concept.name in sentence:
                    concepts_in_sentence.append(concept_id)
            
            # Create relationships between co-occurring concepts
            for i in range(len(concepts_in_sentence)):
                for j in range(i + 1, len(concepts_in_sentence)):
                    source_id = concepts_in_sentence[i]
                    target_id = concepts_in_sentence[j]
                    relationships.append((source_id, target_id, "co_occurs"))
        
        return relationships
    
    def build_from_corpus(self, corpus_file: str):
        """
        Build knowledge graph from a text corpus.
        
        Args:
            corpus_file: Path to corpus file
        """
        print(f"Building knowledge graph from {corpus_file}...")
        
        with open(corpus_file, 'r', encoding='utf-8') as f:
            text = f.read()
        
        # Split into chunks for processing
        chunks = text.split('\n\n')
        
        all_concept_ids = []
        
        for i, chunk in enumerate(chunks):
            if len(chunk) < 50:
                continue
            
            source = f"chunk_{i}"
            
            # Extract concepts
            concept_ids = self.extract_concepts_from_text(chunk, source)
            all_concept_ids.extend(concept_ids)
            
            # Extract relationships
            if len(concept_ids) > 1:
                relationships = self.extract_relationships_from_text(chunk, concept_ids)
                for source_id, target_id, rel_type in relationships:
                    self.add_relationship(source_id, target_id, rel_type)
            
            if (i + 1) % 100 == 0:
                print(f"Processed {i + 1} chunks...")
        
        print(f"Knowledge graph built: {len(self.concepts)} concepts, {self.graph.number_of_edges()} edges")
    
    def get_concept(self, concept_id: str) -> Optional[Dict]:
        """Get concept details."""
        if concept_id in self.concepts:
            concept = self.concepts[concept_id]
            return {
                'id': concept.id,
                'name': concept.name,
                'description': concept.description,
                'category': concept.category,
                'source': concept.source
            }
        return None
    
    def get_related_concepts(self, concept_id: str, k: int = 10) -> List[Dict]:
        """
        Get concepts related to a given concept.
        
        Args:
            concept_id: Concept ID
            k: Number of related concepts to return
            
        Returns:
            List of related concepts
        """
        if concept_id not in self.graph:
            return []
        
        related = []
        
        # Get neighbors
        neighbors = list(self.graph.neighbors(concept_id))
        
        # Also get predecessors (incoming edges)
        predecessors = list(self.graph.predecessors(concept_id))
        
        all_related = list(set(neighbors + predecessors))
        
        # Sort by edge weight
        for rel_id in all_related[:k]:
            if rel_id in self.concepts:
                concept = self.concepts[rel_id]
                related.append({
                    'id': concept.id,
                    'name': concept.name,
                    'description': concept.description,
                    'category': concept.category
                })
        
        return related
    
    def search(self, query: str, limit: int = 20) -> List[Dict]:
        """
        Search for concepts by name.
        
        Args:
            query: Search query
            limit: Maximum results
            
        Returns:
            List of matching concepts
        """
        results = []
        
        for concept_id, concept in self.concepts.items():
            if query.lower() in concept.name.lower():
                results.append({
                    'id': concept.id,
                    'name': concept.name,
                    'description': concept.description,
                    'category': concept.category
                })
            
            if len(results) >= limit:
                break
        
        return results
    
    def get_nodes(self, limit: int = 100) -> List[Dict]:
        """Get nodes for visualization."""
        nodes = []
        for i, (concept_id, concept) in enumerate(self.concepts.items()):
            if i >= limit:
                break
            nodes.append({
                'id': concept.id,
                'name': concept.name,
                'category': concept.category
            })
        return nodes
    
    def get_edges(self, limit: int = 200) -> List[Dict]:
        """Get edges for visualization."""
        edges = []
        for i, (source, target, data) in enumerate(self.graph.edges(data=True)):
            if i >= limit:
                break
            edges.append({
                'source': source,
                'target': target,
                'relation': data.get('relation', 'related'),
                'weight': data.get('weight', 1.0)
            })
        return edges
    
    def save(self, output_path: str):
        """Save knowledge graph to JSON file."""
        data = {
            'concepts': [c.__dict__ for c in self.concepts.values()],
            'edges': [
                {
                    'source': source,
                    'target': target,
                    'relation': data.get('relation', 'related'),
                    'weight': data.get('weight', 1.0)
                }
                for source, target, data in self.graph.edges(data=True)
            ]
        }
        
        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        
        print(f"Knowledge graph saved to {output_path}")
    
    def load(self, input_path: str):
        """Load knowledge graph from JSON file."""
        with open(input_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # Load concepts
        for concept_data in data['concepts']:
            concept = Concept(**concept_data)
            self.concepts[concept.id] = concept
            self.graph.add_node(concept.id, **concept.__dict__)
        
        # Load edges
        for edge_data in data['edges']:
            self.graph.add_edge(
                edge_data['source'],
                edge_data['target'],
                relation=edge_data.get('relation', 'related'),
                weight=edge_data.get('weight', 1.0)
            )
        
        # Update counter
        if self.concepts:
            max_id = max(int(cid.split('_')[1]) for cid in self.concepts.keys())
            self.concept_id_counter = max_id
        
        print(f"Knowledge graph loaded: {len(self.concepts)} concepts, {self.graph.number_of_edges()} edges")
    
    def get_statistics(self) -> Dict:
        """Get graph statistics."""
        return {
            'num_concepts': len(self.concepts),
            'num_edges': self.graph.number_of_edges(),
            'num_categories': len(set(c.category for c in self.concepts.values())),
            'density': nx.density(self.graph) if self.graph.number_of_nodes() > 0 else 0
        }


if __name__ == "__main__":
    # Build knowledge graph from corpus
    kg = KnowledgeGraph()
    
    corpus_file = "data/processed/combined_corpus.txt"
    if Path(corpus_file).exists():
        kg.build_from_corpus(corpus_file)
        kg.save("data/knowledge_graph.json")
        
        # Print statistics
        stats = kg.get_statistics()
        print("\nKnowledge Graph Statistics:")
        print(f"  Concepts: {stats['num_concepts']}")
        print(f"  Edges: {stats['num_edges']}")
        print(f"  Categories: {stats['num_categories']}")
        print(f"  Density: {stats['density']:.4f}")
        
        # Test search
        print("\nTesting search...")
        results = kg.search("الذكاء", limit=5)
        for result in results:
            print(f"  - {result['name']}: {result['description'][:50]}...")
    else:
        print("Corpus file not found. Run data preprocessing first.")
