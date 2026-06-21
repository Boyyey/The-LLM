"""
Retrieval-Augmented Generation (RAG) Module
Implements document retrieval using FAISS for augmented generation.
"""

import json
from pathlib import Path
from typing import List, Dict, Optional
import numpy as np
import pickle


class SimpleEmbedding:
    """Simple embedding using character n-grams (no external dependencies)."""
    
    def __init__(self, ngram_size: int = 3, max_features: int = 1000):
        self.ngram_size = ngram_size
        self.max_features = max_features
        self.vocabulary = {}
        self.idf = {}
    
    def extract_ngrams(self, text: str) -> Dict[str, int]:
        """Extract character n-grams from text."""
        ngrams = {}
        for i in range(len(text) - self.ngram_size + 1):
            ngram = text[i:i + self.ngram_size]
            ngrams[ngram] = ngrams.get(ngram, 0) + 1
        return ngrams
    
    def fit(self, texts: List[str]):
        """Build vocabulary from texts."""
        # Count n-gram frequencies
        doc_freq = defaultdict(int)
        total_docs = len(texts)
        
        for text in texts:
            ngrams = set(self.extract_ngrams(text).keys())
            for ngram in ngrams:
                doc_freq[ngram] += 1
        
        # Select top n-grams
        sorted_ngrams = sorted(doc_freq.items(), key=lambda x: x[1], reverse=True)
        top_ngrams = sorted_ngrams[:self.max_features]
        
        # Create vocabulary
        for idx, (ngram, freq) in enumerate(top_ngrams):
            self.vocabulary[ngram] = idx
            self.idf[ngram] = np.log(total_docs / (freq + 1))
    
    def transform(self, text: str) -> np.ndarray:
        """Transform text to embedding vector."""
        ngrams = self.extract_ngrams(text)
        vector = np.zeros(self.max_features)
        
        for ngram, count in ngrams.items():
            if ngram in self.vocabulary:
                idx = self.vocabulary[ngram]
                vector[idx] = count * self.idf.get(ngram, 1.0)
        
        # Normalize
        norm = np.linalg.norm(vector)
        if norm > 0:
            vector = vector / norm
        
        return vector
    
    def fit_transform(self, texts: List[str]) -> np.ndarray:
        """Fit and transform texts."""
        self.fit(texts)
        return np.array([self.transform(text) for text in texts])


class SimpleFAISS:
    """Simple vector similarity search (FAISS-like without external dependency)."""
    
    def __init__(self, dimension: int):
        self.dimension = dimension
        self.vectors = []
        self.metadata = []
    
    def add(self, vectors: np.ndarray, metadata: List[Dict]):
        """Add vectors to index."""
        for vec, meta in zip(vectors, metadata):
            self.vectors.append(vec)
            self.metadata.append(meta)
    
    def search(self, query_vector: np.ndarray, k: int = 5) -> List[Dict]:
        """Search for similar vectors."""
        if not self.vectors:
            return []
        
        # Compute similarities
        similarities = []
        for idx, vec in enumerate(self.vectors):
            similarity = np.dot(query_vector, vec)
            similarities.append((similarity, idx))
        
        # Sort by similarity
        similarities.sort(reverse=True, key=lambda x: x[0])
        
        # Return top k results
        results = []
        for sim, idx in similarities[:k]:
            result = self.metadata[idx].copy()
            result['score'] = float(sim)
            results.append(result)
        
        return results
    
    def save(self, path: str):
        """Save index to file."""
        data = {
            'vectors': self.vectors,
            'metadata': self.metadata
        }
        with open(path, 'wb') as f:
            pickle.dump(data, f)
    
    def load(self, path: str):
        """Load index from file."""
        with open(path, 'rb') as f:
            data = pickle.load(f)
        self.vectors = data['vectors']
        self.metadata = data['metadata']


class RAGSystem:
    """Retrieval-Augmented Generation system."""
    
    def __init__(self, embedding_dim: int = 1000):
        self.embedding = SimpleEmbedding(max_features=embedding_dim)
        self.index = SimpleFAISS(embedding_dim)
        self.documents = []
        self.is_built = False
    
    def add_documents(self, texts: List[str], metadata: Optional[List[Dict]] = None):
        """
        Add documents to the RAG system.
        
        Args:
            texts: List of document texts
            metadata: Optional metadata for each document
        """
        if metadata is None:
            metadata = [{'id': i, 'source': 'unknown'} for i in range(len(texts))]
        
        for text, meta in zip(texts, metadata):
            self.documents.append({
                'text': text,
                'metadata': meta
            })
    
    def build_index(self):
        """Build the retrieval index."""
        if not self.documents:
            print("No documents to index")
            return
        
        print(f"Building RAG index with {len(self.documents)} documents...")
        
        # Extract texts
        texts = [doc['text'] for doc in self.documents]
        
        # Fit embedding model
        print("Training embedding model...")
        self.embedding.fit(texts)
        
        # Generate embeddings
        print("Generating embeddings...")
        embeddings = self.embedding.fit_transform(texts)
        
        # Build index
        print("Building search index...")
        metadata = [doc['metadata'] for doc in self.documents]
        for i, (emb, meta) in enumerate(zip(embeddings, metadata)):
            meta_with_text = meta.copy()
            meta_with_text['text'] = self.documents[i]['text']
            self.index.add(np.array([emb]), [meta_with_text])
        
        self.is_built = True
        print("RAG index built successfully")
    
    def retrieve(self, query: str, k: int = 5) -> List[Dict]:
        """
        Retrieve relevant documents for a query.
        
        Args:
            query: Query text
            k: Number of documents to retrieve
            
        Returns:
            List of retrieved documents with scores
        """
        if not self.is_built:
            print("RAG index not built. Call build_index() first.")
            return []
        
        # Generate query embedding
        query_vector = self.embedding.transform(query)
        
        # Search
        results = self.index.search(query_vector, k=k)
        
        return results
    
    def build_from_corpus(self, corpus_file: str, chunk_size: int = 500):
        """
        Build RAG system from a text corpus.
        
        Args:
            corpus_file: Path to corpus file
            chunk_size: Size of text chunks
        """
        print(f"Building RAG from {corpus_file}...")
        
        with open(corpus_file, 'r', encoding='utf-8') as f:
            text = f.read()
        
        # Split into chunks
        chunks = []
        words = text.split()
        
        for i in range(0, len(words), chunk_size):
            chunk = ' '.join(words[i:i + chunk_size])
            if len(chunk) > 50:
                chunks.append(chunk)
        
        print(f"Created {len(chunks)} chunks")
        
        # Add documents
        metadata = [{'id': i, 'source': corpus_file} for i in range(len(chunks))]
        self.add_documents(chunks, metadata)
        
        # Build index
        self.build_index()
    
    def save_index(self, path: str):
        """Save RAG index to file."""
        if not self.is_built:
            print("No index to save")
            return
        
        # Save index
        self.index.save(path)
        
        # Save embedding model
        embedding_path = path.replace('.faiss', '_embedding.pkl')
        with open(embedding_path, 'wb') as f:
            pickle.dump(self.embedding, f)
        
        print(f"RAG index saved to {path}")
    
    def load_index(self, path: str):
        """Load RAG index from file."""
        # Load index
        self.index.load(path)
        
        # Load embedding model
        embedding_path = path.replace('.faiss', '_embedding.pkl')
        with open(embedding_path, 'rb') as f:
            self.embedding = pickle.load(f)
        
        self.is_built = True
        print(f"RAG index loaded from {path}")
    
    def get_statistics(self) -> Dict:
        """Get RAG system statistics."""
        return {
            'num_documents': len(self.documents),
            'index_built': self.is_built,
            'embedding_dim': self.embedding.max_features,
            'vocabulary_size': len(self.embedding.vocabulary)
        }


from collections import defaultdict


if __name__ == "__main__":
    # Build RAG system from corpus
    rag = RAGSystem(embedding_dim=1000)
    
    corpus_file = "data/processed/combined_corpus.txt"
    if Path(corpus_file).exists():
        rag.build_from_corpus(corpus_file, chunk_size=500)
        rag.save_index("data/rag_index.faiss")
        
        # Print statistics
        stats = rag.get_statistics()
        print("\nRAG System Statistics:")
        print(f"  Documents: {stats['num_documents']}")
        print(f"  Index Built: {stats['index_built']}")
        print(f"  Embedding Dim: {stats['embedding_dim']}")
        print(f"  Vocabulary Size: {stats['vocabulary_size']}")
        
        # Test retrieval
        print("\nTesting retrieval...")
        query = "ما هو الذكاء الاصطناعي"
        results = rag.retrieve(query, k=3)
        print(f"\nQuery: {query}")
        print("Retrieved documents:")
        for i, result in enumerate(results):
            print(f"  {i+1}. Score: {result['score']:.4f}")
            print(f"     Text: {result['text'][:100]}...")
    else:
        print("Corpus file not found. Run data preprocessing first.")
