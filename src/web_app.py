"""
Web-based Interface for Arabic LLM
Flask application with chat interface and knowledge graph visualization.
"""

from flask import Flask, render_template, request, jsonify, Response
import torch
from pathlib import Path
import json
import sys
import os

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from model import TinyGPT, ModelConfig
from tokenizer import ArabicTokenizer
from rag import RAGSystem
from knowledge_graph import KnowledgeGraph

app = Flask(__name__)

# Global variables for model and systems
model = None
tokenizer = None
rag_system = None
knowledge_graph = None


def load_systems():
    """Load model, tokenizer, RAG, and knowledge graph systems."""
    global model, tokenizer, rag_system, knowledge_graph
    
    print("Loading systems...")
    
    # Load tokenizer
    tokenizer_path = "models/arabic_tokenizer.model"
    if Path(tokenizer_path).exists():
        tokenizer = ArabicTokenizer(model_path=tokenizer_path)
        print("✓ Tokenizer loaded")
    else:
        print("⚠ Tokenizer not found")
    
    # Load model
    checkpoint_path = "checkpoints/best_model.pt"
    if Path(checkpoint_path).exists():
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        checkpoint = torch.load(checkpoint_path, map_location=device)
        
        config = checkpoint.get('config', ModelConfig(
            vocab_size=tokenizer.get_vocab_size() if tokenizer else 32000,
            max_seq_len=512,
            d_model=512,
            n_layers=6,
            n_heads=8,
            d_ff=2048
        ))
        
        model = TinyGPT(config).to(device)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()
        print(f"✓ Model loaded on {device}")
    else:
        print("⚠ Model checkpoint not found")
    
    # Load RAG system
    try:
        rag_system = RAGSystem()
        rag_system.load_index("data/rag_index.faiss")
        print("✓ RAG system loaded")
    except:
        print("⚠ RAG system not initialized (run rag.py first)")
    
    # Load knowledge graph
    try:
        knowledge_graph = KnowledgeGraph()
        knowledge_graph.load("data/knowledge_graph.json")
        print("✓ Knowledge graph loaded")
    except:
        print("⚠ Knowledge graph not initialized (run knowledge_graph.py first)")


@app.route('/')
def home():
    """Render the home page."""
    return render_template('index.html')


@app.route('/api/chat', methods=['POST'])
def chat():
    """Handle chat requests."""
    data = request.json
    prompt = data.get('prompt', '')
    use_rag = data.get('use_rag', False)
    use_kg = data.get('use_kg', False)
    temperature = data.get('temperature', 0.8)
    max_tokens = data.get('max_tokens', 200)
    
    if not prompt:
        return jsonify({'error': 'No prompt provided'}), 400
    
    if model is None or tokenizer is None:
        return jsonify({'error': 'Model not loaded'}), 500
    
    try:
        # Build context
        context = prompt
        
        # Add RAG context if enabled
        if use_rag and rag_system:
            retrieved_docs = rag_system.retrieve(prompt, k=3)
            rag_context = "\n".join([doc['text'] for doc in retrieved_docs])
            context = f"السياق: {rag_context}\n\nالسؤال: {prompt}"
        
        # Add knowledge graph context if enabled
        if use_kg and knowledge_graph:
            related_concepts = knowledge_graph.get_related_concepts(prompt, k=5)
            kg_context = " ".join([c['name'] for c in related_concepts])
            context = f"المفاهيم ذات الصلة: {kg_context}\n\n{context}"
        
        # Encode prompt
        prompt_ids = tokenizer.encode(context)
        if len(prompt_ids) > 512 - max_tokens:
            prompt_ids = prompt_ids[-(512 - max_tokens):]
        
        prompt_tensor = torch.tensor([prompt_ids], dtype=torch.long).to(model.lm_head.weight.device)
        
        # Generate response
        with torch.no_grad():
            generated = model.generate(
                prompt_tensor,
                max_new_tokens=max_tokens,
                temperature=temperature,
                top_k=40
            )
        
        # Decode
        generated_ids = generated[0].cpu().tolist()
        generated_text = tokenizer.decode(generated_ids)
        response = generated_text[len(context):]
        
        # Get retrieved documents if RAG was used
        retrieved = []
        if use_rag and rag_system:
            retrieved = rag_system.retrieve(prompt, k=3)
        
        # Get related concepts if KG was used
        concepts = []
        if use_kg and knowledge_graph:
            concepts = knowledge_graph.get_related_concepts(prompt, k=5)
        
        return jsonify({
            'response': response,
            'retrieved_docs': retrieved,
            'related_concepts': concepts
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/knowledge_graph', methods=['GET'])
def get_knowledge_graph():
    """Get knowledge graph data for visualization."""
    if knowledge_graph is None:
        return jsonify({'error': 'Knowledge graph not loaded'}), 500
    
    try:
        # Get graph data
        nodes = knowledge_graph.get_nodes(limit=100)
        edges = knowledge_graph.get_edges(limit=200)
        
        return jsonify({
            'nodes': nodes,
            'edges': edges
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/knowledge_graph/search', methods=['POST'])
def search_knowledge_graph():
    """Search knowledge graph for concepts."""
    data = request.json
    query = data.get('query', '')
    
    if knowledge_graph is None:
        return jsonify({'error': 'Knowledge graph not loaded'}), 500
    
    try:
        concepts = knowledge_graph.search(query, limit=20)
        return jsonify({'concepts': concepts})
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/knowledge_graph/concept/<concept_id>', methods=['GET'])
def get_concept_details(concept_id):
    """Get details about a specific concept."""
    if knowledge_graph is None:
        return jsonify({'error': 'Knowledge graph not loaded'}), 500
    
    try:
        concept = knowledge_graph.get_concept(concept_id)
        related = knowledge_graph.get_related_concepts(concept_id, k=10)
        
        return jsonify({
            'concept': concept,
            'related': related
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/status', methods=['GET'])
def status():
    """Get system status."""
    return jsonify({
        'model_loaded': model is not None,
        'tokenizer_loaded': tokenizer is not None,
        'rag_loaded': rag_system is not None,
        'knowledge_graph_loaded': knowledge_graph is not None,
        'device': str(model.lm_head.weight.device) if model else None
    })


if __name__ == '__main__':
    # Create templates directory
    templates_dir = Path(__file__).parent.parent / 'templates'
    templates_dir.mkdir(exist_ok=True)
    
    # Load systems
    load_systems()
    
    # Run app
    app.run(debug=True, host='0.0.0.0', port=5000)
