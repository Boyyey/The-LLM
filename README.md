# Arabic Tiny LLM

A 50-70 million parameter Arabic language model trained on philosophical, religious, and academic texts. This project demonstrates building a complete LLM pipeline from scratch, including data processing, tokenization, model architecture, training, and inference.

## Features

- **Custom Transformer Architecture**: 6-layer GPT-style model with rotary positional embeddings
- **Arabic-Specific Tokenizer**: SentencePiece-based tokenizer optimized for Arabic text
- **PDF Data Pipeline**: Automated extraction and cleaning of text from Arabic PDF books
- **Interactive Chat Interface**: Command-line and web-based interfaces for conversing with the trained model
- **Hardware Optimized**: Designed to run on consumer hardware (GTX 1650 Ti, 8GB RAM)
- **Conversational Dataset**: Includes Arabic Q&A pairs for general chat capability
- **Knowledge Graph**: Extracts and manages relationships between concepts from the corpus
- **Retrieval-Augmented Generation (RAG)**: Document retrieval system for enhanced responses
- **Web Interface**: Modern web-based UI with real-time chat and knowledge graph visualization

## Model Architecture

```
- Parameters: ~50-70M
- Layers: 6
- Attention Heads: 8
- Embedding Dimension: 512
- Feed-Forward Dimension: 2048
- Maximum Sequence Length: 512
- Vocabulary Size: 32,000
```

## Project Structure

```
The-LLM/
├── Data/                          # Raw PDF books
│   ├── الاستبصار فيما اختلف من الأخبار/
│   ├── الکافی/
│   ├── من لا يحضره الفقيه/
│   └── [PDF files]
├── data/
│   ├── processed/                 # Processed text files
│   │   ├── train.txt
│   │   ├── val.txt
│   │   ├── test.txt
│   │   └── combined_corpus.txt
│   └── conversational_data.txt    # Q&A pairs for chat
├── src/
│   ├── pdf_extractor.py          # PDF text extraction
│   ├── data_preprocessing.py     # Data cleaning and preprocessing
│   ├── tokenizer.py              # Arabic tokenizer
│   ├── model.py                  # Transformer model architecture
│   ├── train.py                  # Training script
│   ├── chat.py                   # Command-line chat interface
│   ├── web_app.py                # Web-based interface
│   ├── knowledge_graph.py        # Knowledge graph extraction and management
│   └── rag.py                    # Retrieval-augmented generation system
├── templates/
│   └── index.html                # Web interface template
├── models/                        # Trained models and tokenizers
│   ├── arabic_tokenizer.model
│   └── arabic_tokenizer.vocab
├── checkpoints/                   # Model checkpoints
│   ├── best_model.pt
│   └── checkpoint_epoch_*.pt
├── logs/                          # Training logs
├── requirements.txt               # Python dependencies
├── config.json                    # Training configuration
├── LICENSE                        # MIT License
└── README.md                      # This file
```

## Installation

### Prerequisites

- Python 3.8 or higher
- CUDA-capable GPU (optional, but recommended for training)
- 8GB RAM minimum
- ~10GB free disk space

### Setup

1. Clone the repository:
```bash
cd The-LLM
```

2. Create a virtual environment (recommended):
```bash
python -m venv venv
venv\Scripts\activate  # On Windows
source venv/bin/activate  # On Linux/Mac
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### Step 1: Extract Text from PDFs

Extract text from your Arabic PDF books:

```bash
python src/pdf_extractor.py
```

This will:
- Find all PDF files in the `Data/` directory
- Extract text from each PDF
- Clean the extracted text
- Save individual text files to `data/processed/`
- Create a combined corpus file

### Step 2: Preprocess Data

Clean and split the data into train/validation/test sets:

```bash
python src/data_preprocessing.py
```

This will:
- Remove diacritics (optional)
- Normalize whitespace
- Remove artifacts and duplicates
- Split text into chunks
- Create train/val/test splits
- Save to `data/processed/train.txt`, `val.txt`, `test.txt`

### Step 3: Train Tokenizer

Train a SentencePiece tokenizer on your data:

```bash
python src/tokenizer.py
```

This will:
- Train a BPE tokenizer with 32,000 vocabulary size
- Save the model to `models/arabic_tokenizer.model`
- Save vocabulary to `models/vocab.json`

### Step 4: Train the Model

Train the language model:

```bash
python src/train.py
```

Use a custom configuration:
```bash
python src/train.py --config config.json
```

Training features:
- Automatic checkpointing every N epochs
- Best model saving based on validation loss
- Gradient clipping for stability
- Cosine annealing learning rate schedule
- Optional Weights & Biases logging
- Sample generation during training

### Step 5: Chat with the Model

Interact with your trained model:

```bash
python src/chat.py
```

Specify custom checkpoint:
```bash
python src/chat.py --checkpoint checkpoints/best_model.pt
```

Single prompt mode:
```bash
python src/chat.py --prompt "ما هو الذكاء الاصطناعي؟"
```

Chat commands:
- `quit` or `exit`: End the conversation
- `clear`: Clear conversation history

### Step 6: Build Knowledge Graph

Extract concepts and relationships from your corpus:

```bash
python src/knowledge_graph.py
```

This will:
- Extract concepts from the corpus using pattern matching
- Build relationships between co-occurring concepts
- Create a knowledge graph stored in `data/knowledge_graph.json`
- Provide statistics about the graph

### Step 7: Build RAG System

Build a retrieval-augmented generation system:

```bash
python src/rag.py
```

This will:
- Chunk the corpus into smaller segments
- Build character n-gram embeddings for each chunk
- Create a searchable index stored in `data/rag_index.faiss`
- Enable document retrieval for enhanced generation

### Step 8: Launch Web Interface

Start the web-based interface:

```bash
python src/web_app.py
```

Then open your browser to `http://localhost:5000`

Web interface features:
- Real-time chat with the model
- Toggle RAG and Knowledge Graph integration
- Adjustable temperature and token limits
- Knowledge graph search and visualization
- System status monitoring

## Configuration

Edit `config.json` to customize training:

```json
{
  "vocab_size": 32000,
  "max_seq_len": 512,
  "d_model": 512,
  "n_layers": 6,
  "n_heads": 8,
  "d_ff": 2048,
  "dropout": 0.1,
  "batch_size": 4,
  "learning_rate": 5e-4,
  "min_learning_rate": 1e-5,
  "weight_decay": 0.01,
  "grad_clip": 1.0,
  "max_epochs": 10,
  "train_file": "data/processed/train.txt",
  "val_file": "data/processed/val.txt",
  "tokenizer_model": "models/arabic_tokenizer.model",
  "checkpoint_dir": "checkpoints",
  "save_every": 5,
  "use_wandb": false
}
```

### Hardware-Specific Settings

For GTX 1650 Ti (4GB VRAM):
- Reduce `batch_size` to 2 or 4
- Reduce `max_seq_len` to 256 if needed
- Use gradient accumulation for larger effective batch sizes

For 8GB RAM:
- Monitor memory usage during training
- Reduce dataset chunk size if needed

## Model Details

### Architecture

The model uses a GPT-style transformer with:
- **Multi-Head Self-Attention**: 8 heads with rotary positional embeddings (RoPE)
- **Feed-Forward Networks**: 2-layer MLP with GELU activation
- **Layer Normalization**: Pre-norm architecture for stable training
- **Weight Tying**: Shared embedding and output projection weights

### Training

- **Objective**: Next-token prediction (causal language modeling)
- **Optimizer**: AdamW with cosine annealing scheduler
- **Regularization**: Dropout (0.1) and weight decay (0.01)
- **Gradient Clipping**: Max norm of 1.0

### Tokenization

- **Algorithm**: Byte Pair Encoding (BPE)
- **Vocabulary Size**: 32,000 tokens
- **Character Coverage**: 0.995 (optimized for Arabic)
- **Normalization**: NMT NFKC

## Data

The model is trained on:
- **Primary Data**: Arabic philosophical and religious texts (PDF books)
- **Conversational Data**: Arabic Q&A pairs covering various topics
  - Philosophy and ethics
  - Science and mathematics
  - AI and technology
  - General knowledge

### Adding Your Own Data

1. Place PDF files in the `Data/` directory
2. Run `python src/pdf_extractor.py`
3. The pipeline will automatically process new files

### Adding Conversational Data

Edit `data/conversational_data.txt` to add Q&A pairs. Format:
```
Question
Answer
```

## Performance

Expected training time on GTX 1650 Ti:
- **Per epoch**: ~2-4 hours (depends on dataset size)
- **Full training (10 epochs)**: ~20-40 hours

Expected model capabilities:
- Coherent Arabic text generation
- Knowledge of training domain (philosophy, religion)
- Basic conversational ability
- Context-aware responses

## Troubleshooting

### Out of Memory Errors

- Reduce `batch_size` in config.json
- Reduce `max_seq_len` to 256
- Close other applications to free RAM

### Slow Training

- Enable GPU acceleration (CUDA)
- Reduce model size (fewer layers or smaller embeddings)
- Use smaller dataset for testing

### Poor Generation Quality

- Train for more epochs
- Increase dataset size
- Adjust temperature during generation (lower = more focused)
- Ensure data quality is high

## Advanced Usage

### Custom Model Architecture

Modify `src/model.py` to change:
- Number of layers
- Attention heads
- Embedding dimensions
- Positional encoding strategy

### Fine-Tuning

To fine-tune on additional data:
1. Add new data to `data/processed/train.txt`
2. Load existing checkpoint
3. Continue training with lower learning rate

### Evaluation

Evaluate on test set:
```python
python src/train.py --config config.json --eval_only
```

### Knowledge Graph Integration

The knowledge graph system extracts concepts and relationships from your corpus:

```python
from src.knowledge_graph import KnowledgeGraph

kg = KnowledgeGraph()
kg.build_from_corpus("data/processed/combined_corpus.txt")
kg.save("data/knowledge_graph.json")

# Search for concepts
results = kg.search("الذكاء", limit=10)

# Get related concepts
related = kg.get_related_concepts(concept_id, k=5)
```

### RAG Integration

The RAG system enhances responses with retrieved documents:

```python
from src.rag import RAGSystem

rag = RAGSystem(embedding_dim=1000)
rag.build_from_corpus("data/processed/combined_corpus.txt", chunk_size=500)
rag.save_index("data/rag_index.faiss")

# Retrieve relevant documents
results = rag.retrieve("ما هو الذكاء الاصطناعي؟", k=3)
```

### Web API Endpoints

The web interface provides REST API endpoints:

- `POST /api/chat` - Send chat messages with optional RAG/KG
- `GET /api/status` - Check system status
- `GET /api/knowledge_graph` - Get graph data for visualization
- `POST /api/knowledge_graph/search` - Search knowledge graph
- `GET /api/knowledge_graph/concept/<id>` - Get concept details

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

Copyright (c) 2026 AmirHosseinRasti

## Citation

If you use this project in your research, please cite:

```bibtex
@software{arabic_tiny_llm,
  author = {AmirHosseinRasti},
  title = {Arabic Tiny LLM: A 50-70M Parameter Arabic Language Model},
  year = {2026},
  license = {MIT}
}
```

## Acknowledgments

- Inspired by modern LLM architectures (GPT, LLaMA)
- Built with PyTorch and SentencePiece
- Trained on Arabic philosophical and religious texts

## Future Improvements

- [x] Add retrieval-augmented generation (RAG)
- [x] Implement knowledge graph integration
- [x] Create web-based interface
- [ ] Add multilingual support
- [ ] Optimize for mobile deployment
- [ ] Add quantization for smaller model size
- [ ] Implement advanced NER for better concept extraction
- [ ] Add graph visualization with interactive force-directed layout
- [ ] Support for streaming responses in web interface

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## Contact

For questions or feedback, please open an issue on the repository.

---

**Note**: This is a research/educational project. The model's outputs reflect the training data and should be used responsibly.
