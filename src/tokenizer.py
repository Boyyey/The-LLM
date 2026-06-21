"""
Arabic Tokenizer Module
Builds and manages a SentencePiece tokenizer for Arabic text.
"""

import sentencepiece as spm
from pathlib import Path
from typing import List, Optional
import json


class ArabicTokenizer:
    """Manages Arabic tokenization using SentencePiece."""
    
    def __init__(self, model_path: Optional[str] = None, vocab_size: int = 32000):
        self.vocab_size = vocab_size
        self.model_path = model_path
        self.sp = None
        
        if model_path and Path(model_path).exists():
            self.load(model_path)
    
    def train(self, input_file: str, 
              model_prefix: str = "models/arabic_tokenizer",
              character_coverage: float = 0.995,
              model_type: str = "bpe"):
        """
        Train a SentencePiece tokenizer on Arabic text.
        
        Args:
            input_file: Path to training text file
            model_prefix: Prefix for output model files
            character_coverage: Character coverage for vocabulary
            model_type: Type of tokenizer (bpe, unigram, word, char)
        """
        print(f"Training tokenizer with vocab_size={self.vocab_size}")
        
        # SentencePiece training arguments
        arguments = [
            f"--input={input_file}",
            f"--model_prefix={model_prefix}",
            f"--vocab_size={self.vocab_size}",
            f"--character_coverage={character_coverage}",
            f"--model_type={model_type}",
            "--normalization_rule_name=nmt_nfkc",
            "--remove_extra_whitespace=true",
            "--input_sentence_size=10000000",
            "--shuffle_input_sentence=true",
        ]
        
        # Train the model
        spm.SentencePieceTrainer.Train(' '.join(arguments))
        
        print(f"Tokenizer trained: {model_prefix}.model")
        
        # Load the trained model
        self.load(f"{model_prefix}.model")
    
    def load(self, model_path: str):
        """Load a trained tokenizer model."""
        self.sp = spm.SentencePieceProcessor()
        self.sp.Load(model_path)
        self.model_path = model_path
        print(f"Tokenizer loaded from {model_path}")
        print(f"Vocabulary size: {self.sp.GetPieceSize()}")
    
    def encode(self, text: str) -> List[int]:
        """Encode text to token IDs."""
        if self.sp is None:
            raise ValueError("Tokenizer not loaded. Train or load a model first.")
        return self.sp.EncodeAsIds(text)
    
    def decode(self, ids: List[int]) -> str:
        """Decode token IDs to text."""
        if self.sp is None:
            raise ValueError("Tokenizer not loaded. Train or load a model first.")
        return self.sp.DecodeIds(ids)
    
    def encode_as_pieces(self, text: str) -> List[str]:
        """Encode text to token pieces (for debugging)."""
        if self.sp is None:
            raise ValueError("Tokenizer not loaded. Train or load a model first.")
        return self.sp.EncodeAsPieces(text)
    
    def get_vocab_size(self) -> int:
        """Get vocabulary size."""
        if self.sp is None:
            return self.vocab_size
        return self.sp.GetPieceSize()
    
    def save_vocab(self, output_path: str):
        """Save vocabulary to a JSON file."""
        if self.sp is None:
            raise ValueError("Tokenizer not loaded.")
        
        vocab = {self.sp.IdToPiece(i): i for i in range(self.sp.GetPieceSize())}
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(vocab, f, ensure_ascii=False, indent=2)
        
        print(f"Vocabulary saved to {output_path}")
    
    @staticmethod
    def prepare_training_data(input_files: List[str], 
                           output_file: str = "data/processed/tokenizer_training.txt"):
        """
        Combine multiple text files for tokenizer training.
        
        Args:
            input_files: List of input text files
            output_file: Combined output file
        """
        combined_text = []
        
        for file_path in input_files:
            path = Path(file_path)
            if path.exists():
                with open(path, 'r', encoding='utf-8') as f:
                    text = f.read()
                    combined_text.append(text)
                print(f"Added: {file_path}")
        
        full_text = '\n'.join(combined_text)
        
        output_path = Path(output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(full_text)
        
        print(f"Combined training data saved: {len(full_text)} characters")


if __name__ == "__main__":
    # Example usage
    tokenizer = ArabicTokenizer(vocab_size=32000)
    
    # Prepare training data
    train_file = "data/processed/train.txt"
    if Path(train_file).exists():
        tokenizer.prepare_training_data([train_file], 
                                       "data/processed/tokenizer_training.txt")
        
        # Train tokenizer
        tokenizer.train("data/processed/tokenizer_training.txt",
                       model_prefix="models/arabic_tokenizer")
        
        # Test encoding/decoding
        test_text = "السلام عليكم ورحمة الله وبركاته"
        encoded = tokenizer.encode(test_text)
        decoded = tokenizer.decode(encoded)
        
        print(f"\nOriginal: {test_text}")
        print(f"Encoded: {encoded[:20]}...")  # Show first 20 tokens
        print(f"Decoded: {decoded}")
        print(f"Match: {test_text == decoded}")
        
        # Save vocabulary
        tokenizer.save_vocab("models/vocab.json")
    else:
        print("Training data not found. Run data_preprocessing.py first.")
