"""
Data Preprocessing Module
Cleans and prepares Arabic text for tokenization and training.
"""

import re
from pathlib import Path
from typing import List
import random


class ArabicTextPreprocessor:
    """Preprocesses Arabic text for LLM training."""
    
    def __init__(self):
        # Arabic diacritics (tashkeel) - optional to remove
        self.arabic_diacritics = re.compile(r'[\u064B-\u065F\u0670]')
        
        # Arabic punctuation
        self.arabic_punctuation = r'.,،؛:؟!()-'
        
        # Common patterns to remove
        self.page_number_pattern = re.compile(r'\n\s*\d+\s*\n')
        self.header_pattern = re.compile(r'^.{0,50}$', re.MULTILINE)
        
    def remove_diacritics(self, text: str) -> str:
        """Remove Arabic diacritics (tashkeel)."""
        return self.arabic_diacritics.sub('', text)
    
    def normalize_whitespace(self, text: str) -> str:
        """Normalize whitespace characters."""
        # Replace multiple spaces with single space
        text = re.sub(r' +', ' ', text)
        # Replace multiple newlines with double newline
        text = re.sub(r'\n\s*\n\s*\n', '\n\n', text)
        # Remove leading/trailing whitespace
        text = text.strip()
        return text
    
    def remove_artifacts(self, text: str) -> str:
        """Remove common PDF extraction artifacts."""
        # Remove page numbers
        text = self.page_number_pattern.sub('\n', text)
        
        # Remove tatweel (kashida) overuse
        text = re.sub(r'ـ+', '', text)
        
        # Remove repeated characters (more than 2)
        text = re.sub(r'(.)\1{2,}', r'\1\1', text)
        
        return text
    
    def filter_short_lines(self, text: str, min_length: int = 10) -> str:
        """Remove very short lines that are likely artifacts."""
        lines = text.split('\n')
        filtered_lines = [line for line in lines if len(line.strip()) >= min_length]
        return '\n'.join(filtered_lines)
    
    def remove_duplicates(self, text: str, window_size: int = 100) -> str:
        """Remove repeated paragraphs or sections."""
        paragraphs = text.split('\n\n')
        unique_paragraphs = []
        seen = set()
        
        for para in paragraphs:
            # Create a simple hash for comparison
            para_hash = hash(para[:window_size])
            if para_hash not in seen:
                seen.add(para_hash)
                unique_paragraphs.append(para)
        
        return '\n\n'.join(unique_paragraphs)
    
    def preprocess(self, text: str, 
                   remove_diacritics: bool = True,
                   filter_short: bool = True) -> str:
        """
        Full preprocessing pipeline.
        
        Args:
            text: Raw text
            remove_diacritics: Whether to remove Arabic diacritics
            filter_short: Whether to filter short lines
            
        Returns:
            Preprocessed text
        """
        # Remove artifacts
        text = self.remove_artifacts(text)
        
        # Remove diacritics (optional)
        if remove_diacritics:
            text = self.remove_diacritics(text)
        
        # Normalize whitespace
        text = self.normalize_whitespace(text)
        
        # Filter short lines
        if filter_short:
            text = self.filter_short_lines(text)
        
        # Remove duplicates
        text = self.remove_duplicates(text)
        
        return text
    
    def split_into_chunks(self, text: str, 
                         chunk_size: int = 512,
                         overlap: int = 50) -> List[str]:
        """
        Split text into overlapping chunks for training.
        
        Args:
            text: Input text
            chunk_size: Target chunk size in characters
            overlap: Overlap between chunks
            
        Returns:
            List of text chunks
        """
        words = text.split()
        chunks = []
        
        for i in range(0, len(words), chunk_size - overlap):
            chunk = ' '.join(words[i:i + chunk_size])
            if len(chunk) > 100:  # Only keep substantial chunks
                chunks.append(chunk)
        
        return chunks
    
    def shuffle_chunks(self, chunks: List[str], seed: int = 42) -> List[str]:
        """Shuffle chunks randomly."""
        random.seed(seed)
        random.shuffle(chunks)
        return chunks


class DatasetSplitter:
    """Splits dataset into train, validation, and test sets."""
    
    def __init__(self, train_ratio: float = 0.9,
                 val_ratio: float = 0.05,
                 test_ratio: float = 0.05):
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.test_ratio = test_ratio
        
        assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6
    
    def split(self, chunks: List[str], seed: int = 42):
        """Split chunks into train, val, test sets."""
        random.seed(seed)
        random.shuffle(chunks)
        
        n = len(chunks)
        train_end = int(n * self.train_ratio)
        val_end = train_end + int(n * self.val_ratio)
        
        train_chunks = chunks[:train_end]
        val_chunks = chunks[train_end:val_end]
        test_chunks = chunks[val_end:]
        
        return train_chunks, val_chunks, test_chunks
    
    def save_splits(self, train_chunks: List[str],
                   val_chunks: List[str],
                   test_chunks: List[str],
                   output_dir: str = "data/processed"):
        """Save split datasets to files."""
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        with open(output_path / "train.txt", 'w', encoding='utf-8') as f:
            f.write('\n\n'.join(train_chunks))
        
        with open(output_path / "val.txt", 'w', encoding='utf-8') as f:
            f.write('\n\n'.join(val_chunks))
        
        with open(output_path / "test.txt", 'w', encoding='utf-8') as f:
            f.write('\n\n'.join(test_chunks))
        
        print(f"Saved splits:")
        print(f"  Train: {len(train_chunks)} chunks")
        print(f"  Val: {len(val_chunks)} chunks")
        print(f"  Test: {len(test_chunks)} chunks")


if __name__ == "__main__":
    # Example usage
    preprocessor = ArabicTextPreprocessor()
    
    # Load combined corpus
    corpus_path = Path("data/processed/combined_corpus.txt")
    if corpus_path.exists():
        with open(corpus_path, 'r', encoding='utf-8') as f:
            text = f.read()
        
        # Preprocess
        cleaned = preprocessor.preprocess(text)
        
        # Split into chunks
        chunks = preprocessor.split_into_chunks(cleaned, chunk_size=512)
        chunks = preprocessor.shuffle_chunks(chunks)
        
        # Split datasets
        splitter = DatasetSplitter()
        train, val, test = splitter.split(chunks)
        splitter.save_splits(train, val, test)
    else:
        print("Combined corpus not found. Run pdf_extractor.py first.")
