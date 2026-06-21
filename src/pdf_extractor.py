"""
PDF Text Extraction Module
Extracts text from Arabic PDF books with proper handling of RTL text.
"""

import os
import pdfplumber
from pathlib import Path
from typing import List, Optional
import re


class PDFExtractor:
    """Extracts and cleans text from Arabic PDF files."""
    
    def __init__(self, data_dir: str = "Data"):
        self.data_dir = Path(data_dir)
        
    def find_pdfs(self) -> List[Path]:
        """Find all PDF files in the data directory."""
        pdf_files = list(self.data_dir.rglob("*.pdf"))
        return pdf_files
    
    def extract_text_from_pdf(self, pdf_path: Path) -> Optional[str]:
        """
        Extract text from a single PDF file.
        
        Args:
            pdf_path: Path to the PDF file
            
        Returns:
            Extracted text or None if extraction fails
        """
        try:
            text_parts = []
            with pdfplumber.open(pdf_path) as pdf:
                for page in pdf.pages:
                    page_text = page.extract_text()
                    if page_text:
                        text_parts.append(page_text)
            
            full_text = "\n".join(text_parts)
            return full_text
            
        except Exception as e:
            print(f"Error extracting from {pdf_path}: {e}")
            return None
    
    def clean_arabic_text(self, text: str) -> str:
        """
        Clean Arabic text by removing artifacts.
        
        Args:
            text: Raw extracted text
            
        Returns:
            Cleaned text
        """
        # Remove page numbers (common patterns)
        text = re.sub(r'\n\s*\d+\s*\n', '\n', text)
        
        # Remove excessive whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Remove empty lines
        text = re.sub(r'\n\s*\n', '\n\n', text)
        
        # Remove common PDF artifacts
        text = re.sub(r'ـ+', '', text)  # Remove tatweel overuse
        text = re.sub(r'[^\w\s\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF\uFB50-\uFDFF\uFE70-\uFEFF.,،؛:؟!()-]', ' ', text)
        
        return text.strip()
    
    def extract_all_pdfs(self, output_dir: str = "data/processed") -> dict:
        """
        Extract text from all PDFs and save to files.
        
        Args:
            output_dir: Directory to save extracted text
            
        Returns:
            Dictionary mapping PDF names to extracted text
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        pdf_files = self.find_pdfs()
        extracted_data = {}
        
        print(f"Found {len(pdf_files)} PDF files")
        
        for pdf_path in pdf_files:
            print(f"Extracting: {pdf_path.name}")
            text = self.extract_text_from_pdf(pdf_path)
            
            if text:
                cleaned_text = self.clean_arabic_text(text)
                
                # Save to file
                output_filename = pdf_path.stem + ".txt"
                output_file = output_path / output_filename
                
                with open(output_file, 'w', encoding='utf-8') as f:
                    f.write(cleaned_text)
                
                extracted_data[pdf_path.name] = cleaned_text
                print(f"  Saved: {output_filename} ({len(cleaned_text)} characters)")
            else:
                print(f"  Failed to extract: {pdf_path.name}")
        
        return extracted_data
    
    def combine_all_text(self, output_file: str = "data/processed/combined_corpus.txt") -> str:
        """
        Combine all extracted text into a single corpus file.
        
        Args:
            output_file: Path to save combined corpus
            
        Returns:
            Combined text
        """
        processed_dir = Path("data/processed")
        text_files = list(processed_dir.glob("*.txt"))
        
        combined_text = []
        
        for text_file in text_files:
            if text_file.name != "combined_corpus.txt":
                with open(text_file, 'r', encoding='utf-8') as f:
                    text = f.read()
                    combined_text.append(text)
        
        full_corpus = "\n\n".join(combined_text)
        
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write(full_corpus)
        
        print(f"Combined corpus saved: {len(full_corpus)} characters")
        return full_corpus


if __name__ == "__main__":
    extractor = PDFExtractor()
    extractor.extract_all_pdfs()
    extractor.combine_all_text()
