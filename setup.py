"""
Setup script for Arabic Tiny LLM
Runs the complete pipeline from data extraction to training.
"""

import subprocess
import sys
from pathlib import Path


def run_command(command: str, description: str):
    """Run a command and print status."""
    print(f"\n{'='*60}")
    print(f"{description}")
    print(f"{'='*60}")
    result = subprocess.run(command, shell=True)
    if result.returncode != 0:
        print(f"Error: {description} failed")
        sys.exit(1)
    print(f"✓ {description} completed")


def main():
    """Run the complete setup pipeline."""
    print("Arabic Tiny LLM - Complete Setup Pipeline")
    print("=" * 60)
    
    # Step 1: Extract text from PDFs
    if Path("Data").exists():
        run_command("python src/pdf_extractor.py", "Step 1: Extracting text from PDFs")
    else:
        print("⚠ No Data directory found, skipping PDF extraction")
    
    # Step 2: Preprocess data
    if Path("data/processed/combined_corpus.txt").exists():
        run_command("python src/data_preprocessing.py", "Step 2: Preprocessing data")
    else:
        print("⚠ No combined corpus found, skipping preprocessing")
    
    # Step 3: Train tokenizer
    if Path("data/processed/train.txt").exists():
        run_command("python src/tokenizer.py", "Step 3: Training tokenizer")
    else:
        print("⚠ No training data found, skipping tokenizer training")
    
    # Step 4: Train model
    if Path("models/arabic_tokenizer.model").exists():
        print("\n" + "="*60)
        print("Step 4: Training Model")
        print("="*60)
        print("To train the model, run:")
        print("  python src/train.py")
        print("\nOr with custom config:")
        print("  python src/train.py --config config.json")
        print("\nNote: Training may take several hours depending on your hardware")
    else:
        print("⚠ No tokenizer found, cannot train model")
    
    print("\n" + "="*60)
    print("Setup Pipeline Complete!")
    print("="*60)
    print("\nNext steps:")
    print("1. Review the generated data in data/processed/")
    print("2. Check the tokenizer in models/")
    print("3. Train the model: python src/train.py")
    print("4. Chat with the model: python src/chat.py")


if __name__ == "__main__":
    main()
