"""
Training Script for Tiny Arabic LLM
Handles data loading, training loop, and checkpointing.
"""

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
import json
from tqdm import tqdm
import wandb
from datetime import datetime
import argparse

from model import TinyGPT, ModelConfig
from tokenizer import ArabicTokenizer


class TextDataset(Dataset):
    """Dataset for language modeling."""
    
    def __init__(self, text_file: str, tokenizer: ArabicTokenizer, 
                 max_seq_len: int = 512):
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len
        
        # Load text
        with open(text_file, 'r', encoding='utf-8') as f:
            self.text = f.read()
        
        # Tokenize
        print(f"Tokenizing dataset...")
        self.tokens = tokenizer.encode(self.text)
        print(f"Total tokens: {len(self.tokens)}")
    
    def __len__(self):
        return len(self.tokens) // self.max_seq_len
    
    def __getitem__(self, idx):
        # Get chunk of tokens
        start = idx * self.max_seq_len
        end = start + self.max_seq_len + 1  # +1 for target
        
        chunk = self.tokens[start:end]
        
        # Pad if necessary
        if len(chunk) < self.max_seq_len + 1:
            chunk = chunk + [0] * (self.max_seq_len + 1 - len(chunk))
        
        # Input and target
        x = torch.tensor(chunk[:-1], dtype=torch.long)
        y = torch.tensor(chunk[1:], dtype=torch.long)
        
        return x, y


class Trainer:
    """Trainer class for the language model."""
    
    def __init__(self, config: dict):
        self.config = config
        
        # Setup device
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {self.device}")
        
        # Initialize wandb if enabled
        if config.get('use_wandb', False):
            wandb.init(project="arabic-tiny-llm", config=config)
        
        # Load tokenizer
        print("Loading tokenizer...")
        self.tokenizer = ArabicTokenizer(
            model_path=config['tokenizer_model'],
            vocab_size=config['vocab_size']
        )
        
        # Initialize model
        print("Initializing model...")
        model_config = ModelConfig(
            vocab_size=config['vocab_size'],
            max_seq_len=config['max_seq_len'],
            d_model=config['d_model'],
            n_layers=config['n_layers'],
            n_heads=config['n_heads'],
            d_ff=config['d_ff'],
            dropout=config['dropout']
        )
        self.model = TinyGPT(model_config).to(self.device)
        
        # Count parameters
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        print(f"Total parameters: {total_params / 1e6:.2f}M")
        print(f"Trainable parameters: {trainable_params / 1e6:.2f}M")
        
        # Setup optimizer
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=config['learning_rate'],
            weight_decay=config['weight_decay'],
            betas=(0.9, 0.999)
        )
        
        # Setup scheduler
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=config['max_epochs'],
            eta_min=config['min_learning_rate']
        )
        
        # Load datasets
        print("Loading datasets...")
        self.train_dataset = TextDataset(
            config['train_file'],
            self.tokenizer,
            config['max_seq_len']
        )
        self.val_dataset = TextDataset(
            config['val_file'],
            self.tokenizer,
            config['max_seq_len']
        )
        
        # Setup dataloaders
        self.train_loader = DataLoader(
            self.train_dataset,
            batch_size=config['batch_size'],
            shuffle=True,
            num_workers=0,
            pin_memory=True if self.device.type == 'cuda' else False
        )
        self.val_loader = DataLoader(
            self.val_dataset,
            batch_size=config['batch_size'],
            shuffle=False,
            num_workers=0
        )
        
        print(f"Train batches: {len(self.train_loader)}")
        print(f"Val batches: {len(self.val_loader)}")
        
        # Training state
        self.current_epoch = 0
        self.global_step = 0
        self.best_val_loss = float('inf')
        
        # Create checkpoint directory
        self.checkpoint_dir = Path(config['checkpoint_dir'])
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    
    def train_epoch(self):
        """Train for one epoch."""
        self.model.train()
        total_loss = 0
        progress_bar = tqdm(self.train_loader, desc=f"Epoch {self.current_epoch}")
        
        for batch_idx, (x, y) in enumerate(progress_bar):
            x = x.to(self.device)
            y = y.to(self.device)
            
            # Forward pass
            logits, loss = self.model(x, y)
            
            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config['grad_clip'])
            
            # Optimizer step
            self.optimizer.step()
            
            # Update metrics
            total_loss += loss.item()
            self.global_step += 1
            
            # Update progress bar
            progress_bar.set_postfix({
                'loss': f"{loss.item():.4f}",
                'lr': f"{self.optimizer.param_groups[0]['lr']:.6f}"
            })
            
            # Log to wandb
            if self.config.get('use_wandb', False) and self.global_step % 10 == 0:
                wandb.log({
                    'train/loss': loss.item(),
                    'train/learning_rate': self.optimizer.param_groups[0]['lr'],
                    'train/global_step': self.global_step
                })
            
            # Generate sample
            if self.global_step % 100 == 0:
                self.generate_sample()
        
        avg_loss = total_loss / len(self.train_loader)
        return avg_loss
    
    def validate(self):
        """Validate the model."""
        self.model.eval()
        total_loss = 0
        
        with torch.no_grad():
            for x, y in tqdm(self.val_loader, desc="Validation"):
                x = x.to(self.device)
                y = y.to(self.device)
                
                logits, loss = self.model(x, y)
                total_loss += loss.item()
        
        avg_loss = total_loss / len(self.val_loader)
        
        if self.config.get('use_wandb', False):
            wandb.log({'val/loss': avg_loss, 'epoch': self.current_epoch})
        
        return avg_loss
    
    def generate_sample(self):
        """Generate a text sample."""
        self.model.eval()
        
        # Sample prompt
        prompt = "السلام عليكم"
        prompt_ids = self.tokenizer.encode(prompt)
        prompt_tensor = torch.tensor([prompt_ids], dtype=torch.long).to(self.device)
        
        # Generate
        with torch.no_grad():
            generated = self.model.generate(
                prompt_tensor,
                max_new_tokens=50,
                temperature=0.8,
                top_k=40
            )
        
        # Decode
        generated_text = self.tokenizer.decode(generated[0].cpu().tolist())
        
        print(f"\n--- Generated Sample ---")
        print(generated_text)
        print(f"----------------------\n")
        
        if self.config.get('use_wandb', False):
            wandb.log({'sample': generated_text})
    
    def save_checkpoint(self, filename: str):
        """Save training checkpoint."""
        checkpoint_path = self.checkpoint_dir / filename
        self.model.save_checkpoint(
            str(checkpoint_path),
            optimizer=self.optimizer,
            epoch=self.current_epoch,
            loss=self.best_val_loss
        )
        print(f"Checkpoint saved: {checkpoint_path}")
    
    def load_checkpoint(self, checkpoint_path: str):
        """Load training checkpoint."""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.current_epoch = checkpoint['epoch']
        self.best_val_loss = checkpoint['loss']
        print(f"Checkpoint loaded from {checkpoint_path}")
    
    def train(self):
        """Main training loop."""
        print(f"Starting training for {self.config['max_epochs']} epochs")
        
        for epoch in range(self.current_epoch, self.config['max_epochs']):
            self.current_epoch = epoch
            
            # Train
            train_loss = self.train_epoch()
            print(f"Epoch {epoch} - Train Loss: {train_loss:.4f}")
            
            # Validate
            val_loss = self.validate()
            print(f"Epoch {epoch} - Val Loss: {val_loss:.4f}")
            
            # Update scheduler
            self.scheduler.step()
            
            # Save checkpoint
            is_best = val_loss < self.best_val_loss
            if is_best:
                self.best_val_loss = val_loss
                self.save_checkpoint('best_model.pt')
            
            # Save periodic checkpoint
            if (epoch + 1) % self.config.get('save_every', 5) == 0:
                self.save_checkpoint(f'checkpoint_epoch_{epoch+1}.pt')
        
        print("Training completed!")
        self.save_checkpoint('final_model.pt')
        
        if self.config.get('use_wandb', False):
            wandb.finish()


def main():
    parser = argparse.ArgumentParser(description='Train Tiny Arabic LLM')
    parser.add_argument('--config', type=str, default='config.json',
                       help='Path to config file')
    args = parser.parse_args()
    
    # Load config
    config_path = Path(args.config)
    if config_path.exists():
        with open(config_path, 'r', encoding='utf-8') as f:
            config = json.load(f)
    else:
        # Default config
        config = {
            'vocab_size': 32000,
            'max_seq_len': 512,
            'd_model': 512,
            'n_layers': 6,
            'n_heads': 8,
            'd_ff': 2048,
            'dropout': 0.1,
            'batch_size': 4,
            'learning_rate': 5e-4,
            'min_learning_rate': 1e-5,
            'weight_decay': 0.01,
            'grad_clip': 1.0,
            'max_epochs': 10,
            'train_file': 'data/processed/train.txt',
            'val_file': 'data/processed/val.txt',
            'tokenizer_model': 'models/arabic_tokenizer.model',
            'checkpoint_dir': 'checkpoints',
            'save_every': 5,
            'use_wandb': False
        }
        
        # Save default config
        with open('config.json', 'w', encoding='utf-8') as f:
            json.dump(config, f, indent=2, ensure_ascii=False)
        print("Created default config.json")
    
    # Train
    trainer = Trainer(config)
    trainer.train()


if __name__ == "__main__":
    main()
