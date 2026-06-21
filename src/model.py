"""
Tiny Transformer Model Architecture
A 50-70M parameter GPT-style transformer for Arabic text generation.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from dataclasses import dataclass
from typing import Optional


@dataclass
class ModelConfig:
    """Configuration for the tiny transformer model."""
    vocab_size: int = 32000
    max_seq_len: int = 512
    d_model: int = 512  # Embedding dimension
    n_layers: int = 6   # Number of transformer layers
    n_heads: int = 8    # Number of attention heads
    d_ff: int = 2048    # Feed-forward dimension
    dropout: float = 0.1
    bias: bool = True
    
    def __post_init__(self):
        # Calculate approximate parameter count
        # Embedding: vocab_size * d_model
        # Positional: max_seq_len * d_model
        # Each layer: 4 * d_model * d_model (attention) + 2 * d_model * d_ff (ffn)
        # Output: vocab_size * d_model
        embedding_params = self.vocab_size * self.d_model + self.max_seq_len * self.d_model
        layer_params = self.n_layers * (4 * self.d_model * self.d_model + 2 * self.d_model * self.d_ff)
        output_params = self.vocab_size * self.d_model
        total_params = embedding_params + layer_params + output_params
        print(f"Model config: ~{total_params / 1e6:.1f}M parameters")


class RotaryPositionalEmbedding(nn.Module):
    """Rotary Positional Embedding (RoPE) for better position encoding."""
    
    def __init__(self, d_model: int, max_seq_len: int = 512):
        super().__init__()
        self.d_model = d_model
        
        # Create rotary frequencies
        freqs = 1.0 / (10000 ** (torch.arange(0, d_model, 2).float() / d_model))
        self.register_buffer('freqs', freqs)
        
        # Create position indices
        positions = torch.arange(max_seq_len)
        self.register_buffer('positions', positions)
    
    def forward(self, seq_len: int):
        """Get rotary embeddings for given sequence length."""
        freqs = self.freqs[:seq_len]
        positions = self.positions[:seq_len]
        
        # Compute rotary embeddings
        angles = positions[:, None] * freqs[None, :]
        angles = angles.view(seq_len, -1)
        
        return torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)


class MultiHeadAttention(nn.Module):
    """Multi-head self-attention mechanism."""
    
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.d_model = config.d_model
        self.n_heads = config.n_heads
        self.d_k = self.d_model // self.n_heads
        
        assert self.d_model % self.n_heads == 0, "d_model must be divisible by n_heads"
        
        # Linear projections for Q, K, V
        self.wq = nn.Linear(self.d_model, self.d_model, bias=config.bias)
        self.wk = nn.Linear(self.d_model, self.d_model, bias=config.bias)
        self.wv = nn.Linear(self.d_model, self.d_model, bias=config.bias)
        
        # Output projection
        self.wo = nn.Linear(self.d_model, self.d_model, bias=config.bias)
        
        # Dropout
        self.dropout = nn.Dropout(config.dropout)
        
        # Rotary position embedding
        self.rope = RotaryPositionalEmbedding(self.d_k, config.max_seq_len)
    
    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None):
        """
        Args:
            x: Input tensor of shape (batch_size, seq_len, d_model)
            mask: Optional attention mask
            
        Returns:
            Output tensor of shape (batch_size, seq_len, d_model)
        """
        batch_size, seq_len, _ = x.shape
        
        # Linear projections and reshape for multi-head attention
        Q = self.wq(x).view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        K = self.wk(x).view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        V = self.wv(x).view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        
        # Apply rotary position embeddings
        rope_emb = self.rope(seq_len)
        rope_emb = rope_emb.view(1, seq_len, self.d_k)
        
        # Split into sin and cos
        sin, cos = rope_emb.chunk(2, dim=-1)
        
        # Apply rotary to Q and K
        Q = self.apply_rotary(Q, sin, cos)
        K = self.apply_rotary(K, sin, cos)
        
        # Scaled dot-product attention
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)
        
        # Apply mask if provided (causal mask for autoregressive)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float('-inf'))
        
        # Softmax and dropout
        attention_weights = F.softmax(scores, dim=-1)
        attention_weights = self.dropout(attention_weights)
        
        # Apply attention to values
        context = torch.matmul(attention_weights, V)
        
        # Reshape and project output
        context = context.transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_model)
        output = self.wo(context)
        
        return output
    
    def apply_rotary(self, x: torch.Tensor, sin: torch.Tensor, cos: torch.Tensor):
        """Apply rotary position embedding."""
        # x shape: (batch_size, n_heads, seq_len, d_k)
        batch_size, n_heads, seq_len, d_k = x.shape
        
        # Split x into two halves
        x1, x2 = x.chunk(2, dim=-1)
        
        # Apply rotation
        x_rotated = torch.cat([
            x1 * cos - x2 * sin,
            x1 * sin + x2 * cos
        ], dim=-1)
        
        return x_rotated


class FeedForward(nn.Module):
    """Position-wise feed-forward network."""
    
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.w1 = nn.Linear(config.d_model, config.d_ff, bias=config.bias)
        self.w2 = nn.Linear(config.d_ff, config.d_model, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)
        self.activation = nn.GELU()
    
    def forward(self, x: torch.Tensor):
        return self.w2(self.dropout(self.activation(self.w1(x))))


class TransformerBlock(nn.Module):
    """Single transformer block with attention and feed-forward."""
    
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.attention = MultiHeadAttention(config)
        self.feed_forward = FeedForward(config)
        self.norm1 = nn.LayerNorm(config.d_model)
        self.norm2 = nn.LayerNorm(config.d_model)
        self.dropout = nn.Dropout(config.dropout)
    
    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None):
        # Self-attention with residual connection
        attn_output = self.attention(self.norm1(x), mask)
        x = x + self.dropout(attn_output)
        
        # Feed-forward with residual connection
        ff_output = self.feed_forward(self.norm2(x))
        x = x + self.dropout(ff_output)
        
        return x


class TinyGPT(nn.Module):
    """Tiny GPT-style language model."""
    
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        
        # Token and position embeddings
        self.token_embedding = nn.Embedding(config.vocab_size, config.d_model)
        self.position_embedding = nn.Embedding(config.max_seq_len, config.d_model)
        self.dropout = nn.Dropout(config.dropout)
        
        # Transformer blocks
        self.blocks = nn.ModuleList([
            TransformerBlock(config) for _ in range(config.n_layers)
        ])
        
        # Final layer norm
        self.ln_f = nn.LayerNorm(config.d_model)
        
        # Output projection (language modeling head)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        
        # Weight tying (share embedding and output weights)
        self.lm_head.weight = self.token_embedding.weight
        
        # Initialize weights
        self.apply(self._init_weights)
    
    def _init_weights(self, module):
        """Initialize model weights."""
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            torch.nn.init.zeros_(module.bias)
            torch.nn.init.ones_(module.weight)
    
    def forward(self, idx: torch.Tensor, targets: Optional[torch.Tensor] = None):
        """
        Forward pass.
        
        Args:
            idx: Input token IDs of shape (batch_size, seq_len)
            targets: Optional target token IDs for computing loss
            
        Returns:
            If targets provided: (logits, loss)
            Otherwise: logits
        """
        batch_size, seq_len = idx.shape
        device = idx.device
        
        # Create causal mask
        mask = torch.tril(torch.ones(seq_len, seq_len, device=device)).unsqueeze(0).unsqueeze(0)
        mask = mask.expand(batch_size, self.config.n_heads, seq_len, seq_len)
        
        # Embeddings
        tok_emb = self.token_embedding(idx)
        pos_emb = self.position_embedding(torch.arange(seq_len, device=device))
        x = self.dropout(tok_emb + pos_emb)
        
        # Transformer blocks
        for block in self.blocks:
            x = block(x, mask)
        
        # Final layer norm
        x = self.ln_f(x)
        
        # Compute logits
        logits = self.lm_head(x)
        
        # Compute loss if targets provided
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
                ignore_index=-1
            )
            return logits, loss
        
        return logits
    
    def generate(self, idx: torch.Tensor, max_new_tokens: int, 
                temperature: float = 1.0, top_k: Optional[int] = None):
        """
        Generate text autoregressively.
        
        Args:
            idx: Input token IDs of shape (batch_size, seq_len)
            max_new_tokens: Maximum number of tokens to generate
            temperature: Sampling temperature
            top_k: Optional top-k sampling
            
        Returns:
            Generated token IDs
        """
        self.eval()
        with torch.no_grad():
            for _ in range(max_new_tokens):
                # Crop context if too long
                idx_cond = idx if idx.size(1) <= self.config.max_seq_len else idx[:, -self.config.max_seq_len:]
                
                # Forward pass
                logits = self(idx_cond)
                logits = logits[:, -1, :] / temperature
                
                # Top-k filtering
                if top_k is not None:
                    v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                    logits[logits < v[:, [-1]]] = -float('Inf')
                
                # Sample
                probs = F.softmax(logits, dim=-1)
                idx_next = torch.multinomial(probs, num_samples=1)
                
                # Append
                idx = torch.cat([idx, idx_next], dim=1)
        
        return idx
    
    @classmethod
    def from_pretrained(cls, checkpoint_path: str, config: ModelConfig):
        """Load model from checkpoint."""
        model = cls(config)
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        model.load_state_dict(checkpoint['model_state_dict'])
        return model
    
    def save_checkpoint(self, path: str, optimizer: Optional[torch.optim.Optimizer] = None,
                       epoch: int = 0, loss: float = 0.0):
        """Save model checkpoint."""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.state_dict(),
            'loss': loss,
            'config': self.config
        }
        if optimizer is not None:
            checkpoint['optimizer_state_dict'] = optimizer.state_dict()
        
        torch.save(checkpoint, path)
        print(f"Checkpoint saved to {path}")


if __name__ == "__main__":
    # Test the model
    config = ModelConfig(
        vocab_size=32000,
        max_seq_len=512,
        d_model=512,
        n_layers=6,
        n_heads=8,
        d_ff=2048
    )
    
    model = TinyGPT(config)
    
    # Test forward pass
    batch_size = 2
    seq_len = 128
    x = torch.randint(0, config.vocab_size, (batch_size, seq_len))
    targets = torch.randint(0, config.vocab_size, (batch_size, seq_len))
    
    logits, loss = model(x, targets)
    print(f"Input shape: {x.shape}")
    print(f"Logits shape: {logits.shape}")
    print(f"Loss: {loss.item():.4f}")
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params / 1e6:.2f}M")
    
    # Test generation
    generated = model.generate(x[:, :10], max_new_tokens=20, temperature=0.8)
    print(f"Generated shape: {generated.shape}")
