"""
Chat Interface for Arabic LLM
Interactive command-line interface for talking with the trained model.
"""

import torch
from pathlib import Path
import argparse
from model import TinyGPT, ModelConfig
from tokenizer import ArabicTokenizer


class ChatInterface:
    """Interactive chat interface for the Arabic LLM."""
    
    def __init__(self, checkpoint_path: str, tokenizer_path: str, 
                 max_seq_len: int = 512, device: str = 'auto'):
        self.max_seq_len = max_seq_len
        
        # Setup device
        if device == 'auto':
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
        
        print(f"Using device: {self.device}")
        
        # Load tokenizer
        print("Loading tokenizer...")
        self.tokenizer = ArabicTokenizer(model_path=tokenizer_path)
        
        # Load model
        print("Loading model...")
        self.load_model(checkpoint_path)
        
        print("Model loaded successfully!")
        print("=" * 50)
    
    def load_model(self, checkpoint_path: str):
        """Load model from checkpoint."""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        # Get config from checkpoint or use default
        if 'config' in checkpoint:
            config = checkpoint['config']
        else:
            config = ModelConfig(
                vocab_size=self.tokenizer.get_vocab_size(),
                max_seq_len=self.max_seq_len,
                d_model=512,
                n_layers=6,
                n_heads=8,
                d_ff=2048
            )
        
        self.model = TinyGPT(config).to(self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()
    
    def generate_response(self, prompt: str, 
                         max_new_tokens: int = 200,
                         temperature: float = 0.8,
                         top_k: int = 40,
                         top_p: float = 0.95) -> str:
        """
        Generate a response to the given prompt.
        
        Args:
            prompt: Input text prompt
            max_new_tokens: Maximum number of tokens to generate
            temperature: Sampling temperature (higher = more random)
            top_k: Top-k sampling parameter
            top_p: Nucleus sampling parameter
            
        Returns:
            Generated response text
        """
        # Encode prompt
        prompt_ids = self.tokenizer.encode(prompt)
        
        # Truncate if too long
        if len(prompt_ids) > self.max_seq_len - max_new_tokens:
            prompt_ids = prompt_ids[-(self.max_seq_len - max_new_tokens):]
        
        # Convert to tensor
        prompt_tensor = torch.tensor([prompt_ids], dtype=torch.long).to(self.device)
        
        # Generate
        with torch.no_grad():
            generated = self.model.generate(
                prompt_tensor,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_k=top_k
            )
        
        # Decode
        generated_ids = generated[0].cpu().tolist()
        generated_text = self.tokenizer.decode(generated_ids)
        
        # Remove prompt from response
        response = generated_text[len(prompt):]
        
        return response
    
    def chat_loop(self):
        """Run interactive chat loop."""
        print("\n🤖 Arabic LLM Chat Interface")
        print("Type 'quit' or 'exit' to end the conversation")
        print("Type 'clear' to clear conversation history")
        print("=" * 50)
        
        conversation_history = []
        
        while True:
            # Get user input
            try:
                user_input = input("\n👤 You: ").strip()
            except KeyboardInterrupt:
                print("\n\nGoodbye!")
                break
            
            # Check for commands
            if user_input.lower() in ['quit', 'exit', 'q']:
                print("\n👋 Goodbye!")
                break
            
            if user_input.lower() == 'clear':
                conversation_history = []
                print("Conversation history cleared.")
                continue
            
            if not user_input:
                continue
            
            # Build prompt with conversation history
            if conversation_history:
                prompt = "\n".join(conversation_history) + f"\n👤: {user_input}\n🤖:"
            else:
                prompt = f"👤: {user_input}\n🤖:"
            
            # Generate response
            print("🤖 AI: ", end='', flush=True)
            response = self.generate_response(
                prompt,
                max_new_tokens=200,
                temperature=0.8,
                top_k=40
            )
            print(response)
            
            # Add to conversation history
            conversation_history.append(f"👤: {user_input}")
            conversation_history.append(f"🤖: {response}")
            
            # Keep only last 4 turns to avoid context overflow
            if len(conversation_history) > 8:
                conversation_history = conversation_history[-8:]
    
    def single_turn(self, prompt: str, **generation_kwargs):
        """Generate a single response without conversation history."""
        response = self.generate_response(prompt, **generation_kwargs)
        return response


def main():
    parser = argparse.ArgumentParser(description='Chat with Arabic LLM')
    parser.add_argument('--checkpoint', type=str, default='checkpoints/best_model.pt',
                       help='Path to model checkpoint')
    parser.add_argument('--tokenizer', type=str, default='models/arabic_tokenizer.model',
                       help='Path to tokenizer model')
    parser.add_argument('--max_seq_len', type=int, default=512,
                       help='Maximum sequence length')
    parser.add_argument('--device', type=str, default='auto',
                       help='Device to use (auto, cpu, cuda)')
    parser.add_argument('--prompt', type=str, default=None,
                       help='Single prompt to process (non-interactive mode)')
    
    args = parser.parse_args()
    
    # Check if checkpoint exists
    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.exists():
        print(f"Error: Checkpoint not found at {args.checkpoint}")
        print("Please train the model first using train.py")
        return
    
    # Initialize chat interface
    chat = ChatInterface(
        checkpoint_path=args.checkpoint,
        tokenizer_path=args.tokenizer,
        max_seq_len=args.max_seq_len,
        device=args.device
    )
    
    # Run chat or single prompt
    if args.prompt:
        response = chat.single_turn(args.prompt)
        print(f"\nPrompt: {args.prompt}")
        print(f"Response: {response}")
    else:
        chat.chat_loop()


if __name__ == "__main__":
    main()
