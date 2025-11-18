#!/usr/bin/env python3
"""
Script Generation AI - Main inference script
Load trained model and generate text
"""

import os
import torch
import torch.nn as nn
from torch.nn import functional as F
from tokenizers import ByteLevelBPETokenizer


# Hyperparameters (must match training)
batch_size = 16
block_size = 32
n_embd = 64
n_head = 4
n_layer = 4
dropout = 0.0


# Model Architecture
class Head(nn.Module):
    def __init__(self, head_size):
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        self.register_buffer('tril', torch.tril(torch.ones(block_size, block_size)))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        B, T, C = x.shape
        k = self.key(x)
        q = self.query(x)
        wei = q @ k.transpose(-2, -1) * C**-0.5
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf'))
        wei = F.softmax(wei, dim=-1)
        wei = self.dropout(wei)
        v = self.value(x)
        out = wei @ v
        return out


class MultiHeadAttention(nn.Module):
    def __init__(self, num_heads, head_size):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
        self.proj = nn.Linear(n_embd, n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        out = self.dropout(self.proj(out))
        return out


class FeedFoward(nn.Module):
    def __init__(self, n_embd):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    def __init__(self, n_embd, n_head):
        super().__init__()
        head_size = n_embd // n_head
        self.sa = MultiHeadAttention(n_head, head_size)
        self.ffwd = FeedFoward(n_embd)
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)

    def forward(self, x):
        x = x + self.sa(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x


class BigramLanguageModel(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        self.position_embedding_table = nn.Embedding(block_size, n_embd)
        self.blocks = nn.Sequential(*[Block(n_embd, n_head=n_head) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        device = idx.device
        tok_emb = self.token_embedding_table(idx)
        pos_emb = self.position_embedding_table(torch.arange(T, device=device))
        x = tok_emb + pos_emb
        x = self.blocks(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            logits = logits.view(B * T, vocab_size)
            targets = targets.view(B * T)
            loss = F.cross_entropy(logits, targets)

        return logits, loss

    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -block_size:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :]
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
        return idx


def load_or_train_tokenizer(dataset_path="dataset.txt", vocab_path="./bpe_shakespeare-vocab.json", merges_path="./bpe_shakespeare-merges.txt"):
    """Load existing tokenizer or train a new one if files don't exist"""
    if os.path.exists(vocab_path) and os.path.exists(merges_path):
        print(f"Loading existing tokenizer from {vocab_path} and {merges_path}")
        tokenizer = ByteLevelBPETokenizer(vocab_path, merges_path)
    else:
        print(f"Tokenizer files not found. Training new tokenizer from {dataset_path}...")
        if not os.path.exists(dataset_path):
            raise FileNotFoundError(f"Dataset file not found: {dataset_path}")

        with open(dataset_path, 'r', encoding='utf-8') as f:
            text = f.read()

        tokenizer = ByteLevelBPETokenizer()
        tokenizer.train_from_iterator(
            [text],
            vocab_size=5000,
            min_frequency=2,
            special_tokens=["<pad>", "<s>", "</s>", "<unk>", "<mask>"]
        )
        tokenizer.save_model(".", "bpe_shakespeare")
        print(f"Tokenizer trained and saved to {vocab_path} and {merges_path}")

    return tokenizer


def load_model(model_path="scriptGen_model.pth", vocab_size=5000, device='cpu'):
    """Load the trained model"""
    print(f"Loading model from {model_path}")
    model = BigramLanguageModel(vocab_size)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model = model.to(device)
    model.eval()
    print(f"Model loaded successfully. Parameters: {sum(p.numel() for p in model.parameters())/1e6:.2f}M")
    return model


def generate_text(model, tokenizer, prompt="", max_tokens=500, device='cpu'):
    """Generate text from the model"""
    if prompt:
        print(f"\nPrompt: {prompt}")
        # Encode the prompt
        encoded = tokenizer.encode(prompt)
        context = torch.tensor([encoded.ids], dtype=torch.long, device=device)
    else:
        print("\nGenerating from scratch (no prompt)")
        # Start with a zero token
        context = torch.zeros((1, 1), dtype=torch.long, device=device)

    print(f"Generating {max_tokens} tokens...\n")
    print("-" * 80)

    with torch.no_grad():
        output_ids = model.generate(context, max_new_tokens=max_tokens)

    generated_text = tokenizer.decode(output_ids[0].tolist())
    print(generated_text)
    print("-" * 80)

    return generated_text


def main():
    # Set device
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")

    # Load or train tokenizer
    tokenizer = load_or_train_tokenizer()
    vocab_size = tokenizer.get_vocab_size()
    print(f"Vocabulary size: {vocab_size}")

    # Load model
    model = load_model(vocab_size=vocab_size, device=device)

    # Generate text
    print("\n" + "=" * 80)
    print("TEXT GENERATION")
    print("=" * 80)

    # Get user input for number of tokens
    while True:
        try:
            num_tokens = input("\nHow many tokens to generate? (default 500): ").strip()
            if num_tokens == "":
                num_tokens = 500
            else:
                num_tokens = int(num_tokens)
            if num_tokens <= 0:
                print("Please enter a positive number.")
                continue
            break
        except ValueError:
            print("Invalid input. Please enter a number.")

    # Get user input for prompt
    use_prompt = input("\nDo you want to use a prompt? (y/n, default n): ").strip().lower()

    if use_prompt in ['y', 'yes']:
        prompt = input("Enter your prompt: ").strip()
    else:
        prompt = ""

    # Generate text
    generate_text(model, tokenizer, prompt=prompt, max_tokens=num_tokens, device=device)


if __name__ == "__main__":
    main()
