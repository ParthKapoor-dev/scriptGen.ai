# ScriptGen AI

A transformer-based language model for generating Shakespeare-style text.

## Quick Start with Docker (Recommended)

The easiest way to run ScriptGen AI is using Docker:

```bash
# Build the Docker image
docker build -t scriptgen-ai .

# Run the application interactively
docker run -it scriptgen-ai
```

That's it! The application will start and prompt you for:
- Number of tokens to generate
- Whether to use a prompt
- Your custom prompt (optional)

## Local Setup (Without Docker)

### Requirements

- Python 3.9+
- UV package manager (or pip)

### Setup with UV

```bash
# Create a virtual environment
uv venv

# Activate it
source .venv/bin/activate  # On Linux/Mac
# or
.venv\Scripts\activate  # On Windows

# Install dependencies
uv pip install torch tokenizers
```

### Usage

Run the model to generate text:

```bash
python main.py
```

The application will prompt you for:
- Number of tokens to generate (default: 500)
- Whether to use a prompt (y/n)
- Your custom prompt if selected

## Advanced Docker Usage

### Run with custom options

You can specify the number of tokens directly by modifying the interaction, or rebuild the Docker image with custom defaults.

### View Docker logs

```bash
docker run -it scriptgen-ai
```

### Remove the Docker image

```bash
docker rmi scriptgen-ai
```

## Customization

The application is interactive and will prompt you for:
- **Number of tokens**: Enter any positive integer (e.g., 500, 1000, 2000)
- **Prompt**: Optional starting text to guide the generation (e.g., "ROMEO:", "LORD:")

For more advanced customization, you can modify `main.py`:
- Adjust model architecture parameters (n_embd, n_head, n_layer)
- Change sampling temperature or other generation parameters
- Modify the tokenizer settings

## Files

- `main.py` - Main inference script
- `scriptGen_model.pth` - Trained model weights
- `dataset.txt` - Training dataset
- `pyproject.toml` - Project dependencies
- `scriptGen_Ai_Notebook.ipynb` - Training notebook
- `Dockerfile` - Docker configuration
- `.dockerignore` - Docker build exclusions

## How it Works

1. The script loads or trains a BPE tokenizer from the dataset
2. Loads the trained model weights from `scriptGen_model.pth`
3. Prompts user for generation parameters
4. Generates text using the transformer model

## Model Architecture

- **Type**: Transformer-based Language Model
- **Parameters**: ~0.85M
- **Embedding dimension**: 64
- **Attention heads**: 4
- **Layers**: 4
- **Context window**: 32 tokens
- **Tokenizer**: Byte-Level BPE with 5000 vocab size
