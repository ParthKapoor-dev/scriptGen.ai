# Use Python 3.11 slim image for smaller size
FROM python:3.11-slim

# Set working directory
WORKDIR /app

# Copy requirements files
COPY pyproject.toml ./

# Install dependencies
RUN pip install --no-cache-dir torch>=2.0.0 tokenizers>=0.13.0

# Copy application files
COPY main.py ./
COPY dataset.txt ./
COPY scriptGen_model.pth ./

# Set environment variable to prevent Python from buffering stdout/stderr
ENV PYTHONUNBUFFERED=1

# Run the application
CMD ["python", "main.py"]
