# Use Python 3.11 slim image as base
FROM python:3.11-slim

# Set working directory
WORKDIR /app

# Set environment variables
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    STREAMLIT_SERVER_PORT=8501 \
    STREAMLIT_SERVER_ADDRESS=0.0.0.0 \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false \
    LOG_LEVEL=INFO \
    MAX_FILE_SIZE_MB=50

# Install system dependencies
RUN apt-get update && apt-get install -y \
    gcc \
    g++ \
    gcc g++ libffi-dev libssl-dev curl \
    libffi-dev \
    libssl-dev \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first for better caching
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Create NLTK data directory
RUN mkdir -p /root/nltk_data

# Download required NLTK data (including punkt_tab for NLTK>=3.9)
RUN python -m nltk.downloader punkt punkt_tab stopwords averaged_perceptron_tagger wordnet

ENV NLTK_DATA=/root/nltk_data

# Copy application code
COPY . .

# Create necessary directories
RUN mkdir -p faiss_index data

# Expose port
EXPOSE 8501

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD curl -f http://localhost:8501/_stcore/health || exit 1

# Run the application
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
