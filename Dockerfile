FROM python:3.10-slim

# Set working directory
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    gcc \
    g++ \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first for better caching
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY app/ ./app/
COPY start_grpc_beta.py ./start_grpc_beta.py
COPY start_services.py ./start_services.py

# Copy environment file
COPY .env .env

# Create API keys file (will be overridden by volume mount)
RUN touch app/api_keys.py

# Make startup scripts executable
RUN chmod +x start_services.py start_grpc_beta.py

# Expose both WebSocket and gRPC ports
EXPOSE 2003 2004

# Health check for WebSocket service (gRPC health check can be added later)
HEALTHCHECK --interval=30s --timeout=10s --start-period=15s --retries=3 \
    CMD curl -f http://localhost:2003/health || exit 1

# Run both services using the service manager
CMD ["python", "start_services.py"]


