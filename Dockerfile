# Energy Consumption Forecasting - FUOYE BSc Project
# Multi-stage Docker build for production deployment

# Base image with Python
FROM python:3.9-slim as base

# Set working directory
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    gcc \
    g++ \
    git \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements file
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY . .

# Create necessary directories
RUN mkdir -p data/raw data/processed models results logs

# Expose ports
EXPOSE 5000 8501

# Set environment variables
ENV PYTHONUNBUFFERED=1
ENV FLASK_APP=deployment/flask_app/app.py

# Default command (can be overridden)
CMD ["python", "deployment/flask_app/app.py"]
