#!/bin/bash

# Setup script for Energy Consumption Forecasting Project
# FUOYE BSc Computer Science Project

echo "=========================================="
echo "Energy Consumption Forecasting Setup"
echo "FUOYE BSc Computer Science Project"
echo "=========================================="
echo ""

# Check if Python is installed
if ! command -v python3 &> /dev/null; then
    echo "Error: Python 3 is not installed. Please install Python 3.8 or higher."
    exit 1
fi

PYTHON_VERSION=$(python3 --version | awk '{print $2}')
echo "Found Python version: $PYTHON_VERSION"
echo ""

# Create virtual environment
echo "Creating virtual environment..."
python3 -m venv venv

# Activate virtual environment
echo "Activating virtual environment..."
source venv/bin/activate

# Upgrade pip
echo "Upgrading pip..."
pip install --upgrade pip

# Install dependencies
echo "Installing dependencies..."
pip install -r requirements.txt

# Create necessary directories
echo "Creating directories..."
mkdir -p data/raw data/processed data/external
mkdir -p models
mkdir -p results/figures results/metrics results/model_comparison
mkdir -p logs

# Generate sample data
echo "Generating sample data..."
python scripts/generate_sample_data.py

echo ""
echo "=========================================="
echo "Setup Complete!"
echo "=========================================="
echo ""
echo "Next steps:"
echo "1. Activate virtual environment:"
echo "   source venv/bin/activate"
echo ""
echo "2. Explore the data:"
echo "   jupyter notebook notebooks/01_data_exploration.ipynb"
echo ""
echo "3. Run preprocessing:"
echo "   python src/data/preprocessor.py"
echo ""
echo "4. Start the API:"
echo "   python deployment/flask_app/app.py"
echo ""
echo "5. Start the dashboard:"
echo "   streamlit run deployment/streamlit_app/dashboard.py"
echo ""
echo "Or use Docker:"
echo "   docker-compose up --build"
echo ""
echo "For more information, see README.md"
echo ""
