#!/bin/bash
# Setup script for MA-GRL Traffic Routing
# This script creates a virtual environment and installs dependencies

echo "============================================================"
echo "MA-GRL Traffic Routing - Environment Setup"
echo "============================================================"

# Check for Python
if ! command -v python3 &> /dev/null; then
    echo "Python 3 not found. Please install Python 3.9 or later."
    exit 1
fi

# Create virtual environment
echo ""
echo "Creating virtual environment..."
python3 -m venv venv
if [ $? -ne 0 ]; then
    echo "Failed to create virtual environment."
    exit 1
fi

# Activate virtual environment
echo "Activating virtual environment..."
source venv/bin/activate

# Upgrade pip
echo ""
echo "Upgrading pip..."
pip install --upgrade pip

# Install PyTorch (CPU version)
echo ""
echo "Installing PyTorch..."
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu

# For CUDA 11.8, uncomment the line below instead:
# pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# Install PyTorch Geometric
echo ""
echo "Installing PyTorch Geometric..."
pip install torch-geometric torch-scatter torch-sparse

# Install remaining dependencies
echo ""
echo "Installing remaining dependencies..."
pip install gymnasium numpy pandas networkx scipy matplotlib seaborn plotly pyyaml hydra-core omegaconf tqdm python-dotenv rich pytest pytest-cov jupyter ipykernel wandb tensorboard

# Install SUMO Python packages
echo ""
echo "Installing SUMO Python packages..."
pip install traci sumolib libsumo

echo ""
echo "============================================================"
echo "Setup complete!"
echo "============================================================"
echo ""
echo "To activate the environment, run:"
echo "  source venv/bin/activate"
echo ""
echo "To verify SUMO installation:"
echo "  export SUMO_HOME=/usr/share/sumo"
echo ""
echo "To run the experiment:"
echo "  python scripts/run_experiment.py --mode check"
echo "  python scripts/run_experiment.py --mode quick"
