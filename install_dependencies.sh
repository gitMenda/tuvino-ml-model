#!/bin/bash

# NCF Hyperparameter Tuning Dependencies Installation Script

echo "NCF Hyperparameter Tuning - Dependencies Installation"
echo "====================================================="

# Check if Python 3 is available
if ! command -v python3 &> /dev/null; then
    echo "Error: Python 3 is not installed. Please install Python 3.8+ first."
    exit 1
fi

echo "✓ Python 3 found: $(python3 --version)"

# Check if pip is available
if ! command -v pip3 &> /dev/null; then
    echo "Installing pip3..."
    sudo apt update
    sudo apt install -y python3-pip
fi

echo "✓ pip3 found: $(pip3 --version)"

# Install basic requirements
echo "Installing basic requirements..."
pip3 install pandas numpy scikit-learn matplotlib seaborn

# Install TensorFlow
echo "Installing TensorFlow..."
pip3 install tensorflow

# Install Optuna (optional, for Bayesian optimization)
echo "Installing Optuna (for Bayesian optimization)..."
pip3 install optuna

# Install other requirements
echo "Installing other requirements..."
pip3 install xgboost joblib psutil

echo ""
echo "Installation completed!"
echo ""
echo "To test your environment, run:"
echo "  python3 test_environment.py"
echo ""
echo "To run hyperparameter tuning, use:"
echo "  python3 ncf_hyperparameter_tuning.py          # Bayesian optimization"
echo "  python3 ncf_hyperparameter_tuning_simple.py   # Random search"
