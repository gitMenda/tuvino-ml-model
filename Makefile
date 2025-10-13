.PHONY: setup clean help install-system-deps

# Default Python version
PYTHON := python3
VENV := venv
PIP := $(VENV)/bin/pip
PYTHON_VENV := $(VENV)/bin/python

help:
	@echo "Available commands:"
	@echo "  make setup             - Create virtual environment and install dependencies"
	@echo "  make install-system-deps - Install required system packages (requires sudo)"
	@echo "  make clean             - Remove virtual environment and cache files"
	@echo "  make help              - Show this help message"

install-system-deps:
	@echo "Installing system dependencies..."
	@echo "This requires sudo privileges."
	sudo apt-get update
	sudo apt-get install -y python3-dev build-essential

setup:
	@echo "Checking for system dependencies..."
	@if ! dpkg -l | grep -q python3-dev; then \
		echo ""; \
		echo "⚠️  Missing required system packages!"; \
		echo "Please run: make install-system-deps"; \
		echo ""; \
		exit 1; \
	fi
	@echo "Checking for existing virtual environment..."
	@if [ -d "$(VENV)" ]; then \
		echo "Removing existing virtual environment..."; \
		if rm -rf $(VENV) 2>/dev/null; then \
			echo "Removed successfully."; \
		else \
			echo "Permission denied. Trying with sudo..."; \
			sudo rm -rf $(VENV); \
		fi \
	fi
	@echo "Creating virtual environment..."
	$(PYTHON) -m venv $(VENV)
	@echo "Upgrading pip, setuptools, and wheel..."
	$(PIP) install --upgrade pip setuptools wheel
	@echo "Installing dependencies from requirements.txt..."
	$(PIP) install -r requirements.txt
	@echo ""
	@echo "✓ Setup complete!"
	@echo ""
	@echo "To activate the virtual environment, run:"
	@echo "  source $(VENV)/bin/activate"

clean:
	@echo "Removing virtual environment and cache files..."
	@if [ -d "$(VENV)" ]; then \
		if rm -rf $(VENV) 2>/dev/null; then \
			echo "Virtual environment removed."; \
		else \
			echo "Permission denied. Trying with sudo..."; \
			sudo rm -rf $(VENV); \
		fi \
	fi
	@find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	@find . -type f -name "*.pyc" -delete
	@echo "✓ Cleanup complete!"