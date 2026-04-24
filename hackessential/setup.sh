#!/bin/bash
set -e

echo "=== HealthIntel Setup ==="

# 1. Homebrew
if ! command -v brew &>/dev/null; then
  echo "Installing Homebrew..."
  /bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
fi

# 2. Python packages
echo "Installing Python dependencies..."
pip3 install -r requirements-minimal.txt

# 3. Ollama
if ! command -v ollama &>/dev/null; then
  echo "Installing Ollama..."
  brew install ollama
fi

# 4. Pull model
echo "Pulling qwen2.5:7b model (~5GB, may take a while)..."
ollama pull qwen2.5:7b

echo ""
echo "=== Setup complete! Run: bash start.sh ==="
