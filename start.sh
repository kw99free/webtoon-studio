#!/bin/bash
# Webtoon Studio Launcher

echo ""
echo "╔══════════════════════════════════════════════╗"
echo "║      ⚡ WEBTOON STUDIO — AI Scene Gen        ║"
echo "╚══════════════════════════════════════════════╝"
echo ""

# Check Python
if ! command -v python3 &> /dev/null; then
    echo "❌ Python 3 not found. Please install Python 3.9+"
    exit 1
fi

# Check required packages
python3 -c "import flask, PIL, numpy" 2>/dev/null
if [ $? -ne 0 ]; then
    echo "📦 Installing required packages..."
    pip install flask pillow numpy huggingface_hub
fi

# Check AI packages
python3 -c "import diffusers, torch" 2>/dev/null
if [ $? -ne 0 ]; then
    echo "⚠️  AI packages not found — running in Demo/Compose mode"
    echo "   For AI generation, run:"
    echo "   pip install torch torchvision diffusers transformers accelerate"
    echo ""
fi

# Launch
echo "🚀 Starting server at http://localhost:5000"
echo "   Press Ctrl+C to stop"
echo ""
python3 app.py
