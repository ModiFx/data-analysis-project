#!/bin/bash

# IFF Data Analytics Dashboard Setup Script
# This script sets up and launches the IFF Data Analytics Dashboard

echo "🌿 IFF Data Analytics Dashboard Setup"
echo "====================================="
echo ""

# Check if Python 3 is installed
if ! command -v python3 &> /dev/null; then
    echo "❌ Python 3 is not installed. Please install Python 3.8 or higher."
    exit 1
fi

echo "✅ Python 3 found: $(python3 --version)"

# Check if virtual environment exists
if [ ! -d ".venv" ]; then
    echo "📦 Creating virtual environment..."
    python3 -m venv .venv
    echo "✅ Virtual environment created"
else
    echo "✅ Virtual environment already exists"
fi

# Activate virtual environment
echo "🔧 Activating virtual environment..."
source .venv/bin/activate

# Install dependencies
echo "📚 Installing dependencies..."
pip install -r requirements.txt

# Test the installation
echo "🧪 Testing installation..."
python test_dashboard.py

if [ $? -eq 0 ]; then
    echo ""
    echo "🎉 Setup completed successfully!"
    echo ""
    echo "🚀 To launch the dashboard, run:"
    echo "   source .venv/bin/activate && streamlit run streamlit_app.py"
    echo ""
    echo "📱 Or use the launcher script:"
    echo "   python run_dashboard.py"
    echo ""
    echo "🌐 The dashboard will be available at: http://localhost:8501"
    echo ""
    
    # Ask if user wants to launch now
    read -p "Would you like to launch the dashboard now? (y/n): " -n 1 -r
    echo
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        echo "🚀 Launching dashboard..."
        streamlit run streamlit_app.py
    else
        echo "👋 Setup complete! You can launch the dashboard later."
    fi
else
    echo "❌ Setup failed. Please check the error messages above."
    exit 1
fi 