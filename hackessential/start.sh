#!/bin/bash
cd "$(dirname "$0")"
echo "=== Starting HealthIntel Backend ==="
echo "Open healthintel.html in your browser once the server is running."
echo ""
python3 -m uvicorn backend.main:app --reload
