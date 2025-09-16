#!/usr/bin/env python3
"""
Startup script for Educational AI gRPC Beta Service
Run this to start the gRPC server on port 2004
"""
import sys
import os

# Add the current directory to Python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from app.beta_grpc_server import main

if __name__ == "__main__":
    print("🚀 Starting Educational AI gRPC Beta Service...")
    print("📡 Server will run on port 2004")
    print("✨ Features: Binary image transfer, ReAct streaming, Platform navigation")
    print("🔧 Use test_grpc_client.py to test the service")
    print("-" * 60)
    main()