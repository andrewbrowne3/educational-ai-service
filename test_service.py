#!/usr/bin/env python3
"""
Test script for Educational AI Microservice
"""

import asyncio
import httpx
import json
from datetime import datetime

BASE_URL = "http://localhost:2003"

async def test_health():
    """Test health endpoint"""
    print("🔍 Testing health endpoint...")
    async with httpx.AsyncClient() as client:
        try:
            response = await client.get(f"{BASE_URL}/health")
            print(f"✅ Health check: {response.status_code}")
            print(f"   Response: {response.json()}")
            return response.status_code == 200
        except Exception as e:
            print(f"❌ Health check failed: {e}")
            return False

async def test_models():
    """Test models endpoint"""
    print("\n🔍 Testing models endpoint...")
    async with httpx.AsyncClient() as client:
        try:
            response = await client.get(f"{BASE_URL}/api/v1/models")
            print(f"✅ Models endpoint: {response.status_code}")
            data = response.json()
            print(f"   Available models: {len(data.get('supported_models', {}))} providers")
            return response.status_code == 200
        except Exception as e:
            print(f"❌ Models test failed: {e}")
            return False

async def main():
    """Run basic tests"""
    print("🚀 Educational AI Microservice Test Suite")
    print("=" * 50)
    
    health_ok = await test_health()
    if health_ok:
        models_ok = await test_models()
    
    print("\n" + "=" * 50)
    print("🏁 Basic tests completed!")

if __name__ == "__main__":
    asyncio.run(main())
