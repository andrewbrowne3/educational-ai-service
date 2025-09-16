#!/usr/bin/env python3
"""
Simple gRPC Test - Ask questions without images
"""
import asyncio
import grpc
import sys
import os

# Add current directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from app.proto import education_service_pb2
from app.proto import education_service_pb2_grpc


async def test_simple_question():
    """Test with a simple question (no images)"""
    
    # Connect to gRPC server
    channel = grpc.aio.insecure_channel('localhost:2004')
    stub = education_service_pb2_grpc.EducationalAnalysisServiceStub(channel)
    
    try:
        print("🔗 Connecting to gRPC server on localhost:2004...")
        
        # Test 1: Health check
        print("\n=== Health Check ===")
        health_request = education_service_pb2.HealthRequest()
        health_response = await stub.HealthCheck(health_request)
        print(f"✅ Service healthy: {health_response.healthy}")
        print(f"📋 Service: {health_response.service_name}")
        
        # Test 2: Navigation
        print("\n=== Navigation Test ===")
        nav_request = education_service_pb2.NavigationRequest(
            destination="chemistry",
            session_id="test_user"
        )
        nav_response = await stub.NavigateToSection(nav_request)
        print(f"🧭 Navigation success: {nav_response.success}")
        print(f"🎯 Route: {nav_response.route}")
        print(f"📝 Message: {nav_response.message}")
        
        # Test 3: Simple analysis (no image)
        print("\n=== Simple Question (No Image) ===")
        question = input("❓ Enter your question: ").strip()
        if not question:
            question = "Explain the difference between speed and velocity in physics"
        
        # Create request with empty image data
        request = education_service_pb2.ImageAnalysisRequest(
            image_data=b'',  # No image
            query=question,
            session_id="test_user",
            subject="physics",
            options=education_service_pb2.AnalysisOptions(
                llm_provider="anthropic",
                temperature=0.7,
                max_steps=5
            )
        )
        
        print(f"🤔 Asking: '{question}'")
        print("⏳ Processing...")
        
        response = await stub.AnalyzeImage(request)
        
        print(f"\n✅ Success: {response.success}")
        if response.success:
            print(f"🎓 Subject: {response.subject}")
            print(f"📚 Topic: {response.topic}")
            print(f"🔢 Steps taken: {response.steps_taken}")
            print(f"\n📖 Analysis:")
            print("-" * 50)
            print(response.analysis)
            print("-" * 50)
            print(f"\n💡 Final Response:")
            print(response.final_response)
            
            if response.navigation:
                print(f"\n🎯 Suggested navigation: {response.navigation.route}")
        else:
            print(f"❌ Error: {response.error_message}")
        
    except Exception as e:
        print(f"❌ Test failed: {e}")
    finally:
        await channel.close()


if __name__ == "__main__":
    print("🧪 Simple gRPC Test Client")
    print("=" * 40)
    asyncio.run(test_simple_question())