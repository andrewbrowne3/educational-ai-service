#!/usr/bin/env python3
"""
Test script for chemical image functionality in educational AI
"""
import grpc
import sys
import os

# Add the app directory to the path
sys.path.append('/home/ab/projects/educational_ai_service/app')

from app.proto import education_service_pb2, education_service_pb2_grpc

def test_chemical_image_functionality():
    """Test the chemical image functionality via gRPC"""

    # Connect to the gRPC server
    channel = grpc.insecure_channel('localhost:2004')
    stub = education_service_pb2_grpc.EducationalAnalysisServiceStub(channel)

    # Create a chat request asking for a chemical structure
    request = education_service_pb2.ChatRequest(
        query="Show me the structure of caffeine",
        session_id="test-session-123",
        grade_level="intermediate",
        subject="chemistry",
        options=education_service_pb2.AnalysisOptions(
            llm_provider="anthropic",
            temperature=0.7,
            enable_streaming=True,
            max_steps=10
        )
    )

    print("🧪 Testing chemical image functionality...")
    print(f"📝 Query: {request.query}")
    print("=" * 60)

    try:
        # Stream the chat responses
        step_count = 0
        image_found = False

        for response in stub.StreamChat(request):
            step_count += 1

            if response.type == education_service_pb2.ChatResponse.THOUGHT:
                print(f"💭 Thought: {response.content}")
            elif response.type == education_service_pb2.ChatResponse.ACTION:
                print(f"⚡ Action: {response.action}")
            elif response.type == education_service_pb2.ChatResponse.OBSERVATION:
                print(f"👁️ Observation: {response.content}")

                # Check for image data
                if response.image_data and len(response.image_data) > 0:
                    image_found = True
                    print(f"🧪 ✅ Chemical image found! Size: {len(response.image_data)} bytes")

                    # Optionally save the image for verification
                    with open('/tmp/chemical_structure_test.png', 'wb') as f:
                        f.write(response.image_data)
                    print("💾 Image saved to /tmp/chemical_structure_test.png")

            elif response.type == education_service_pb2.ChatResponse.COMPLETE:
                print(f"🏁 Complete: {response.final_answer}")

                # Check for image data in final response
                if response.image_data and len(response.image_data) > 0:
                    if not image_found:  # Only log if we didn't already find it
                        image_found = True
                        print(f"🧪 ✅ Chemical image found in final response! Size: {len(response.image_data)} bytes")

                        # Optionally save the image for verification
                        with open('/tmp/chemical_structure_final.png', 'wb') as f:
                            f.write(response.image_data)
                        print("💾 Final image saved to /tmp/chemical_structure_final.png")

                break
            elif response.type == education_service_pb2.ChatResponse.ERROR:
                print(f"❌ Error: {response.error_message}")
                break

        print("=" * 60)
        print(f"📊 Test Results:")
        print(f"   Total steps: {step_count}")
        print(f"   Chemical image found: {'✅ YES' if image_found else '❌ NO'}")

        if image_found:
            print("🎉 SUCCESS: Chemical image functionality is working!")
            return True
        else:
            print("❌ FAILURE: No chemical image was returned")
            return False

    except Exception as e:
        print(f"❌ Error during test: {e}")
        return False
    finally:
        channel.close()

if __name__ == "__main__":
    success = test_chemical_image_functionality()
    sys.exit(0 if success else 1)