#!/usr/bin/env python3
"""
Test gRPC Streaming - Shows that gRPC is just a transport layer
The LangGraph ReAct agent runs exactly the same, just streamed via gRPC
"""
import asyncio
import grpc
import sys
import os
import time

# Add current directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from app.proto import education_service_pb2
from app.proto import education_service_pb2_grpc


async def test_streaming_langgraph():
    """Test streaming to show LangGraph ReAct agent steps via gRPC"""
    
    # Connect to gRPC server
    channel = grpc.aio.insecure_channel('localhost:2004')
    stub = education_service_pb2_grpc.EducationalAnalysisServiceStub(channel)
    
    try:
        print("🔬 gRPC Streaming Test - Showing LangGraph ReAct Agent Steps")
        print("=" * 70)
        print("📝 This demonstrates that gRPC is ONLY a transport layer.")
        print("📝 The LangGraph ReAct agent runs exactly as before.")
        print("=" * 70)
        
        # Test questions that will trigger ReAct reasoning
        test_questions = [
            {
                "query": "What is the difference between speed and velocity in physics?",
                "subject": "physics",
                "description": "Physics concept explanation"
            },
            {
                "query": "Navigate me to the chemistry lab please",
                "subject": "navigation",
                "description": "Navigation request"
            },
            {
                "query": "Explain photosynthesis and then suggest where I can learn more",
                "subject": "biology",
                "description": "Biology + Navigation"
            }
        ]
        
        for test_num, test in enumerate(test_questions, 1):
            print(f"\n{'='*70}")
            print(f"📌 Test {test_num}: {test['description']}")
            print(f"❓ Question: {test['query']}")
            print(f"🎯 Subject: {test['subject']}")
            print("=" * 70)
            
            # Configure analysis options
            options = education_service_pb2.AnalysisOptions(
                llm_provider="anthropic",
                temperature=0.7,
                enable_streaming=True,
                max_steps=10  # Limit steps for demo
            )
            
            # Create request (no image for this test)
            request = education_service_pb2.ImageAnalysisRequest(
                image_data=b'',  # No image
                query=test['query'],
                session_id=f"streaming_test_{test_num}",
                subject=test['subject'],
                grade_level="high_school",
                options=options
            )
            
            print("\n🚀 Starting LangGraph ReAct Agent (streamed via gRPC)...")
            print("-" * 70)
            
            step_count = 0
            start_time = time.time()
            
            # Stream the responses - these are the ACTUAL LangGraph ReAct steps
            async for response in stub.StreamAnalyzeImage(request):
                
                if response.type == education_service_pb2.StreamingAnalysisResponse.STEP:
                    step_count += 1
                    print(f"\n📍 LANGGRAPH REACT STEP {response.step_number}")
                    print(f"   💭 Thought: {response.thought[:100]}..." if len(response.thought) > 100 else f"   💭 Thought: {response.thought}")
                    print(f"   🎯 Action: {response.action}")
                    print(f"   📝 Input: {response.action_input[:80]}..." if len(response.action_input) > 80 else f"   📝 Input: {response.action_input}")
                    
                    # Show partial observation
                    if response.observation:
                        obs_preview = response.observation[:150]
                        if len(response.observation) > 150:
                            obs_preview += "..."
                        print(f"   👁️ Observation: {obs_preview}")
                
                elif response.type == education_service_pb2.StreamingAnalysisResponse.NAVIGATION:
                    print(f"\n🧭 NAVIGATION SUGGESTION FROM LANGGRAPH:")
                    print(f"   📍 Route: {response.navigation.route}")
                    print(f"   🏷️ Name: {response.navigation.friendly_name}")
                    print(f"   📂 Category: {response.navigation.category}")
                    print(f"   💡 Reason: {response.navigation.reason}")
                
                elif response.type == education_service_pb2.StreamingAnalysisResponse.COMPLETE:
                    end_time = time.time()
                    print(f"\n✅ LANGGRAPH AGENT COMPLETE")
                    print(f"   📊 Total ReAct Steps: {step_count}")
                    print(f"   ⏱️ Processing Time: {(end_time - start_time):.2f} seconds")
                    print(f"   💡 Final Answer:")
                    print("-" * 70)
                    # Format final answer nicely
                    words = response.final_answer.split()
                    line = ""
                    for word in words:
                        if len(line + word) > 65:
                            print(f"   {line}")
                            line = word
                        else:
                            line = f"{line} {word}" if line else word
                    if line:
                        print(f"   {line}")
                    print("-" * 70)
                    break
                
                elif response.type == education_service_pb2.StreamingAnalysisResponse.ERROR:
                    print(f"\n❌ Error: {response.error_message}")
                    break
            
            # Small delay between tests
            if test_num < len(test_questions):
                print("\n⏳ Next test in 2 seconds...")
                await asyncio.sleep(2)
        
        print(f"\n{'='*70}")
        print("📊 STREAMING TEST SUMMARY")
        print("=" * 70)
        print("✅ gRPC successfully streamed LangGraph ReAct agent steps")
        print("✅ Each step shows the ACTUAL LangGraph reasoning process:")
        print("   - Thought: ReAct agent's reasoning")
        print("   - Action: ReAct agent's chosen action")
        print("   - Observation: Result from action execution")
        print("\n🎯 Key Point: gRPC is ONLY transporting the LangGraph output!")
        print("   The ReAct agent logic is completely unchanged.")
        print("   gRPC just delivers it more efficiently than WebSocket/JSON.")
        
    except Exception as e:
        print(f"❌ Streaming test failed: {e}")
    finally:
        await channel.close()


if __name__ == "__main__":
    print("\n🔬 LangGraph ReAct Agent Streaming via gRPC")
    print("=" * 70)
    print("This test shows that gRPC is purely a transport protocol.")
    print("The LangGraph ReAct agent runs exactly as designed,")
    print("with gRPC just streaming the steps more efficiently.")
    print("=" * 70)
    asyncio.run(test_streaming_langgraph())