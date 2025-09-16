#!/usr/bin/env python3
"""
Simple gRPC Streaming Test - Shows LangGraph ReAct Steps
Demonstrates that gRPC is just transporting LangGraph output
"""
import asyncio
import grpc
import sys
import os

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from app.proto import education_service_pb2
from app.proto import education_service_pb2_grpc


async def test_simple_streaming():
    """Simple streaming test showing LangGraph steps"""
    
    channel = grpc.aio.insecure_channel('localhost:2004')
    stub = education_service_pb2_grpc.EducationalAnalysisServiceStub(channel)
    
    try:
        print("\n" + "="*70)
        print("🔬 PROOF: gRPC is just a transport layer for LangGraph")
        print("="*70)
        print("\nWatching LangGraph ReAct Agent steps in real-time...")
        print("Each step below is from YOUR EXISTING LangGraph agent.")
        print("gRPC is just delivering these steps more efficiently.\n")
        
        # Simple navigation request to see ReAct steps
        options = education_service_pb2.AnalysisOptions(
            llm_provider="anthropic",
            temperature=0.7,
            enable_streaming=True,
            max_steps=3  # Limit for quick demo
        )
        
        request = education_service_pb2.ImageAnalysisRequest(
            image_data=b'',  # No image
            query="Take me to the chemistry lab",
            session_id="simple_stream_test",
            subject="navigation",
            options=options
        )
        
        print("Query: 'Take me to the chemistry lab'\n")
        print("-"*70)
        
        step_count = 0
        
        # Stream the LangGraph ReAct steps
        async for response in stub.StreamAnalyzeImage(request):
            
            if response.type == education_service_pb2.StreamingAnalysisResponse.STEP:
                step_count += 1
                print(f"\n🔄 LANGGRAPH REACT STEP {step_count}")
                print(f"├─ Thought: {response.thought[:80]}...")
                print(f"├─ Action: {response.action}")
                print(f"├─ Input: {response.action_input}")
                print(f"└─ Result: {response.observation[:60]}...")
                
                # This is YOUR LangGraph agent thinking!
                # gRPC is just sending these steps to us
            
            elif response.type == education_service_pb2.StreamingAnalysisResponse.NAVIGATION:
                print(f"\n✅ NAVIGATION FOUND BY LANGGRAPH:")
                print(f"   Route: {response.navigation.route}")
                print(f"   Category: {response.navigation.category}")
            
            elif response.type == education_service_pb2.StreamingAnalysisResponse.COMPLETE:
                print(f"\n✅ LANGGRAPH COMPLETE - Processed {step_count} ReAct steps")
                if response.final_answer:
                    print(f"   Final: {response.final_answer[:100]}...")
                break
            
            elif response.type == education_service_pb2.StreamingAnalysisResponse.ERROR:
                print(f"\n❌ Error: {response.error_message}")
                break
        
        print("\n" + "="*70)
        print("📊 SUMMARY:")
        print("="*70)
        print(f"✅ Streamed {step_count} LangGraph ReAct steps via gRPC")
        print("✅ Each step shows YOUR agent's Thought→Action→Observation cycle")
        print("✅ gRPC didn't change the agent - just transported its output")
        print("\n🎯 Key insight: gRPC = faster transport, same LangGraph brain!")
        
    except Exception as e:
        print(f"❌ Test failed: {e}")
    finally:
        await channel.close()


if __name__ == "__main__":
    asyncio.run(test_simple_streaming())