#!/usr/bin/env python3
"""
Test script for ReAct implementation in Educational AI Service
"""

import asyncio
import json
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Add the app directory to path
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from app.state import ReActEducationalState
from app.agents.react_agent import educational_graph


async def test_navigation():
    """Test navigation functionality"""
    print("\n=== Testing Navigation ===")
    
    test_queries = [
        "take me to the chemistry lab",
        "I want to go to arcade",
        "navigate to physics",
        "show me the calculator",
        "open the whiteboard"
    ]
    
    for query in test_queries:
        print(f"\nQuery: {query}")
        
        # Create initial state
        state = ReActEducationalState(
            query=query,
            thread_id=f"test-{query[:10]}",
            session_id="test-session"
        )
        
        # Create config
        config = {
            "configurable": {
                "thread_id": state.thread_id
            },
            "recursion_limit": 10
        }
        
        try:
            # Run the graph
            result = educational_graph.invoke(state, config)
            
            # Extract final state
            if isinstance(result, dict):
                final_state = ReActEducationalState(**result)
            else:
                final_state = result
            
            # Show results
            print(f"Steps taken: {final_state.current_step}")
            if final_state.react_trace:
                last_step = final_state.react_trace[-1]
                print(f"Final action: {last_step['action']}")
                print(f"Thought: {last_step['thought'][:100]}...")
                
            if final_state.navigation_target:
                print(f"✓ Navigation target: {final_state.navigation_target}")
            else:
                print(f"Response: {final_state.final_response[:100]}...")
                
        except Exception as e:
            print(f"❌ Error: {str(e)}")


async def test_general_queries():
    """Test general question handling"""
    print("\n=== Testing General Queries ===")
    
    test_queries = [
        "Hello, can you help me?",
        "What sections are available?",
        "I need help with my homework"
    ]
    
    for query in test_queries:
        print(f"\nQuery: {query}")
        
        state = ReActEducationalState(
            query=query,
            thread_id=f"test-general-{query[:10]}",
            session_id="test-session"
        )
        
        config = {
            "configurable": {
                "thread_id": state.thread_id
            },
            "recursion_limit": 10
        }
        
        try:
            result = educational_graph.invoke(state, config)
            
            if isinstance(result, dict):
                final_state = ReActEducationalState(**result)
            else:
                final_state = result
                
            print(f"Steps: {final_state.current_step}")
            print(f"Response: {final_state.final_response[:200] if final_state.final_response else 'No response'}...")
            
        except Exception as e:
            print(f"❌ Error: {str(e)}")


async def main():
    """Run all tests"""
    print("Starting ReAct Educational AI Tests")
    print("=" * 50)
    
    # Check for API key
    if not os.getenv("OPENAI_API_KEY"):
        print("⚠️  Warning: OPENAI_API_KEY not found in environment")
        print("Please set it in .env file or environment variables")
        return
    
    await test_navigation()
    await test_general_queries()
    
    print("\n" + "=" * 50)
    print("Tests completed!")


if __name__ == "__main__":
    asyncio.run(main())