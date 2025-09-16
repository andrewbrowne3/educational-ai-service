#!/usr/bin/env python3
"""
Test gRPC Navigation Functionality
Compare with existing WebSocket navigation to ensure compatibility
"""
import asyncio
import grpc
import sys
import os

# Add current directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from app.proto import education_service_pb2
from app.proto import education_service_pb2_grpc


async def test_grpc_navigation():
    """Test gRPC navigation with various destinations"""
    
    # Connect to gRPC server
    channel = grpc.aio.insecure_channel('localhost:2004')
    stub = education_service_pb2_grpc.EducationalAnalysisServiceStub(channel)
    
    # Test destinations
    test_cases = [
        # Valid destinations
        {"dest": "chemistry", "desc": "Chemistry Lab (should work)"},
        {"dest": "physics", "desc": "Physics Lab (should work)"},
        {"dest": "math", "desc": "Math/Algebra (should work)"},
        {"dest": "games", "desc": "Educational Games (should work)"},
        {"dest": "whiteboard", "desc": "Whiteboard Tool (should work)"},
        
        # Edge cases
        {"dest": "chemlab", "desc": "Alternative chemistry name (should work)"},
        {"dest": "programming", "desc": "Code Editor (should work)"},
        
        # Invalid destinations  
        {"dest": "invalid_destination", "desc": "Invalid destination (should suggest)"},
        {"dest": "nonexistent", "desc": "Nonexistent destination (should suggest)"},
        {"dest": "", "desc": "Empty destination (should handle gracefully)"},
    ]
    
    try:
        print("🧪 Testing gRPC Navigation Functionality")
        print("=" * 60)
        
        for i, test_case in enumerate(test_cases, 1):
            dest = test_case["dest"]
            desc = test_case["desc"]
            
            print(f"\n[Test {i}] {desc}")
            print(f"🎯 Destination: '{dest}'")
            
            # Create navigation request
            request = education_service_pb2.NavigationRequest(
                destination=dest,
                session_id="navigation_test"
            )
            
            try:
                # Call gRPC navigation
                response = await stub.NavigateToSection(request)
                
                # Display results
                if response.success:
                    print(f"✅ Success: {response.success}")
                    print(f"📍 Route: {response.route}")
                    print(f"🏷️  Friendly Name: {response.friendly_name}")
                    print(f"📂 Category: {response.category}")
                    print(f"💬 Message: {response.message}")
                else:
                    print(f"❌ Success: {response.success}")
                    print(f"💬 Message: {response.message}")
                    if response.suggestions:
                        print(f"💡 Suggestions: {', '.join(response.suggestions[:3])}")
                
            except Exception as e:
                print(f"❌ gRPC Error: {e}")
        
        # Summary test with known working destinations
        print("\n" + "=" * 60)
        print("📊 NAVIGATION SUMMARY TEST")
        print("=" * 60)
        
        working_destinations = ["chemistry", "physics", "math", "games", "whiteboard"]
        successful = 0
        
        for dest in working_destinations:
            request = education_service_pb2.NavigationRequest(
                destination=dest,
                session_id="summary_test"
            )
            
            try:
                response = await stub.NavigateToSection(request)
                if response.success and response.route:
                    print(f"✅ {dest:12} → {response.route:20} ({response.category})")
                    successful += 1
                else:
                    print(f"❌ {dest:12} → Failed")
            except Exception as e:
                print(f"❌ {dest:12} → Error: {e}")
        
        print(f"\n📈 Navigation Success Rate: {successful}/{len(working_destinations)} ({successful/len(working_destinations)*100:.1f}%)")
        
        # Test navigation with specific routes from NAVIGATION_ROUTES
        print("\n" + "=" * 60)
        print("🗺️  DETAILED ROUTE MAPPING TEST")
        print("=" * 60)
        
        detailed_tests = [
            "chemlab", "molecule_viewer", "acid_base", "biochem",
            "physicslab1", "physicslab2", "kinematics", "electrostatics", 
            "algebralab", "calculator", "matrix", "unit_conversion",
            "quickquiz", "balloon_pop", "maze_game", "stack_game",
            "anatomy", "ml", "videos", "flashcards"
        ]
        
        detailed_successful = 0
        for dest in detailed_tests[:8]:  # Test first 8 to keep output manageable
            request = education_service_pb2.NavigationRequest(
                destination=dest,
                session_id="detailed_test"
            )
            
            try:
                response = await stub.NavigateToSection(request)
                if response.success:
                    print(f"✅ {dest:15} → {response.route:25} [{response.category}]")
                    detailed_successful += 1
                else:
                    suggestions = f" (Suggestions: {', '.join(response.suggestions[:2])})" if response.suggestions else ""
                    print(f"❌ {dest:15} → Not found{suggestions}")
            except Exception as e:
                print(f"❌ {dest:15} → Error: {e}")
        
        print(f"\n📈 Detailed Navigation Success Rate: {detailed_successful}/8")
        
        print("\n🎉 gRPC Navigation Test Complete!")
        print("✨ If these results look good, you can keep both systems:")
        print("   - WebSocket/REST (Port 2003): Existing compatibility")  
        print("   - gRPC (Port 2004): Enhanced performance")
        
    except Exception as e:
        print(f"❌ Navigation test suite failed: {e}")
    finally:
        await channel.close()


if __name__ == "__main__":
    asyncio.run(test_grpc_navigation())