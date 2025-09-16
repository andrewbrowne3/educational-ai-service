#!/usr/bin/env python3
"""
Test gRPC through nginx setup
Tests if nginx is properly routing to gRPC backend
"""
import asyncio
import grpc
import sys
import os
import ssl

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from app.proto import education_service_pb2
from app.proto import education_service_pb2_grpc


async def test_nginx_grpc_routing():
    """Test gRPC through nginx routing"""
    
    test_addresses = [
        # Direct connection (should work)
        {"addr": "localhost:2004", "desc": "Direct to gRPC server", "secure": False},
        
        # Through nginx HTTPS (your setup)
        {"addr": "api.thestemcenter.org:443", "desc": "Through nginx HTTPS", "secure": True},
    ]
    
    for test in test_addresses:
        print(f"\n{'='*70}")
        print(f"🧪 Testing: {test['desc']}")
        print(f"📡 Address: {test['addr']}")
        print("="*70)
        
        try:
            # Create appropriate channel
            if test['secure']:
                # For HTTPS/TLS connections
                credentials = grpc.ssl_channel_credentials()
                channel = grpc.aio.secure_channel(test['addr'], credentials)
            else:
                # For direct localhost connection
                channel = grpc.aio.insecure_channel(test['addr'])
            
            stub = education_service_pb2_grpc.EducationalAnalysisServiceStub(channel)
            
            # Test 1: Health check
            print("\n🔍 Testing Health Check...")
            health_request = education_service_pb2.HealthRequest()
            
            try:
                health_response = await asyncio.wait_for(
                    stub.HealthCheck(health_request), 
                    timeout=10.0
                )
                print(f"✅ Health Check Success!")
                print(f"   Service: {health_response.service_name}")
                print(f"   Healthy: {health_response.healthy}")
            except asyncio.TimeoutError:
                print("❌ Health Check - Timeout (10s)")
            except grpc.RpcError as e:
                print(f"❌ Health Check - gRPC Error: {e.code()}: {e.details()}")
            except Exception as e:
                print(f"❌ Health Check - Error: {e}")
            
            # Test 2: Navigation
            print("\n🧭 Testing Navigation...")
            nav_request = education_service_pb2.NavigationRequest(
                destination="chemistry",
                session_id="nginx_test"
            )
            
            try:
                nav_response = await asyncio.wait_for(
                    stub.NavigateToSection(nav_request),
                    timeout=10.0
                )
                print(f"✅ Navigation Success!")
                print(f"   Success: {nav_response.success}")
                print(f"   Route: {nav_response.route}")
                print(f"   Message: {nav_response.message}")
            except asyncio.TimeoutError:
                print("❌ Navigation - Timeout (10s)")
            except grpc.RpcError as e:
                print(f"❌ Navigation - gRPC Error: {e.code()}: {e.details()}")
            except Exception as e:
                print(f"❌ Navigation - Error: {e}")
            
            # Test 3: Simple analysis
            print("\n🤖 Testing Simple Analysis...")
            analysis_request = education_service_pb2.ImageAnalysisRequest(
                image_data=b'',  # No image
                query="What is 2+2?",
                session_id="nginx_analysis_test",
                options=education_service_pb2.AnalysisOptions(
                    llm_provider="anthropic",
                    max_steps=2
                )
            )
            
            try:
                analysis_response = await asyncio.wait_for(
                    stub.AnalyzeImage(analysis_request),
                    timeout=30.0
                )
                print(f"✅ Analysis Success!")
                print(f"   Success: {analysis_response.success}")
                print(f"   Subject: {analysis_response.subject}")
                print(f"   Steps: {analysis_response.steps_taken}")
                print(f"   Response: {analysis_response.final_response[:100]}...")
            except asyncio.TimeoutError:
                print("❌ Analysis - Timeout (30s)")
            except grpc.RpcError as e:
                print(f"❌ Analysis - gRPC Error: {e.code()}: {e.details()}")
            except Exception as e:
                print(f"❌ Analysis - Error: {e}")
            
            await channel.close()
            
        except Exception as e:
            print(f"❌ Connection failed: {e}")
    
    print(f"\n{'='*70}")
    print("📊 NGINX GRPC TEST SUMMARY")
    print("="*70)
    print("If direct connection works but nginx fails, check:")
    print("1. Nginx config syntax errors")
    print("2. Firewall blocking port 2004")
    print("3. SSL certificate issues")
    print("4. Nginx error logs: /var/log/nginx/error.log")
    print("5. grpc_pass directive format")


async def test_grpc_over_http():
    """Test if we can detect gRPC over HTTP issues"""
    print(f"\n{'='*70}")
    print("🔧 NGINX GRPC DIAGNOSTIC")
    print("="*70)
    
    # Test if nginx is trying to route gRPC correctly
    print("\nCommon nginx gRPC issues:")
    print("1. Missing 'http2' in listen directive")
    print("2. Wrong grpc_pass format")
    print("3. SSL certificate problems")
    print("4. Backend server not reachable")
    
    print(f"\nYour nginx should have:")
    print(f"  listen 443 ssl http2;  ✅ (HTTP/2 needed)")
    print(f"  location /grpc/ {{")
    print(f"    grpc_pass grpc://127.0.0.1:2004;")
    print(f"  }}")
    
    print(f"\nTo test nginx config:")
    print(f"  nginx -t")
    print(f"  systemctl reload nginx")
    print(f"  tail -f /var/log/nginx/error.log")


if __name__ == "__main__":
    print("🧪 Testing gRPC through Nginx Setup")
    print("Testing both direct connection and nginx routing")
    asyncio.run(test_nginx_grpc_routing())
    asyncio.run(test_grpc_over_http())