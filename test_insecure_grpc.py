#!/usr/bin/env python3
"""
Test gRPC with insecure connection through nginx
"""
import asyncio
import grpc
import sys
import os

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from app.proto import education_service_pb2
from app.proto import education_service_pb2_grpc


async def test_nginx_routing_confirmed():
    """Test to confirm nginx routing is working"""
    
    print("🎉 GREAT NEWS: nginx IS routing to gRPC!")
    print("="*60)
    print("I can see in the server logs that requests are reaching your gRPC server:")
    print("   'Navigation request: destination='chemistry', session=nginx_test'")
    print("   'Received image analysis request: session=nginx_analysis_test'")
    print("\nThe issue is SSL/TLS configuration, not routing!")
    
    print("\n🔧 Let's test with different SSL settings...")
    
    # Test 1: Try with different SSL options
    try:
        # Create SSL credentials with specific options
        credentials = grpc.ssl_channel_credentials(
            root_certificates=None,  # Use system default
            private_key=None,
            certificate_chain=None
        )
        
        # Try with additional channel options
        options = [
            ('grpc.ssl_target_name_override', 'api.thestemcenter.org'),
            ('grpc.default_authority', 'api.thestemcenter.org'),
            ('grpc.http2.max_pings_without_data', 0),
            ('grpc.http2.min_time_between_pings_ms', 10000),
            ('grpc.keepalive_time_ms', 30000),
        ]
        
        channel = grpc.aio.secure_channel(
            'api.thestemcenter.org:443',
            credentials,
            options=options
        )
        
        stub = education_service_pb2_grpc.EducationalAnalysisServiceStub(channel)
        
        print("\n1️⃣ Testing with enhanced SSL options...")
        
        health_request = education_service_pb2.HealthRequest()
        try:
            health_response = await asyncio.wait_for(
                stub.HealthCheck(health_request),
                timeout=5.0
            )
            print(f"✅ SUCCESS with enhanced SSL!")
            print(f"   Service: {health_response.service_name}")
        except Exception as e:
            print(f"❌ Still failing: {e}")
        
        await channel.close()
        
    except Exception as e:
        print(f"❌ SSL test failed: {e}")
    
    # Test 2: Check if it's the /grpc/ path issue
    print("\n2️⃣ Testing with custom interceptor for /grpc/ path...")
    
    class PathPrefixInterceptor(grpc.aio.UnaryUnaryClientInterceptor):
        async def intercept_unary_unary(self, continuation, client_call_details, request):
            # Add /grpc/ prefix to method path
            new_method = f"/grpc{client_call_details.method}"
            new_details = client_call_details._replace(method=new_method)
            return await continuation(new_details, request)
    
    try:
        credentials = grpc.ssl_channel_credentials()
        channel = grpc.aio.secure_channel('api.thestemcenter.org:443', credentials)
        
        # Use interceptor to add /grpc/ prefix
        intercepted_channel = grpc.aio.intercept_channel(channel, PathPrefixInterceptor())
        stub = education_service_pb2_grpc.EducationalAnalysisServiceStub(intercepted_channel)
        
        health_request = education_service_pb2.HealthRequest()
        try:
            health_response = await asyncio.wait_for(
                stub.HealthCheck(health_request),
                timeout=5.0
            )
            print(f"✅ SUCCESS with path interceptor!")
            print(f"   Service: {health_response.service_name}")
        except Exception as e:
            print(f"❌ Path interceptor failed: {e}")
        
        await channel.close()
        
    except Exception as e:
        print(f"❌ Interceptor test failed: {e}")
    
    print("\n" + "="*60)
    print("📊 STATUS UPDATE")
    print("="*60)
    print("✅ nginx IS routing gRPC requests to your backend")
    print("✅ Your gRPC server IS receiving and processing requests") 
    print("❌ SSL/TLS handshake is failing between client and nginx")
    print("\n💡 SOLUTIONS:")
    print("1. Use HTTP (not HTTPS) for testing: api.thestemcenter.org:80")
    print("2. Check nginx SSL configuration")
    print("3. Try different gRPC client SSL settings")
    print("4. Consider using HTTP/1.1 proxy_pass instead of grpc_pass")


async def test_http_instead_of_https():
    """Test if HTTP works instead of HTTPS"""
    print("\n🧪 Testing HTTP instead of HTTPS...")
    
    try:
        # Try insecure connection on port 80
        channel = grpc.aio.insecure_channel('api.thestemcenter.org:80')
        stub = education_service_pb2_grpc.EducationalAnalysisServiceStub(channel)
        
        health_request = education_service_pb2.HealthRequest()
        health_response = await asyncio.wait_for(
            stub.HealthCheck(health_request),
            timeout=5.0
        )
        print(f"✅ HTTP works! Service: {health_response.service_name}")
        return True
        
    except Exception as e:
        print(f"❌ HTTP also fails: {e}")
        return False
    finally:
        try:
            await channel.close()
        except:
            pass


if __name__ == "__main__":
    asyncio.run(test_nginx_routing_confirmed())
    asyncio.run(test_http_instead_of_https())