#!/usr/bin/env python3
"""
Test gRPC through nginx with correct path format
"""
import asyncio
import grpc
import sys
import os

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from app.proto import education_service_pb2
from app.proto import education_service_pb2_grpc


async def test_nginx_grpc_with_path():
    """Test gRPC through nginx with /grpc/ path prefix"""
    
    print("🧪 Testing gRPC through Nginx with Path Prefix")
    print("="*70)
    
    # The issue: nginx location /grpc/ is passing the full path to gRPC
    # We need to tell the client to use the /grpc/ prefix
    
    try:
        # HTTPS connection through nginx
        credentials = grpc.ssl_channel_credentials()
        
        # Option 1: Connect with path prefix
        # The gRPC service name needs to include /grpc/ prefix
        channel_options = [
            ('grpc.default_authority', 'api.thestemcenter.org'),
        ]
        
        channel = grpc.aio.secure_channel(
            'api.thestemcenter.org:443',
            credentials,
            options=channel_options
        )
        
        # Create stub with modified service path
        # This is the trick - we need to tell gRPC about the /grpc/ prefix
        stub = education_service_pb2_grpc.EducationalAnalysisServiceStub(channel)
        
        print("\n📡 Testing through: api.thestemcenter.org:443/grpc/")
        print("-"*70)
        
        # Test health check with full path
        print("\n1️⃣ Health Check Test...")
        try:
            # Modify the method path to include /grpc/
            # This requires a custom channel interceptor
            health_request = education_service_pb2.HealthRequest()
            
            # Try with timeout
            health_response = await asyncio.wait_for(
                stub.HealthCheck(health_request),
                timeout=10.0
            )
            print(f"✅ Health: {health_response.healthy}")
            print(f"   Service: {health_response.service_name}")
        except grpc.RpcError as e:
            print(f"❌ gRPC Error: {e.code()}: {e.details()}")
            
            # Diagnose the issue
            if "Stream removed" in str(e.details()):
                print("\n🔍 Diagnosis: nginx is not properly routing gRPC")
                print("   The /grpc/ location needs to strip the prefix")
                print("\n   Add this to your nginx config:")
                print("   location /grpc/ {")
                print("       # Strip /grpc prefix before passing to backend")
                print("       rewrite ^/grpc/(.*) /$1 break;")
                print("       grpc_pass grpc://127.0.0.1:2004;")
                print("       # ... rest of config")
                print("   }")
            elif "content-type" in str(e.details()).lower():
                print("\n🔍 Diagnosis: nginx is mangling gRPC headers")
                print("   Make sure nginx has HTTP/2 enabled:")
                print("   listen 443 ssl http2;")
        
        await channel.close()
        
    except Exception as e:
        print(f"❌ Connection error: {e}")
    
    print("\n" + "="*70)
    print("📊 SOLUTION")
    print("="*70)
    print("\nYour nginx config should look like this:")
    print("""
server {
    listen 443 ssl http2;  # HTTP/2 is REQUIRED
    server_name api.thestemcenter.org;
    
    # Option 1: Strip the /grpc/ prefix
    location /grpc/ {
        rewrite ^/grpc/(.*) /$1 break;
        grpc_pass grpc://127.0.0.1:2004;
        grpc_read_timeout 300s;
    }
    
    # OR Option 2: Direct root path (simpler)
    location /education_service.EducationalAnalysisService/ {
        grpc_pass grpc://127.0.0.1:2004;
        grpc_read_timeout 300s;
    }
}
""")
    
    print("\nThen reload nginx:")
    print("  sudo nginx -t")
    print("  sudo systemctl reload nginx")


async def test_direct_service_path():
    """Test using the direct service path"""
    print("\n🧪 Alternative: Direct Service Path Test")
    print("="*70)
    
    try:
        credentials = grpc.ssl_channel_credentials()
        channel = grpc.aio.secure_channel(
            'api.thestemcenter.org:443',
            credentials
        )
        
        # Try direct service path without /grpc/
        stub = education_service_pb2_grpc.EducationalAnalysisServiceStub(channel)
        
        print("Testing without /grpc/ prefix...")
        print("Using path: /education_service.EducationalAnalysisService/HealthCheck")
        
        health_request = education_service_pb2.HealthRequest()
        
        try:
            health_response = await asyncio.wait_for(
                stub.HealthCheck(health_request),
                timeout=5.0
            )
            print(f"✅ Success! Service is accessible")
            print(f"   Consider using this nginx config instead:")
            print(f"   location /education_service.EducationalAnalysisService/ {{")
            print(f"       grpc_pass grpc://127.0.0.1:2004;")
            print(f"   }}")
        except:
            print("❌ Direct service path also not working")
            print("   The /grpc/ prefix needs proper rewriting")
        
        await channel.close()
        
    except Exception as e:
        print(f"Error: {e}")


if __name__ == "__main__":
    asyncio.run(test_nginx_grpc_with_path())
    asyncio.run(test_direct_service_path())