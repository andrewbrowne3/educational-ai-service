#!/usr/bin/env python3
"""
Debug nginx gRPC issues with detailed diagnostics
"""
import asyncio
import grpc
import sys
import os

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from app.proto import education_service_pb2
from app.proto import education_service_pb2_grpc


async def test_with_metadata_debug():
    """Test with detailed metadata debugging"""
    
    print("🔍 NGINX GRPC DEBUGGING")
    print("="*70)
    
    # The error "Error parsing 'content-type' metadata" suggests nginx 
    # is sending wrong headers to gRPC
    
    print("\nThe error 'content-type' metadata: invalid value means:")
    print("1. nginx might be sending HTML error pages instead of gRPC")
    print("2. nginx might not have HTTP/2 properly configured")
    print("3. The /grpc/ path might not be matching correctly")
    
    print("\n📋 REQUIRED nginx configuration:")
    print("""
# Make sure you have EXACTLY this (including http2):
server {
    listen 443 ssl http2;  # ← MUST have 'http2' here
    server_name api.thestemcenter.org;
    
    ssl_certificate /etc/letsencrypt/live/api.thestemcenter.org/fullchain.pem;
    ssl_certificate_key /etc/letsencrypt/live/api.thestemcenter.org/privkey.pem;
    
    # gRPC location
    location /grpc/ {
        grpc_pass grpc://127.0.0.1:2004;
        
        # No rewrite needed if we use the right service path
        # But if added, should be:
        # rewrite ^/grpc/(.*) /$1 break;
    }
}
""")
    
    print("\n🧪 Testing different connection methods...")
    
    # Test 1: Check if nginx is even receiving the request
    print("\n1️⃣ Testing if nginx receives gRPC requests...")
    try:
        import http.client
        import ssl
        
        context = ssl.create_default_context()
        conn = http.client.HTTPSConnection("api.thestemcenter.org", 443, context=context)
        
        # Try to access the gRPC path with regular HTTP to see nginx response
        conn.request("GET", "/grpc/")
        response = conn.getresponse()
        data = response.read().decode('utf-8', errors='ignore')
        
        print(f"   HTTP Response Code: {response.status}")
        print(f"   Headers: {dict(response.headers)}")
        
        if response.status == 426:
            print("   ✅ nginx recognizes this as gRPC (426 Upgrade Required)")
        elif response.status == 404:
            print("   ❌ nginx doesn't have /grpc/ location configured")
        elif response.status in [502, 503, 504]:
            print("   ⚠️ nginx has /grpc/ but can't reach backend")
        else:
            print(f"   🤔 Unexpected response: {response.status}")
            if data:
                print(f"   Body preview: {data[:200]}")
        
        conn.close()
    except Exception as e:
        print(f"   ❌ HTTP test failed: {e}")
    
    # Test 2: Try without /grpc/ prefix
    print("\n2️⃣ Testing direct service path (without /grpc/)...")
    try:
        credentials = grpc.ssl_channel_credentials()
        
        # Try using the service name directly as the path
        channel = grpc.aio.secure_channel(
            'api.thestemcenter.org:443',
            credentials
        )
        
        stub = education_service_pb2_grpc.EducationalAnalysisServiceStub(channel)
        
        try:
            health_request = education_service_pb2.HealthRequest()
            await asyncio.wait_for(stub.HealthCheck(health_request), timeout=3.0)
            print("   ✅ Works without /grpc/ prefix!")
            print("   Use this nginx config instead:")
            print("   location /education_service.EducationalAnalysisService/ {")
            print("       grpc_pass grpc://127.0.0.1:2004;")
            print("   }")
        except grpc.RpcError as e:
            if "content-type" in str(e).lower():
                print("   ❌ Still getting content-type error")
                print("   nginx is likely missing 'http2' in listen directive")
            else:
                print(f"   ❌ Error: {e.code()}: {e.details()}")
        
        await channel.close()
    except Exception as e:
        print(f"   ❌ Test failed: {e}")
    
    print("\n" + "="*70)
    print("💡 TROUBLESHOOTING STEPS:")
    print("="*70)
    print("""
1. Check if nginx has HTTP/2 module:
   nginx -V 2>&1 | grep -o with-http_v2_module

2. Verify your server block has 'http2':
   grep "listen.*443.*http2" /etc/nginx/sites-enabled/*

3. Check nginx error logs:
   sudo tail -f /var/log/nginx/error.log

4. Test nginx config:
   sudo nginx -t

5. Try simpler config first:
   location /education_service.EducationalAnalysisService/ {
       grpc_pass grpc://127.0.0.1:2004;
   }

6. Make sure firewall allows localhost:2004:
   sudo ss -tlnp | grep 2004
""")


if __name__ == "__main__":
    asyncio.run(test_with_metadata_debug())