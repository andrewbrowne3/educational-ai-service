#!/usr/bin/env python3
"""
Check if nginx 1.18.0 has gRPC support enabled
"""
import subprocess
import sys

def check_nginx_modules():
    """Check nginx modules and configuration"""
    
    print("🔍 NGINX gRPC SUPPORT CHECK")
    print("="*50)
    
    try:
        # Check nginx version
        result = subprocess.run(['nginx', '-v'], capture_output=True, text=True)
        version_info = result.stderr.strip() if result.stderr else "Unknown"
        print(f"✅ nginx version: {version_info}")
        
        # Check compiled modules
        result = subprocess.run(['nginx', '-V'], capture_output=True, text=True)
        modules_info = result.stderr if result.stderr else ""
        
        # Check for HTTP/2 module
        if 'with-http_v2_module' in modules_info:
            print("✅ HTTP/2 module: ENABLED")
        else:
            print("❌ HTTP/2 module: NOT FOUND")
            
        # Check for other relevant modules
        relevant_modules = [
            'with-http_ssl_module',
            'with-http_realip_module',
            'with-http_stub_status_module',
            'with-pcre'
        ]
        
        print("\n📋 Other modules:")
        for module in relevant_modules:
            if module in modules_info:
                print(f"   ✅ {module}")
            else:
                print(f"   ❌ {module}")
        
        # Test if grpc_pass directive is recognized
        print("\n🧪 Testing grpc_pass directive...")
        test_config = """
events {}
http {
    server {
        listen 80;
        location /test/ {
            grpc_pass grpc://localhost:2004;
        }
    }
}
"""
        
        # Write test config to temporary location
        with open('/tmp/test_grpc_config.conf', 'w') as f:
            f.write(test_config)
        
        # Test the config
        result = subprocess.run([
            'nginx', '-t', '-c', '/tmp/test_grpc_config.conf'
        ], capture_output=True, text=True)
        
        if result.returncode == 0:
            print("✅ grpc_pass directive: RECOGNIZED")
            print("   Your nginx 1.18.0 fully supports gRPC!")
        else:
            print("❌ grpc_pass directive: NOT RECOGNIZED")
            print(f"   Error: {result.stderr}")
            
            # Check if it's a module issue
            if 'unknown directive' in result.stderr:
                print("\n💡 Solution: Install nginx-full package")
                print("   sudo apt install nginx-full")
            elif 'bind() failed' in result.stderr:
                print("\n💡 Config syntax is OK, just port conflict")
        
        # Clean up
        subprocess.run(['rm', '-f', '/tmp/test_grpc_config.conf'], capture_output=True)
        
    except FileNotFoundError:
        print("❌ nginx not found in PATH")
    except Exception as e:
        print(f"❌ Error checking nginx: {e}")
    
    print("\n" + "="*50)
    print("📊 DIAGNOSIS:")
    print("="*50)
    
    print("""
If grpc_pass is NOT recognized:
1. Install nginx-full: sudo apt install nginx-full
2. Or install from official nginx repo for latest features

If grpc_pass IS recognized but still not working:
1. Check your nginx config has 'listen 443 ssl http2;'
2. Make sure location /grpc/ is correctly configured
3. Verify backend server (localhost:2004) is accessible
4. Check nginx error logs: sudo tail -f /var/log/nginx/error.log
""")

if __name__ == "__main__":
    check_nginx_modules()