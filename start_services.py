#!/usr/bin/env python3
"""
Multi-service startup script for Educational AI Service
Runs both WebSocket (port 2003) and gRPC (port 2004) services
"""
import os
import sys
import signal
import asyncio
import threading
import subprocess
from concurrent.futures import ThreadPoolExecutor

# Add the app directory to Python path
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'app'))

class ServiceManager:
    def __init__(self):
        self.services = {}
        self.running = True
        
    def signal_handler(self, signum, frame):
        print(f"\n🛑 Received signal {signum}, shutting down services...")
        self.running = False
        self.stop_all_services()
        
    def stop_all_services(self):
        """Stop all running services"""
        for name, process in self.services.items():
            if process and process.poll() is None:
                print(f"🔄 Stopping {name}...")
                process.terminate()
                try:
                    process.wait(timeout=10)
                    print(f"✅ {name} stopped gracefully")
                except subprocess.TimeoutExpired:
                    print(f"⚠️  Force killing {name}...")
                    process.kill()
                    
    def start_websocket_service(self):
        """Start the WebSocket service (FastAPI + WebSocket)"""
        print("🌐 Starting WebSocket Service on port 2003...")
        try:
            # Start the FastAPI application with WebSocket support
            cmd = [
                sys.executable, "-m", "uvicorn", 
                "app.main:app", 
                "--host", "0.0.0.0", 
                "--port", "2003",
                "--log-level", "info"
            ]
            
            process = subprocess.Popen(cmd, 
                                     stdout=subprocess.PIPE, 
                                     stderr=subprocess.STDOUT,
                                     universal_newlines=True)
            
            self.services['websocket'] = process
            print("✅ WebSocket Service started successfully")
            
            # Monitor the process
            while self.running and process.poll() is None:
                output = process.stdout.readline()
                if output:
                    print(f"[WebSocket] {output.strip()}")
                    
        except Exception as e:
            print(f"❌ Failed to start WebSocket service: {e}")
            
    def start_grpc_service(self):
        """Start the gRPC service"""
        print("🔧 Starting gRPC Service on port 2004...")
        try:
            # Start the gRPC server
            cmd = [sys.executable, "start_grpc_beta.py"]
            
            process = subprocess.Popen(cmd,
                                     stdout=subprocess.PIPE,
                                     stderr=subprocess.STDOUT,
                                     universal_newlines=True)
            
            self.services['grpc'] = process
            print("✅ gRPC Service started successfully")
            
            # Monitor the process
            while self.running and process.poll() is None:
                output = process.stdout.readline()
                if output:
                    print(f"[gRPC] {output.strip()}")
                    
        except Exception as e:
            print(f"❌ Failed to start gRPC service: {e}")
            
    def run(self):
        """Run both services concurrently"""
        print("🚀 Educational AI Service Manager Starting...")
        print("=" * 60)
        print("📡 WebSocket Service: http://localhost:2003")
        print("🔧 gRPC Service: localhost:2004") 
        print("🏥 Health Check: http://localhost:2003/health")
        print("=" * 60)
        
        # Set up signal handlers
        signal.signal(signal.SIGINT, self.signal_handler)
        signal.signal(signal.SIGTERM, self.signal_handler)
        
        # Start both services in separate threads
        with ThreadPoolExecutor(max_workers=2) as executor:
            try:
                # Submit both services to thread pool
                websocket_future = executor.submit(self.start_websocket_service)
                grpc_future = executor.submit(self.start_grpc_service)
                
                print("⏳ Waiting for services to initialize...")
                
                # Wait for both services to complete or fail
                while self.running:
                    # Check if any service has died
                    dead_services = []
                    for name, process in self.services.items():
                        if process and process.poll() is not None:
                            dead_services.append(name)
                            
                    if dead_services:
                        print(f"💀 Services died: {dead_services}")
                        break
                        
                    # Sleep briefly to avoid busy waiting
                    asyncio.run(asyncio.sleep(1))
                    
            except KeyboardInterrupt:
                print("\n🛑 Keyboard interrupt received")
            except Exception as e:
                print(f"❌ Service manager error: {e}")
            finally:
                self.stop_all_services()
                print("👋 All services stopped. Goodbye!")

def main():
    """Main entry point"""
    try:
        manager = ServiceManager()
        manager.run()
    except Exception as e:
        print(f"💥 Critical error: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()