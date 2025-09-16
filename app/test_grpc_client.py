"""
Test client for Educational AI gRPC Beta Service
Demonstrates binary image transfer and performance benchmarking
"""
import asyncio
import grpc
import time
import base64
import io
from PIL import Image, ImageDraw, ImageFont
import os

# Import generated protobuf classes
from app.proto import education_service_pb2
from app.proto import education_service_pb2_grpc


class EducationalGRPCTestClient:
    """Test client for gRPC educational analysis service"""

    def __init__(self, server_address: str = "localhost:2004"):
        self.server_address = server_address
        self.channel = None
        self.stub = None

    async def connect(self):
        """Connect to the gRPC server"""
        # Configure channel options for large messages
        options = [
            ('grpc.keepalive_time_ms', 30000),
            ('grpc.keepalive_timeout_ms', 5000),
            ('grpc.max_receive_message_length', 100 * 1024 * 1024),  # 100MB
            ('grpc.max_send_message_length', 100 * 1024 * 1024),     # 100MB
        ]
        
        self.channel = grpc.aio.insecure_channel(self.server_address, options=options)
        self.stub = education_service_pb2_grpc.EducationalAnalysisServiceStub(self.channel)
        print(f"Connected to gRPC server at {self.server_address}")

    async def close(self):
        """Close the connection"""
        if self.channel:
            await self.channel.close()

    def create_test_whiteboard_image(self, content: str = "2x + 5 = 13\nSolve for x") -> bytes:
        """Create a test whiteboard image with mathematical content"""
        # Create a white image
        img = Image.new('RGB', (800, 600), color='white')
        draw = ImageDraw.Draw(img)
        
        try:
            # Try to use a decent font
            font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 36)
        except:
            # Fallback to default font
            font = ImageFont.load_default()
        
        # Draw the mathematical content
        lines = content.split('\n')
        y_offset = 50
        for line in lines:
            draw.text((50, y_offset), line, fill='black', font=font)
            y_offset += 80
        
        # Convert to bytes
        buffer = io.BytesIO()
        img.save(buffer, format='PNG')
        return buffer.getvalue()

    async def test_health_check(self):
        """Test the health check endpoint"""
        print("\n=== Health Check Test ===")
        try:
            request = education_service_pb2.HealthRequest()
            response = await self.stub.HealthCheck(request)
            
            print(f"Service Healthy: {response.healthy}")
            print(f"Service Name: {response.service_name}")
            print(f"Version: {response.version}")
            print("Status:")
            for key, value in response.status.items():
                print(f"  {key}: {value}")
            
        except Exception as e:
            print(f"Health check failed: {e}")

    async def test_navigation(self, destination: str = "chemistry"):
        """Test navigation functionality"""
        print(f"\n=== Navigation Test: {destination} ===")
        try:
            request = education_service_pb2.NavigationRequest(
                destination=destination,
                session_id="test_session_nav"
            )
            
            start_time = time.time()
            response = await self.stub.NavigateToSection(request)
            end_time = time.time()
            
            print(f"Navigation Success: {response.success}")
            print(f"Route: {response.route}")
            print(f"Friendly Name: {response.friendly_name}")
            print(f"Category: {response.category}")
            print(f"Message: {response.message}")
            if response.suggestions:
                print(f"Suggestions: {', '.join(response.suggestions)}")
            print(f"Response Time: {(end_time - start_time) * 1000:.2f}ms")
            
        except Exception as e:
            print(f"Navigation test failed: {e}")

    async def test_image_analysis(self, query: str = "Please analyze this math problem and provide a solution"):
        """Test binary image analysis"""
        print(f"\n=== Binary Image Analysis Test ===")
        try:
            # Create test image
            image_data = self.create_test_whiteboard_image()
            print(f"Created test image: {len(image_data)} bytes")
            
            # Configure analysis options
            options = education_service_pb2.AnalysisOptions(
                llm_provider="anthropic",
                model_name="claude-3-haiku-20240307",
                temperature=0.7,
                enable_streaming=False,
                max_steps=10
            )
            
            request = education_service_pb2.ImageAnalysisRequest(
                image_data=image_data,  # Raw binary data - no base64 encoding!
                query=query,
                session_id="test_session_analysis",
                grade_level="high_school",
                subject="mathematics",
                options=options
            )
            
            start_time = time.time()
            response = await self.stub.AnalyzeImage(request)
            end_time = time.time()
            
            print(f"Analysis Success: {response.success}")
            print(f"Subject: {response.subject}")
            print(f"Topic: {response.topic}")
            print(f"Content Types: {', '.join(response.content_types)}")
            print(f"Steps Taken: {response.steps_taken}")
            print(f"Analysis:\n{response.analysis}")
            print(f"Final Response: {response.final_response}")
            
            if response.navigation:
                print(f"Suggested Navigation: {response.navigation.route} ({response.navigation.friendly_name})")
            
            print(f"Response Time: {(end_time - start_time) * 1000:.2f}ms")
            
            if not response.success:
                print(f"Error: {response.error_message}")
            
        except Exception as e:
            print(f"Image analysis test failed: {e}")

    async def test_streaming_analysis(self, query: str = "Solve this step by step and explain each part"):
        """Test streaming binary image analysis"""
        print(f"\n=== Streaming Analysis Test ===")
        try:
            # Create test image
            image_data = self.create_test_whiteboard_image("x² - 4x + 4 = 0\nFind the roots")
            print(f"Created test image: {len(image_data)} bytes")
            
            # Configure analysis options
            options = education_service_pb2.AnalysisOptions(
                llm_provider="anthropic",
                model_name="claude-3-haiku-20240307",
                temperature=0.7,
                enable_streaming=True,
                max_steps=15
            )
            
            request = education_service_pb2.ImageAnalysisRequest(
                image_data=image_data,
                query=query,
                session_id="test_session_streaming",
                grade_level="high_school",
                subject="mathematics",
                options=options
            )
            
            start_time = time.time()
            step_count = 0
            
            # Stream the responses
            async for response in self.stub.StreamAnalyzeImage(request):
                step_count += 1
                
                if response.type == education_service_pb2.StreamingAnalysisResponse.STEP:
                    print(f"\n--- Step {response.step_number} ---")
                    print(f"Thought: {response.thought}")
                    print(f"Action: {response.action}")
                    print(f"Input: {response.action_input}")
                    print(f"Observation: {response.observation[:100]}...")
                
                elif response.type == education_service_pb2.StreamingAnalysisResponse.NAVIGATION:
                    print(f"\n--- Navigation Suggestion ---")
                    print(f"Route: {response.navigation.route}")
                    print(f"Reason: {response.navigation.reason}")
                
                elif response.type == education_service_pb2.StreamingAnalysisResponse.COMPLETE:
                    end_time = time.time()
                    print(f"\n--- Analysis Complete ---")
                    print(f"Final Answer: {response.final_answer}")
                    print(f"Total Steps: {step_count}")
                    print(f"Total Time: {(end_time - start_time) * 1000:.2f}ms")
                
                elif response.type == education_service_pb2.StreamingAnalysisResponse.ERROR:
                    print(f"\n--- Error ---")
                    print(f"Error: {response.error_message}")
                    break
            
        except Exception as e:
            print(f"Streaming analysis test failed: {e}")

    async def performance_benchmark(self, num_requests: int = 5):
        """Benchmark gRPC vs theoretical WebSocket performance"""
        print(f"\n=== Performance Benchmark ({num_requests} requests) ===")
        
        # Create test image once
        image_data = self.create_test_whiteboard_image()
        image_size = len(image_data)
        base64_size = len(base64.b64encode(image_data))
        
        print(f"Binary image size: {image_size} bytes")
        print(f"Base64 equivalent: {base64_size} bytes")
        print(f"Size reduction: {((base64_size - image_size) / base64_size * 100):.1f}%")
        
        # Configure request
        options = education_service_pb2.AnalysisOptions(
            llm_provider="anthropic",
            max_steps=5
        )
        
        request = education_service_pb2.ImageAnalysisRequest(
            image_data=image_data,
            query="Quick analysis",
            session_id="benchmark_session",
            options=options
        )
        
        # Run benchmark
        times = []
        for i in range(num_requests):
            start_time = time.time()
            try:
                response = await self.stub.AnalyzeImage(request)
                end_time = time.time()
                request_time = (end_time - start_time) * 1000
                times.append(request_time)
                print(f"Request {i+1}: {request_time:.2f}ms - Success: {response.success}")
            except Exception as e:
                print(f"Request {i+1}: Failed - {e}")
        
        if times:
            avg_time = sum(times) / len(times)
            min_time = min(times)
            max_time = max(times)
            print(f"\nBenchmark Results:")
            print(f"Average: {avg_time:.2f}ms")
            print(f"Min: {min_time:.2f}ms") 
            print(f"Max: {max_time:.2f}ms")
            print(f"Throughput: {1000/avg_time:.2f} requests/second")


async def main():
    """Run all tests"""
    client = EducationalGRPCTestClient()
    
    try:
        await client.connect()
        
        # Run tests
        await client.test_health_check()
        await client.test_navigation("chemistry")
        await client.test_navigation("invalid_destination")  # Test error handling
        await client.test_image_analysis()
        await client.test_streaming_analysis()
        await client.performance_benchmark(3)
        
    except Exception as e:
        print(f"Test suite failed: {e}")
    finally:
        await client.close()


if __name__ == "__main__":
    print("Educational AI gRPC Beta Service - Test Client")
    print("=" * 50)
    asyncio.run(main())