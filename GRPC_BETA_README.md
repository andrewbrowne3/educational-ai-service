# Educational AI Service - gRPC Beta Implementation

## Overview

The gRPC Beta implementation provides high-performance binary image transfer for educational whiteboard analysis. This runs parallel to the existing WebSocket/REST services without breaking any current functionality.

## Key Features

### 🚀 Performance Improvements
- **Binary Image Transfer**: No base64 encoding overhead (~33% size reduction)  
- **HTTP/2 Protocol**: Multiplexing, header compression, efficient binary framing
- **Built-in Compression**: Automatic gzip/deflate compression
- **Large Message Support**: Up to 100MB image transfers

### 🤖 Enhanced AI Capabilities
- **ReAct Agent Streaming**: Real-time step-by-step analysis
- **Binary Vision Analysis**: Direct processing of raw image bytes
- **Subject-Specific Analysis**: Chemistry, Physics, Math, Biology
- **Platform Navigation**: Intelligent routing to educational tools

### 🔧 Developer Features
- **Type-Safe APIs**: Protocol Buffer schemas
- **Comprehensive Testing**: Performance benchmarking tools
- **Health Monitoring**: Service status and diagnostics
- **Backward Compatible**: Existing WebSocket APIs unchanged

## Architecture

```
Client Application
    ↓ (Binary Image Data)
gRPC Server (Port 2004)
    ↓
Beta ReAct Agent
    ↓
Vision Analysis Tools
    ↓
Educational Platform Navigation
```

## Quick Start

### 1. Install Dependencies
```bash
# Already added to requirements.txt
source educational_ai_env/bin/activate
pip install -r requirements.txt
```

### 2. Start gRPC Beta Server
```bash
# Option 1: Direct startup
python start_grpc_beta.py

# Option 2: Module startup
python -m app.beta_grpc_server

# Option 3: Custom port
GRPC_PORT=2005 python start_grpc_beta.py
```

### 3. Test the Service
```bash
# Run comprehensive test suite
python -m app.test_grpc_client

# Or direct execution
python app/test_grpc_client.py
```

## API Reference

### 1. Image Analysis (Synchronous)
```python
import grpc
from app.proto import education_service_pb2, education_service_pb2_grpc

# Read image as binary
with open('whiteboard.png', 'rb') as f:
    image_data = f.read()

# Create request
request = education_service_pb2.ImageAnalysisRequest(
    image_data=image_data,  # Raw bytes - no base64!
    query="Analyze this math problem",
    session_id="user_123",
    subject="mathematics",
    options=education_service_pb2.AnalysisOptions(
        llm_provider="anthropic",
        temperature=0.7
    )
)

# Send request
response = await stub.AnalyzeImage(request)
print(f"Analysis: {response.analysis}")
```

### 2. Streaming Analysis
```python
# Stream ReAct steps in real-time
async for step in stub.StreamAnalyzeImage(request):
    if step.type == StreamingAnalysisResponse.STEP:
        print(f"Step {step.step_number}: {step.action}")
    elif step.type == StreamingAnalysisResponse.COMPLETE:
        print(f"Final: {step.final_answer}")
```

### 3. Navigation
```python
nav_request = education_service_pb2.NavigationRequest(
    destination="chemistry",
    session_id="user_123"
)
response = await stub.NavigateToSection(nav_request)
print(f"Route: {response.route}")
```

### 4. Health Check
```python
health = await stub.HealthCheck(education_service_pb2.HealthRequest())
print(f"Service healthy: {health.healthy}")
```

## Performance Comparison

| Feature | WebSocket/REST | gRPC Beta | Improvement |
|---------|---------------|-----------|-------------|
| Image Encoding | Base64 | Binary | ~33% smaller |
| Protocol | HTTP/1.1 | HTTP/2 | Multiplexing |
| Compression | Manual | Built-in | Automatic |
| Streaming | JSON chunks | Protobuf | Type-safe |
| Error Handling | HTTP codes | gRPC status | Rich errors |

## Configuration

### Environment Variables
```bash
# gRPC server port (default: 2004)
GRPC_PORT=2004

# LLM API keys (required)
ANTHROPIC_API_KEY=your_key_here
OPENAI_API_KEY=your_key_here
```

### Protocol Buffer Configuration
- **Message Size**: Up to 100MB images
- **Keepalive**: 30s intervals
- **Compression**: Automatic gzip/deflate
- **Concurrent Streams**: 10 worker threads

## Testing & Benchmarking

### Test Suite
```bash
python app/test_grpc_client.py
```

**Tests included:**
- Health check validation
- Navigation functionality
- Binary image analysis
- Streaming analysis
- Performance benchmarking

### Performance Benchmarking
The test client includes built-in benchmarking:
- Image size comparison (binary vs base64)
- Request latency measurements
- Throughput calculations
- Error rate monitoring

## Integration with Existing System

### Nginx Configuration
```nginx
# Add to your nginx.conf
upstream grpc_backend {
    server 127.0.0.1:2004;
}

server {
    listen 443 ssl http2;
    server_name api-beta.yourdomain.com;
    
    location / {
        grpc_pass grpc://grpc_backend;
        grpc_set_header Host $host;
    }
}
```

### Docker Deployment
```dockerfile
# Add to Dockerfile
EXPOSE 2004
CMD ["python", "start_grpc_beta.py"]
```

### Load Balancing
```yaml
# docker-compose.yml
services:
  grpc-beta:
    build: .
    ports:
      - "2004:2004"
    environment:
      - GRPC_PORT=2004
    healthcheck:
      test: ["CMD", "python", "-c", "import grpc; print('ok')"]
```

## Development & Extension

### Adding New Services
1. Update `education_service.proto`
2. Regenerate Python classes: `python -m grpc_tools.protoc ...`
3. Implement service methods in `beta_grpc_server.py`
4. Add tests in `test_grpc_client.py`

### Custom Analysis Tools
```python
# Extend vision_tools.py
def analyze_whiteboard_custom(self, image_bytes: bytes, domain: str):
    # Your custom analysis logic
    return analysis_result
```

### Client Libraries
The generated protobuf classes work with multiple languages:
- Python: `education_service_pb2_grpc.py`
- JavaScript/TypeScript: Generate from `.proto`
- Go: `protoc --go_out=.`
- Java: `protoc --java_out=.`

## Monitoring & Debugging

### Logging
```python
import logging
logging.getLogger('grpc').setLevel(logging.DEBUG)
```

### Metrics Collection
- Request/response times
- Image sizes processed
- Error rates by type
- Service health status

### Debugging Tips
1. Use `test_grpc_client.py` for validation
2. Check server logs for detailed errors
3. Monitor memory usage for large images
4. Verify API key configuration

## Troubleshooting

### Common Issues

**1. Import Errors**
```bash
# Regenerate protobuf classes
python -m grpc_tools.protoc --python_out=. --grpc_python_out=. --proto_path=. app/proto/education_service.proto
```

**2. Large Image Failures**
```python
# Increase message size limits
options = [('grpc.max_receive_message_length', 200 * 1024 * 1024)]
```

**3. Connection Issues**
```python
# Add retry logic
import grpc
from grpc import RpcError
try:
    response = await stub.AnalyzeImage(request)
except RpcError as e:
    if e.code() == grpc.StatusCode.UNAVAILABLE:
        # Retry logic
```

**4. Performance Issues**
- Check image sizes (compress if > 10MB)
- Monitor CPU usage during analysis
- Use streaming for long operations

## Migration Guide

### From WebSocket to gRPC
```python
# Before (WebSocket)
await websocket.send_json({
    "question": "Analyze this",
    "whiteboard_image": base64_image
})

# After (gRPC)
request = ImageAnalysisRequest(
    query="Analyze this",
    image_data=raw_image_bytes  # No base64 needed
)
response = await stub.AnalyzeImage(request)
```

## Future Roadmap

### Phase 2 Enhancements
- [ ] Client-side image compression
- [ ] Multi-image batch analysis
- [ ] Real-time collaborative whiteboards
- [ ] Advanced caching strategies

### Phase 3 Features
- [ ] Video stream analysis
- [ ] 3D model visualization
- [ ] AR/VR integration
- [ ] Edge deployment support

## Contributing

1. Follow existing code patterns
2. Add comprehensive tests
3. Update protobuf schemas carefully
4. Document API changes
5. Benchmark performance impacts

## License

Same as main project - see main repository LICENSE file.

---

**Status**: Beta Implementation ✨  
**Compatibility**: Fully backward compatible  
**Performance**: ~33% faster image processing  
**Deployment**: Ready for production testing  