"""
Beta gRPC Server for Educational AI Service
Optimized for binary image transfer and high-performance analysis
"""
import asyncio
import grpc
import uuid
import os
import logging
from concurrent import futures
from typing import Iterator, Optional
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Import generated protobuf classes
from app.proto import education_service_pb2
from app.proto import education_service_pb2_grpc

# Import our agents and state
from app.state import ReActEducationalState
from app.agents.beta_grpc_agent import beta_educational_graph
from app.agents.react_agent import execute_navigation, NAVIGATION_ROUTES

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class EducationalAnalysisServicer(education_service_pb2_grpc.EducationalAnalysisServiceServicer):
    """gRPC service implementation for educational analysis"""

    def __init__(self):
        self.sessions = {}
        self.beta_graph = beta_educational_graph
        logger.info("Educational Analysis gRPC Service initialized")

    def AnalyzeImage(self, request: education_service_pb2.ImageAnalysisRequest, 
                     context) -> education_service_pb2.AnalysisResponse:
        """Analyze whiteboard image with binary data (synchronous)"""
        try:
            logger.info(f"Received image analysis request: session={request.session_id}, query='{request.query}', image_size={len(request.image_data)} bytes")
            
            # Create thread ID for state management
            thread_id = f"grpc-{request.session_id}-{uuid.uuid4().hex[:8]}"
            
            # Initialize state with binary image data
            initial_state = ReActEducationalState(
                query=request.query,
                thread_id=thread_id,
                session_id=request.session_id,
                subject=request.subject or None,
                grade_level=request.grade_level or None,
                whiteboard_image_binary=request.image_data,  # Binary data (no base64 conversion)
                active_agent="grpc_beta",
                llm_provider=request.options.llm_provider or "anthropic",
                model_name=request.options.model_name or None,
                temperature=request.options.temperature or 0.7,
                max_steps=request.options.max_steps or 20
            )
            
            # Create config for LangGraph
            config = {
                "configurable": {
                    "thread_id": thread_id
                },
                "recursion_limit": 50
            }
            
            # Run the beta graph
            result = self.beta_graph.invoke(initial_state, config)
            
            # Extract final state
            if isinstance(result, dict):
                final_state = ReActEducationalState(**result)
            else:
                final_state = result
            
            # Build navigation suggestion if available
            navigation_suggestion = None
            if final_state.navigation_target:
                navigation_suggestion = education_service_pb2.NavigationSuggestion(
                    route=final_state.navigation_target,
                    friendly_name=final_state.navigation_context.get("friendly_name", ""),
                    category=final_state.navigation_context.get("category", ""),
                    reason="Suggested based on analyzed content"
                )
            
            # Extract analysis results
            analysis_data = final_state.vision_analysis or {}
            
            return education_service_pb2.AnalysisResponse(
                success=True,
                analysis=analysis_data.get("full_analysis", final_state.final_response),
                subject=analysis_data.get("subject", "general"),
                topic=analysis_data.get("topic", "STEM content"),
                content_types=analysis_data.get("content_types", []),
                final_response=final_state.final_response or "Analysis completed",
                steps_taken=len(final_state.react_trace),
                navigation=navigation_suggestion
            )

        except Exception as e:
            logger.error(f"Error in image analysis: {str(e)}", exc_info=True)
            return education_service_pb2.AnalysisResponse(
                success=False,
                error_message=f"Analysis failed: {str(e)}",
                final_response="Sorry, I encountered an error processing your image."
            )

    def StreamAnalyzeImage(self, request: education_service_pb2.ImageAnalysisRequest, 
                          context) -> Iterator[education_service_pb2.StreamingAnalysisResponse]:
        """Stream ReAct agent steps during image analysis"""
        try:
            logger.info(f"Received streaming analysis request: session={request.session_id}, query='{request.query}', image_size={len(request.image_data)} bytes")
            
            # Create thread ID for state management
            thread_id = f"stream-grpc-{request.session_id}-{uuid.uuid4().hex[:8]}"
            
            # Initialize state with binary image data
            initial_state = ReActEducationalState(
                query=request.query,
                thread_id=thread_id,
                session_id=request.session_id,
                subject=request.subject or None,
                grade_level=request.grade_level or None,
                whiteboard_image_binary=request.image_data,  # Binary data
                active_agent="grpc_beta",
                llm_provider=request.options.llm_provider or "anthropic",
                model_name=request.options.model_name or None,
                temperature=request.options.temperature or 0.7,
                max_steps=request.options.max_steps or 20
            )
            
            # Create config for LangGraph
            config = {
                "configurable": {
                    "thread_id": thread_id
                },
                "recursion_limit": 50
            }
            
            # Stream the graph execution
            step_count = 0
            
            # Stream intermediate states
            for output in self.beta_graph.stream(initial_state, config):
                step_count += 1
                
                # Extract state from output
                if isinstance(output, dict):
                    # Get the agent key from the output
                    agent_key = list(output.keys())[0] if output else "beta_agent"
                    state = output.get(agent_key, output)
                    if isinstance(state, dict):
                        state = ReActEducationalState(**state)
                else:
                    state = output
                
                # Stream current step if available
                if state.react_trace:
                    current_step = state.react_trace[-1]
                    yield education_service_pb2.StreamingAnalysisResponse(
                        type=education_service_pb2.StreamingAnalysisResponse.STEP,
                        step_number=step_count,
                        thought=current_step.get("thought", ""),
                        action=current_step.get("action", ""),
                        action_input=current_step.get("action_input", ""),
                        observation=current_step.get("observation", "")
                    )
                
                # Check if navigation is found
                if state.navigation_target:
                    navigation_suggestion = education_service_pb2.NavigationSuggestion(
                        route=state.navigation_target,
                        friendly_name=state.navigation_context.get("friendly_name", ""),
                        category=state.navigation_context.get("category", ""),
                        reason="Suggested based on analyzed content"
                    )
                    yield education_service_pb2.StreamingAnalysisResponse(
                        type=education_service_pb2.StreamingAnalysisResponse.NAVIGATION,
                        navigation=navigation_suggestion
                    )
                
                # Check if complete
                if state.is_complete:
                    break
            
            # Send final response
            final_result = self.beta_graph.invoke(initial_state, config)
            if isinstance(final_result, dict):
                # Get the final state from the agent
                agent_key = list(final_result.keys())[0] if final_result else "beta_agent"
                final_state_data = final_result.get(agent_key, final_result)
                if isinstance(final_state_data, dict):
                    final_state = ReActEducationalState(**final_state_data)
                else:
                    final_state = final_state_data
            else:
                final_state = final_result
            
            yield education_service_pb2.StreamingAnalysisResponse(
                type=education_service_pb2.StreamingAnalysisResponse.COMPLETE,
                final_answer=final_state.final_response or "Analysis completed"
            )

        except Exception as e:
            logger.error(f"Error in streaming analysis: {str(e)}", exc_info=True)
            yield education_service_pb2.StreamingAnalysisResponse(
                type=education_service_pb2.StreamingAnalysisResponse.ERROR,
                error_message=f"Streaming analysis failed: {str(e)}"
            )

    def StreamChat(self, request: education_service_pb2.ChatRequest,
                   context) -> Iterator[education_service_pb2.ChatResponse]:
        """Stream chat responses without requiring images (text-only)"""
        try:
            logger.info(f"Received streaming chat request: session={request.session_id}, query='{request.query}'")

            # Create thread ID for state management
            thread_id = f"grpc-chat-{request.session_id}-{uuid.uuid4().hex[:8]}"

            # Initialize state for text-only chat (no image)
            initial_state = ReActEducationalState(
                query=request.query,
                thread_id=thread_id,
                session_id=request.session_id,
                active_agent="grpc_beta",
                grade_level=request.grade_level or "intermediate",
                subject=request.subject or None,
                # Chat configuration
                llm_provider=request.options.llm_provider if request.options else "anthropic",
                model_name=request.options.model_name if request.options else None,
                temperature=request.options.temperature if request.options else 0.7,
                max_steps=request.options.max_steps if request.options else 50,
                # No image data for chat
                whiteboard_image_binary=None,
                vision_analysis=None
            )

            # Store session state
            self.sessions[thread_id] = initial_state

            # Configuration for the agent
            config = {
                "configurable": {"thread_id": thread_id},
                "recursion_limit": 50
            }

            # Stream the ReAct agent execution
            for state_update in self.beta_graph.stream(initial_state, config):
                if isinstance(state_update, dict):
                    # Get the agent key and state
                    agent_key = list(state_update.keys())[0] if state_update else "beta_agent"
                    state_data = state_update.get(agent_key, state_update)

                    # Convert to ReActEducationalState if it's a dict
                    if isinstance(state_data, dict):
                        state = ReActEducationalState(**state_data)
                    else:
                        state = state_data

                    # Send ReAct step updates - with safe attribute access
                    if hasattr(state, 'thoughts') and state.thoughts and hasattr(initial_state, 'thoughts') and len(state.thoughts) > len(initial_state.thoughts):
                        latest_thought = state.thoughts[-1]
                        yield education_service_pb2.ChatResponse(
                            type=education_service_pb2.ChatResponse.THOUGHT,
                            step_number=len(state.thoughts),
                            content=latest_thought
                        )

                    if hasattr(state, 'actions') and state.actions and hasattr(initial_state, 'actions') and len(state.actions) > len(initial_state.actions):
                        latest_action = state.actions[-1]
                        yield education_service_pb2.ChatResponse(
                            type=education_service_pb2.ChatResponse.ACTION,
                            step_number=len(state.actions),
                            action=latest_action,
                            content=f"Taking action: {latest_action}"
                        )

                    if hasattr(state, 'observations') and state.observations and hasattr(initial_state, 'observations') and len(state.observations) > len(initial_state.observations):
                        latest_observation = state.observations[-1]
                        yield education_service_pb2.ChatResponse(
                            type=education_service_pb2.ChatResponse.OBSERVATION,
                            step_number=len(state.observations),
                            content=latest_observation
                        )

                    # Send navigation if available
                    if hasattr(state, 'navigation_target') and state.navigation_target:
                        navigation_context = getattr(state, 'navigation_context', {}) or {}
                        navigation_suggestion = education_service_pb2.NavigationSuggestion(
                            route=state.navigation_target,
                            friendly_name=navigation_context.get("friendly_name", ""),
                            category=navigation_context.get("category", ""),
                            reason="Agent suggested navigation"
                        )

                        logger.info(f"🧭 NAVIGATION RESPONSE: Sending navigation suggestion - route: {state.navigation_target}, friendly_name: {navigation_context.get('friendly_name', '')}")

                        yield education_service_pb2.ChatResponse(
                            type=education_service_pb2.ChatResponse.NAVIGATION,
                            navigation=navigation_suggestion,
                            content=f"Navigating to {state.navigation_target}"
                        )

                    # Update our reference state
                    initial_state = state

                    # Check if complete
                    if hasattr(state, 'is_complete') and state.is_complete:
                        break

            # Send final response
            final_result = self.beta_graph.invoke(initial_state, config)
            if isinstance(final_result, dict):
                agent_key = list(final_result.keys())[0] if final_result else "beta_agent"
                final_state_data = final_result.get(agent_key, final_result)
                if isinstance(final_state_data, dict):
                    final_state = ReActEducationalState(**final_state_data)
                else:
                    final_state = final_state_data
            else:
                final_state = final_result

            # Safely extract final response
            if hasattr(final_state, 'final_response') and final_state.final_response:
                final_answer = final_state.final_response
            elif isinstance(final_state, str):
                final_answer = final_state
            else:
                final_answer = "Chat completed"

            yield education_service_pb2.ChatResponse(
                type=education_service_pb2.ChatResponse.COMPLETE,
                final_answer=final_answer,
                content=final_answer
            )

            logger.info(f"Chat streaming completed for session: {request.session_id}")

        except Exception as e:
            logger.error(f"Error in StreamChat: {str(e)}")
            yield education_service_pb2.ChatResponse(
                type=education_service_pb2.ChatResponse.ERROR,
                error_message=f"Chat streaming failed: {str(e)}"
            )

    def NavigateToSection(self, request: education_service_pb2.NavigationRequest, 
                         context) -> education_service_pb2.NavigationResponse:
        """Navigate to platform sections"""
        try:
            logger.info(f"Navigation request: destination='{request.destination}', session={request.session_id}")
            
            result = execute_navigation(request.destination)
            
            suggestions = []
            if not result["success"] and result.get("suggestions"):
                suggestions = result["suggestions"]
            
            return education_service_pb2.NavigationResponse(
                success=result["success"],
                route=result.get("route", ""),
                friendly_name=result.get("friendly_name", ""),
                category=result.get("category", ""),
                message=result["message"],
                suggestions=suggestions
            )

        except Exception as e:
            logger.error(f"Error in navigation: {str(e)}", exc_info=True)
            return education_service_pb2.NavigationResponse(
                success=False,
                message=f"Navigation failed: {str(e)}"
            )

    def HealthCheck(self, request: education_service_pb2.HealthRequest, 
                   context) -> education_service_pb2.HealthResponse:
        """Health check endpoint"""
        try:
            status = {
                "grpc_server": "running",
                "beta_agent": "active",
                "routes_available": str(len(NAVIGATION_ROUTES)),
                "llm_providers": "anthropic,openai"
            }
            
            return education_service_pb2.HealthResponse(
                healthy=True,
                service_name="Educational AI gRPC Beta Service",
                version="1.0.0-beta",
                status=status
            )
        except Exception as e:
            logger.error(f"Health check error: {str(e)}")
            return education_service_pb2.HealthResponse(
                healthy=False,
                service_name="Educational AI gRPC Beta Service",
                version="1.0.0-beta"
            )


async def serve(port: int = 2004):
    """Start the gRPC server"""
    server = grpc.aio.server(futures.ThreadPoolExecutor(max_workers=10))
    
    # Add our service
    education_service_pb2_grpc.add_EducationalAnalysisServiceServicer_to_server(
        EducationalAnalysisServicer(), server
    )
    
    # Configure server options for binary data
    options = [
        ('grpc.keepalive_time_ms', 30000),
        ('grpc.keepalive_timeout_ms', 5000),
        ('grpc.keepalive_permit_without_calls', True),
        ('grpc.http2.max_pings_without_data', 0),
        ('grpc.http2.min_time_between_pings_ms', 10000),
        ('grpc.http2.min_ping_interval_without_data_ms', 300000),
        ('grpc.max_receive_message_length', 100 * 1024 * 1024),  # 100MB for large images
        ('grpc.max_send_message_length', 100 * 1024 * 1024),     # 100MB for responses
    ]
    
    # Listen on all interfaces
    listen_addr = f'0.0.0.0:{port}'
    server.add_insecure_port(listen_addr)
    
    logger.info(f"Starting Educational AI gRPC Beta Server on {listen_addr}")
    logger.info("Server features:")
    logger.info("  - Binary image processing (zero base64 overhead)")
    logger.info("  - ReAct agent streaming")
    logger.info("  - Platform navigation")
    logger.info("  - Health monitoring")
    
    await server.start()
    
    try:
        await server.wait_for_termination()
    except KeyboardInterrupt:
        logger.info("Shutting down gRPC server...")
        await server.stop(5)


def main():
    """Main entry point"""
    port = int(os.getenv("GRPC_PORT", 2004))
    asyncio.run(serve(port))


if __name__ == "__main__":
    main()