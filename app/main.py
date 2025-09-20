"""
Educational AI Service - FastAPI WebSocket Server with ReAct Framework
"""

import json
import uuid
import os
from typing import Any, Dict, Optional
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
import asyncio
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

from app.state import ReActEducationalState
from app.agents.react_agent import educational_graph, NAVIGATION_ROUTES, get_route_category

app = FastAPI(title="Educational AI Service with ReAct")

# Enable CORS for streaming support (nginx CORS alone doesn't handle streaming well)
from fastapi.middleware.cors import CORSMiddleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class QueryRequest(BaseModel):
    """Request model for educational queries"""
    query: str
    thread_id: Optional[str] = None
    grade_level: Optional[str] = None
    subject: Optional[str] = None


class EducationalAssistant:
    """Main assistant using ReAct framework"""

    def __init__(self):
        self.sessions = {}
        self.graph = educational_graph

    async def process_message(self, message: str, session_id: str, image_data: Optional[str] = None) -> Dict[str, Any]:
        """Process message using ReAct agent with optional whiteboard image"""
        
        # Create thread ID for state management
        thread_id = f"session-{session_id}-{uuid.uuid4().hex[:8]}"
        
        # Initialize state
        initial_state = ReActEducationalState(
            query=message,
            thread_id=thread_id,
            session_id=session_id,
            whiteboard_image=image_data  # Add image data if provided
        )
        
        # Create config for LangGraph
        config = {
            "configurable": {
                "thread_id": thread_id
            },
            "recursion_limit": 50  # Increased from 25 to handle complex queries
        }
        
        try:
            # Run the graph
            result = self.graph.invoke(initial_state, config)
            
            # Extract response from result
            if isinstance(result, dict):
                final_state = ReActEducationalState(**result)
            else:
                final_state = result
            
            # Build response
            response = {
                "type": "answer",
                "question": message,
                "answer": final_state.final_response or "I'm processing your request...",
                "steps": len(final_state.react_trace),
                "trace": final_state.react_trace[-1] if final_state.react_trace else None
            }
            
            # Enhanced response with navigation and educational workflow info
            if final_state.navigation_target:
                response["navigate"] = {
                    "destination": final_state.navigation_target,
                    "context": final_state.navigation_context
                }

            # Add educational workflow information
            if hasattr(final_state, 'workflow_stage'):
                response["workflow"] = {
                    "stage": final_state.workflow_stage,
                    "educational_mode": getattr(final_state, 'educational_mode', 'explain'),
                    "sections_completed": getattr(final_state, 'sections_completed', 0),
                    "sections_needed": getattr(final_state, 'content_sections_needed', 3),
                    "learning_path_complete": getattr(final_state, 'learning_path_complete', False)
                }

            # Add smart navigation suggestions if available
            if hasattr(final_state, 'navigation_suggestions') and final_state.navigation_suggestions:
                response["smart_navigation"] = {
                    "suggestions": final_state.navigation_suggestions,
                    "active": getattr(final_state, 'smart_navigation_active', False)
                }
            
            return response
            
        except Exception as e:
            print(f"Error in ReAct processing: {str(e)}")
            # Fallback to simple response
            return {
                "type": "answer", 
                "question": message,
                "answer": f"I encountered an issue processing your request: {str(e)}. Please try again.",
                "error": True
            }
    
    async def process_message_stream(self, message: str, session_id: str, image_data: Optional[str] = None):
        """Process message with streaming ReAct steps and optional whiteboard image"""
        
        # Create thread ID for state management
        thread_id = f"stream-{session_id}-{uuid.uuid4().hex[:8]}"
        
        # Initialize state
        initial_state = ReActEducationalState(
            query=message,
            thread_id=thread_id,
            session_id=session_id,
            whiteboard_image=image_data  # Add image data if provided
        )
        
        # Create config for LangGraph
        config = {
            "configurable": {
                "thread_id": thread_id
            },
            "recursion_limit": 50  # Increased from 25 to handle complex queries
        }
        
        try:
            # Stream the graph execution
            step_count = 0
            
            # Send initial message
            yield {
                "type": "start",
                "message": f"Processing query: '{message}'",
                "query": message
            }
            
            # Run the graph and stream intermediate states
            for output in self.graph.stream(initial_state, config):
                step_count += 1
                
                # Extract state from output
                if isinstance(output, dict):
                    state = ReActEducationalState(**output)
                else:
                    state = output
                
                # Stream current step if available
                if state.react_trace:
                    current_step = state.react_trace[-1]
                    yield {
                        "type": "step",
                        "step_number": step_count,
                        "thought": current_step.get("thought", ""),
                        "action": current_step.get("action", ""),
                        "action_input": current_step.get("action_input", ""),
                        "observation": current_step.get("observation", "")
                    }
                    
                    # Small delay to make streaming visible
                    await asyncio.sleep(0.1)
                
                # Enhanced streaming for navigation and educational workflows
                if state.navigation_target:
                    yield {
                        "type": "navigation",
                        "destination": state.navigation_target,
                        "context": state.navigation_context
                    }

                # Stream educational workflow progress
                if hasattr(state, 'workflow_stage'):
                    yield {
                        "type": "workflow_progress",
                        "stage": state.workflow_stage,
                        "educational_mode": getattr(state, 'educational_mode', 'explain'),
                        "sections_completed": getattr(state, 'sections_completed', 0),
                        "sections_needed": getattr(state, 'content_sections_needed', 3),
                        "progress_percentage": round((getattr(state, 'sections_completed', 0) / getattr(state, 'content_sections_needed', 3)) * 100, 1)
                    }

                # Stream smart navigation suggestions
                if hasattr(state, 'navigation_suggestions') and state.navigation_suggestions:
                    yield {
                        "type": "smart_navigation",
                        "suggestions": state.navigation_suggestions,
                        "active": getattr(state, 'smart_navigation_active', False)
                    }
                
                # Check if complete
                if state.is_complete:
                    break
            
            # Send final response
            final_result = self.graph.invoke(initial_state, config)
            if isinstance(final_result, dict):
                final_state = ReActEducationalState(**final_result)
            else:
                final_state = final_result
            
            # Enhanced final response with all workflow information
            final_data = {
                "type": "complete",
                "answer": final_state.final_response or "Task completed",
                "steps_total": len(final_state.react_trace),
                "educational_mode": getattr(final_state, 'educational_mode', 'explain')
            }

            # Add navigation info if present (PRESERVED)
            if final_state.navigation_target:
                final_data["navigation"] = {
                    "destination": final_state.navigation_target,
                    "context": final_state.navigation_context
                }

            # Add workflow completion info
            if hasattr(final_state, 'workflow_stage'):
                final_data["workflow"] = {
                    "stage": final_state.workflow_stage,
                    "sections_completed": getattr(final_state, 'sections_completed', 0),
                    "sections_needed": getattr(final_state, 'content_sections_needed', 3),
                    "learning_path_complete": getattr(final_state, 'learning_path_complete', False),
                    "compiled_content_available": bool(getattr(final_state, 'compiled_explanation', ''))
                }

            # Add smart navigation suggestions
            if hasattr(final_state, 'navigation_suggestions') and final_state.navigation_suggestions:
                final_data["smart_navigation"] = {
                    "suggestions": final_state.navigation_suggestions,
                    "active": getattr(final_state, 'smart_navigation_active', False)
                }

            yield final_data
            
        except Exception as e:
            print(f"Error in streaming ReAct processing: {str(e)}")
            yield {
                "type": "error",
                "message": f"I encountered an issue: {str(e)}. Please try again."
            }


# Create assistant instance
assistant = EducationalAssistant()


@app.post("/api/query")
async def query_endpoint(request: QueryRequest):
    """REST API endpoint for testing ReAct agent"""
    try:
        # Create a unique session ID
        session_id = f"api-{uuid.uuid4().hex[:8]}"
        
        # Process the query
        response = await assistant.process_message(request.query, session_id)
        
        return response
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/query/stream")
async def stream_query_endpoint(request: QueryRequest):
    """Streaming API endpoint for ReAct agent"""
    async def generate():
        try:
            session_id = f"stream-{uuid.uuid4().hex[:8]}"
            
            # Stream the processing steps
            async for step in assistant.process_message_stream(request.query, session_id):
                yield f"data: {json.dumps(step)}\n\n"
                
        except Exception as e:
            error_data = {"type": "error", "message": str(e)}
            yield f"data: {json.dumps(error_data)}\n\n"
    
    return StreamingResponse(
        generate(), 
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache", 
            "Connection": "keep-alive",
            "Access-Control-Allow-Origin": "*",
            "Access-Control-Allow-Headers": "*"
        }
    )


@app.get("/api/routes")
async def get_routes():
    """Get all available navigation routes with descriptions and categories"""
    
    route_descriptions = {
        # Main sections
        "home": "Main dashboard and home page",
        "homepage": "Alternative home page",
        "qa": "Question and answer section", 
        "blog": "Educational blog and articles",
        "chat": "Chat and discussion areas",
        "profile": "User profile and settings",
        
        # Educational Games & Arcade
        "arcade": "Educational games hub with various learning games",
        "quickquiz": "Quick quiz games for rapid learning",
        "balloon_pop": "Fun balloon popping educational game",
        "maze_game": "Educational maze navigation game",
        "stack_game": "Stack-based learning game",
        "games": "General games section",
        
        # Chemistry Labs & Tools  
        "chemistry": "Chemistry laboratory with periodic table",
        "chemlab": "Advanced chemistry lab experiments",
        "molecule_viewer": "3D molecular structure visualization",
        "molecules": "Molecular modeling tools",
        "nomenclature": "Chemical nomenclature learning game",
        "acid_base": "Acid-base chemistry simulations",
        "biochem": "Biochemistry reaction games",
        "drug_discovery": "Drug discovery learning game",
        "dosage": "Pharmaceutical dosage calculations",
        "stereocenters": "Stereochemistry learning game",
        
        # Physics Labs
        "physics": "Physics laboratory and simulations",
        "physicslab1": "Basic physics experiments",
        "physicslab2": "Momentum and collision simulations", 
        "physicslab3": "Wave physics demonstrations",
        "physicslab4": "Light refraction experiments",
        "physicslab5": "Wave interference patterns",
        "momentum": "Momentum physics simulations",
        "waves": "Wave mechanics demonstrations",
        "refraction": "Light refraction experiments",
        "wave_interference": "Wave interference simulations",
        "kinematics": "Kinematics problem solving",
        "electrostatics": "Electrostatics simulations",
        
        # Math & Algebra
        "algebra": "Algebra learning tools and practice",
        "math": "General mathematics section",
        "mathematics": "Advanced mathematics tools",
        "calculators": "Mathematical and scientific calculators",
        "calculator": "Basic calculator tools",
        "matrix": "Matrix mathematics operations",
        "matrices": "Advanced matrix calculations",
        "unit_conversion": "Unit conversion tools",
        
        # Programming & Code
        "programming": "Programming tutorials and exercises",
        "code_editor": "Online code editing environment",
        "code": "General coding tools",
        "coding": "Programming practice area",
        
        # Learning & Courses
        "courses": "Structured learning courses",
        "interactive_labs": "Hands-on laboratory experiences",
        "labs": "General laboratory section",
        "assessments": "Adaptive testing and assessments", 
        "assessment": "Assessment tools",
        
        # Study Tools
        "flashcards": "Study flashcards and memory tools",
        "flashcard": "Flashcard study system",
        "study": "General study tools",
        "notes": "Community notes sharing",
        "community_notes": "Collaborative note sharing",
        
        # Collaboration Tools
        "whiteboard": "Digital whiteboard for collaboration",
        "drawing": "Digital drawing tools",
        "draw": "Drawing and sketching tools",
        "private_chat": "Private messaging system",
        
        # Biology & Anatomy
        "anatomy": "Human anatomy exploration tools",
        "human_anatomy": "Detailed human anatomy study",
        "biology": "General biology tools",
        
        # Machine Learning & AI
        "ml": "Machine learning visualization and tutorials",
        "machine_learning": "Advanced ML tools",
        "ai": "Artificial intelligence tools",
        "artificial_intelligence": "AI learning resources",
        
        # Video Learning  
        "videos": "Educational video library",
        "video": "Video learning tools",
        "lectures": "Video lectures and tutorials",
        
        # Advanced Features
        "usage_dashboard": "Usage statistics and analytics",
        "dashboard": "Personal dashboard",
        "leaderboard": "Student leaderboards",
        "founder_letter": "Message from the founders"
    }
    
    routes_info = {}
    for key, route in NAVIGATION_ROUTES.items():
        routes_info[key] = {
            "route": route,
            "friendly_name": key.replace("_", " ").title(),
            "description": route_descriptions.get(key, f"Educational section for {key}"),
            "category": get_route_category(key)
        }
    
    # Group by category
    by_category = {}
    for key, info in routes_info.items():
        category = info["category"]
        if category not in by_category:
            by_category[category] = []
        by_category[category].append({
            "key": key,
            **info
        })
    
    return {
        "routes": routes_info, 
        "total": len(routes_info),
        "by_category": by_category,
        "categories": list(by_category.keys())
    }


@app.get("/api/test")
async def test_endpoint():
    """Simple test endpoint to verify the service is running"""
    return {
        "status": "ok",
        "message": "Educational AI Service with ReAct is running",
        "features": ["navigation", "react_framework", "websocket", "rest_api", "streaming", "enhanced_routes"]
    }


@app.get("/health")
async def health():
    return {"status": "healthy", "service": "Educational AI Service"}


@app.websocket("/wschat/QA/{username}")
async def websocket_endpoint(websocket: WebSocket, username: str):
    """WebSocket endpoint matching Django's URL pattern"""
    # Accept all origins for WebSocket (CORS doesn't apply to WebSocket)
    # Security is handled by authentication if needed
    await websocket.accept()
    session_id = f"{username}_{id(websocket)}"

    print(f"✅ WebSocket connected: {username} (session: {session_id})")

    # Send initial connection message
    await websocket.send_json(
        {
            "type": "system_message",
            "message": "Connected to Educational AI Assistant (FastAPI). I can help you navigate the platform!",
        }
    )

    try:
        while True:
            # Receive message
            data = await websocket.receive_text()
            message_data = json.loads(data)

            # Process the message with streaming
            question = message_data.get("question", "")
            image_data = message_data.get("whiteboard_image", None)  # Extract image if provided
            
            # Stream the processing steps (with image if provided)
            async for step in assistant.process_message_stream(question, session_id, image_data):
                await websocket.send_json(step)

    except WebSocketDisconnect:
        print(f"❌ WebSocket disconnected: {username}")
    except Exception as e:
        print(f"Error: {e}")
        await websocket.send_json({"type": "error", "message": str(e)})


# Also add a route with trailing slash
@app.websocket("/wschat/QA/{username}/")
async def websocket_endpoint_slash(websocket: WebSocket, username: str):
    """WebSocket endpoint matching Django's URL pattern"""
    # Accept all origins for WebSocket (CORS doesn't apply to WebSocket)
    # Security is handled by authentication if needed
    await websocket.accept()
    session_id = f"{username}_{id(websocket)}"

    print(f" WebSocket connected: {username} (session: {session_id})")

    # Send initial connection message
    await websocket.send_json(
        {
            "type": "system_message",
            "message": "Connected to Educational AI Assistant (FastAPI). I can help you navigate the platform!",
        }
    )

    try:
        while True:
            # Receive message
            data = await websocket.receive_text()
            message_data = json.loads(data)

            # Process the message with streaming
            question = message_data.get("question", "")
            image_data = message_data.get("whiteboard_image", None)  # Extract image if provided
            
            # Stream the processing steps (with image if provided)
            async for step in assistant.process_message_stream(question, session_id, image_data):
                await websocket.send_json(step)

    except WebSocketDisconnect:
        print(f"L WebSocket disconnected: {username}")
    except Exception as e:
        print(f"Error: {e}")
        await websocket.send_json({"type": "error", "message": str(e)})


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=2003)

