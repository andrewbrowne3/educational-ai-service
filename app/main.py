"""
Educational AI Service - FastAPI WebSocket Server
Direct replacement for Django SimpleQAConsumer
"""

import json
import asyncio
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from typing import Dict, Any, Optional

app = FastAPI(title="Educational AI Service")

# Configure CORS - Allow connections from React dev server
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000", 
        "http://localhost:3001", 
        "https://andrewslearning.com",
        "https://thestemcenter.org",
        "https://www.thestemcenter.org",
        "https://api.thestemcenter.org",
        "*"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Navigation routes mapping
NAVIGATION_ROUTES = {
    # Main sections
    "home": "/",
    "arcade": "/arcade",
    "qa": "/qa",
    "ml": "/ML",
    "courses": "/Courses",
    "interactive_labs": "/InteractiveLabs",
    "profile": "/Profile",
    "blog": "/Blog",
    "chat": "/Chat",
    "whiteboard": "/Whiteboard",
    "code_editor": "/code-editor",
    "nomenclature": "/nomenclature",
    "assessments": "/AdaptiveAssessments",
    
    # Subject areas
    "calculators": "/Calculators",
    "algebra": "/Algebralab",
    "physics": "/Physicslab1",
    "chemistry": "/Chemlab",
    "molecule_viewer": "/MoleculeViewer",
    "programming": "/Programming",
    "flashcards": "/flashcardstudy",
    
    # Games
    "quickquiz": "/quickquiz",
    "balloon_pop": "/balloonpop",
    "maze_game": "/maze",
    "anatomy": "/anatomy",
}

class EducationalAssistant:
    """Main assistant logic"""
    
    def __init__(self):
        self.sessions = {}
    
    async def process_message(self, message: str, session_id: str) -> Dict[str, Any]:
        """Process incoming message and return response"""
        
        message_lower = message.lower().strip()
        
        # Check for navigation intent
        nav_keywords = ["go to", "take me to", "navigate to", "open", "show me"]
        for keyword in nav_keywords:
            if keyword in message_lower:
                # Extract destination
                destination = message_lower.replace(keyword, "").strip()
                
                # Find matching route
                for key, route in NAVIGATION_ROUTES.items():
                    if key in destination or destination in key:
                        return {
                            "type": "answer",
                            "answer": f"Navigating to {key}...",
                            "navigate": {
                                "destination": route,
                                "friendly_name": key.replace("_", " ").title()
                            }
                        }
                
                return {
                    "type": "answer",
                    "answer": f"I couldn't find '{destination}'. Try: arcade, chemistry, physics, algebra, or other sections."
                }
        
        # Default response for now
        return {
            "type": "answer",
            "question": message,
            "answer": f"I received: '{message}'. I can help you navigate - try saying 'go to arcade' or 'take me to chemistry'."
        }

# Create assistant instance
assistant = EducationalAssistant()

@app.get("/health")
async def health():
    return {"status": "healthy", "service": "Educational AI Service"}

@app.websocket("/wschat/QA/{username}")
async def websocket_endpoint(websocket: WebSocket, username: str):
    """WebSocket endpoint matching Django's URL pattern"""
    await websocket.accept()
    session_id = f"{username}_{id(websocket)}"
    
    print(f"✅ WebSocket connected: {username} (session: {session_id})")
    
    # Send initial connection message
    await websocket.send_json({
        "type": "system_message",
        "message": "Connected to Educational AI Assistant (FastAPI). I can help you navigate the platform!"
    })
    
    try:
        while True:
            # Receive message
            data = await websocket.receive_text()
            message_data = json.loads(data)
            
            # Send processing status
            await websocket.send_json({
                "type": "status",
                "message": "Processing..."
            })
            
            # Process the message
            question = message_data.get("question", "")
            response = await assistant.process_message(question, session_id)
            
            # Send response
            await websocket.send_json(response)
            
    except WebSocketDisconnect:
        print(f"❌ WebSocket disconnected: {username}")
    except Exception as e:
        print(f"Error: {e}")
        await websocket.send_json({
            "type": "error",
            "message": str(e)
        })

# Also add a route with trailing slash
@app.websocket("/wschat/QA/{username}/")
async def websocket_endpoint_slash(websocket: WebSocket, username: str):
    """WebSocket endpoint matching Django's URL pattern"""
    await websocket.accept()
    session_id = f"{username}_{id(websocket)}"
    
    print(f" WebSocket connected: {username} (session: {session_id})")
    
    # Send initial connection message
    await websocket.send_json({
        "type": "system_message",
        "message": "Connected to Educational AI Assistant (FastAPI). I can help you navigate the platform!"
    })
    
    try:
        while True:
            # Receive message
            data = await websocket.receive_text()
            message_data = json.loads(data)
            
            # Send processing status
            await websocket.send_json({
                "type": "status",
                "message": "Processing..."
            })
            
            # Process the message
            question = message_data.get("question", "")
            response = await assistant.process_message(question, session_id)
            
            # Send response
            await websocket.send_json(response)
            
    except WebSocketDisconnect:
        print(f"L WebSocket disconnected: {username}")
    except Exception as e:
        print(f"Error: {e}")
        await websocket.send_json({
            "type": "error",
            "message": str(e)
        })

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=2003)