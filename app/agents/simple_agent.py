"""
Simple navigation agent that works without external LLM
"""
import json
import re
from typing import Dict, Any
from app.state import ReActEducationalState


# Navigation routes mapping
NAVIGATION_ROUTES = {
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
    "calculators": "/Calculators",
    "algebra": "/Algebralab",
    "physics": "/Physicslab1",
    "chemistry": "/Chemlab",
    "molecule_viewer": "/MoleculeViewer",
    "programming": "/Programming",
    "flashcards": "/flashcardstudy",
    "quickquiz": "/quickquiz",
    "balloon_pop": "/balloonpop",
    "maze_game": "/maze",
    "anatomy": "/anatomy",
}


def detect_navigation_intent(query: str) -> Dict[str, Any]:
    """Detect if query contains navigation intent"""
    query_lower = query.lower().strip()
    
    # Navigation keywords
    nav_keywords = ["go to", "take me to", "navigate to", "open", "show me", "visit", "access"]
    
    has_nav_intent = any(keyword in query_lower for keyword in nav_keywords)
    
    if has_nav_intent:
        # Extract destination
        for keyword in nav_keywords:
            if keyword in query_lower:
                destination = query_lower.replace(keyword, "").strip()
                return {
                    "has_intent": True,
                    "destination": destination,
                    "keyword": keyword
                }
    
    # Check for direct section mentions
    for section_name in NAVIGATION_ROUTES.keys():
        if section_name in query_lower or query_lower in section_name:
            return {
                "has_intent": True,
                "destination": section_name,
                "keyword": "direct_mention"
            }
    
    return {"has_intent": False}


def execute_navigation(destination: str) -> Dict[str, Any]:
    """Execute navigation to platform section"""
    destination_lower = destination.lower().strip()
    
    # Clean up common words
    destination_lower = destination_lower.replace("the ", "").replace("lab", "").strip()
    
    # Find matching route
    for key, route in NAVIGATION_ROUTES.items():
        if key in destination_lower or destination_lower in key:
            return {
                "success": True,
                "route": route,
                "friendly_name": key.replace("_", " ").title(),
                "message": f"Navigating to {key.replace('_', ' ')}..."
            }
    
    # Fuzzy matching for common terms
    fuzzy_matches = {
        "chemistry": "chemistry",
        "chem": "chemistry", 
        "physics": "physics",
        "math": "algebra",
        "algebra": "algebra",
        "calculator": "calculators",
        "calc": "calculators",
        "game": "arcade",
        "games": "arcade",
        "quiz": "quickquiz",
        "study": "flashcards",
        "programming": "programming",
        "code": "code_editor",
        "whiteboard": "whiteboard",
        "board": "whiteboard"
    }
    
    for term, section in fuzzy_matches.items():
        if term in destination_lower:
            route = NAVIGATION_ROUTES.get(section)
            if route:
                return {
                    "success": True,
                    "route": route,
                    "friendly_name": section.replace("_", " ").title(),
                    "message": f"Navigating to {section.replace('_', ' ')}..."
                }
    
    # No match found
    available_sections = list(NAVIGATION_ROUTES.keys())[:10]  # Show first 10
    return {
        "success": False,
        "route": None,
        "friendly_name": None,
        "message": f"Could not find '{destination}'. Available sections: {', '.join(available_sections)}..."
    }


def simple_react_process(query: str, session_id: str) -> Dict[str, Any]:
    """Simple ReAct-like processing without external LLM"""
    
    # Step 1: Analyze the query
    nav_intent = detect_navigation_intent(query)
    
    # Create ReAct trace
    react_trace = []
    
    if nav_intent["has_intent"]:
        # Navigation flow
        thought = f"The user wants to navigate. I detected the keyword '{nav_intent.get('keyword', 'unknown')}' and destination '{nav_intent['destination']}'"
        action = "NAVIGATE"
        action_input = nav_intent["destination"]
        
        # Execute navigation
        nav_result = execute_navigation(action_input)
        observation = json.dumps(nav_result)
        
        react_trace.append({
            "step": 1,
            "thought": thought,
            "action": action,
            "action_input": action_input,
            "observation": observation
        })
        
        # Build response
        response = {
            "type": "answer",
            "question": query,
            "answer": nav_result["message"],
            "steps": 1,
            "trace": react_trace[0]
        }
        
        if nav_result["success"]:
            response["navigate"] = {
                "destination": nav_result["route"],
                "context": nav_result
            }
        
        return response
    
    else:
        # General query handling
        thought = "The user has a general question that doesn't require navigation"
        action = "ANSWER"
        action_input = "provide helpful response"
        observation = "Generated a helpful response for the user"
        
        react_trace.append({
            "step": 1,
            "thought": thought,
            "action": action,
            "action_input": action_input,
            "observation": observation
        })
        
        # Generate helpful response
        response_text = f"I understand you asked: '{query}'. "
        
        if "help" in query.lower():
            response_text += "I can help you navigate the educational platform! Try saying 'take me to chemistry' or 'go to arcade' to visit different sections."
        elif "what" in query.lower() or "which" in query.lower():
            response_text += f"Available sections include: {', '.join(list(NAVIGATION_ROUTES.keys())[:8])} and more!"
        else:
            response_text += "I'm here to help you navigate the platform and answer questions. What would you like to explore?"
        
        return {
            "type": "answer",
            "question": query,
            "answer": response_text,
            "steps": 1,
            "trace": react_trace[0]
        }