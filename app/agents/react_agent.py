"""
ReAct Agent implementation for Educational AI Service
Enhanced with vision analysis capabilities for whiteboard content
"""
import os
import re
import json
from typing import Dict, Any, Tuple, Optional, List
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver

from app.state import ReActEducationalState
from app.tools.vision_tools import WhiteboardVisionTool, SubjectSpecificAnalyzer


# Complete navigation routes from React app
NAVIGATION_ROUTES = {
    # Main sections
    "home": "/",
    "homepage": "/homepage", 
    "qa": "/qa",
    "blog": "/Blog",
    "chat": "/Chat",
    "profile": "/Profile",
    "cart": "/cart",
    "checkout": "/Checkout",
    "contact": "/Contact",
    "about": "/About",
    "pricing": "/pricing",
    "simple_pricing": "/simple-pricing",
    
    # Educational Games & Arcade
    "arcade": "/arcade",
    "quickquiz": "/QuickQuizGame",
    "quick_quiz": "/QuickQuizGame", 
    "balloon_pop": "/balloon-pop",
    "maze_game": "/maze-game",
    "maze": "/maze-game",
    "stack_game": "/stack-game",
    "games": "/arcade",
    
    # Chemistry Labs & Tools
    "chemistry": "/Chemlab",
    "chemlab": "/Chemlab",
    "chem_lab": "/Chemlab",
    "molecule_viewer": "/MoleculeViewer",
    "molecules": "/MoleculeViewer",
    "molecular_viewer": "/MoleculeViewer",
    "nomenclature": "/nomenclature",
    "acid_base": "/AcidBase",
    "biochem": "/Biochem",
    "drug_discovery": "/DrugDiscoveryGame",
    "dosage": "/DosageGame",
    "stereocenters": "/stereocentergame",
    
    # Physics Labs
    "physics": "/Physicslab1",
    "physicslab1": "/Physicslab1",
    "physicslab2": "/Physicslab2",
    "physicslab3": "/Physicslab3", 
    "physicslab4": "/Physicslab4",
    "physicslab5": "/Physicslab5",
    "physics_lab": "/Physicslab1",
    "momentum": "/Physicslab2",
    "waves": "/Physicslab3",
    "refraction": "/Physicslab4",
    "wave_interference": "/Physicslab5",
    "kinematics": "/Kinematics",
    "electrostatics": "/Electrostatics",
    
    # Math & Algebra
    "algebra": "/Algebralab",
    "algebralab": "/Algebralab",
    "algebralab2": "/Algebralab2",
    "algebralab3": "/Algebralab3",
    "algebralab4": "/Algebralab4", 
    "algebralab5": "/Algebralab5",
    "math": "/Algebralab",
    "mathematics": "/Algebralab",
    "calculators": "/Calculators",
    "calculator": "/Calculators",
    "matrix": "/Matrix",
    "matrices": "/Matrix",
    "unit_conversion": "/Unit Conversions",
    "unit_conversions": "/Unit Conversions",
    
    # Programming & Code
    "programming": "/Programming",
    "code_editor": "/code-editor",
    "code": "/code-editor",
    "coding": "/code-editor",
    
    # Learning & Courses
    "courses": "/Courses",
    "course": "/Courses",
    "interactive_labs": "/InteractiveLabs",
    "labs": "/InteractiveLabs",
    "assessments": "/AdaptiveAssessments",
    "adaptive_assessments": "/AdaptiveAssessments",
    "assessment": "/AdaptiveAssessments",
    
    # Study Tools
    "flashcards": "/flashcardstudy",
    "flashcard": "/flashcardstudy",
    "study": "/flashcardstudy",
    "notes": "/community-notes",
    "community_notes": "/community-notes",
    
    # Collaboration Tools
    "whiteboard": "/Whiteboard",
    "drawing": "/Whiteboard",
    "draw": "/Whiteboard",
    "private_chat": "/chat",
    
    # Biology & Anatomy  
    "anatomy": "/anatomy2",
    "human_anatomy": "/anatomy2",
    "biology": "/anatomy2",
    
    # Machine Learning & AI
    "ml": "/ML",
    "machine_learning": "/ML",
    "ai": "/ML",
    "artificial_intelligence": "/ML",
    
    # Video Learning
    "videos": "/videos",
    "video": "/videos",
    "lectures": "/videos",
    
    # Advanced Features
    "usage_dashboard": "/usage-dashboard",
    "dashboard": "/usage-dashboard",
    "leaderboard": "/leaderboard",
    "founder_letter": "/founder-letter",
}


# Enhanced ReAct prompt for educational assistance
REACT_TEMPLATE = ChatPromptTemplate.from_messages([
    ("system", """You are an expert educational assistant using the ReAct (Reasoning and Acting) framework.
Your goal is to provide comprehensive educational support through step-by-step reasoning and appropriate actions.

Available Actions:
1. **NAVIGATE**: Guide user to specific platform sections (chemistry labs, physics simulations, math tools, games, etc.)
2. **EXPLAIN**: Provide detailed explanations of concepts, theories, or topics
3. **SOLVE**: Work through problems step-by-step with clear explanations
4. **QUIZ**: Generate practice questions or quiz content on specific topics
5. **RESEARCH**: Look up and synthesize information about educational topics
6. **GUIDE**: Provide step-by-step tutorials or learning pathways
7. **ANALYZE_WHITEBOARD**: Analyze whiteboard images for STEM content (math equations, chemical formulas, physics diagrams, etc.)
8. **ANSWER**: Provide direct answers to simple questions
9. **FINISH**: Complete the interaction when task is fully resolved

**Action Guidelines:**
- Use NAVIGATE when user wants to go to specific platform features or tools
- Use EXPLAIN for concept clarification, theory explanations, or "how does X work?" questions
- Use SOLVE for math problems, chemistry equations, physics calculations, or step-by-step problem solving
- Use QUIZ to create practice questions, test knowledge, or generate learning exercises  
- Use RESEARCH for complex topics requiring information gathering and synthesis
- Use GUIDE for multi-step processes, tutorials, or learning pathways
- Use ANALYZE_WHITEBOARD when user has whiteboard content or images to analyze for STEM subjects
- Use ANSWER for simple, direct questions that don't need elaborate reasoning
- Use FINISH when the user's request has been fully addressed

**Educational Focus Areas:**
- Chemistry: Periodic table, reactions, molecular structure, lab procedures
- Physics: Mechanics, waves, electricity, quantum concepts, simulations
- Mathematics: Algebra, calculus, geometry, statistics, problem solving
- Programming: Code examples, algorithms, debugging, best practices
- Study Skills: Note-taking, flashcards, study techniques, time management

Always think step by step and explain your reasoning before taking action.
Format your response EXACTLY as:
Thought: [Your detailed reasoning about what the user needs and why you chose this action]
Action: [Choose ONE action from the list above]
Action Input: [Specific, detailed input for the action]"""),
    ("human", """User Query: {query}

Previous Context: {context}

Student Progress: {progress}

What should you do next?""")
])


def get_llm(provider: str = "anthropic", model_name: Optional[str] = None):
    """Get the LLM instance"""
    if provider == "anthropic":
        api_key = os.getenv("ANTHROPIC_API_KEY")
        if not api_key:
            raise ValueError("ANTHROPIC_API_KEY not found in environment")
        return ChatAnthropic(
            model=model_name or "claude-3-haiku-20240307",
            temperature=0.7
        )
    else:
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY not found in environment")
        return ChatOpenAI(
            model=model_name or "gpt-4o-mini",
            api_key=api_key,
            temperature=0.7
        )


def parse_react_output(response: str) -> Tuple[str, str, str]:
    """Parse the ReAct formatted response"""
    thought_match = re.search(r'Thought:\s*(.+?)(?=Action:|$)', response, re.DOTALL)
    action_match = re.search(r'Action:\s*(\w+)', response)
    input_match = re.search(r'Action Input:\s*(.+?)(?=\n|$)', response, re.DOTALL)
    
    thought = thought_match.group(1).strip() if thought_match else "Processing request"
    action = action_match.group(1) if action_match else "ANSWER"
    action_input = input_match.group(1).strip() if input_match else ""
    
    return thought, action, action_input


def get_route_category(route_key: str) -> str:
    """Categorize routes for better organization"""
    categories = {
        "games": ["arcade", "quickquiz", "quick_quiz", "balloon_pop", "maze_game", "maze", "stack_game", "games"],
        "chemistry": ["chemistry", "chemlab", "chem_lab", "molecule_viewer", "molecules", "molecular_viewer", 
                     "nomenclature", "acid_base", "biochem", "drug_discovery", "dosage", "stereocenters"],
        "physics": ["physics", "physicslab1", "physicslab2", "physicslab3", "physicslab4", "physicslab5", 
                   "physics_lab", "momentum", "waves", "refraction", "wave_interference", "kinematics", "electrostatics"],
        "math": ["algebra", "algebralab", "algebralab2", "algebralab3", "algebralab4", "algebralab5", 
                "math", "mathematics", "calculators", "calculator", "matrix", "matrices", "unit_conversion", "unit_conversions"],
        "programming": ["programming", "code_editor", "code", "coding"],
        "learning": ["courses", "course", "interactive_labs", "labs", "assessments", "adaptive_assessments", "assessment"],
        "tools": ["flashcards", "flashcard", "study", "notes", "community_notes", "whiteboard", "drawing", "draw"],
        "biology": ["anatomy", "human_anatomy", "biology"],
        "ai": ["ml", "machine_learning", "ai", "artificial_intelligence"],
        "social": ["chat", "private_chat", "profile", "blog"],
        "general": ["home", "homepage", "qa", "cart", "checkout", "contact", "about", "pricing", "videos", "lectures"]
    }
    
    for category, keys in categories.items():
        if route_key in keys:
            return category
    return "general"


def find_similar_routes(destination: str, max_suggestions: int = 5) -> List[str]:
    """Find similar routes using fuzzy matching"""
    destination_lower = destination.lower().strip()
    suggestions = []
    
    # Score routes based on similarity
    route_scores = []
    for key in NAVIGATION_ROUTES.keys():
        score = 0
        
        # Exact match gets highest score
        if key == destination_lower:
            score = 100
        # Contains match
        elif destination_lower in key or key in destination_lower:
            score = 80
        # Partial word match
        else:
            dest_words = destination_lower.split()
            key_words = key.replace("_", " ").split()
            common_words = set(dest_words) & set(key_words)
            if common_words:
                score = len(common_words) * 30
        
        if score > 0:
            route_scores.append((key, score))
    
    # Sort by score and return top suggestions
    route_scores.sort(key=lambda x: x[1], reverse=True)
    return [route for route, _ in route_scores[:max_suggestions]]


def execute_navigation(destination: str) -> Dict[str, Any]:
    """Execute navigation to platform section with enhanced matching"""
    destination_lower = destination.lower().strip()
    
    # Clean up common words that might interfere
    clean_dest = destination_lower.replace("the ", "").replace("go to ", "").replace("take me to ", "").strip()
    
    # Direct exact match first
    if clean_dest in NAVIGATION_ROUTES:
        route = NAVIGATION_ROUTES[clean_dest]
        return {
            "success": True,
            "route": route,
            "friendly_name": clean_dest.replace("_", " ").title(),
            "category": get_route_category(clean_dest),
            "message": f"Navigating to {clean_dest.replace('_', ' ')}..."
        }
    
    # Find the best matching route
    similar_routes = find_similar_routes(clean_dest, max_suggestions=1)
    if similar_routes:
        best_match = similar_routes[0]
        route = NAVIGATION_ROUTES[best_match]
        return {
            "success": True,
            "route": route,
            "friendly_name": best_match.replace("_", " ").title(),
            "category": get_route_category(best_match),
            "message": f"Navigating to {best_match.replace('_', ' ')}..."
        }
    
    # If no good match, provide suggestions
    all_suggestions = find_similar_routes(clean_dest, max_suggestions=5)
    if all_suggestions:
        suggestions_text = ", ".join(all_suggestions[:3])
        return {
            "success": False,
            "route": None,
            "friendly_name": None,
            "category": None,
            "suggestions": all_suggestions,
            "message": f"Could not find '{destination}'. Did you mean: {suggestions_text}?"
        }
    
    # No matches at all - show categories
    categories = list(set(get_route_category(key) for key in NAVIGATION_ROUTES.keys()))
    return {
        "success": False,
        "route": None,
        "friendly_name": None,
        "category": None,
        "message": f"Could not find '{destination}'. Available categories: {', '.join(categories[:5])}. Try 'chemistry', 'physics', 'games', etc."
    }


def execute_action(state: ReActEducationalState, action: str, action_input: str) -> str:
    """Execute the specified action"""
    
    action = action.upper()
    
    if action == "NAVIGATE":
        result = execute_navigation(action_input)
        if result["success"]:
            state.navigation_target = result["route"]
            state.navigation_context = result
        return json.dumps(result)
    
    elif action == "EXPLAIN":
        # Enhanced explanation with structured educational content
        explanation = f"Educational Explanation: {action_input}\n\n"
        explanation += "This concept involves multiple components and real-world applications. "
        explanation += "Let me break this down step by step for better understanding."
        return explanation
    
    elif action == "SOLVE":
        # Step-by-step problem solving approach
        solution = f"Problem-Solving Approach for: {action_input}\n\n"
        solution += "Step 1: Identify the key components and variables\n"
        solution += "Step 2: Apply relevant formulas or methods\n" 
        solution += "Step 3: Work through the calculation systematically\n"
        solution += "Step 4: Verify the solution and explain the reasoning"
        return solution
    
    elif action == "QUIZ":
        # Generate interactive quiz content
        quiz = f"Quiz Generation for: {action_input}\n\n"
        quiz += "Creating practice questions to test understanding:\n"
        quiz += "• Multiple choice questions for concept recognition\n"
        quiz += "• Problem-solving exercises for application\n"
        quiz += "• Critical thinking questions for deeper analysis"
        return quiz
    
    elif action == "RESEARCH":
        # Information synthesis and research
        research = f"Research Summary for: {action_input}\n\n"
        research += "Gathering and synthesizing information from multiple educational sources:\n"
        research += "• Current scientific understanding and theories\n"
        research += "• Historical context and development\n"
        research += "• Practical applications and real-world examples\n"
        research += "• Related concepts and connections"
        return research
    
    elif action == "GUIDE":
        # Step-by-step learning pathway
        guide = f"Learning Guide for: {action_input}\n\n"
        guide += "Structured learning pathway:\n"
        guide += "Phase 1: Foundation concepts and prerequisites\n"
        guide += "Phase 2: Core principles and methodology\n"
        guide += "Phase 3: Advanced applications and practice\n"
        guide += "Phase 4: Assessment and mastery verification"
        return guide
    
    elif action == "ANALYZE_WHITEBOARD":
        # Vision analysis for whiteboard content
        vision_tool = WhiteboardVisionTool(provider=state.llm_provider)
        
        # Check if we have image data in state
        if hasattr(state, 'whiteboard_image') and state.whiteboard_image:
            result = vision_tool.analyze_whiteboard(state.whiteboard_image)
            
            if result["success"]:
                analysis = result["analysis"]
                response = f"Whiteboard Analysis Complete:\n\n"
                response += f"Subject: {analysis['subject'].title()}\n"
                response += f"Topic: {analysis['topic']}\n\n"
                response += f"Detailed Analysis:\n{analysis['full_analysis']}\n"
                
                # Store analysis in state for future reference
                if hasattr(state, 'vision_analysis'):
                    state.vision_analysis = analysis
                
                # Suggest navigation based on subject
                if analysis['subject'] == 'chemistry':
                    response += "\n\nYou might want to explore the Chemistry Lab for more practice!"
                elif analysis['subject'] == 'physics':
                    response += "\n\nCheck out the Physics Labs for interactive simulations!"
                elif analysis['subject'] == 'mathematics':
                    response += "\n\nTry the Algebra Labs for step-by-step problem solving!"
                
                return response
            else:
                return f"Vision analysis failed: {result.get('error', 'Unknown error')}"
        else:
            return "No whiteboard image provided. Please share an image to analyze."
    
    elif action == "ANSWER":
        return f"Direct Response: {action_input}"
    
    elif action == "FINISH":
        state.is_complete = True
        return "Educational interaction completed successfully"
    
    else:
        return f"Unknown action: {action}. Available actions: NAVIGATE, EXPLAIN, SOLVE, QUIZ, RESEARCH, GUIDE, ANALYZE_WHITEBOARD, ANSWER, FINISH"


def react_step(state: ReActEducationalState) -> ReActEducationalState:
    """Execute one step of the ReAct agent"""
    
    # Check if we should finish
    if state.current_step >= state.max_steps - 1:
        state.is_complete = True
        return state
    
    # Get LLM
    llm = get_llm(state.llm_provider, state.model_name)
    
    # Build context from previous steps
    context = ""
    if state.react_trace:
        recent = state.react_trace[-2:]
        context = "\n".join([f"Previous: {s['action']} - {s['observation'][:50]}..." for s in recent])
    
    # Build rich context for better reasoning
    progress_context = ""
    if hasattr(state, 'session_id') and state.session_id:
        progress_context = f"Session: {state.session_id}, Step: {state.current_step + 1}/{state.max_steps}"
    
    # Check for whiteboard image data and add context
    whiteboard_context = ""
    if hasattr(state, 'whiteboard_image') and state.whiteboard_image:
        whiteboard_context = "\n\n**IMPORTANT: WHITEBOARD IMAGE DETECTED**\nA whiteboard image has been provided for analysis. You MUST use the ANALYZE_WHITEBOARD action to analyze the visual content (math equations, chemical formulas, physics diagrams, etc.) before proceeding with other actions."
        # Modify query to ensure whiteboard analysis is prioritized
        if "analyze" in state.query.lower() and ("whiteboard" in state.query.lower() or "board" in state.query.lower()):
            state.query = f"{state.query} [WHITEBOARD IMAGE PROVIDED - USE ANALYZE_WHITEBOARD ACTION]"
    
    # Generate ReAct response with enhanced context
    react_chain = REACT_TEMPLATE | llm | StrOutputParser()
    response = react_chain.invoke({
        "query": state.query,
        "context": (context or "No previous context") + whiteboard_context,
        "progress": progress_context or "Starting new educational interaction"
    })
    
    # Parse response
    thought, action, action_input = parse_react_output(response)
    
    # Execute action
    observation = execute_action(state, action, action_input)
    
    # Store in trace
    step_record = {
        "step": state.current_step + 1,
        "thought": thought,
        "action": action,
        "action_input": action_input,
        "observation": observation
    }
    
    state.react_trace.append(step_record)
    state.thoughts.append(thought)
    state.actions.append(action)
    state.observations.append(observation)
    state.current_step += 1
    
    # Store final response if navigation successful
    if action == "NAVIGATE" and "success" in observation:
        nav_data = json.loads(observation)
        if nav_data["success"]:
            state.final_response = nav_data["message"]
    elif action == "ANSWER":
        state.final_response = action_input
    
    return state


def should_continue(state: ReActEducationalState) -> str:
    """Determine if the agent should continue"""
    if state.is_complete or state.current_step >= state.max_steps:
        return END
    
    # Stop after successful navigation
    if state.navigation_target:
        return END
    
    # Continue if no final response yet
    if not state.final_response:
        return "agent"
    
    return END


def create_educational_graph():
    """Create the LangGraph workflow"""
    workflow = StateGraph(ReActEducationalState)
    
    # Add the agent node
    workflow.add_node("agent", react_step)
    
    # Add edges
    workflow.add_edge(START, "agent")
    workflow.add_conditional_edges(
        "agent",
        should_continue,
        {
            "agent": "agent",
            END: END
        }
    )
    
    # Compile with memory
    memory = MemorySaver()
    return workflow.compile(checkpointer=memory)


# Create the compiled graph
educational_graph = create_educational_graph()