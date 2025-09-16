"""
Beta gRPC ReAct Agent implementation for Educational AI Service
Optimized for binary image transfer and enhanced performance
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
from app.agents.react_agent import (
    NAVIGATION_ROUTES, get_route_category, find_similar_routes,
    execute_navigation, get_llm, parse_react_output
)


# Enhanced ReAct prompt for gRPC beta agent
BETA_REACT_TEMPLATE = ChatPromptTemplate.from_messages([
    ("system", """You are an expert educational assistant using the ReAct (Reasoning and Acting) framework with enhanced binary image processing capabilities.
Your goal is to provide comprehensive educational support through step-by-step reasoning and appropriate actions.

Available Actions:
1. **NAVIGATE**: Guide user to specific platform sections (chemistry labs, physics simulations, math tools, games, etc.)
2. **EXPLAIN**: Provide detailed explanations of concepts, theories, or topics
3. **SOLVE**: Work through problems step-by-step with clear explanations
4. **QUIZ**: Generate practice questions or quiz content on specific topics
5. **RESEARCH**: Look up and synthesize information about educational topics
6. **GUIDE**: Provide step-by-step tutorials or learning pathways
7. **ANALYZE_WHITEBOARD_BINARY**: Analyze binary whiteboard images for STEM content (optimized for gRPC)
8. **ANSWER**: Provide direct answers to simple questions
9. **FINISH**: Complete the interaction when task is fully resolved

**gRPC Beta Features:**
- Binary image processing with zero base64 overhead
- Optimized for high-frequency whiteboard analysis
- Enhanced streaming capabilities
- Improved performance for large image datasets

**Action Guidelines:**
- Use NAVIGATE when user wants to go to specific platform features or tools
- Use EXPLAIN for concept clarification, theory explanations, or "how does X work?" questions
- Use SOLVE for math problems, chemistry equations, physics calculations, or step-by-step problem solving
- Use QUIZ to create practice questions, test knowledge, or generate learning exercises  
- Use RESEARCH for complex topics requiring information gathering and synthesis
- Use GUIDE for multi-step processes, tutorials, or learning pathways
- Use ANALYZE_WHITEBOARD_BINARY when binary image data is available for STEM analysis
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

Image Data Available: {has_image_data}

What should you do next?""")
])


def execute_beta_action(state: ReActEducationalState, action: str, action_input: str) -> str:
    """Execute the specified action with beta gRPC optimizations"""
    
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
    
    elif action == "ANALYZE_WHITEBOARD_BINARY":
        # Binary vision analysis for whiteboard content (gRPC optimized)
        vision_tool = WhiteboardVisionTool(provider=state.llm_provider)
        
        # Check for binary image data first (gRPC beta feature)
        if hasattr(state, 'whiteboard_image_binary') and state.whiteboard_image_binary:
            result = vision_tool.analyze_whiteboard_binary(state.whiteboard_image_binary)
            
            if result["success"]:
                analysis = result["analysis"]
                response = f"Binary Whiteboard Analysis Complete (gRPC Beta):\n\n"
                response += f"Subject: {analysis['subject'].title()}\n"
                response += f"Topic: {analysis['topic']}\n\n"
                response += f"Detailed Analysis:\n{analysis['full_analysis']}\n"
                
                # Store analysis in state for future reference
                if hasattr(state, 'vision_analysis'):
                    state.vision_analysis = analysis
                
                # Suggest navigation based on subject
                if analysis['subject'] == 'chemistry':
                    response += "\n\n[gRPC Beta] You might want to explore the Chemistry Lab for more practice!"
                elif analysis['subject'] == 'physics':
                    response += "\n\n[gRPC Beta] Check out the Physics Labs for interactive simulations!"
                elif analysis['subject'] == 'mathematics':
                    response += "\n\n[gRPC Beta] Try the Algebra Labs for step-by-step problem solving!"
                
                return response
            else:
                return f"Binary vision analysis failed: {result.get('error', 'Unknown error')}"
        
        # Fallback to base64 if binary data not available
        elif hasattr(state, 'whiteboard_image') and state.whiteboard_image:
            result = vision_tool.analyze_whiteboard(state.whiteboard_image)
            
            if result["success"]:
                analysis = result["analysis"]
                response = f"Whiteboard Analysis Complete (Fallback Mode):\n\n"
                response += f"Subject: {analysis['subject'].title()}\n"
                response += f"Topic: {analysis['topic']}\n\n"
                response += f"Detailed Analysis:\n{analysis['full_analysis']}\n"
                
                # Store analysis in state
                if hasattr(state, 'vision_analysis'):
                    state.vision_analysis = analysis
                
                return response
            else:
                return f"Vision analysis failed: {result.get('error', 'Unknown error')}"
        else:
            return "No image data provided. Please share a binary image via gRPC or base64 image via WebSocket to analyze."
    
    elif action == "ANSWER":
        return f"Direct Response: {action_input}"
    
    elif action == "FINISH":
        state.is_complete = True
        return "Educational interaction completed successfully (gRPC Beta)"
    
    else:
        return f"Unknown action: {action}. Available actions: NAVIGATE, EXPLAIN, SOLVE, QUIZ, RESEARCH, GUIDE, ANALYZE_WHITEBOARD_BINARY, ANSWER, FINISH"


def beta_react_step(state: ReActEducationalState) -> ReActEducationalState:
    """Execute one step of the beta gRPC ReAct agent"""
    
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
        progress_context = f"gRPC Beta Session: {state.session_id}, Step: {state.current_step + 1}/{state.max_steps}"
    
    # Check for binary image data and add context
    has_image_data = "No"
    image_context = ""
    if hasattr(state, 'whiteboard_image_binary') and state.whiteboard_image_binary:
        has_image_data = "Yes (Binary - gRPC Optimized)"
        image_context = "\n\n**BINARY IMAGE DETECTED (gRPC Beta)**\nOptimized binary image data is available for analysis. You MUST use the ANALYZE_WHITEBOARD_BINARY action to analyze the visual content with zero base64 overhead."
        # Modify query to ensure binary analysis is prioritized
        if "analyze" in state.query.lower() and ("whiteboard" in state.query.lower() or "board" in state.query.lower()):
            state.query = f"{state.query} [BINARY IMAGE PROVIDED - USE ANALYZE_WHITEBOARD_BINARY ACTION]"
    elif hasattr(state, 'whiteboard_image') and state.whiteboard_image:
        has_image_data = "Yes (Base64 - Legacy)"
        image_context = "\n\n**BASE64 IMAGE DETECTED (Legacy Mode)**\nFallback to legacy base64 image analysis."
    
    # Generate ReAct response with enhanced context
    react_chain = BETA_REACT_TEMPLATE | llm | StrOutputParser()
    response = react_chain.invoke({
        "query": state.query,
        "context": (context or "No previous context") + image_context,
        "progress": progress_context or "Starting new gRPC beta educational interaction",
        "has_image_data": has_image_data
    })
    
    # Parse response
    thought, action, action_input = parse_react_output(response)
    
    # Execute action with beta optimizations
    observation = execute_beta_action(state, action, action_input)
    
    # Store in trace
    step_record = {
        "step": state.current_step + 1,
        "thought": thought,
        "action": action,
        "action_input": action_input,
        "observation": observation,
        "agent_type": "grpc_beta"
    }
    
    state.react_trace.append(step_record)
    state.thoughts.append(thought)
    state.actions.append(action)
    state.observations.append(observation)
    state.current_step += 1
    state.active_agent = "grpc_beta"
    
    # Store final response if navigation successful
    if action == "NAVIGATE" and "success" in observation:
        nav_data = json.loads(observation)
        if nav_data["success"]:
            state.final_response = nav_data["message"]
    elif action == "ANSWER":
        state.final_response = action_input
    
    return state


def should_continue_beta(state: ReActEducationalState) -> str:
    """Determine if the beta agent should continue"""
    if state.is_complete or state.current_step >= state.max_steps:
        return END
    
    # Stop after successful navigation
    if state.navigation_target:
        return END
    
    # Continue if no final response yet
    if not state.final_response:
        return "beta_agent"
    
    return END


def create_beta_educational_graph():
    """Create the LangGraph workflow for gRPC beta agent"""
    workflow = StateGraph(ReActEducationalState)
    
    # Add the beta agent node
    workflow.add_node("beta_agent", beta_react_step)
    
    # Add edges
    workflow.add_edge(START, "beta_agent")
    workflow.add_conditional_edges(
        "beta_agent",
        should_continue_beta,
        {
            "beta_agent": "beta_agent",
            END: END
        }
    )
    
    # Compile with memory
    memory = MemorySaver()
    return workflow.compile(checkpointer=memory)


# Create the compiled beta graph
beta_educational_graph = create_beta_educational_graph()