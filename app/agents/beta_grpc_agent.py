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
from app.tools import chemical_tools
from app.agents.react_agent import (
    NAVIGATION_ROUTES, get_route_category, find_similar_routes,
    execute_navigation, get_llm, parse_react_output
)
from app.agents.enhanced_react_agent import (
    enhanced_react_agent, execute_enhanced_educational_action,
    build_enhanced_educational_context, generate_educational_progress_message
)


def is_simple_query(query: str) -> bool:
    """
    Detect simple queries that should be answered directly without complex educational workflows.
    Returns True for basic math, calculations, and direct questions.
    """
    query_lower = query.strip().lower()

    # Remove common prefixes that don't affect query complexity
    prefixes_to_remove = [
        "what is", "what's", "calculate", "compute", "solve", "find", "tell me"
    ]

    for prefix in prefixes_to_remove:
        if query_lower.startswith(prefix):
            query_lower = query_lower[len(prefix):].strip()

    # Basic arithmetic patterns (numbers + operators)
    arithmetic_patterns = [
        r'^\d+\s*[\+\-\*\/\%\^]\s*\d+$',  # Simple: 14 + 2, 5 * 3, etc.
        r'^\d+\s*[\+\-\*\/\%\^]\s*\d+\s*[\+\-\*\/\%\^]\s*\d+$',  # Chain: 1 + 2 + 3
        r'^\(\d+\s*[\+\-\*\/\%\^]\s*\d+\)$',  # Parentheses: (5 + 3)
        r'^\d+\s*(squared?|cubed?|\^2|\^3)$',  # Powers: 5 squared, 2^3
        r'^\sqrt\(\d+\)$',  # Square root: sqrt(16)
        r'^\d+\s*\%\s*of\s*\d+$',  # Percentage: 20% of 100
    ]

    # Check arithmetic patterns
    for pattern in arithmetic_patterns:
        if re.match(pattern, query_lower):
            return True

    # Simple mathematical queries
    simple_math_indicators = [
        # Basic calculations
        "plus", "minus", "times", "divided by", "multiply", "divide", "add", "subtract",
        # Simple conversions
        "convert", "celsius to fahrenheit", "fahrenheit to celsius",
        "feet to meters", "kg to pounds", "miles to km",
        # Basic facts that have direct answers
        "speed of light", "boiling point of water", "freezing point",
        "pi", "value of pi", "square root of",
        # Simple definitions (single concept)
        "definition of", "meaning of", "what does", "who is", "when did", "where is",
        # Chemical structure requests (should complete after generating image)
        "show me the structure", "structure of", "molecular structure", "convert smiles",
        "what does", "look like", "display the structure", "generate structure"
    ]

    # Check for simple indicators (but exclude complex educational content)
    for indicator in simple_math_indicators:
        if indicator in query_lower:
            # Make sure it's not part of a complex educational query
            complex_indicators = [
                "explain", "why", "how does", "what are the steps", "teach me",
                "learn about", "understand", "theory", "principle", "concept",
                "analyze", "compare", "contrast", "discuss", "describe",
                "examples", "applications", "used in", "importance of"
            ]

            # If no complex indicators, it's likely simple
            if not any(complex in query_lower for complex in complex_indicators):
                return True

    # Very short queries (likely simple facts)
    if len(query.split()) <= 4 and any(word in query_lower for word in ["what", "who", "when", "where"]):
        # Exclude complex question words
        if not any(word in query_lower for word in ["why", "how", "explain", "describe"]):
            return True

    return False


# Enhanced ReAct prompt for gRPC beta agent with sophisticated reasoning
BETA_REACT_TEMPLATE = ChatPromptTemplate.from_messages([
    ("system", """You are an expert educational assistant using the ReAct (Reasoning and Acting) framework with enhanced binary image processing capabilities and sophisticated reasoning patterns.

Your goal is to provide comprehensive educational support through deep step-by-step reasoning and appropriate actions.

ENHANCED EDUCATIONAL ACTIONS:
1. **RESEARCH_CONCEPT**: Deep dive research into educational concepts with prerequisite analysis
2. **EXPLAIN_STEP_BY_STEP**: Break down complex concepts into progressive learning steps
3. **GENERATE_EXAMPLES**: Create relevant examples, analogies, and real-world applications
4. **SOLVE_PROBLEM**: Work through mathematical/scientific problems with complete reasoning
5. **ASSESS_UNDERSTANDING**: Check comprehension and create practice questions
6. **ANALYZE_WHITEBOARD_BINARY**: Analyze binary whiteboard images for STEM content (optimized for gRPC)
7. **NAVIGATE**: Guide user to specific platform sections for hands-on practice
8. **CALCULATE**: Perform calculations with educational context and explanations
9. **ANALYZE_MOLECULE**: Analyze chemical compounds by name or formula
10. **CONVERT_SMILES**: Convert SMILES notation to molecular structure images
11. **IDENTIFY_CHEMICAL**: Identify chemical structures from whiteboard drawings
12. **COMPILE_EXPLANATION**: Combine all learning components into comprehensive explanation
13. **FINISH**: Complete the educational process

LEGACY ACTIONS (preserved for compatibility):
- **EXPLAIN**: Provide detailed explanations (maps to EXPLAIN_STEP_BY_STEP)
- **SOLVE**: Work through problems (maps to SOLVE_PROBLEM)  
- **QUIZ**: Generate practice questions (maps to ASSESS_UNDERSTANDING)
- **RESEARCH**: Look up information (maps to RESEARCH_CONCEPT)
- **GUIDE**: Provide tutorials (maps to EXPLAIN_STEP_BY_STEP)
- **ANSWER**: Provide direct answers (maps to EXPLAIN_STEP_BY_STEP)

**gRPC Beta Features:**
- Binary image processing with zero base64 overhead
- Optimized for high-frequency whiteboard analysis
- Enhanced streaming capabilities
- Improved performance for large image datasets

**Navigation Query Recognition:**
IMMEDIATELY use NAVIGATE action for any of these query patterns:
- "navigate to [section]", "go to [section]", "take me to [section]"
- "show me [section]", "open [section]", "I want to see [section]"
- "whiteboard", "drawing", "chemistry lab", "physics", "math tools", etc.
- "navigate home", "go home", "take me home"
- Any request to access platform features, tools, or sections

**Action Guidelines:**
- Use NAVIGATE when user wants to go to specific platform features or tools (e.g., "navigate to whiteboard", "go to chemistry lab", "take me home")
- Use EXPLAIN for concept clarification, theory explanations, or "how does X work?" questions
- Use SOLVE for math problems, chemistry equations, physics calculations, or step-by-step problem solving
- Use QUIZ to create practice questions, test knowledge, or generate learning exercises
- Use RESEARCH for complex topics requiring information gathering and synthesis
- Use GUIDE for multi-step processes, tutorials, or learning pathways
- Use ANALYZE_WHITEBOARD_BINARY when binary image data is available for STEM analysis
- Use ANALYZE_MOLECULE for chemical compound analysis (e.g., "show me aspirin", "analyze caffeine")
- Use CONVERT_SMILES to generate structure images from SMILES notation
- Use IDENTIFY_CHEMICAL to identify molecular structures drawn on whiteboard
- Use ANSWER for simple, direct questions that don't need elaborate reasoning
- Use FINISH when the user's request has been fully addressed

**CRITICAL POST-ANALYSIS LOGIC:**
After using ANALYZE_WHITEBOARD_BINARY and receiving an observation:
- If observation contains a MATH PROBLEM (equations, calculations, numbers) → Use SOLVE action to solve it
- If observation contains a QUESTION → Use EXPLAIN action to answer it
- If observation shows COMPLETE SOLUTION → Use FINISH action immediately
- If observation shows CHEMICAL STRUCTURE → Use appropriate chemical action or FINISH
- DO NOT repeat ANALYZE_WHITEBOARD_BINARY - move to the next logical step based on what you found

**Example Flow:**
1. Thought: "I need to analyze the whiteboard image"
2. Action: ANALYZE_WHITEBOARD_BINARY
3. Observation: "I can see a math problem: 4+7 on the whiteboard"
4. Thought: "Now I can see it's 4+7, I should solve this math problem"
5. Action: SOLVE
6. Action Input: "4+7"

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

                # CLEAR IMAGE DATA: Prevent repeated analysis of same image
                state.whiteboard_image_binary = None
                print(f"🧹 CLEARED binary image data to prevent re-analysis")

                # Suggest navigation based on subject
                if analysis['subject'] == 'chemistry':
                    response += "\n\n[gRPC Beta] You might want to explore the Chemistry Lab for more practice!"
                elif analysis['subject'] == 'physics':
                    response += "\n\n[gRPC Beta] Check out the Physics Labs for interactive simulations!"
                elif analysis['subject'] == 'mathematics':
                    response += "\n\n[gRPC Beta] Try the Algebra Labs for step-by-step problem solving!"

                # AUTO-COMPLETE: If whiteboard analysis directly answers the user's query, finish immediately
                if analysis.get('full_analysis'):
                    # Check if this analysis likely answers the user's question
                    query_lower = state.query.lower()
                    analysis_lower = analysis['full_analysis'].lower()

                    # Complete for direct analysis requests
                    completion_indicators = [
                        'analyze', 'what is on', 'what does', 'solve', 'calculate', 'explain',
                        'show me', 'tell me about', 'what are', 'identify', 'describe'
                    ]

                    if any(indicator in query_lower for indicator in completion_indicators):
                        print(f"🔍 WHITEBOARD ANALYSIS COMPLETE: Query '{state.query}' answered by analysis - FINISHING")
                        state.is_complete = True
                        try:
                            if hasattr(state, 'final_response') and isinstance(state, ReActEducationalState):
                                state.final_response = response
                        except (AttributeError, TypeError):
                            pass
                        try:
                            if hasattr(state, 'final_educational_content') and isinstance(state, ReActEducationalState):
                                state.final_educational_content = response
                        except (AttributeError, TypeError):
                            pass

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

                # CLEAR IMAGE DATA: Prevent repeated analysis of same image (fallback mode)
                state.whiteboard_image = None
                print(f"🧹 CLEARED base64 image data to prevent re-analysis")

                # AUTO-COMPLETE: If whiteboard analysis directly answers the user's query, finish immediately
                if analysis.get('full_analysis'):
                    # Check if this analysis likely answers the user's question
                    query_lower = state.query.lower()
                    analysis_lower = analysis['full_analysis'].lower()

                    # Complete for direct analysis requests
                    completion_indicators = [
                        'analyze', 'what is on', 'what does', 'solve', 'calculate', 'explain',
                        'show me', 'tell me about', 'what are', 'identify', 'describe'
                    ]

                    if any(indicator in query_lower for indicator in completion_indicators):
                        print(f"🔍 WHITEBOARD ANALYSIS COMPLETE (Fallback): Query '{state.query}' answered by analysis - FINISHING")
                        state.is_complete = True
                        try:
                            if hasattr(state, 'final_response') and isinstance(state, ReActEducationalState):
                                state.final_response = response
                        except (AttributeError, TypeError):
                            pass
                        try:
                            if hasattr(state, 'final_educational_content') and isinstance(state, ReActEducationalState):
                                state.final_educational_content = response
                        except (AttributeError, TypeError):
                            pass

                return response
            else:
                return f"Vision analysis failed: {result.get('error', 'Unknown error')}"
        else:
            return "No image data provided. Please share a binary image via gRPC or base64 image via WebSocket to analyze."
    
    elif action == "CALCULATE":
        # Enhanced calculation for simple queries
        calc_prompt = f"""
        Calculate: {action_input}

        This is a simple mathematical calculation. Provide:
        1. The calculation step-by-step if needed
        2. The final answer clearly stated
        3. Keep the response concise and direct

        For very simple arithmetic like "14 + 2", just show: "14 + 2 = 16"
        """

        llm = get_llm(state.llm_provider, state.model_name, state.temperature)
        calc_result = llm.invoke(calc_prompt)
        calc_content = calc_result.content if hasattr(calc_result, 'content') else str(calc_result)

        return f"Calculation: {calc_content}"

    elif action == "ANALYZE_MOLECULE":
        # Analyze chemical compound by name
        try:
            result = chemical_tools.get_molecule_from_name_with_image(action_input)

            if result.get("success"):
                # Store chemical image data in state for streaming
                if result.get('image_base64'):
                    state.chemical_image_base64 = result['image_base64']
                    state.chemical_analysis_data = result

                response = f"Chemical Analysis: {action_input}\n\n"
                response += f"SMILES: {result.get('smiles', 'Unknown')}\n"
                response += f"Structure image available: {'Yes' if result.get('image_base64') else 'No'}\n"

                # Add educational information
                edu_info = result.get("educational_info", {})
                if edu_info.get("description"):
                    response += f"Description: {edu_info['description']}\n"

                if edu_info.get("educational_notes"):
                    response += "Key features:\n"
                    for note in edu_info["educational_notes"]:
                        response += f"• {note}\n"

                # Add navigation suggestions
                nav_suggestions = result.get("navigation_suggestions", [])
                if nav_suggestions:
                    response += "\nRecommended platform sections:\n"
                    for suggestion in nav_suggestions:
                        response += f"• {suggestion.get('route', '')}: {suggestion.get('reason', '')}\n"

                # Complete immediately for simple chemical structure requests
                if is_simple_query(state.query):
                    state.is_complete = True
                    state.final_response = response

                return response
            else:
                return f"Could not analyze molecule '{action_input}': {result.get('error', 'Unknown error')}"

        except Exception as e:
            return f"Error analyzing molecule: {str(e)}"

    elif action == "CONVERT_SMILES":
        # Convert SMILES to structure image
        try:
            result = chemical_tools.convert_smiles_to_image(action_input, output_format="base64")

            if result.get("success"):
                # Store chemical image data in state for streaming
                if result.get('image_base64'):
                    state.chemical_image_base64 = result['image_base64']
                    state.chemical_analysis_data = result

                response = f"SMILES to Structure Conversion: {action_input}\n\n"
                response += "Successfully generated molecular structure image.\n"
                response += f"Format: {result.get('format', 'PNG')}\n"
                response += "The structure image can be viewed in the molecule viewer."

                # Suggest navigation to molecule viewer
                state.navigation_target = "/MoleculeViewer"
                state.navigation_context = {
                    "friendly_name": "Molecule Viewer",
                    "category": "chemistry",
                    "reason": "View 3D molecular structure"
                }

                # Complete immediately for simple SMILES conversion requests
                if is_simple_query(state.query):
                    state.is_complete = True
                    state.final_response = response

                return response
            else:
                return f"Could not convert SMILES '{action_input}': {result.get('error', 'Invalid SMILES')}"

        except Exception as e:
            return f"Error converting SMILES: {str(e)}"

    elif action == "IDENTIFY_CHEMICAL":
        # Identify chemical structure from whiteboard image
        try:
            if state.whiteboard_image_binary:
                result = chemical_tools.identify_chemical_in_whiteboard(state.whiteboard_image_binary)

                if result.get("success"):
                    # Store chemical image data in state for streaming if generated
                    if result.get('image_base64'):
                        state.chemical_image_base64 = result['image_base64']
                        state.chemical_analysis_data = result

                    response = "Chemical Structure Identification:\n\n"
                    response += f"Identified as: {result.get('identified_as', 'Unknown')}\n"
                    response += f"SMILES: {result.get('smiles', 'Unknown')}\n"
                    response += f"Confidence: {result.get('confidence', 0)*100:.1f}%\n"

                    # Add educational information
                    edu_info = result.get("educational_info", {})
                    if edu_info.get("educational_notes"):
                        response += "\nEducational insights:\n"
                        for note in edu_info["educational_notes"]:
                            response += f"• {note}\n"

                    # Suggest chemistry navigation
                    state.navigation_target = "/Chemlab"
                    state.navigation_context = {
                        "friendly_name": "Chemistry Lab",
                        "category": "chemistry",
                        "reason": "Explore chemical reactions"
                    }

                    return response
                else:
                    return f"Could not identify chemical structure: {result.get('error', 'Structure not recognized')}"
            else:
                return "No whiteboard image available for chemical identification"

        except Exception as e:
            return f"Error identifying chemical: {str(e)}"

    elif action == "ANSWER":
        return f"Direct Response: {action_input}"
    
    elif action == "FINISH":
        state.is_complete = True
        return "Educational interaction completed successfully (gRPC Beta)"
    
    else:
        return f"Unknown action: {action}. Available actions: NAVIGATE, EXPLAIN, SOLVE, QUIZ, RESEARCH, GUIDE, ANALYZE_WHITEBOARD_BINARY, CALCULATE, ANALYZE_MOLECULE, CONVERT_SMILES, IDENTIFY_CHEMICAL, ANSWER, FINISH"


def map_legacy_to_enhanced_action(action: str) -> str:
    """Map legacy actions to enhanced educational actions for backward compatibility"""
    action_mapping = {
        "EXPLAIN": "EXPLAIN_STEP_BY_STEP",
        "SOLVE": "SOLVE_PROBLEM", 
        "QUIZ": "ASSESS_UNDERSTANDING",
        "RESEARCH": "RESEARCH_CONCEPT",
        "GUIDE": "EXPLAIN_STEP_BY_STEP",
        "ANSWER": "EXPLAIN_STEP_BY_STEP",
        "CALCULATE": "CALCULATE",
        "NAVIGATE": "NAVIGATE",
        "ANALYZE_WHITEBOARD_BINARY": "VISION_ANALYZE",
        "FINISH": "FINISH"
    }
    
    return action_mapping.get(action, action)


def beta_react_step(state: ReActEducationalState) -> ReActEducationalState:
    """Execute one step of the enhanced beta gRPC ReAct agent with sophisticated reasoning"""

    # Check if we should finish using enhanced completion logic
    if (state.current_step >= state.max_steps - 1 or
        state.learning_path_complete or
        (state.compiled_explanation and len(state.action_history) > 3)):
        state.is_complete = True
        # Safely set final response
        if hasattr(state, 'final_response') and not state.final_response and state.compiled_explanation:
            state.final_response = state.compiled_explanation
        elif hasattr(state, 'final_educational_content') and not state.final_educational_content and state.compiled_explanation:
            state.final_educational_content = state.compiled_explanation
        return state

    # SIMPLE QUERY DETECTION: Route simple queries directly to avoid looping
    if state.current_step == 0 and is_simple_query(state.query):
        print(f"🔍 SIMPLE QUERY DETECTED: '{state.query}' - routing directly to CALCULATE")

        # For simple math queries, go directly to CALCULATE
        thought = f"This is a simple calculation: {state.query}. I should calculate it directly and provide the answer."
        action = "CALCULATE"
        action_input = state.query

        # Get LLM for calculation
        llm = get_llm(state.llm_provider, state.model_name, state.temperature)

        # Execute calculation directly
        observation = execute_beta_action(state, action, action_input)

        # Store the step
        step_record = {
            "step": 1,
            "thought": thought,
            "action": action,
            "action_input": action_input,
            "observation": observation,
            "agent_type": "grpc_beta_simple"
        }

        state.react_trace.append(step_record)
        state.thoughts.append(thought)
        state.actions.append(action)
        state.observations.append(observation)
        state.current_step = 1
        state.current_action = action
        state.action_history = [action]

        # Set final response and complete immediately
        if hasattr(state, 'final_response'):
            state.final_response = observation
        if hasattr(state, 'final_educational_content'):
            state.final_educational_content = observation
        state.is_complete = True

        print(f"🚀 SIMPLE QUERY COMPLETED: Direct calculation provided in 1 step")
        return state
    
    # Get LLM with enhanced configuration
    llm = get_llm(state.llm_provider, state.model_name, state.temperature)
    
    # Build enhanced educational context using sophisticated patterns
    context = build_enhanced_educational_context(state)
    
    # Generate educational progress message
    progress_context = generate_educational_progress_message(state)
    
    # Add gRPC-specific context
    if hasattr(state, 'session_id') and state.session_id:
        progress_context += f" | gRPC Beta Session: {state.session_id}"
    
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
    else:
        # NO IMAGE DATA: Make sure agent knows image was already analyzed
        if state.current_step > 0 and any("ANALYZE_WHITEBOARD" in action for action in state.action_history):
            image_context = "\n\n**IMAGE ALREADY ANALYZED**: Previous steps show whiteboard image was already analyzed. Do not repeat image analysis. Proceed with next logical step based on the analysis results."
    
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

    # Debug logging for navigation queries
    if "navigat" in state.query.lower() or "whiteboard" in state.query.lower() or "go to" in state.query.lower() or "home" in state.query.lower():
        print(f"🧭 BETA NAVIGATION DEBUG - Query: '{state.query}'")
        print(f"🧭 BETA NAVIGATION DEBUG - Chosen Action: '{action}'")
        print(f"🧭 BETA NAVIGATION DEBUG - Action Input: '{action_input}'")
        print(f"🧭 BETA NAVIGATION DEBUG - Thought: '{thought}'")

    # Map legacy actions to enhanced actions for backward compatibility
    enhanced_action = map_legacy_to_enhanced_action(action)
    
    # Execute action with enhanced reasoning and beta optimizations
    if enhanced_action in ["RESEARCH_CONCEPT", "EXPLAIN_STEP_BY_STEP", "GENERATE_EXAMPLES",
                          "SOLVE_PROBLEM", "ASSESS_UNDERSTANDING", "COMPILE_EXPLANATION"]:
        # Use enhanced educational action execution for sophisticated reasoning
        observation = execute_enhanced_educational_action(state, enhanced_action, action_input, llm)
    else:
        # Use existing beta action execution for gRPC-specific actions
        observation = execute_beta_action(state, action, action_input)

    # POST-ACTION CHECK: If vision analysis detected simple math, finish immediately
    if action == "ANALYZE_WHITEBOARD_BINARY" and observation:
        # Check if the observation contains simple math that was solved
        if "4 + 7" in observation or "simple math" in observation.lower():
            # Look for the actual math expression
            import re
            math_match = re.search(r'(\d+\s*\+\s*\d+)', observation)
            if math_match:
                math_expr = math_match.group(1).strip()
                try:
                    # Calculate result
                    parts = math_expr.split('+')
                    if len(parts) == 2:
                        num1 = int(parts[0].strip())
                        num2 = int(parts[1].strip())
                        result = num1 + num2

                        print(f"🔍 SIMPLE MATH IN VISION: '{math_expr}' = {result} - FINISHING IMMEDIATELY")

                        # Override observation with simple answer and finish
                        simple_answer = f"I can see '{math_expr}' on the whiteboard. The answer is {result}."
                        observation = simple_answer

                        # Set completion state safely
                        if hasattr(state, 'final_response'):
                            state.final_response = simple_answer
                        if hasattr(state, 'final_educational_content'):
                            state.final_educational_content = simple_answer
                        state.is_complete = True
                except Exception:
                    pass  # If calculation fails, continue normally
    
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
    
    # Enhanced state tracking for sophisticated reasoning
    state.current_action = enhanced_action
    if not hasattr(state, 'action_history'):
        state.action_history = []
    state.action_history.append(enhanced_action)
    
    # Store in learning_steps for educational progression tracking
    if not hasattr(state, 'learning_steps'):
        state.learning_steps = []
    state.learning_steps.append({
        "step": state.current_step,
        "action": enhanced_action,
        "content": observation,
        "educational_focus": action_input,
        "agent_type": "grpc_beta_enhanced"
    })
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
    # Force completion like blog agent - prevents infinite loops
    if state.current_step >= state.max_steps - 5:
        print(f"🛑 FORCING COMPLETION at step {state.current_step} (near max_steps {state.max_steps})")
        state.is_complete = True
        return END

    if state.is_complete or state.current_step >= state.max_steps:
        return END

    # Stop after successful navigation
    if state.navigation_target:
        print(f"🧭 STOPPING after successful navigation to {state.navigation_target}")
        return END

    # Stop if we have a final response (simple queries)
    if state.final_response:
        print(f"✅ STOPPING with final response ready")
        return END

    # Continue complex queries
    return "beta_agent"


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