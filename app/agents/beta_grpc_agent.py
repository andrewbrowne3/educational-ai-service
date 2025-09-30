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
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver

# Simple spaCy import with fallback
try:
    import spacy
    SPACY_AVAILABLE = True
except ImportError:
    SPACY_AVAILABLE = False
    print("spaCy not available, using basic text processing")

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


def simple_spacy_extract(text: str) -> Dict[str, Any]:
    """
    Simple spaCy extraction - basic entities, numbers, POS tags
    No fancy stuff, just out-of-the-box spaCy features
    """
    if not SPACY_AVAILABLE or not text:
        return {
            "entities": [],
            "numbers": [],
            "nouns": [],
            "verbs": [],
            "main_sentence": text[:200] if text else ""
        }

    try:
        # Load English model (will need to download with: python -m spacy download en_core_web_sm)
        nlp = spacy.load("en_core_web_sm")
        doc = nlp(text)

        # Extract basic info
        entities = [(ent.text.strip(), ent.label_) for ent in doc.ents if ent.text.strip()]
        numbers = [token.text for token in doc if token.like_num]
        nouns = [token.text for token in doc if token.pos_ == "NOUN" and len(token.text) > 2]
        verbs = [token.text for token in doc if token.pos_ == "VERB" and len(token.text) > 2]

        # Find the longest sentence (likely contains the main problem)
        sentences = [sent.text.strip() for sent in doc.sents]
        main_sentence = max(sentences, key=len) if sentences else text[:200]

        return {
            "entities": entities[:10],  # Limit to first 10
            "numbers": numbers[:10],    # Limit to first 10
            "nouns": nouns[:8],         # Key concepts
            "verbs": verbs[:5],         # Actions needed
            "main_sentence": main_sentence
        }

    except Exception as e:
        print(f"spaCy extraction error: {e}")
        # Fallback to basic extraction
        return {
            "entities": [],
            "numbers": re.findall(r'\d+\.?\d*', text)[:10],
            "nouns": [],
            "verbs": [],
            "main_sentence": text[:200] if text else ""
        }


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
3. Observation: "I can see a math problem on the whiteboard"
4. Thought: "Now I can see the problem, I should solve it step by step"
5. Action: SOLVE
6. Action Input: "[the actual problem from the whiteboard]"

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

                # STORE ANALYSIS RESULTS: Set up for step-by-step explanation phase
                if analysis.get('full_analysis'):
                    # Store the analysis results in state
                    state.whiteboard_analysis_result = analysis
                    state.needs_step_by_step_explanation = True

                    # Determine problem type from subject
                    state.problem_type = analysis.get('subject', 'general').lower()

                    print(f"🎯 WHITEBOARD ANALYSIS STORED: Set needs_step_by_step_explanation=True for {state.problem_type} problem")

                    # EXTRACT CLEAN QUESTION: Parse the actual problem/question from the analysis
                    full_analysis = analysis.get('full_analysis', '')
                    extracted_question = _extract_question_from_analysis(full_analysis, state.problem_type)
                    state.extracted_question = extracted_question

                    print(f"📝 QUESTION EXTRACTED: '{extracted_question[:100]}...' - Ready for dedicated explanation")

                    # Create brief problem description for context
                    topic = analysis.get('topic', '')
                    if topic:
                        state.problem_description = f"{state.problem_type} problem: {topic}"
                    else:
                        state.problem_description = f"{state.problem_type} problem found on whiteboard"

                    print(f"📋 ANALYSIS STORED: Found {state.problem_type} problem - '{state.problem_description}' - Ready for step-by-step explanation")

                    # Don't force completion - let agent naturally proceed to explanation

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

                # STORE ANALYSIS RESULTS: Set up for step-by-step explanation phase (Fallback Mode)
                if analysis.get('full_analysis'):
                    # Store the analysis results in state
                    state.whiteboard_analysis_result = analysis
                    state.needs_step_by_step_explanation = True

                    # Determine problem type from subject
                    state.problem_type = analysis.get('subject', 'general').lower()

                    # EXTRACT CLEAN QUESTION: Parse the actual problem/question from the analysis (Fallback Mode)
                    full_analysis = analysis.get('full_analysis', '')
                    extracted_question = _extract_question_from_analysis(full_analysis, state.problem_type)
                    state.extracted_question = extracted_question

                    print(f"📝 QUESTION EXTRACTED (Fallback): '{extracted_question[:100]}...' - Ready for dedicated explanation")

                    # Create brief problem description for context
                    topic = analysis.get('topic', '')
                    if topic:
                        state.problem_description = f"{state.problem_type} problem: {topic}"
                    else:
                        state.problem_description = f"{state.problem_type} problem found on whiteboard"

                    print(f"📋 ANALYSIS STORED (Fallback): Found {state.problem_type} problem - '{state.problem_description}' - Ready for step-by-step explanation")

                    # Don't force completion - let agent naturally proceed to explanation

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

    # STEP-BY-STEP EXPLANATION GUIDANCE: Guide agent to provide educational explanation
    explanation_context = ""
    if hasattr(state, 'needs_step_by_step_explanation') and state.needs_step_by_step_explanation:
        problem_desc = getattr(state, 'problem_description', 'problem found on whiteboard')
        problem_type = getattr(state, 'problem_type', 'general')

        explanation_context = f"\n\n**READY FOR STEP-BY-STEP EXPLANATION**: You have analyzed the whiteboard and found a {problem_desc}. Now provide a detailed, educational step-by-step explanation/solution using the SOLVE action. Your goal is to teach the student how to solve this {problem_type} problem step by step."

        print(f"🎯 GUIDING AGENT: Directing toward step-by-step explanation for {problem_type} problem")

    # Generate ReAct response with enhanced context
    react_chain = BETA_REACT_TEMPLATE | llm | StrOutputParser()
    response = react_chain.invoke({
        "query": state.query,
        "context": (context or "No previous context") + image_context + explanation_context,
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

    # REMOVED: Broken shortcut that was hijacking all solutions
    # This was checking for "4 + 7" which appears in the example prompt,
    # causing it to always give simple answers instead of step-by-step solutions
    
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

    # DEBUG: Log action being taken
    if hasattr(state, 'needs_step_by_step_explanation') and state.needs_step_by_step_explanation:
        print(f"🔍 ACTION TAKEN: '{action}' while needs_step_by_step_explanation=True")

    # OLD COMPLETION LOGIC REMOVED: Now we route to explanation node instead of completing here
    # The extracted_question will trigger routing to the explanation node via should_continue_beta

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

    # ROUTE TO EXPLANATION NODE: If we have an extracted question, route to dedicated explanation
    if hasattr(state, 'extracted_question') and state.extracted_question:
        print(f"🎓 ROUTING TO EXPLANATION: Found extracted question - routing to explanation node")
        return "explain_question"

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


def _extract_question_from_analysis(full_analysis: str, problem_type: str) -> str:
    """Extract the actual question/problem from whiteboard analysis using spaCy + fallback"""

    # First, try spaCy approach for better extraction
    spacy_data = simple_spacy_extract(full_analysis)

    # Use spaCy to find the main sentence if available
    if spacy_data['main_sentence'] and len(spacy_data['main_sentence']) > 10:
        main_sentence = spacy_data['main_sentence']

        # If it has numbers and verbs, it's likely the problem
        if spacy_data['numbers'] and spacy_data['verbs']:
            print(f"🧠 SPACY EXTRACTED: Found main sentence with {len(spacy_data['numbers'])} numbers and {len(spacy_data['verbs'])} verbs")
            return main_sentence

    # Fallback to original logic for line-by-line analysis
    lines = full_analysis.split('\n')

    # Look for lines that contain the actual problem/equation
    question_indicators = [
        'equation:', 'problem:', 'solve:', 'find:', 'calculate:', 'what is',
        'determine:', 'evaluate:', 'simplify:', 'factor:', 'expand:',
        'balance:', 'reaction:', 'formula:', 'structure:', 'identify:'
    ]

    extracted_lines = []

    for line in lines:
        line_lower = line.lower().strip()

        # Skip empty lines and pure analysis comments
        if not line_lower or line_lower.startswith('analysis:') or line_lower.startswith('subject:'):
            continue

        # Look for actual mathematical expressions, equations, or problems
        if (any(indicator in line_lower for indicator in question_indicators) or
            any(char in line for char in ['=', '+', '-', '×', '÷', '²', '³']) or
            ('?' in line) or
            (problem_type == 'chemistry' and any(chem in line_lower for chem in ['h2o', 'co2', 'ch4', '→', '⇌'])) or
            (problem_type == 'physics' and any(phys in line_lower for phys in ['force', 'velocity', 'acceleration', 'energy']))):

            # Clean up the line and add it
            clean_line = line.strip()
            if clean_line and clean_line not in extracted_lines:
                extracted_lines.append(clean_line)

    # If we found specific problem content, use it
    if extracted_lines:
        return ' '.join(extracted_lines[:3])  # Take first 3 relevant lines

    # Use spaCy main sentence as final fallback if available
    if spacy_data['main_sentence']:
        return spacy_data['main_sentence']

    # Final fallback: use the topic or first substantial line
    topic = ''
    for line in lines:
        if len(line.strip()) > 10 and not line.lower().startswith(('analysis', 'subject', 'topic')):
            topic = line.strip()
            break

    return topic or f"Please explain the {problem_type} problem shown on the whiteboard"


def extract_whiteboard_text(state: ReActEducationalState) -> ReActEducationalState:
    """Node 1: Extract text/questions from whiteboard image using vision + spaCy"""

    print(f"📸 EXTRACT NODE: Starting whiteboard text extraction")

    # Initialize vision tool
    vision_tool = WhiteboardVisionTool(provider=state.llm_provider)

    # Check for binary image data (gRPC optimized)
    if hasattr(state, 'whiteboard_image_binary') and state.whiteboard_image_binary:
        print(f"🔍 EXTRACT NODE: Processing binary image data ({len(state.whiteboard_image_binary)} bytes)")
        result = vision_tool.analyze_whiteboard_binary(state.whiteboard_image_binary)

        if result["success"]:
            analysis = result["analysis"]

            # Extract clean question from the analysis
            full_analysis = analysis.get('full_analysis', '')
            problem_type = analysis.get('subject', 'general').lower()

            # Use spaCy + extraction logic to get clean question
            extracted_question = _extract_question_from_analysis(full_analysis, problem_type)

            # Store extraction results in state
            state.extracted_question = extracted_question
            state.subject = analysis.get('subject', 'general')
            state.topic = analysis.get('topic', '')
            state.problem_type = problem_type

            # Extract additional context using spaCy
            spacy_data = simple_spacy_extract(extracted_question)
            state.key_numbers = spacy_data.get('numbers', [])
            state.key_concepts = spacy_data.get('nouns', [])
            state.key_actions = spacy_data.get('verbs', [])

            # Clear image data to prevent reprocessing
            state.whiteboard_image_binary = None

            print(f"✅ EXTRACT NODE: Successfully extracted question: '{extracted_question[:100]}...'")
            print(f"📊 EXTRACT NODE: Subject={state.subject}, Numbers={len(state.key_numbers)}, Concepts={len(state.key_concepts)}")

        else:
            print(f"❌ EXTRACT NODE: Vision analysis failed: {result.get('error', 'Unknown error')}")
            state.final_response = f"I couldn't analyze the whiteboard image: {result.get('error', 'Unknown error')}"
            state.is_complete = True

    elif hasattr(state, 'whiteboard_image') and state.whiteboard_image:
        # Fallback to base64 image
        print(f"🔍 EXTRACT NODE: Processing base64 image data (fallback mode)")
        result = vision_tool.analyze_whiteboard(state.whiteboard_image)

        if result["success"]:
            analysis = result["analysis"]

            # Same extraction logic as binary
            full_analysis = analysis.get('full_analysis', '')
            problem_type = analysis.get('subject', 'general').lower()
            extracted_question = _extract_question_from_analysis(full_analysis, problem_type)

            state.extracted_question = extracted_question
            state.subject = analysis.get('subject', 'general')
            state.topic = analysis.get('topic', '')
            state.problem_type = problem_type

            spacy_data = simple_spacy_extract(extracted_question)
            state.key_numbers = spacy_data.get('numbers', [])
            state.key_concepts = spacy_data.get('nouns', [])
            state.key_actions = spacy_data.get('verbs', [])

            state.whiteboard_image = None

            print(f"✅ EXTRACT NODE: Successfully extracted (fallback): '{extracted_question[:100]}...'")

        else:
            print(f"❌ EXTRACT NODE: Fallback vision analysis failed: {result.get('error', 'Unknown error')}")
            state.final_response = f"I couldn't analyze the whiteboard image: {result.get('error', 'Unknown error')}"
            state.is_complete = True
    else:
        print(f"❌ EXTRACT NODE: No image data found in state")
        state.final_response = "No whiteboard image was provided for analysis."
        state.is_complete = True

    return state


def teacher_answer_node(state: ReActEducationalState) -> ReActEducationalState:
    """Node 2: Provide educational explanation as a teacher using LangChain templates"""

    if not state.extracted_question:
        print("⚠️ TEACHER NODE: No extracted question found")
        state.final_response = "I don't have a clear question to explain. Please try uploading your whiteboard again."
        state.is_complete = True
        return state

    print(f"🎓 TEACHER NODE: Providing educational explanation for: '{state.extracted_question[:100]}...'")

    # Get the LLM instance
    llm = ChatAnthropic(
        model="claude-3-7-sonnet-20250219",  # Updated to current model
        temperature=0.3,
        max_tokens=4096
    )

    # Create LangChain template with teacher persona
    messages = [
        ("system", "You are an expert {subject} teacher providing clear, step-by-step explanations. Your goal is to help students understand both the solution and the underlying concepts."),
        ("human", """
Question/Problem: {question}

Subject: {subject}
Topic: {topic}
Key Numbers: {numbers}
Key Concepts: {concepts}
Required Actions: {actions}

As an experienced teacher, please provide a comprehensive explanation that includes:

1. **Problem Understanding**: What is this problem asking?
2. **Concepts Review**: What key concepts are needed?
3. **Step-by-Step Solution**: Break down the solution process
4. **Final Answer**: Provide the clear final answer
5. **Teaching Tips**: Common mistakes to avoid or helpful insights

Make your explanation appropriate for a student learning {subject}. Be encouraging and educational.
        """)
    ]

    # Create prompt template and chain
    prompt_template = ChatPromptTemplate.from_messages(messages)
    chain = prompt_template | llm | StrOutputParser()

    try:
        # Invoke with extracted data
        explanation = chain.invoke({
            "question": state.extracted_question,
            "subject": state.subject or 'general studies',
            "topic": state.topic or 'problem solving',
            "numbers": ', '.join(state.key_numbers[:5]) if state.key_numbers else 'none identified',
            "concepts": ', '.join(state.key_concepts[:8]) if state.key_concepts else 'general concepts',
            "actions": ', '.join(state.key_actions[:5]) if state.key_actions else 'problem solving'
        })

        # Set the explanation as final response
        state.final_response = explanation
        state.is_complete = True

        print(f"✅ TEACHER NODE: Generated {len(explanation)} character educational explanation")

    except Exception as e:
        print(f"❌ TEACHER NODE ERROR: {str(e)}")
        state.final_response = f"I encountered an error while generating the explanation: {str(e)}"
        state.is_complete = True

    return state


def explain_question_node(state: ReActEducationalState) -> ReActEducationalState:
    """Dedicated node for providing step-by-step educational explanations using LangChain templates + spaCy"""

    if not state.extracted_question:
        print("⚠️ EXPLANATION NODE: No extracted question found")
        state.final_response = "I don't have a clear question to explain. Please try uploading your whiteboard again."
        state.is_complete = True
        return state

    print(f"🎓 EXPLANATION NODE: Providing step-by-step explanation for: '{state.extracted_question[:100]}...'")

    # Extract additional context using spaCy
    spacy_data = simple_spacy_extract(state.extracted_question)
    print(f"🧠 SPACY CONTEXT: Found {len(spacy_data['numbers'])} numbers, {len(spacy_data['nouns'])} key concepts, {len(spacy_data['verbs'])} actions")

    # Get the LLM instance
    llm = ChatAnthropic(
        model="claude-3-7-sonnet-20250219",  # Updated to current model
        temperature=0.3,
        max_tokens=4096
    )

    # Create LangChain template with state variables
    messages = [
        ("system", "You are an expert educator providing step-by-step explanations for {subject} problems."),
        ("human", """
Question/Problem: {question}

Subject: {subject}
Student Level: {level}
Learning Style: {learning_style}

Key Numbers Identified: {numbers}
Key Concepts: {concepts}
Actions Required: {actions}

Please provide a clear, educational step-by-step explanation that:
1. Breaks down the problem into manageable parts
2. Explains the concepts and principles involved
3. Shows each step of the solution process
4. Provides the final answer
5. Includes helpful tips or common mistakes to avoid

Focus on helping the student understand not just the answer, but the reasoning process.
Make your explanation appropriate for a {level} level {learning_style} learner.
        """)
    ]

    # Create prompt template and chain
    prompt_template = ChatPromptTemplate.from_messages(messages)
    chain = prompt_template | llm | StrOutputParser()

    try:
        # Invoke with state variables + spaCy data
        explanation = chain.invoke({
            "question": state.extracted_question,
            "subject": state.problem_type or 'General',
            "level": state.difficulty_level or 'intermediate',
            "learning_style": state.learning_style or 'visual',
            "numbers": ', '.join(spacy_data['numbers'][:5]) if spacy_data['numbers'] else 'None detected',
            "concepts": ', '.join(spacy_data['nouns'][:8]) if spacy_data['nouns'] else 'None detected',
            "actions": ', '.join(spacy_data['verbs'][:5]) if spacy_data['verbs'] else 'None detected'
        })

        # Set the explanation as final response
        state.final_response = explanation
        state.is_complete = True

        # Store in educational content
        if hasattr(state, 'final_educational_content'):
            state.final_educational_content = explanation

        print(f"✅ EXPLANATION COMPLETE: Generated {len(explanation)} character educational explanation using LangChain templates + spaCy data")

    except Exception as e:
        print(f"❌ EXPLANATION ERROR: {str(e)}")
        state.final_response = f"I encountered an error while generating the explanation: {str(e)}"
        state.is_complete = True

    return state


def router_node(state: ReActEducationalState) -> ReActEducationalState:
    """Router node: decides between whiteboard workflow or agent workflow"""

    # Check if this is a whiteboard analysis request
    has_image = (hasattr(state, 'whiteboard_image_binary') and state.whiteboard_image_binary) or \
                (hasattr(state, 'whiteboard_image') and state.whiteboard_image)

    if has_image:
        print(f"🔀 ROUTER: Image detected, routing to whiteboard workflow")
        state.workflow_path = "whiteboard"
    else:
        print(f"🔀 ROUTER: No image, routing to agent workflow for navigation/chat")
        state.workflow_path = "agent"

    return state


def should_continue_router(state: ReActEducationalState) -> str:
    """Conditional routing based on workflow path"""
    return state.workflow_path


def create_beta_educational_graph():
    """Create the LangGraph workflow with router and two-node whiteboard workflow"""
    workflow = StateGraph(ReActEducationalState)

    # Add all nodes
    workflow.add_node("router", router_node)
    workflow.add_node("extract_whiteboard_text", extract_whiteboard_text)
    workflow.add_node("teacher_answer_node", teacher_answer_node)
    workflow.add_node("beta_agent", beta_react_step)
    workflow.add_node("explain_question", explain_question_node)  # Keep for legacy support

    # Start with router
    workflow.add_edge(START, "router")

    # Conditional edges from router
    workflow.add_conditional_edges(
        "router",
        should_continue_router,
        {
            "whiteboard": "extract_whiteboard_text",  # Whiteboard workflow path
            "agent": "beta_agent"  # Agent workflow path
        }
    )

    # Whiteboard workflow: extract → teacher → end
    workflow.add_edge("extract_whiteboard_text", "teacher_answer_node")
    workflow.add_edge("teacher_answer_node", END)

    # Agent workflow: agent loop with legacy explanation support
    workflow.add_conditional_edges(
        "beta_agent",
        should_continue_beta,
        {
            "beta_agent": "beta_agent",
            "explain_question": "explain_question",  # Legacy support
            END: END
        }
    )
    workflow.add_edge("explain_question", END)

    # Compile with memory
    memory = MemorySaver()
    return workflow.compile(checkpointer=memory)


# Create the compiled beta graph
beta_educational_graph = create_beta_educational_graph()