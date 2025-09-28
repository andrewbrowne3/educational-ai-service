"""
Enhanced ReAct Agent for Educational AI Service
Incorporates sophisticated reasoning patterns from blog ReAct framework
while preserving all existing gRPC and educational functionality
"""
import re
from typing import Dict, Any, Tuple, Optional
from langchain_core.prompts import ChatPromptTemplate
from langchain_anthropic import ChatAnthropic
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver

from app.state import ReActEducationalState
from app.tools.vision_tools import WhiteboardVisionTool
from app.agents.react_agent import NAVIGATION_ROUTES, get_route_category, execute_navigation


def get_llm(provider: str = "anthropic", model: Optional[str] = None, temperature: float = 0.7):
    """Get LLM instance based on provider (preserving existing functionality)"""
    if provider == "anthropic":
        return ChatAnthropic(
            model=model or "claude-3-7-sonnet-20250219",
            temperature=temperature
        )
    elif provider == "openai":
        return ChatOpenAI(
            model=model or "gpt-4o",
            temperature=temperature
        )
    else:
        # Default to Anthropic
        return ChatAnthropic(
            model="claude-3-7-sonnet-20250219",
            temperature=temperature
        )


# Enhanced ReAct template inspired by blog framework
enhanced_educational_template = ChatPromptTemplate.from_messages([
    ("system", """You are an expert educational AI assistant using the ReAct (Reasoning and Acting) framework.

EDUCATIONAL CONTEXT:
Subject: {subject}
Grade Level: {grade_level}  
Learning Objective: {learning_objective}
Reasoning Depth: {reasoning_depth} (1=basic, 5=expert level)

AVAILABLE ACTIONS:
- RESEARCH_CONCEPT: Deep dive research into educational concepts
- EXPLAIN_STEP_BY_STEP: Break down complex concepts into learning steps
- GENERATE_EXAMPLES: Create relevant examples and analogies
- SOLVE_PROBLEM: Work through mathematical or scientific problems
- ASSESS_UNDERSTANDING: Check comprehension and create practice questions
- CALCULATE: Perform mathematical calculations
- NAVIGATE: Suggest platform sections for hands-on practice
- VISION_ANALYZE: Analyze whiteboard images or diagrams
- COMPILE_EXPLANATION: Combine all learning components into final explanation
- FINISH: Complete the educational process

**CRITICAL POST-ANALYSIS LOGIC:**
After using VISION_ANALYZE and receiving an observation:
- If observation contains a MATH PROBLEM (equations, calculations, numbers) → Use SOLVE_PROBLEM action to solve it
- If observation contains a QUESTION → Use EXPLAIN_STEP_BY_STEP action to answer it
- If observation shows COMPLETE SOLUTION → Use FINISH action immediately
- If observation shows CHEMICAL STRUCTURE → Use appropriate action or FINISH
- DO NOT repeat VISION_ANALYZE - move to the next logical step based on what you found

**Example Flow:**
1. Thought: "I need to analyze the whiteboard image"
2. Action: VISION_ANALYZE
3. Observation: "I can see a math problem on the whiteboard"
4. Thought: "Now I can see the problem, I should solve it step by step"
5. Action: SOLVE_PROBLEM
6. Action Input: "[the actual problem from the whiteboard]"

Your task is to provide comprehensive educational assistance through step-by-step reasoning.

FORMAT YOUR RESPONSE AS:
Thought: [Your educational reasoning and analysis]
Action: [Chosen action from available list]
Action Input: [Specific input for the action]

Focus on clear explanations, building understanding progressively, and connecting concepts to real-world applications."""),
    ("human", """Student Query: {query}

Previous Educational Context:
{context}

Current Progress: {progress}

Please reason through this educational challenge step by step.""")
])


def generate_enhanced_react_step(
    state: ReActEducationalState,
    context: str,
    progress_message: str,
    llm
) -> Tuple[str, str, str]:
    """Generate enhanced ReAct step with educational focus"""
    
    # Extract reasoning depth and subject context
    reasoning_depth = state.reasoning_depth
    subject = state.subject or "general"
    grade_level = state.grade_level or "general"
    learning_objective = state.learning_objective or f"Understand {state.topic or state.query}"
    
    # Create the chain
    chain = enhanced_educational_template | llm
    
    # Invoke with educational context
    response = chain.invoke({
        "query": state.query,
        "subject": subject,
        "grade_level": grade_level,
        "learning_objective": learning_objective,
        "reasoning_depth": reasoning_depth,
        "context": context,
        "progress": progress_message
    })
    
    response_text = response.content if hasattr(response, 'content') else str(response)
    
    # Parse ReAct response
    return parse_enhanced_react_response(response_text)


def parse_enhanced_react_response(response: str) -> Tuple[str, str, str]:
    """Parse enhanced ReAct formatted response into components"""
    thought_match = re.search(r'Thought:\s*(.*?)(?=Action:|$)', response, re.DOTALL)
    action_match = re.search(r'Action:\s*(.*?)(?=Action Input:|$)', response, re.DOTALL)
    input_match = re.search(r'Action Input:\s*(.*?)(?=\n|$)', response, re.DOTALL)
    
    thought = thought_match.group(1).strip() if thought_match else "Analyzing the educational requirements..."
    action = action_match.group(1).strip() if action_match else "RESEARCH_CONCEPT"
    action_input = input_match.group(1).strip() if input_match else state.query
    
    return thought, action, action_input


def execute_enhanced_educational_action(
    state: ReActEducationalState, 
    action: str, 
    action_input: str, 
    llm
) -> str:
    """Execute enhanced educational actions (preserving existing + adding new)"""
    
    if action == "RESEARCH_CONCEPT":
        # Deep concept research with educational focus
        research_prompt = f"""
        Research the educational concept: {action_input}
        
        Context: {state.subject} for {state.grade_level} level
        Focus on:
        - Core principles and definitions
        - Common misconceptions students have
        - Prerequisites and foundational knowledge
        - Real-world applications and examples
        - Connection to broader educational topics
        
        Provide comprehensive research findings suitable for teaching.
        """
        
        research_result = llm.invoke(research_prompt)
        research_content = research_result.content if hasattr(research_result, 'content') else str(research_result)
        
        # Store research data
        state.research_data.append({
            "concept": action_input,
            "research": research_content,
            "timestamp": state.current_step
        })
        
        return f"Research completed on {action_input}:\n{research_content}"
    
    elif action == "EXPLAIN_STEP_BY_STEP":
        # Detailed step-by-step explanations
        explanation_prompt = f"""
        Create a detailed step-by-step explanation for: {action_input}
        
        Educational Context:
        - Subject: {state.subject}
        - Grade Level: {state.grade_level}
        - Reasoning Depth: {state.reasoning_depth}/5
        
        Structure your explanation as:
        1. Overview and learning objectives
        2. Prerequisites (what students should know first)
        3. Step-by-step breakdown with clear reasoning
        4. Common mistakes to avoid
        5. Practice suggestions
        6. Connection to next concepts
        
        Make it educational and progressive.
        """
        
        explanation_result = llm.invoke(explanation_prompt)
        explanation_content = explanation_result.content if hasattr(explanation_result, 'content') else str(explanation_result)
        
        # Store explanation
        state.concept_explanations.append({
            "topic": action_input,
            "explanation": explanation_content,
            "depth": state.reasoning_depth,
            "step": state.current_step
        })
        
        return f"Step-by-step explanation created for {action_input}:\n{explanation_content}"
    
    elif action == "GENERATE_EXAMPLES":
        # Generate educational examples and analogies
        examples_prompt = f"""
        Generate educational examples and analogies for: {action_input}
        
        Context: {state.subject} at {state.grade_level} level
        
        Create:
        - 3 concrete examples with explanations
        - 2 helpful analogies or metaphors
        - 1 real-world application scenario
        - Visual description suggestions
        
        Make examples relatable and progressive in difficulty.
        """
        
        examples_result = llm.invoke(examples_prompt)
        examples_content = examples_result.content if hasattr(examples_result, 'content') else str(examples_result)
        
        # Store examples
        state.generated_examples.append({
            "concept": action_input,
            "examples": examples_content,
            "step": state.current_step
        })
        
        return f"Examples generated for {action_input}:\n{examples_content}"
    
    elif action == "SOLVE_PROBLEM":
        # Detailed problem solving with educational reasoning
        problem_prompt = f"""
        Solve this problem with complete educational reasoning: {action_input}
        
        Context: {state.subject} for {state.grade_level}
        
        Provide:
        1. Problem analysis and what approach to use
        2. Step-by-step solution with reasoning for each step
        3. Verification of the answer
        4. Alternative solution methods if applicable
        5. Common errors students make on similar problems
        6. Practice problem suggestions
        
        Show your mathematical/scientific reasoning clearly.
        """
        
        solution_result = llm.invoke(problem_prompt)
        solution_content = solution_result.content if hasattr(solution_result, 'content') else str(solution_result)
        
        # Store solution
        state.step_by_step_solutions.append({
            "problem": action_input,
            "solution": solution_content,
            "step": state.current_step
        })
        
        return f"Problem solved with detailed reasoning:\n{solution_content}"
    
    elif action == "ASSESS_UNDERSTANDING":
        # Create assessment questions and check comprehension
        assessment_prompt = f"""
        Create understanding assessment for: {action_input}
        
        Based on the educational content covered so far:
        Subject: {state.subject}
        Grade: {state.grade_level}
        
        Generate:
        - 3 conceptual understanding questions
        - 2 application problems
        - 1 critical thinking challenge
        - Answer key with explanations
        - Difficulty indicators (beginner/intermediate/advanced)
        
        Focus on checking deep understanding, not just memorization.
        """
        
        assessment_result = llm.invoke(assessment_prompt)
        assessment_content = assessment_result.content if hasattr(assessment_result, 'content') else str(assessment_result)
        
        # Store assessment
        state.understanding_assessment.append({
            "topic": action_input,
            "assessment": assessment_content,
            "step": state.current_step
        })
        
        return f"Understanding assessment created:\n{assessment_content}"
    
    elif action == "COMPILE_EXPLANATION":
        # Compile all learning components into comprehensive explanation
        compile_prompt = f"""
        Compile a comprehensive educational explanation using all the research, explanations, examples, and solutions gathered.
        
        Learning Journey for: {state.query}
        Subject: {state.subject}
        Grade Level: {state.grade_level}
        
        Available Content:
        - Research Data: {len(state.research_data)} items
        - Concept Explanations: {len(state.concept_explanations)} items  
        - Generated Examples: {len(state.generated_examples)} items
        - Step-by-Step Solutions: {len(state.step_by_step_solutions)} items
        - Understanding Assessments: {len(state.understanding_assessment)} items
        
        Create a cohesive, well-structured educational response that:
        1. Introduces the topic clearly
        2. Builds understanding progressively
        3. Includes concrete examples
        4. Shows problem-solving approaches
        5. Provides practice opportunities
        6. Connects to broader concepts
        
        Make it comprehensive yet accessible for the target grade level.
        """
        
        compilation_result = llm.invoke(compile_prompt)
        compiled_content = compilation_result.content if hasattr(compilation_result, 'content') else str(compilation_result)
        
        # Store compiled explanation
        state.compiled_explanation = compiled_content
        state.final_educational_content = compiled_content
        state.learning_path_complete = True
        
        return f"Comprehensive educational explanation compiled:\n{compiled_content}"
    
    # Preserve existing actions
    elif action == "VISION_ANALYZE":
        # Use existing vision analysis tool
        if state.whiteboard_image or state.whiteboard_image_binary:
            vision_tool = WhiteboardVisionTool()
            
            # Use binary data if available (gRPC), otherwise base64 (WebSocket)
            if state.whiteboard_image_binary:
                result = vision_tool.analyze_whiteboard_binary(
                    query=action_input,
                    image_data=state.whiteboard_image_binary,
                    subject=state.subject,
                    grade_level=state.grade_level
                )
            else:
                result = vision_tool.analyze_whiteboard(
                    query=action_input,
                    image_data=state.whiteboard_image,
                    subject=state.subject,
                    grade_level=state.grade_level
                )
            
            # Store vision analysis
            state.vision_analysis = result

            response = f"Vision analysis completed:\n{result.get('full_analysis', 'Analysis complete')}"

            # AUTO-COMPLETE: If vision analysis directly answers the user's query, finish immediately
            if result.get('full_analysis'):
                # Check if this analysis likely answers the user's question
                query_lower = state.query.lower()

                # Complete for direct analysis requests
                completion_indicators = [
                    'analyze', 'what is on', 'what does', 'solve', 'calculate', 'explain',
                    'show me', 'tell me about', 'what are', 'identify', 'describe'
                ]

                if any(indicator in query_lower for indicator in completion_indicators):
                    print(f"🔍 VISION ANALYSIS COMPLETE: Query '{state.query}' answered by analysis - FINISHING")
                    state.is_complete = True
                    state.learning_path_complete = True
                    if hasattr(state, 'final_response'):
                        state.final_response = response
                    if hasattr(state, 'final_educational_content'):
                        state.final_educational_content = response

            return response
        else:
            return "No whiteboard image provided for analysis"
    
    elif action == "NAVIGATE":
        # Use existing navigation system
        nav_result = execute_navigation(action_input)
        if nav_result["success"]:
            state.navigation_target = nav_result["route"]
            state.navigation_context = {
                "friendly_name": nav_result.get("friendly_name", ""),
                "category": nav_result.get("category", ""),
                "description": nav_result.get("message", "")
            }
            return f"Navigation suggestion: {nav_result['message']}"
        else:
            return f"Navigation failed: {nav_result['message']}"
    
    elif action == "CALCULATE":
        # Enhanced calculation with educational context
        calc_prompt = f"""
        Perform this calculation with educational explanation: {action_input}
        
        Context: {state.subject} for {state.grade_level}
        
        Provide:
        1. The calculation setup and approach
        2. Step-by-step computation
        3. Final answer with appropriate units/precision
        4. Explanation of the mathematical concepts used
        5. Real-world interpretation if applicable
        """
        
        calc_result = llm.invoke(calc_prompt)
        calc_content = calc_result.content if hasattr(calc_result, 'content') else str(calc_result)
        
        state.calculations.append(calc_content)
        return f"Calculation completed:\n{calc_content}"
    
    elif action == "FINISH":
        # Complete the educational process
        state.is_complete = True
        
        # Use compiled explanation as final response if available
        if state.compiled_explanation:
            state.final_response = state.compiled_explanation
        else:
            # Create final summary
            summary_prompt = f"""
            Provide a final educational summary for the student query: {state.query}
            
            Context: {state.subject} at {state.grade_level} level
            
            Summarize the key learning points and next steps for the student.
            """
            
            summary_result = llm.invoke(summary_prompt)
            summary_content = summary_result.content if hasattr(summary_result, 'content') else str(summary_result)
            state.final_response = summary_content
        
        return f"Educational process completed. Final response prepared."
    
    else:
        return f"Unknown action: {action}. Available actions: RESEARCH_CONCEPT, EXPLAIN_STEP_BY_STEP, GENERATE_EXAMPLES, SOLVE_PROBLEM, ASSESS_UNDERSTANDING, CALCULATE, NAVIGATE, VISION_ANALYZE, COMPILE_EXPLANATION, FINISH"


def enhanced_react_agent(state: ReActEducationalState) -> ReActEducationalState:
    """Enhanced ReAct agent with sophisticated educational reasoning"""
    
    # Get LLM instance
    llm = get_llm(state.llm_provider, state.model_name, state.temperature)
    
    # Build comprehensive context from previous steps
    context = build_enhanced_educational_context(state)
    
    # Generate progress message
    progress_message = generate_educational_progress_message(state)
    
    # Generate the next ReAct step
    thought, action, action_input = generate_enhanced_react_step(
        state, context, progress_message, llm
    )
    
    # Execute the action
    observation = execute_enhanced_educational_action(state, action, action_input, llm)
    
    # Update state with enhanced tracking
    state.current_step += 1
    state.current_action = action
    state.action_history.append(action)
    
    # Store in react_trace
    state.react_trace.append({
        "step": state.current_step,
        "thought": thought,
        "action": action,
        "action_input": action_input,
        "observation": observation
    })
    
    # Store in learning_steps for educational progression
    state.learning_steps.append({
        "step": state.current_step,
        "action": action,
        "content": observation,
        "educational_focus": action_input
    })
    
    # Check completion conditions
    if (action == "FINISH" or 
        state.current_step >= state.max_steps or 
        state.learning_path_complete):
        state.is_complete = True
        
        # Ensure final response is set
        if not state.final_response and state.compiled_explanation:
            state.final_response = state.compiled_explanation
        elif not state.final_response:
            state.final_response = "Educational analysis completed with step-by-step reasoning."
    
    return state


def build_enhanced_educational_context(state: ReActEducationalState) -> str:
    """Build comprehensive educational context from all previous steps"""
    if not state.react_trace:
        return "This is the first step. Begin by understanding the educational requirements."
    
    context_parts = []
    
    # Recent reasoning trace
    if state.react_trace:
        context_parts.append("RECENT EDUCATIONAL REASONING:")
        for step in state.react_trace[-3:]:  # Last 3 steps
            context_parts.append(f"Step {step['step']}: {step['action']} - {step['thought'][:200]}...")
    
    # Educational content collected
    if state.research_data:
        context_parts.append(f"RESEARCH COMPLETED: {len(state.research_data)} concepts researched")
    
    if state.concept_explanations:
        context_parts.append(f"EXPLANATIONS CREATED: {len(state.concept_explanations)} detailed explanations")
    
    if state.generated_examples:
        context_parts.append(f"EXAMPLES GENERATED: {len(state.generated_examples)} sets of examples")
    
    if state.step_by_step_solutions:
        context_parts.append(f"PROBLEMS SOLVED: {len(state.step_by_step_solutions)} detailed solutions")
    
    if state.understanding_assessment:
        context_parts.append(f"ASSESSMENTS CREATED: {len(state.understanding_assessment)} understanding checks")
    
    # Vision analysis if available
    if state.vision_analysis:
        context_parts.append(f"VISUAL ANALYSIS: Whiteboard content analyzed for {state.vision_analysis.get('subject', 'educational content')}")
    
    # Navigation suggestions
    if state.navigation_target:
        context_parts.append(f"PLATFORM NAVIGATION: Suggested {state.navigation_target} for hands-on practice")
    
    return "\n".join(context_parts) if context_parts else "Educational context building in progress."


def generate_educational_progress_message(state: ReActEducationalState) -> str:
    """Generate progress message for educational workflow"""
    if state.current_step == 0:
        return f"Starting educational assistance for: {state.query}"
    
    total_content = (len(state.research_data) + len(state.concept_explanations) + 
                    len(state.generated_examples) + len(state.step_by_step_solutions))
    
    if total_content == 0:
        return f"Step {state.current_step}: Beginning research and analysis phase"
    elif total_content < 3:
        return f"Step {state.current_step}: Building foundational understanding ({total_content} components ready)"
    elif total_content < 5:
        return f"Step {state.current_step}: Developing comprehensive explanation ({total_content} components ready)"
    elif not state.compiled_explanation:
        return f"Step {state.current_step}: Ready to compile comprehensive educational response"
    else:
        return f"Step {state.current_step}: Educational explanation complete, providing final guidance"


def should_continue_enhanced(state: ReActEducationalState) -> str:
    """Determine if enhanced ReAct loop should continue"""
    # Force completion if near max steps
    if state.current_step >= state.max_steps - 5:
        state.is_complete = True
        return END
    
    if state.is_complete or state.current_step >= state.max_steps:
        return END
    
    return "enhanced_react_agent"


# Create enhanced educational graph
def create_enhanced_educational_graph():
    """Create enhanced educational graph with sophisticated reasoning"""
    workflow = StateGraph(ReActEducationalState)
    
    # Add the enhanced ReAct agent node
    workflow.add_node("enhanced_react_agent", enhanced_react_agent)
    
    # Set up the flow
    workflow.add_edge(START, "enhanced_react_agent")
    workflow.add_conditional_edges(
        "enhanced_react_agent",
        should_continue_enhanced,
        {
            "enhanced_react_agent": "enhanced_react_agent",  # Continue the loop
            END: END  # End the workflow
        }
    )
    
    # Compile with memory saver for state persistence
    checkpointer = MemorySaver()
    return workflow.compile(checkpointer=checkpointer)


# Create the enhanced graph instance
enhanced_educational_graph = create_enhanced_educational_graph()