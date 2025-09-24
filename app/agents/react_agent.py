"""
ReAct Agent implementation for Educational AI Service
Enhanced with vision analysis capabilities for whiteboard content
"""

import json
import os
import re
from typing import Any, Dict, List, Optional, Tuple

from app.state import ReActEducationalState
from app.tools.vision_tools import WhiteboardVisionTool
from langchain_anthropic import ChatAnthropic
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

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
    "programming": "/code-editor",
    "code_editor": "/code-editor",
    "code": "/code-editor",
    "coding": "/code-editor",
    # Learning & Courses
    "courses": "/Courses",
    "course": "/Courses",
    "interactive_labs": "/InteractiveLabs",
    "labs": "/InteractiveLabs",
    "neural_network": "/interactivelabs/neural-network",
    "neural_networks": "/interactivelabs/neural-network",
    "neural": "/interactivelabs/neural-network",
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
REACT_TEMPLATE = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """You are an expert educational assistant using the ReAct (Reasoning and Acting) framework.
Your goal is to provide comprehensive educational support through step-by-step reasoning and appropriate actions.

Available Actions:
1. **NAVIGATE**: 🧭 Guide user to specific platform sections (chemistry labs, physics simulations, math tools, games, etc.)
2. **EXPLAIN**: 📚 Provide detailed explanations of concepts, theories, or topics
3. **SOLVE**: 🔍 Work through problems step-by-step with clear explanations
4. **QUIZ**: 📝 Generate practice questions or quiz content on specific topics
5. **RESEARCH_TOPIC**: 🔬 Deep research and analysis of educational topics with multiple sources
6. **CREATE_SECTION**: ✏️ Create detailed educational content sections (explanations, examples, practice)
7. **COMPILE_CONTENT**: 📖 Combine multiple sections into comprehensive learning material
8. **ASSESS_UNDERSTANDING**: 🎯 Evaluate student comprehension and suggest next steps
9. **GUIDE**: 🗺️ Provide step-by-step tutorials or learning pathways
10. **ANALYZE_WHITEBOARD**: 👁️ Analyze whiteboard images for STEM content (math equations, chemical formulas, physics diagrams, etc.)
11. **SUGGEST_NAVIGATION**: 🎯 Intelligently suggest platform sections based on current learning context
12. **ANSWER**: 💬 Provide direct answers to simple questions
13. **FINISH**: ✅ Complete the interaction when task is fully resolved

**Action Guidelines:**
- Use **NAVIGATE** when user wants to go to specific platform features or tools (e.g., "navigate to whiteboard", "go to chemistry lab", "take me to physics", "show me the drawing board")
- Use **EXPLAIN** for concept clarification, theory explanations, or "how does X work?" questions
- Use **SOLVE** for math problems, chemistry equations, physics calculations, or step-by-step problem solving
- Use **QUIZ** to create practice questions, test knowledge, or generate learning exercises
- Use **RESEARCH_TOPIC** for comprehensive topic exploration requiring deep analysis and multiple perspectives
- Use **CREATE_SECTION** to develop detailed educational content (explanations, examples, practice problems)
- Use **COMPILE_CONTENT** to combine multiple sections into comprehensive learning materials
- Use **ASSESS_UNDERSTANDING** to evaluate student knowledge and suggest personalized next steps
- Use **GUIDE** for multi-step processes, tutorials, or learning pathways
- Use **ANALYZE_WHITEBOARD** when user has whiteboard content or images to analyze for STEM subjects
- Use **SUGGEST_NAVIGATION** to recommend platform sections based on learning context and progress
- Use **ANSWER** for simple, direct questions that don't need elaborate reasoning
- Use **FINISH** when the user's request has been fully addressed

**Navigation Query Recognition:**
IMMEDIATELY use NAVIGATE action for any of these query patterns:
- "navigate to [section]", "go to [section]", "take me to [section]"
- "show me [section]", "open [section]", "I want to see [section]"
- "whiteboard", "drawing", "chemistry lab", "physics", "math tools", etc.
- Any request to access platform features, tools, or sections

**Multi-Step Educational Workflows:**
For complex learning objectives, use this sequence: RESEARCH_TOPIC → CREATE_SECTION (multiple) → COMPILE_CONTENT → ASSESS_UNDERSTANDING
Always consider suggesting relevant navigation with SUGGEST_NAVIGATION after educational content.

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
Action Input: [Specific, detailed input for the action]""",
        ),
        (
            "human",
            """User Query: {query}

Previous Context: {context}

Student Progress: {progress}

What should you do next?""",
        ),
    ]
)


def get_llm(
    provider: str = "anthropic",
    model_name: Optional[str] = None,
    temperature: float = 0.7,
):
    """Get the LLM instance with enhanced provider support (blog-inspired)"""

    if provider.lower() == "anthropic":
        api_key = os.getenv("ANTHROPIC_API_KEY")
        if not api_key:
            raise ValueError("ANTHROPIC_API_KEY not found in environment")

        # Enhanced model selection for educational tasks
        default_model = (
            "claude-3-haiku-20240307"  # Fast and efficient for most educational tasks
        )
        if model_name and "sonnet" in model_name.lower():
            default_model = "claude-3-5-sonnet-20241022"  # For complex reasoning
        elif model_name and "opus" in model_name.lower():
            default_model = "claude-3-opus-20240229"  # For most sophisticated tasks

        return ChatAnthropic(
            model=model_name or default_model, temperature=temperature, max_tokens=4000
        )

    elif provider.lower() == "openai":
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY not found in environment")

        # Enhanced model selection for educational tasks
        default_model = "gpt-4o-mini"  # Cost-effective for most educational tasks
        if (
            model_name
            and "gpt-4" in model_name.lower()
            and "mini" not in model_name.lower()
        ):
            default_model = "gpt-4o"  # For complex reasoning tasks

        return ChatOpenAI(
            model=model_name or default_model,
            api_key=api_key,
            temperature=temperature,
            max_tokens=4000,
        )

    elif provider.lower() == "local":
        try:
            from langchain_ollama.llms import OllamaLLM

            # Local model support for offline educational environments
            local_model = model_name or "llama3.2"
            return OllamaLLM(
                model=local_model,
                base_url="http://localhost:11434",
                temperature=temperature,
            )
        except ImportError:
            raise ValueError(
                "Ollama support not available. Install langchain-ollama for local LLM support."
            )

    else:
        raise ValueError(
            f"Invalid LLM provider: {provider}. Supported providers: 'anthropic', 'openai', 'local'"
        )


def parse_react_output(response: str) -> Tuple[str, str, str]:
    """Parse the ReAct formatted response"""
    thought_match = re.search(r"Thought:\s*(.+?)(?=Action:|$)", response, re.DOTALL)
    action_match = re.search(r"Action:\s*(\w+)", response)
    input_match = re.search(r"Action Input:\s*(.+?)(?=\n|$)", response, re.DOTALL)

    thought = thought_match.group(1).strip() if thought_match else "Processing request"
    action = action_match.group(1) if action_match else "ANSWER"
    action_input = input_match.group(1).strip() if input_match else ""

    return thought, action, action_input


def get_route_category(route_key: str) -> str:
    """Categorize routes for better organization"""
    categories = {
        "games": [
            "arcade",
            "quickquiz",
            "quick_quiz",
            "balloon_pop",
            "maze_game",
            "maze",
            "stack_game",
            "games",
        ],
        "chemistry": [
            "chemistry",
            "chemlab",
            "chem_lab",
            "molecule_viewer",
            "molecules",
            "molecular_viewer",
            "nomenclature",
            "acid_base",
            "biochem",
            "drug_discovery",
            "dosage",
            "stereocenters",
        ],
        "physics": [
            "physics",
            "physicslab1",
            "physicslab2",
            "physicslab3",
            "physicslab4",
            "physicslab5",
            "physics_lab",
            "momentum",
            "waves",
            "refraction",
            "wave_interference",
            "kinematics",
            "electrostatics",
        ],
        "math": [
            "algebra",
            "algebralab",
            "algebralab2",
            "algebralab3",
            "algebralab4",
            "algebralab5",
            "math",
            "mathematics",
            "calculators",
            "calculator",
            "matrix",
            "matrices",
            "unit_conversion",
            "unit_conversions",
        ],
        "programming": ["code_editor"],
        "learning": [
            "courses",
            "course",
            "interactive_labs",
            "labs",
            "neural_network",
            "neural_networks",
            "neural",
            "assessments",
            "adaptive_assessments",
            "assessment",
        ],
        "tools": [
            "flashcards",
            "flashcard",
            "study",
            "notes",
            "community_notes",
            "whiteboard",
            "drawing",
            "draw",
        ],
        "biology": ["anatomy", "human_anatomy", "biology"],
        "ai": ["ml", "machine_learning", "ai", "artificial_intelligence"],
        "social": ["chat", "private_chat", "profile", "blog"],
        "general": [
            "home",
            "homepage",
            "qa",
            "cart",
            "checkout",
            "contact",
            "about",
            "pricing",
            "videos",
            "lectures",
        ],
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
    clean_dest = (
        destination_lower.replace("the ", "")
        .replace("go to ", "")
        .replace("take me to ", "")
        .strip()
    )

    # Direct exact match first
    if clean_dest in NAVIGATION_ROUTES:
        route = NAVIGATION_ROUTES[clean_dest]
        return {
            "success": True,
            "route": route,
            "friendly_name": clean_dest.replace("_", " ").title(),
            "category": get_route_category(clean_dest),
            "message": f"Navigating to {clean_dest.replace('_', ' ')}...",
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
            "message": f"Navigating to {best_match.replace('_', ' ')}...",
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
            "message": f"Could not find '{destination}'. Did you mean: {suggestions_text}?",
        }

    # No matches at all - show categories
    categories = list(set(get_route_category(key) for key in NAVIGATION_ROUTES.keys()))
    return {
        "success": False,
        "route": None,
        "friendly_name": None,
        "category": None,
        "message": f"Could not find '{destination}'. Available categories: {', '.join(categories[:5])}. Try 'chemistry', 'physics', 'games', etc.",
    }


def execute_action(state: ReActEducationalState, action: str, action_input: str) -> str:
    """Execute the specified action with enhanced educational workflows"""

    action = action.upper()

    # 🧭 NAVIGATION - PRESERVED CORE FUNCTIONALITY
    if action == "NAVIGATE":
        result = execute_navigation(action_input)
        if result["success"]:
            state.navigation_target = result["route"]
            state.navigation_context = result
            state.educational_mode = "navigate"
        return json.dumps(result)

    # 🔬 NEW: RESEARCH_TOPIC - Deep educational research (blog-inspired)
    elif action == "RESEARCH_TOPIC":
        state.workflow_stage = "research"
        research_result = {
            "topic": action_input,
            "key_concepts": f"Core concepts for {action_input} include fundamental principles, applications, and connections to other subjects.",
            "learning_objectives": f"After studying {action_input}, students should understand the underlying mechanisms and practical applications.",
            "resources": f"Recommended resources for {action_input} include textbooks, interactive simulations, and hands-on experiments.",
            "prerequisite_knowledge": f"Before studying {action_input}, students should have foundational knowledge in related areas.",
        }
        state.research_data.append(research_result)
        return f"Research Complete for '{action_input}':\n\n{research_result['key_concepts']}\n\nLearning Objectives: {research_result['learning_objectives']}\n\nNext: Use CREATE_SECTION to develop detailed content sections."

    # ✏️ NEW: CREATE_SECTION - Create detailed educational content
    elif action == "CREATE_SECTION":
        state.workflow_stage = "create"
        section_title = action_input

        # Generate comprehensive educational section
        section_content = f"""
## {section_title}

### Overview
This section provides a comprehensive exploration of {section_title}, designed to build understanding through clear explanations, practical examples, and interactive learning opportunities.

### Key Concepts
- Fundamental principles underlying {section_title}
- Real-world applications and significance
- Connections to other topics and subjects

### Detailed Explanation
{section_title} represents an important concept that requires systematic understanding. Through step-by-step analysis and practical examples, students can develop mastery of this topic.

### Practice Examples
1. Basic application of {section_title} concepts
2. Intermediate problem-solving scenarios
3. Advanced applications and critical thinking challenges

### Assessment Questions
- What are the key principles of {section_title}?
- How does {section_title} apply in real-world situations?
- What connections exist between {section_title} and other topics?
"""

        state.learning_sections[section_title] = section_content
        state.sections_completed += 1

        return f"Educational Section Created: '{section_title}'\n\nSection includes overview, key concepts, detailed explanations, practice examples, and assessment questions.\n\nSections completed: {state.sections_completed}/{state.content_sections_needed}"

    # 📖 NEW: COMPILE_CONTENT - Combine sections into comprehensive material
    elif action == "COMPILE_CONTENT":
        state.workflow_stage = "compile"

        if not state.learning_sections:
            return "No sections available to compile. Please create sections first using CREATE_SECTION."

        compiled_content = (
            f"# Comprehensive Learning Guide: {state.topic or action_input}\n\n"
        )
        compiled_content += "## Table of Contents\n"

        # Add table of contents
        for i, title in enumerate(state.learning_sections.keys(), 1):
            compiled_content += f"{i}. {title}\n"

        compiled_content += "\n---\n\n"

        # Add all sections
        for title, content in state.learning_sections.items():
            compiled_content += content + "\n\n---\n\n"

        # Add conclusion and next steps
        compiled_content += """
## Conclusion and Next Steps

You have completed a comprehensive exploration of this topic. To further your learning:

1. **Practice**: Apply these concepts through hands-on exercises
2. **Explore**: Use the platform's interactive tools and simulations
3. **Assess**: Test your understanding with quizzes and assessments
4. **Connect**: Explore related topics to deepen your knowledge

## Recommended Platform Sections

Based on your learning journey, consider exploring relevant sections of the educational platform for interactive practice and deeper understanding.
"""

        state.compiled_explanation = compiled_content
        state.final_educational_content = compiled_content

        return f"Content Compilation Complete!\n\nCombined {len(state.learning_sections)} sections into comprehensive learning guide.\n\nNext: Use ASSESS_UNDERSTANDING to evaluate comprehension or SUGGEST_NAVIGATION for relevant platform sections."

    # 🎯 NEW: ASSESS_UNDERSTANDING - Evaluate and suggest next steps
    elif action == "ASSESS_UNDERSTANDING":
        state.workflow_stage = "review"

        assessment = {
            "topic": state.topic or action_input,
            "sections_covered": len(state.learning_sections),
            "knowledge_areas": list(state.learning_sections.keys()),
            "proficiency_level": state.difficulty_level,
            "recommendations": [],
        }

        # Generate personalized recommendations
        if state.sections_completed >= state.content_sections_needed:
            assessment["recommendations"].append(
                "✅ Complete coverage achieved - ready for advanced topics"
            )
        else:
            assessment["recommendations"].append(
                f"📚 Continue learning - {state.content_sections_needed - state.sections_completed} more sections recommended"
            )

        assessment["recommendations"].append(
            "🎯 Practice with interactive tools and simulations"
        )
        assessment["recommendations"].append(
            "📝 Test knowledge with quizzes and assessments"
        )
        assessment["recommendations"].append(
            "🔗 Explore related topics to build connections"
        )

        state.assessment_results.append(assessment)

        recommendations_text = "\n".join(
            [f"• {rec}" for rec in assessment["recommendations"]]
        )

        return f"Understanding Assessment for '{assessment['topic']}':\n\nSections Covered: {assessment['sections_covered']}\nProficiency Level: {assessment['proficiency_level']}\n\nRecommendations:\n{recommendations_text}\n\nUse SUGGEST_NAVIGATION to find relevant platform sections for continued learning."

    # 🎯 NEW: SUGGEST_NAVIGATION - Smart navigation suggestions
    elif action == "SUGGEST_NAVIGATION":
        state.smart_navigation_active = True
        topic = action_input.lower()

        # Intelligent route matching based on learning context
        suggestions = []

        # Subject-based suggestions
        if any(
            chem_word in topic
            for chem_word in [
                "chemistry",
                "chemical",
                "molecule",
                "atom",
                "reaction",
                "periodic",
            ]
        ):
            suggestions.extend(
                ["chemistry", "chemlab", "molecule_viewer", "nomenclature"]
            )
        if any(
            phys_word in topic
            for phys_word in [
                "physics",
                "force",
                "energy",
                "wave",
                "motion",
                "electricity",
            ]
        ):
            suggestions.extend(
                ["physics", "physicslab1", "momentum", "waves", "electrostatics"]
            )
        if any(
            math_word in topic
            for math_word in [
                "math",
                "algebra",
                "calculus",
                "equation",
                "formula",
                "calculate",
            ]
        ):
            suggestions.extend(["algebra", "calculators", "matrix"])
        if any(
            bio_word in topic
            for bio_word in ["biology", "anatomy", "body", "cell", "organ"]
        ):
            suggestions.extend(["anatomy", "biology"])
        if any(
            code_word in topic
            for code_word in ["programming", "code", "coding", "software", "computer"]
        ):
            suggestions.extend(["programming", "code_editor"])
        if any(
            ai_word in topic
            for ai_word in ["neural", "network", "ai", "machine learning", "deep learning"]
        ):
            suggestions.extend(["neural_network", "ml", "ai"])

        # Activity-based suggestions
        if any(
            game_word in topic for game_word in ["game", "fun", "play", "interactive"]
        ):
            suggestions.extend(["arcade", "quickquiz", "balloon_pop"])
        if any(
            study_word in topic
            for study_word in ["study", "flashcard", "memorize", "review"]
        ):
            suggestions.extend(["flashcards", "notes"])
        if any(
            test_word in topic for test_word in ["test", "quiz", "assessment", "exam"]
        ):
            suggestions.extend(["assessments", "quickquiz"])

        # Remove duplicates and limit suggestions
        unique_suggestions = list(dict.fromkeys(suggestions))[:3]

        if unique_suggestions:
            nav_suggestions = []
            for suggestion in unique_suggestions:
                if suggestion in NAVIGATION_ROUTES:
                    route = NAVIGATION_ROUTES[suggestion]
                    nav_suggestions.append(
                        {
                            "section": suggestion.replace("_", " ").title(),
                            "route": route,
                            "description": f"Explore {suggestion.replace('_', ' ')} for hands-on learning",
                        }
                    )

            state.navigation_suggestions = unique_suggestions

            suggestions_text = "\n".join(
                [
                    f"• {s['section']} ({s['route']}) - {s['description']}"
                    for s in nav_suggestions
                ]
            )
            return f"🎯 Smart Navigation Suggestions for '{action_input}':\n\n{suggestions_text}\n\nUse NAVIGATE with any of these sections to continue your learning journey!"
        else:
            return f"Based on '{action_input}', I recommend exploring our main sections: Chemistry Lab, Physics Lab, Algebra Lab, or Arcade for interactive learning. Use NAVIGATE with your preferred section."

    elif action == "EXPLAIN":
        # Enhanced explanation with structured educational content
        explanation = f"Educational Explanation: {action_input}\n\n"
        explanation += (
            "This concept involves multiple components and real-world applications. "
        )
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
        if hasattr(state, "whiteboard_image") and state.whiteboard_image:
            result = vision_tool.analyze_whiteboard(state.whiteboard_image)

            if result["success"]:
                analysis = result["analysis"]
                response = "Whiteboard Analysis Complete:\n\n"
                response += f"Subject: {analysis['subject'].title()}\n"
                response += f"Topic: {analysis['topic']}\n\n"
                response += f"Detailed Analysis:\n{analysis['full_analysis']}\n"

                # Store analysis in state for future reference
                if hasattr(state, "vision_analysis"):
                    state.vision_analysis = analysis

                # Suggest navigation based on subject
                if analysis["subject"] == "chemistry":
                    response += "\n\nYou might want to explore the Chemistry Lab for more practice!"
                elif analysis["subject"] == "physics":
                    response += (
                        "\n\nCheck out the Physics Labs for interactive simulations!"
                    )
                elif analysis["subject"] == "mathematics":
                    response += (
                        "\n\nTry the Algebra Labs for step-by-step problem solving!"
                    )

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

    # Get LLM with enhanced provider support
    llm = get_llm(state.llm_provider, state.model_name, state.temperature)

    # Build context from previous steps
    context = ""
    if state.react_trace:
        recent = state.react_trace[-2:]
        context = "\n".join(
            [f"Previous: {s['action']} - {s['observation'][:50]}..." for s in recent]
        )

    # Build rich context for better reasoning
    progress_context = ""
    if hasattr(state, "session_id") and state.session_id:
        progress_context = f"Session: {state.session_id}, Step: {state.current_step + 1}/{state.max_steps}"

    # Check for whiteboard image data and add context
    whiteboard_context = ""
    if hasattr(state, "whiteboard_image") and state.whiteboard_image:
        whiteboard_context = "\n\n**IMPORTANT: WHITEBOARD IMAGE DETECTED**\nA whiteboard image has been provided for analysis. You MUST use the ANALYZE_WHITEBOARD action to analyze the visual content (math equations, chemical formulas, physics diagrams, etc.) before proceeding with other actions."
        # Modify query to ensure whiteboard analysis is prioritized
        if "analyze" in state.query.lower() and (
            "whiteboard" in state.query.lower() or "board" in state.query.lower()
        ):
            state.query = f"{state.query} [WHITEBOARD IMAGE PROVIDED - USE ANALYZE_WHITEBOARD ACTION]"

    # Generate ReAct response with enhanced context
    react_chain = REACT_TEMPLATE | llm | StrOutputParser()
    response = react_chain.invoke(
        {
            "query": state.query,
            "context": (context or "No previous context") + whiteboard_context,
            "progress": progress_context or "Starting new educational interaction",
        }
    )

    # Parse response
    thought, action, action_input = parse_react_output(response)

    # Debug logging for navigation queries
    if (
        "navigat" in state.query.lower()
        or "whiteboard" in state.query.lower()
        or "go to" in state.query.lower()
    ):
        print(f"🧭 NAVIGATION DEBUG - Query: '{state.query}'")
        print(f"🧭 NAVIGATION DEBUG - Chosen Action: '{action}'")
        print(f"🧭 NAVIGATION DEBUG - Action Input: '{action_input}'")
        print(f"🧭 NAVIGATION DEBUG - Thought: '{thought}'")

    # Execute action
    observation = execute_action(state, action, action_input)

    # Store in trace
    step_record = {
        "step": state.current_step + 1,
        "thought": thought,
        "action": action,
        "action_input": action_input,
        "observation": observation,
    }

    state.react_trace.append(step_record)
    state.thoughts.append(thought)
    state.actions.append(action)
    state.observations.append(observation)
    state.current_step += 1

    # Enhanced final response handling for different action types
    if action == "NAVIGATE" and "success" in observation:
        nav_data = json.loads(observation)
        if nav_data["success"]:
            state.final_response = nav_data["message"]
            state.educational_mode = "navigate"
    elif action == "ANSWER":
        state.final_response = action_input
        state.educational_mode = "explain"
    elif action == "COMPILE_CONTENT":
        # Mark learning path as complete when content is compiled
        state.learning_path_complete = True
        state.final_response = "Comprehensive learning guide created successfully!"
        state.educational_mode = "guide"
    elif action in [
        "RESEARCH_TOPIC",
        "CREATE_SECTION",
        "ASSESS_UNDERSTANDING",
        "SUGGEST_NAVIGATION",
    ]:
        # Update workflow stage and provide continuation guidance
        if action == "RESEARCH_TOPIC":
            state.workflow_stage = "analyze"
        elif action == "CREATE_SECTION":
            state.workflow_stage = "create"
        elif action == "ASSESS_UNDERSTANDING":
            state.workflow_stage = "complete"

        # Only set final response if workflow is complete or navigation is suggested
        if state.workflow_stage == "complete" or action == "SUGGEST_NAVIGATION":
            state.final_response = observation

    return state


def should_continue(state: ReActEducationalState) -> str:
    """Determine if the agent should continue with enhanced workflow awareness"""

    # Hard stop conditions
    if state.is_complete or state.current_step >= state.max_steps:
        return END

    # 🧭 NAVIGATION: Stop after successful navigation (PRESERVED)
    if state.navigation_target:
        return END

    # 📚 EDUCATIONAL WORKFLOWS: Enhanced continuation logic
    # Continue multi-step educational workflows
    if state.workflow_stage in ["research", "analyze", "create"]:
        # Continue if we haven't reached target section count
        if state.sections_completed < state.content_sections_needed:
            return "agent"
        # Continue to compilation if sections are complete
        elif state.workflow_stage == "create" and not state.compiled_explanation:
            return "agent"

    # Continue if educational workflow is active but incomplete
    if (
        state.educational_mode in ["research", "solve", "guide"]
        and not state.final_response
    ):
        return "agent"

    # Continue if we have navigation suggestions but no final navigation
    if (
        state.navigation_suggestions
        and not state.navigation_target
        and not state.final_response
    ):
        return "agent"

    # Stop if we have a final response or completed navigation
    if state.final_response or state.navigation_target:
        return END

    # Default: continue if nothing is complete
    return "agent"


def create_educational_graph():
    """Create the LangGraph workflow"""
    workflow = StateGraph(ReActEducationalState)

    # Add the agent node
    workflow.add_node("agent", react_step)

    # Add edges
    workflow.add_edge(START, "agent")
    workflow.add_conditional_edges(
        "agent", should_continue, {"agent": "agent", END: END}
    )

    # Compile with memory
    memory = MemorySaver()
    return workflow.compile(checkpointer=memory)


# Create the compiled graph
educational_graph = create_educational_graph()
