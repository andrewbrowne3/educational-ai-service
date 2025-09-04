"""
Educational tools for the ReAct agent
"""
import json
import re
from typing import Dict, Any, List, Optional
from langchain_core.tools import Tool
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser


# Navigation routes mapping (same as in main.py)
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


def explain_concept(concept: str, level: str = "intermediate") -> str:
    """
    Explain an educational concept at the specified level.
    
    Args:
        concept: The concept to explain
        level: The complexity level (beginner, intermediate, advanced)
    
    Returns:
        A detailed explanation of the concept
    """
    explanations = {
        "photosynthesis": {
            "beginner": "Photosynthesis is how plants make their own food using sunlight, water, and carbon dioxide. They turn these into sugar for energy and release oxygen that we breathe.",
            "intermediate": "Photosynthesis is a process where plants convert light energy into chemical energy. In chloroplasts, chlorophyll captures sunlight to transform CO2 and H2O into glucose (C6H12O6) and oxygen. This occurs in two stages: light-dependent reactions and the Calvin cycle.",
            "advanced": "Photosynthesis involves complex biochemical pathways. Light-dependent reactions in thylakoid membranes generate ATP and NADPH through photosystems I and II. The Calvin cycle in the stroma uses these products to fix CO2 via RuBisCO enzyme, producing G3P that forms glucose."
        },
        "quadratic_equation": {
            "beginner": "A quadratic equation is like ax² + bx + c = 0, where we're trying to find what x equals. It makes a U-shaped curve when graphed.",
            "intermediate": "Quadratic equations have the form ax² + bx + c = 0. Solutions can be found using factoring, completing the square, or the quadratic formula: x = (-b ± √(b²-4ac))/2a. The discriminant (b²-4ac) tells us about the nature of roots.",
            "advanced": "Quadratic equations represent conic sections and have applications in physics, engineering, and optimization. The solutions are roots of a second-degree polynomial, and complex roots occur when the discriminant is negative, appearing as conjugate pairs."
        }
    }
    
    concept_lower = concept.lower()
    for key in explanations:
        if key in concept_lower or concept_lower in key:
            return explanations[key].get(level, explanations[key]["intermediate"])
    
    # Generic explanation if concept not found
    return f"Let me explain {concept} at a {level} level: {concept} is an important concept that involves understanding its fundamental principles, applications, and relationships to other concepts in the field."


def solve_problem(problem: str) -> str:
    """
    Solve a mathematical or scientific problem step by step.
    
    Args:
        problem: The problem statement
    
    Returns:
        Step-by-step solution
    """
    # Simple pattern matching for basic problems
    if "quadratic" in problem.lower():
        return """Step-by-step solution for quadratic equation:
1. Identify coefficients a, b, and c
2. Calculate discriminant: Δ = b² - 4ac
3. Apply quadratic formula: x = (-b ± √Δ) / 2a
4. Simplify to get the two solutions
5. Verify by substituting back into original equation"""
    
    elif any(op in problem for op in ['+', '-', '*', '/', '=']):
        return f"""Step-by-step solution:
1. Parse the problem: {problem}
2. Identify the operation needed
3. Apply appropriate mathematical rules
4. Calculate the result
5. Verify the answer"""
    
    return f"To solve '{problem}', I would need to: 1) Understand the problem, 2) Identify known values, 3) Apply relevant formulas, 4) Calculate step by step, 5) Verify the solution."


def generate_quiz(topic: str, num_questions: int = 3) -> List[Dict[str, Any]]:
    """
    Generate quiz questions on a topic.
    
    Args:
        topic: The topic for quiz questions
        num_questions: Number of questions to generate
    
    Returns:
        List of quiz questions with answers
    """
    # Sample quiz generation
    quizzes = {
        "photosynthesis": [
            {
                "question": "What are the main reactants in photosynthesis?",
                "options": ["CO2 and H2O", "O2 and glucose", "ATP and NADPH", "Chlorophyll and sunlight"],
                "correct": 0,
                "explanation": "Carbon dioxide and water are the main reactants that plants use in photosynthesis."
            },
            {
                "question": "Where does the light-dependent reaction occur?",
                "options": ["Stroma", "Thylakoid membrane", "Cytoplasm", "Mitochondria"],
                "correct": 1,
                "explanation": "Light-dependent reactions occur in the thylakoid membrane of chloroplasts."
            },
            {
                "question": "What is the primary product of photosynthesis?",
                "options": ["Oxygen", "Carbon dioxide", "Glucose", "Water"],
                "correct": 2,
                "explanation": "Glucose (C6H12O6) is the primary product, though oxygen is also produced."
            }
        ],
        "algebra": [
            {
                "question": "What is the solution to x² - 5x + 6 = 0?",
                "options": ["x = 2, 3", "x = -2, -3", "x = 1, 6", "x = -1, -6"],
                "correct": 0,
                "explanation": "Factoring gives (x-2)(x-3) = 0, so x = 2 or x = 3."
            },
            {
                "question": "What type of graph does y = ax² + bx + c create?",
                "options": ["Line", "Parabola", "Circle", "Hyperbola"],
                "correct": 1,
                "explanation": "Quadratic functions create parabolic graphs."
            }
        ]
    }
    
    topic_lower = topic.lower()
    for key in quizzes:
        if key in topic_lower or topic_lower in key:
            return quizzes[key][:num_questions]
    
    # Generic quiz if topic not found
    return [
        {
            "question": f"What is the definition of {topic}?",
            "options": ["Option A", "Option B", "Option C", "Option D"],
            "correct": 0,
            "explanation": f"The correct answer relates to the fundamental definition of {topic}."
        }
    ]


def calculate(expression: str) -> str:
    """
    Perform mathematical calculations.
    
    Args:
        expression: Mathematical expression to evaluate
    
    Returns:
        Calculation result
    """
    try:
        # Remove any dangerous operations
        if any(danger in expression for danger in ['import', 'eval', 'exec', '__']):
            return "Invalid expression: contains restricted operations"
        
        # Basic safety check - only allow numbers and basic operations
        allowed_chars = '0123456789+-*/().^ '
        if not all(c in allowed_chars for c in expression.replace('**', '^')):
            return f"Invalid characters in expression: {expression}"
        
        # Replace ^ with ** for Python
        expression = expression.replace('^', '**')
        
        # Evaluate safely using compile
        code = compile(expression, '<string>', 'eval')
        result = eval(code, {"__builtins__": {}}, {})
        
        return f"Calculation result: {expression.replace('**', '^')} = {result}"
    except Exception as e:
        return f"Calculation error: Could not evaluate '{expression}'. Error: {str(e)}"


def search_knowledge(query: str) -> List[Dict[str, str]]:
    """
    Search for educational resources and knowledge.
    
    Args:
        query: Search query
    
    Returns:
        List of relevant resources
    """
    # Simulated knowledge base
    resources = [
        {
            "title": "Khan Academy - " + query,
            "url": f"https://khanacademy.org/search?q={query.replace(' ', '+')}",
            "description": f"Comprehensive lessons and exercises on {query}"
        },
        {
            "title": "Wikipedia - " + query,
            "url": f"https://wikipedia.org/wiki/{query.replace(' ', '_')}",
            "description": f"Encyclopedia article about {query}"
        },
        {
            "title": "Educational Video - Understanding " + query,
            "url": f"https://youtube.com/results?search_query={query.replace(' ', '+')}",
            "description": f"Video explanations and tutorials on {query}"
        }
    ]
    return resources


def navigate_platform(destination: str) -> Dict[str, Any]:
    """
    Navigate to a specific section of the educational platform.
    
    Args:
        destination: Where to navigate to
    
    Returns:
        Navigation information
    """
    destination_lower = destination.lower().strip()
    
    # Find matching route
    for key, route in NAVIGATION_ROUTES.items():
        if key in destination_lower or destination_lower in key:
            return {
                "success": True,
                "route": route,
                "friendly_name": key.replace("_", " ").title(),
                "message": f"Navigating to {key}..."
            }
    
    # No match found
    return {
        "success": False,
        "route": None,
        "friendly_name": None,
        "message": f"Could not find '{destination}'. Available sections: {', '.join(NAVIGATION_ROUTES.keys())}"
    }


def create_tools(llm=None):
    """
    Create the tool instances for the ReAct agent.
    
    Args:
        llm: Optional LLM instance for tool use
    
    Returns:
        Dictionary of tools
    """
    tools = {
        "EXPLAIN_CONCEPT": Tool(
            name="EXPLAIN_CONCEPT",
            description="Explain an educational concept at beginner, intermediate, or advanced level",
            func=lambda x: explain_concept(x)
        ),
        "SOLVE_PROBLEM": Tool(
            name="SOLVE_PROBLEM",
            description="Solve a mathematical or scientific problem step by step",
            func=lambda x: solve_problem(x)
        ),
        "GENERATE_QUIZ": Tool(
            name="GENERATE_QUIZ",
            description="Generate quiz questions on a specific topic",
            func=lambda x: json.dumps(generate_quiz(x))
        ),
        "CALCULATE": Tool(
            name="CALCULATE",
            description="Perform mathematical calculations",
            func=lambda x: calculate(x)
        ),
        "SEARCH_KNOWLEDGE": Tool(
            name="SEARCH_KNOWLEDGE",
            description="Search for educational resources and information",
            func=lambda x: json.dumps(search_knowledge(x))
        ),
        "NAVIGATE": Tool(
            name="NAVIGATE",
            description="Navigate to a specific section of the platform",
            func=lambda x: json.dumps(navigate_platform(x))
        )
    }
    
    return tools