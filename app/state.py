"""
State management for Educational AI Service using ReAct pattern
Enhanced with blog-inspired reasoning patterns for sophisticated educational workflows
"""
from typing import List, Dict, Any, Optional, Literal
from pydantic import BaseModel, Field


class ReActEducationalState(BaseModel):
    """
    Enhanced ReAct state for educational assistant
    Incorporates sophisticated reasoning patterns inspired by blog ReAct framework
    """
    
    # Core ReAct fields (enhanced)
    query: str = ""
    topic: str = ""  # Main educational topic being explored
    current_step: int = 0
    max_steps: int = 75  # Increased for complex educational workflows
    
    # Enhanced ReAct trace components
    thoughts: List[str] = Field(default_factory=list)
    actions: List[str] = Field(default_factory=list)
    observations: List[str] = Field(default_factory=list)
    react_trace: List[Dict[str, Any]] = Field(default_factory=list)
    
    # Learning progression tracking
    learning_steps: List[Dict[str, Any]] = Field(default_factory=list)
    concept_explanations: List[Dict[str, Any]] = Field(default_factory=list)
    problem_solutions: List[Dict[str, Any]] = Field(default_factory=list)
    
    # Educational workflow state
    current_action: Optional[str] = None
    action_history: List[str] = Field(default_factory=list)
    reasoning_depth: int = 1  # How deep to go in explanations (1-5)
    
    # Educational context
    subject: Optional[str] = None
    grade_level: Optional[str] = None
    learning_objective: Optional[str] = None
    student_profile: Dict[str, Any] = Field(default_factory=dict)
    
    # Enhanced tool results storage (inspired by blog pattern)
    explanations: List[str] = Field(default_factory=list)
    solutions: List[str] = Field(default_factory=list)
    quiz_questions: List[Dict[str, Any]] = Field(default_factory=list)
    calculations: List[str] = Field(default_factory=list)
    resources: List[Dict[str, Any]] = Field(default_factory=list)
    
    # Research and analysis results (blog-inspired)
    research_data: List[Dict[str, Any]] = Field(default_factory=list)
    concept_analysis: List[Dict[str, Any]] = Field(default_factory=list)
    step_by_step_solutions: List[Dict[str, Any]] = Field(default_factory=list)
    generated_examples: List[Dict[str, Any]] = Field(default_factory=list)
    understanding_assessment: List[Dict[str, Any]] = Field(default_factory=list)
    
    # Educational compilation workflow (blog-inspired)
    compiled_explanation: str = ""
    compiled_solution: str = ""
    compiled_guide: str = ""
    compiled_assessment: str = ""
    final_educational_content: str = ""
    learning_path_complete: bool = False

    # Multi-step workflow tracking (blog-inspired)
    workflow_stage: Literal["research", "analyze", "create", "compile", "review", "complete"] = "research"
    stage_progress: Dict[str, bool] = Field(default_factory=dict)
    content_sections_needed: int = 3  # How many educational sections to create
    sections_completed: int = 0  # Track completion progress

    # Enhanced educational content organization
    learning_sections: Dict[str, str] = Field(default_factory=dict)  # Sections for compilation
    learning_modules: List[Dict[str, Any]] = Field(default_factory=list)
    practice_problems: List[Dict[str, Any]] = Field(default_factory=list)
    assessment_results: List[Dict[str, Any]] = Field(default_factory=list)
    learning_path: List[str] = Field(default_factory=list)

    # Educational mode tracking
    educational_mode: Literal["explain", "solve", "quiz", "guide", "research", "navigate"] = "explain"
    difficulty_level: str = "intermediate"  # beginner, intermediate, advanced
    learning_style: str = "visual"  # visual, auditory, kinesthetic, reading

    # Response and session management
    final_response: str = ""
    intermediate_outputs: List[str] = Field(default_factory=list)
    is_complete: bool = False
    thread_id: str = ""
    session_id: str = ""

    # 🚨 CRITICAL: Navigation support - PRESERVED AND ENHANCED
    navigation_target: Optional[str] = None
    navigation_context: Dict[str, Any] = Field(default_factory=dict)
    navigation_suggestions: List[str] = Field(default_factory=list)  # Enhanced: AI-suggested routes
    smart_navigation_active: bool = False  # Enhanced: Context-aware navigation
    
    # Vision analysis support for whiteboard
    whiteboard_image: Optional[str] = None  # Base64 encoded image data (legacy/WebSocket)
    whiteboard_image_binary: Optional[bytes] = None  # Binary image data (gRPC beta)
    vision_analysis: Optional[Dict[str, Any]] = None  # Analysis results from vision tool

    # Whiteboard analysis state for step-by-step explanations
    whiteboard_analysis_result: Optional[Dict[str, Any]] = None  # What was found on whiteboard
    needs_step_by_step_explanation: bool = False  # Flag to trigger explanation phase
    problem_type: Optional[str] = None  # "math", "chemistry", "physics", etc.
    problem_description: Optional[str] = None  # Brief description of the problem found
    extracted_question: Optional[str] = None  # Clean question/problem extracted from whiteboard

    # Two-node workflow state fields
    key_numbers: List[str] = Field(default_factory=list)  # Numbers extracted from whiteboard via spaCy
    key_concepts: List[str] = Field(default_factory=list)  # Key nouns/concepts via spaCy
    key_actions: List[str] = Field(default_factory=list)  # Key verbs/actions via spaCy
    workflow_path: Optional[str] = None  # "whiteboard" or "agent" - determines routing

    # Chemical structure analysis support
    chemical_image_base64: Optional[str] = None  # Base64 encoded chemical structure image
    chemical_analysis_data: Optional[Dict[str, Any]] = None  # Chemical analysis results

    active_agent: str = "navigation"  # navigation | vision | multi-modal | grpc_beta
    
    # LLM configuration
    llm_provider: str = "anthropic"  # "openai", "anthropic", "local"
    model_name: Optional[str] = None
    temperature: float = 0.7
    
    # Error handling
    errors: List[str] = Field(default_factory=list)
    retry_count: int = 0
    
    class Config:
        """Pydantic config"""
        arbitrary_types_allowed = True