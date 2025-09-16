"""
State management for Educational AI Service using ReAct pattern
"""
from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field


class ReActEducationalState(BaseModel):
    """State for the ReAct educational assistant"""
    
    # Core ReAct fields
    query: str = ""
    current_step: int = 0
    max_steps: int = 20
    
    # ReAct trace components
    thoughts: List[str] = Field(default_factory=list)
    actions: List[str] = Field(default_factory=list)
    observations: List[str] = Field(default_factory=list)
    react_trace: List[Dict[str, Any]] = Field(default_factory=list)
    
    # Educational context
    subject: Optional[str] = None
    grade_level: Optional[str] = None
    learning_objective: Optional[str] = None
    student_profile: Dict[str, Any] = Field(default_factory=dict)
    
    # Tool results storage
    explanations: List[str] = Field(default_factory=list)
    solutions: List[str] = Field(default_factory=list)
    quiz_questions: List[Dict[str, Any]] = Field(default_factory=list)
    calculations: List[str] = Field(default_factory=list)
    resources: List[Dict[str, Any]] = Field(default_factory=list)
    
    # Response and session management
    final_response: str = ""
    intermediate_outputs: List[str] = Field(default_factory=list)
    is_complete: bool = False
    thread_id: str = ""
    session_id: str = ""
    
    # Navigation support
    navigation_target: Optional[str] = None
    navigation_context: Dict[str, Any] = Field(default_factory=dict)
    
    # Vision analysis support for whiteboard
    whiteboard_image: Optional[str] = None  # Base64 encoded image data (legacy/WebSocket)
    whiteboard_image_binary: Optional[bytes] = None  # Binary image data (gRPC beta)
    vision_analysis: Optional[Dict[str, Any]] = None  # Analysis results from vision tool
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