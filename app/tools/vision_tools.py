"""
Vision Analysis Tools for Educational AI Service
Handles whiteboard image analysis for STEM content using Claude Vision API
"""
import base64
import json
import os
from typing import Dict, Any, List, Optional, Tuple
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI


class WhiteboardVisionTool:
    """Tool for analyzing whiteboard images containing STEM content"""
    
    def __init__(self, provider: str = "anthropic", model: Optional[str] = None):
        """Initialize vision analysis tool with specified LLM provider"""
        self.provider = provider
        
        if provider == "anthropic":
            api_key = os.getenv("ANTHROPIC_API_KEY")
            if not api_key:
                raise ValueError("ANTHROPIC_API_KEY not found in environment")
            # Claude 3 models with vision capabilities
            self.llm = ChatAnthropic(
                model=model or "claude-3-haiku-20240307",
                temperature=0.3,
                max_tokens=4096
            )
        else:
            api_key = os.getenv("OPENAI_API_KEY")
            if not api_key:
                raise ValueError("OPENAI_API_KEY not found in environment")
            # GPT-4 Vision
            self.llm = ChatOpenAI(
                model=model or "gpt-4-vision-preview",
                temperature=0.3,
                max_tokens=4096
            )
    
    def analyze_whiteboard_binary(self, image_bytes: bytes) -> Dict[str, Any]:
        """
        Analyze whiteboard image from binary data for STEM content (gRPC beta)
        
        Args:
            image_bytes: Raw binary image data (PNG/JPEG)
            
        Returns:
            Dictionary containing analysis results
        """
        # Convert bytes to base64 for LLM API
        image_data = base64.b64encode(image_bytes).decode('utf-8')
        
        # Use existing analysis logic
        return self._analyze_with_base64(image_data)
    
    def analyze_whiteboard(self, image_data: str) -> Dict[str, Any]:
        """
        Analyze whiteboard image for STEM content (legacy WebSocket method)
        
        Args:
            image_data: Base64 encoded image data or data URL
            
        Returns:
            Dictionary containing analysis results
        """
        # Handle data URL format
        if image_data.startswith("data:image"):
            # Extract base64 data from data URL
            image_data = image_data.split(",")[1]
        
        return self._analyze_with_base64(image_data)
    
    def _analyze_with_base64(self, image_data: str) -> Dict[str, Any]:
        """
        Shared analysis logic for base64 image data
        
        Args:
            image_data: Base64 encoded image data
            
        Returns:
            Dictionary containing analysis results
        """
        # Create vision prompt for STEM analysis
        system_prompt = """You are an expert STEM educator analyzing whiteboard content.
        Identify and analyze any mathematical equations, chemical formulas, physics diagrams, 
        biological structures, or other educational content in the image.
        
        Provide:
        1. Subject identification (Math, Chemistry, Physics, Biology, etc.)
        2. Specific topic within the subject
        3. Detailed analysis of the content
        4. Step-by-step explanation if it's a problem
        5. Common mistakes or misconceptions to avoid
        6. Suggestions for related learning resources"""
        
        # Create message with image
        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(
                content=[
                    {
                        "type": "text",
                        "text": "Please analyze this whiteboard content and provide educational insights:"
                    },
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/png;base64,{image_data}"
                        }
                    }
                ]
            )
        ]
        
        try:
            # Get analysis from vision model
            response = self.llm.invoke(messages)
            analysis_text = response.content
            
            # Parse the analysis into structured format
            analysis = self._parse_analysis(analysis_text)
            
            return {
                "success": True,
                "analysis": analysis,
                "raw_response": analysis_text
            }
            
        except Exception as e:
            return {
                "success": False,
                "error": str(e),
                "analysis": None
            }
    
    def _parse_analysis(self, analysis_text: str) -> Dict[str, Any]:
        """Parse the analysis text into structured format"""
        
        # Extract subject and topic
        subject = self._extract_subject(analysis_text)
        topic = self._extract_topic(analysis_text)
        
        # Detect specific content types
        content_types = self._detect_content_types(analysis_text)
        
        return {
            "subject": subject,
            "topic": topic,
            "content_types": content_types,
            "full_analysis": analysis_text,
            "has_equations": "equation" in analysis_text.lower(),
            "has_diagrams": any(word in analysis_text.lower() for word in ["diagram", "graph", "chart"]),
            "has_formulas": any(word in analysis_text.lower() for word in ["formula", "chemical", "reaction"])
        }
    
    def _extract_subject(self, text: str) -> str:
        """Extract the primary subject from analysis text"""
        subjects = {
            "mathematics": ["math", "equation", "algebra", "calculus", "geometry", "trigonometry"],
            "chemistry": ["chemical", "molecule", "reaction", "element", "compound", "periodic"],
            "physics": ["force", "motion", "energy", "wave", "circuit", "momentum"],
            "biology": ["cell", "organism", "dna", "protein", "anatomy", "ecosystem"]
        }
        
        text_lower = text.lower()
        subject_scores = {}
        
        for subject, keywords in subjects.items():
            score = sum(1 for keyword in keywords if keyword in text_lower)
            if score > 0:
                subject_scores[subject] = score
        
        if subject_scores:
            return max(subject_scores, key=subject_scores.get)
        return "general"
    
    def _extract_topic(self, text: str) -> str:
        """Extract specific topic from analysis text"""
        # Simple extraction - can be enhanced with more sophisticated NLP
        lines = text.split('\n')
        for line in lines:
            if any(word in line.lower() for word in ["topic:", "subject:", "analyzing:", "content:"]):
                return line.split(":")[-1].strip()
        return "General STEM content"
    
    def _detect_content_types(self, text: str) -> List[str]:
        """Detect specific types of content in the analysis"""
        content_types = []
        text_lower = text.lower()
        
        detection_map = {
            "equation": ["equation", "solve", "x =", "y ="],
            "chemical_formula": ["h2o", "co2", "chemical", "molecule"],
            "graph": ["graph", "plot", "axis", "coordinate"],
            "diagram": ["diagram", "circuit", "force", "vector"],
            "proof": ["proof", "theorem", "therefore", "qed"],
            "calculation": ["calculate", "compute", "result", "answer"]
        }
        
        for content_type, keywords in detection_map.items():
            if any(keyword in text_lower for keyword in keywords):
                content_types.append(content_type)
        
        return content_types


class SubjectSpecificAnalyzer:
    """Specialized analyzers for different STEM subjects"""
    
    @staticmethod
    def analyze_math(image_data: str, llm) -> Dict[str, Any]:
        """Specialized analysis for mathematical content"""
        messages = [
            SystemMessage(content="""You are a mathematics expert. Analyze the mathematical content and:
            1. Identify the type of problem (algebra, calculus, geometry, etc.)
            2. Show step-by-step solution if it's a problem
            3. Explain the mathematical concepts involved
            4. Provide the final answer if applicable"""),
            HumanMessage(
                content=[
                    {"type": "text", "text": "Solve and explain this mathematical content:"},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image_data}"}}
                ]
            )
        ]
        response = llm.invoke(messages)
        return {"type": "mathematics", "analysis": response.content}
    
    @staticmethod
    def analyze_chemistry(image_data: str, llm) -> Dict[str, Any]:
        """Specialized analysis for chemistry content"""
        messages = [
            SystemMessage(content="""You are a chemistry expert. Analyze the chemical content and:
            1. Identify molecules, reactions, or chemical structures
            2. Balance any chemical equations if present
            3. Explain the chemical principles involved
            4. Describe reaction mechanisms if applicable"""),
            HumanMessage(
                content=[
                    {"type": "text", "text": "Analyze this chemistry content:"},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image_data}"}}
                ]
            )
        ]
        response = llm.invoke(messages)
        return {"type": "chemistry", "analysis": response.content}
    
    @staticmethod
    def analyze_physics(image_data: str, llm) -> Dict[str, Any]:
        """Specialized analysis for physics content"""
        messages = [
            SystemMessage(content="""You are a physics expert. Analyze the physics content and:
            1. Identify the physics concepts (mechanics, waves, electricity, etc.)
            2. Analyze any diagrams or force vectors
            3. Apply relevant physics laws and equations
            4. Calculate numerical results if applicable"""),
            HumanMessage(
                content=[
                    {"type": "text", "text": "Analyze this physics content:"},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image_data}"}}
                ]
            )
        ]
        response = llm.invoke(messages)
        return {"type": "physics", "analysis": response.content}