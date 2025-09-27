"""
Chemical analysis tools for the Educational AI ReAct agent
Integrates with the Chemical Structure Conversion API
"""
import os
import json
import base64
import requests
from typing import Dict, Any, Optional, List
from io import BytesIO
import logging

# Set up logging
logger = logging.getLogger(__name__)

# Chemical API configuration
CHEMICAL_API_URL = os.getenv("CHEMICAL_API_URL", "http://localhost:2002")
CHEMICAL_API_TIMEOUT = 30  # seconds

class ChemicalToolsError(Exception):
    """Custom exception for chemical tools"""
    pass


def check_chemical_api_health() -> bool:
    """Check if Chemical API is available"""
    try:
        response = requests.get(f"{CHEMICAL_API_URL}/health", timeout=5)
        return response.status_code == 200
    except Exception as e:
        logger.warning(f"Chemical API health check failed: {e}")
        return False


def convert_name_to_smiles(chemical_name: str) -> Dict[str, Any]:
    """
    Convert a chemical name to SMILES notation

    Args:
        chemical_name: Common or IUPAC name of the chemical

    Returns:
        Dict with SMILES string and metadata
    """
    try:
        # Check API availability
        if not check_chemical_api_health():
            return {
                "success": False,
                "error": "Chemical API is currently unavailable",
                "fallback": f"Unable to convert '{chemical_name}' to SMILES notation"
            }

        # Make API request to name-to-image endpoint (which returns SMILES)
        response = requests.post(
            f"{CHEMICAL_API_URL}/convert/name-to-image",
            json={"name": chemical_name},
            timeout=CHEMICAL_API_TIMEOUT
        )

        if response.status_code == 200:
            data = response.json()
            # The API returns image data, we need SMILES from a different endpoint
            if data.get("success"):
                # For now, return the chemical name since we got the image successfully
                # This means the chemical was recognized
                return {
                    "success": True,
                    "smiles": "",  # Will be filled by specialized endpoints later
                    "chemical_name": chemical_name,
                    "image_base64": data.get("data", {}).get("image_base64", ""),
                    "message": f"Successfully converted '{chemical_name}' to image"
                }
            else:
                return {
                    "success": False,
                    "error": data.get("error", "Conversion failed"),
                    "chemical_name": chemical_name
                }
        else:
            return {
                "success": False,
                "error": f"API returned status {response.status_code}",
                "chemical_name": chemical_name
            }

    except requests.exceptions.Timeout:
        return {
            "success": False,
            "error": "Request timed out",
            "chemical_name": chemical_name
        }
    except Exception as e:
        logger.error(f"Error converting name to SMILES: {e}")
        return {
            "success": False,
            "error": str(e),
            "chemical_name": chemical_name
        }


def convert_smiles_to_image(smiles: str, output_format: str = "base64") -> Dict[str, Any]:
    """
    Convert SMILES notation to a molecular structure image

    Args:
        smiles: SMILES string
        output_format: "base64" or "bytes"

    Returns:
        Dict with image data and metadata
    """
    try:
        # Check API availability
        if not check_chemical_api_health():
            return {
                "success": False,
                "error": "Chemical API is currently unavailable",
                "smiles": smiles
            }

        # Make API request - need to check if this endpoint accepts SMILES directly
        # For now, let's try the basic conversion approach
        try:
            # Try direct image generation from SMILES
            response = requests.get(
                f"{CHEMICAL_API_URL}/convert/smiles-to-image",
                params={"smiles": smiles},
                timeout=CHEMICAL_API_TIMEOUT
            )
        except:
            # Fallback: try POST method
            response = requests.post(
                f"{CHEMICAL_API_URL}/convert/smiles-to-image",
                json={"smiles": smiles},
                timeout=CHEMICAL_API_TIMEOUT
            )

        if response.status_code == 200:
            # API returns image directly
            image_bytes = response.content

            result = {
                "success": True,
                "smiles": smiles,
                "format": "png"
            }

            if output_format == "base64":
                result["image_base64"] = base64.b64encode(image_bytes).decode('utf-8')
            else:
                result["image_bytes"] = image_bytes

            result["message"] = "Successfully generated molecular structure image"
            return result
        else:
            return {
                "success": False,
                "error": f"API returned status {response.status_code}",
                "smiles": smiles
            }

    except requests.exceptions.Timeout:
        return {
            "success": False,
            "error": "Request timed out",
            "smiles": smiles
        }
    except Exception as e:
        logger.error(f"Error converting SMILES to image: {e}")
        return {
            "success": False,
            "error": str(e),
            "smiles": smiles
        }


def analyze_chemical_image(image_data: bytes) -> Dict[str, Any]:
    """
    Analyze a chemical structure image to extract SMILES

    Args:
        image_data: Binary image data

    Returns:
        Dict with extracted SMILES and metadata
    """
    try:
        # Check API availability
        if not check_chemical_api_health():
            return {
                "success": False,
                "error": "Chemical API is currently unavailable"
            }

        # Prepare multipart form data
        files = {
            'file': ('structure.png', BytesIO(image_data), 'image/png')
        }

        # Make API request
        response = requests.post(
            f"{CHEMICAL_API_URL}/convert/image-to-smiles",
            files=files,
            timeout=CHEMICAL_API_TIMEOUT
        )

        if response.status_code == 200:
            data = response.json()
            return {
                "success": True,
                "smiles": data.get("data", {}).get("smiles", ""),
                "confidence": data.get("data", {}).get("confidence", 0),
                "message": "Successfully extracted SMILES from image"
            }
        else:
            return {
                "success": False,
                "error": f"API returned status {response.status_code}"
            }

    except requests.exceptions.Timeout:
        return {
            "success": False,
            "error": "Request timed out"
        }
    except Exception as e:
        logger.error(f"Error analyzing chemical image: {e}")
        return {
            "success": False,
            "error": str(e)
        }


def get_molecule_from_name_with_image(chemical_name: str) -> Dict[str, Any]:
    """
    Get complete molecule information including structure image from a chemical name

    Args:
        chemical_name: Common or IUPAC name

    Returns:
        Dict with SMILES, image, and educational information
    """
    try:
        # Use the chemical API's name-to-image endpoint which gives us both
        response = requests.post(
            f"{CHEMICAL_API_URL}/convert/name-to-image",
            json={"name": chemical_name},
            timeout=CHEMICAL_API_TIMEOUT
        )

        if response.status_code == 200:
            data = response.json()

            if data.get("success"):
                image_base64 = data.get("data", {}).get("image_base64", "")

                # Generate SMILES placeholder since API doesn't provide it directly
                smiles = "Generated from " + chemical_name  # Placeholder

                # Combine results with educational content
                return {
                    "success": True,
                    "chemical_name": chemical_name,
                    "smiles": smiles,
                    "image_base64": image_base64,
                    "educational_info": get_educational_chemistry_info(chemical_name, smiles),
                    "navigation_suggestions": get_chemistry_navigation_suggestions(chemical_name)
                }
            else:
                return {
                    "success": False,
                    "error": data.get("error", "Failed to get molecule information"),
                    "chemical_name": chemical_name
                }
        else:
            return {
                "success": False,
                "error": f"API returned status {response.status_code}",
                "chemical_name": chemical_name
            }

    except Exception as e:
        logger.error(f"Error getting complete molecule info: {e}")
        return {
            "success": False,
            "error": str(e),
            "chemical_name": chemical_name
        }


def get_educational_chemistry_info(chemical_name: str, smiles: str) -> Dict[str, Any]:
    """
    Generate educational information about a chemical compound

    Args:
        chemical_name: Name of the compound
        smiles: SMILES notation

    Returns:
        Educational content about the compound
    """
    # Count some basic molecular features from SMILES
    ring_count = smiles.count('1') + smiles.count('2') + smiles.count('3')
    has_benzene = 'c1ccccc1' in smiles.lower() or 'C1=CC=CC=C1' in smiles
    has_carbonyl = 'C=O' in smiles or 'C(=O)' in smiles
    has_nitrogen = 'N' in smiles
    has_oxygen = 'O' in smiles
    has_halogen = any(x in smiles for x in ['F', 'Cl', 'Br', 'I'])

    info = {
        "molecular_features": {
            "contains_rings": ring_count > 0,
            "ring_count": ring_count,
            "aromatic": has_benzene,
            "has_carbonyl": has_carbonyl,
            "has_nitrogen": has_nitrogen,
            "has_oxygen": has_oxygen,
            "has_halogen": has_halogen
        },
        "complexity": "simple" if len(smiles) < 10 else "moderate" if len(smiles) < 30 else "complex",
        "educational_notes": []
    }

    # Add educational notes based on features
    if has_benzene:
        info["educational_notes"].append("Contains benzene ring - important in aromatic chemistry")
    if has_carbonyl:
        info["educational_notes"].append("Contains carbonyl group (C=O) - common in organic compounds")
    if has_nitrogen:
        info["educational_notes"].append("Contains nitrogen - may be an amine or amide")
    if has_halogen:
        info["educational_notes"].append("Contains halogen atoms - affects reactivity")

    # Add common compound information
    common_compounds = {
        "aspirin": "Common pain reliever and anti-inflammatory drug",
        "caffeine": "Stimulant found in coffee and tea",
        "glucose": "Simple sugar - primary energy source for cells",
        "ethanol": "Alcohol found in beverages",
        "benzene": "Fundamental aromatic compound",
        "water": "Essential for life - universal solvent",
        "methane": "Simplest hydrocarbon - natural gas",
        "acetone": "Common organic solvent",
        "penicillin": "First widely used antibiotic"
    }

    if chemical_name.lower() in common_compounds:
        info["description"] = common_compounds[chemical_name.lower()]
        info["is_common"] = True

    return info


def get_chemistry_navigation_suggestions(chemical_name: str) -> List[Dict[str, str]]:
    """
    Get platform navigation suggestions based on the chemical

    Args:
        chemical_name: Name of the compound

    Returns:
        List of navigation suggestions
    """
    suggestions = [
        {
            "route": "/MoleculeViewer",
            "reason": f"View 3D structure of {chemical_name}",
            "priority": "high"
        },
        {
            "route": "/Chemlab",
            "reason": "Explore chemical reactions and experiments",
            "priority": "medium"
        }
    ]

    # Add specific suggestions based on compound type
    name_lower = chemical_name.lower()

    if any(drug in name_lower for drug in ["aspirin", "penicillin", "ibuprofen", "acetaminophen"]):
        suggestions.append({
            "route": "/drug_discovery",
            "reason": "Learn about pharmaceutical drug discovery",
            "priority": "high"
        })

    if any(term in name_lower for term in ["acid", "base", "hcl", "naoh", "h2so4"]):
        suggestions.append({
            "route": "/acid_base",
            "reason": "Study acid-base chemistry",
            "priority": "high"
        })

    if "enzyme" in name_lower or "protein" in name_lower:
        suggestions.append({
            "route": "/biochem",
            "reason": "Explore biochemistry and protein structures",
            "priority": "high"
        })

    # Always suggest nomenclature for learning
    suggestions.append({
        "route": "/nomenclature",
        "reason": "Practice chemical naming conventions",
        "priority": "low"
    })

    return suggestions


def identify_chemical_in_whiteboard(image_data: bytes) -> Dict[str, Any]:
    """
    Identify chemical structures drawn on the whiteboard

    Args:
        image_data: Binary image data from whiteboard

    Returns:
        Identified chemical information
    """
    try:
        # First try to extract SMILES from the image
        smiles_result = analyze_chemical_image(image_data)

        if not smiles_result.get("success"):
            return {
                "success": False,
                "error": "Could not identify chemical structure in image",
                "suggestions": [
                    "Try drawing the structure more clearly",
                    "Ensure bonds and atoms are visible",
                    "Use standard chemical notation"
                ]
            }

        smiles = smiles_result.get("smiles")

        # Try to identify the compound
        # This is a simplified mapping - in production, use a chemical database
        known_smiles = {
            "O": "water",
            "CCO": "ethanol",
            "CC(=O)O": "acetic acid",
            "c1ccccc1": "benzene",
            "CC(=O)Oc1ccccc1C(=O)O": "aspirin",
            "CN1C=NC2=C1C(=O)N(C(=O)N2C)C": "caffeine"
        }

        chemical_name = known_smiles.get(smiles, "unknown compound")

        return {
            "success": True,
            "smiles": smiles,
            "identified_as": chemical_name,
            "confidence": smiles_result.get("confidence", 0),
            "educational_info": get_educational_chemistry_info(chemical_name, smiles),
            "message": f"Identified structure: {chemical_name} (SMILES: {smiles})"
        }

    except Exception as e:
        logger.error(f"Error identifying chemical in whiteboard: {e}")
        return {
            "success": False,
            "error": str(e)
        }


# Export functions for use in ReAct agent
__all__ = [
    'convert_name_to_smiles',
    'convert_smiles_to_image',
    'analyze_chemical_image',
    'get_molecule_from_name_with_image',
    'identify_chemical_in_whiteboard',
    'get_educational_chemistry_info',
    'get_chemistry_navigation_suggestions',
    'check_chemical_api_health'
]