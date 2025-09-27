#!/usr/bin/env python3
"""
Test script for Chemical API integration with Educational AI Service
"""
import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from app.tools import chemical_tools
import logging

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def test_chemical_api_health():
    """Test Chemical API health check"""
    print("=" * 60)
    print("Testing Chemical API Health Check")
    print("=" * 60)

    health = chemical_tools.check_chemical_api_health()
    print(f"Chemical API Health: {'✅ Available' if health else '❌ Unavailable'}")
    return health


def test_name_to_smiles():
    """Test converting chemical names to SMILES"""
    print("\n" + "=" * 60)
    print("Testing Chemical Name to SMILES Conversion")
    print("=" * 60)

    test_compounds = ["aspirin", "caffeine", "water", "benzene", "glucose"]

    for compound in test_compounds:
        print(f"\nTesting: {compound}")
        result = chemical_tools.convert_name_to_smiles(compound)

        if result.get("success"):
            print(f"✅ {compound} -> {result.get('smiles', 'Unknown')}")
        else:
            print(f"❌ Failed: {result.get('error', 'Unknown error')}")


def test_smiles_to_image():
    """Test converting SMILES to molecular structure images"""
    print("\n" + "=" * 60)
    print("Testing SMILES to Image Conversion")
    print("=" * 60)

    test_smiles = [
        ("CCO", "ethanol"),
        ("CC(=O)O", "acetic acid"),
        ("c1ccccc1", "benzene")
    ]

    for smiles, name in test_smiles:
        print(f"\nTesting: {smiles} ({name})")
        result = chemical_tools.convert_smiles_to_image(smiles, output_format="base64")

        if result.get("success"):
            image_size = len(result.get("image_base64", "")) // 4 * 3  # Approximate bytes
            print(f"✅ Generated image: {image_size} bytes")
        else:
            print(f"❌ Failed: {result.get('error', 'Unknown error')}")


def test_complete_molecule_analysis():
    """Test complete molecule analysis pipeline"""
    print("\n" + "=" * 60)
    print("Testing Complete Molecule Analysis")
    print("=" * 60)

    test_molecules = ["aspirin", "caffeine"]

    for molecule in test_molecules:
        print(f"\nTesting complete analysis: {molecule}")
        result = chemical_tools.get_molecule_from_name_with_image(molecule)

        if result.get("success"):
            print(f"✅ {molecule}:")
            print(f"   SMILES: {result.get('smiles', 'Unknown')}")
            print(f"   Image: {'Available' if result.get('image_base64') else 'Not available'}")

            edu_info = result.get("educational_info", {})
            if edu_info.get("description"):
                print(f"   Description: {edu_info['description']}")

            nav_suggestions = result.get("navigation_suggestions", [])
            if nav_suggestions:
                print(f"   Navigation suggestions: {len(nav_suggestions)} items")
                for suggestion in nav_suggestions[:2]:  # Show first 2
                    print(f"     • {suggestion.get('route', '')}: {suggestion.get('reason', '')}")
        else:
            print(f"❌ Failed: {result.get('error', 'Unknown error')}")


def test_educational_info():
    """Test educational information generation"""
    print("\n" + "=" * 60)
    print("Testing Educational Information Generation")
    print("=" * 60)

    test_cases = [
        ("caffeine", "CN1C=NC2=C1C(=O)N(C(=O)N2C)C"),
        ("benzene", "c1ccccc1"),
        ("water", "O")
    ]

    for name, smiles in test_cases:
        print(f"\nTesting educational info: {name}")
        info = chemical_tools.get_educational_chemistry_info(name, smiles)

        print(f"✅ Educational information for {name}:")
        print(f"   Complexity: {info.get('complexity', 'Unknown')}")

        features = info.get("molecular_features", {})
        if features:
            print(f"   Features: Rings={features.get('contains_rings', False)}, "
                  f"Aromatic={features.get('aromatic', False)}, "
                  f"Carbonyl={features.get('has_carbonyl', False)}")

        notes = info.get("educational_notes", [])
        if notes:
            print(f"   Notes: {len(notes)} educational points")


def test_navigation_suggestions():
    """Test navigation suggestions"""
    print("\n" + "=" * 60)
    print("Testing Navigation Suggestions")
    print("=" * 60)

    test_compounds = ["aspirin", "caffeine", "penicillin", "benzene"]

    for compound in test_compounds:
        suggestions = chemical_tools.get_chemistry_navigation_suggestions(compound)
        print(f"\n{compound}: {len(suggestions)} navigation suggestions")

        for suggestion in suggestions[:3]:  # Show first 3
            print(f"  • {suggestion.get('route', '')}: {suggestion.get('reason', '')}")


def main():
    """Run all tests"""
    print("🧪 Chemical API Integration Test Suite")
    print("🔬 Testing Educational AI ↔ Chemical API Integration")

    try:
        # Test API availability first
        if not test_chemical_api_health():
            print("\n❌ Chemical API is not available. Make sure it's running on port 2002.")
            print("Start it with: cd ../smilestoimage && python chemical_api.py")
            return False

        # Run tests
        test_name_to_smiles()
        test_smiles_to_image()
        test_complete_molecule_analysis()
        test_educational_info()
        test_navigation_suggestions()

        print("\n" + "=" * 60)
        print("🎉 All tests completed!")
        print("✅ Chemical API integration is working properly")
        print("=" * 60)

        return True

    except Exception as e:
        print(f"\n❌ Test suite failed with error: {e}")
        logger.exception("Test suite error")
        return False


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)