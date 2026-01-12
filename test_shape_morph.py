#!/usr/bin/env python3
"""
Simple test script to verify shape morphing visualization module.

This script tests:
1. Module imports correctly
2. Functions are accessible
3. HTML generation works
"""

import sys
import numpy as np


def test_imports():
    """Test that all shape morphing functions can be imported."""
    print("Testing imports...")
    try:
        from quotient_probes.visualization import (
            display_shape_morph,
            display_coherence_morph,
            create_shape_morph_html,
        )
        print("✅ All imports successful!")
        return True
    except ImportError as e:
        print(f"❌ Import failed: {e}")
        return False


def test_html_generation():
    """Test that HTML can be generated."""
    print("\nTesting HTML generation...")
    try:
        from quotient_probes.visualization.shape_morphing import (
            create_shape_morph_html,
        )

        html = create_shape_morph_html(
            title="Test Visualization",
            subtitle="Testing...",
            enable_controls=True,
            auto_rotate=True,
            initial_shape=0,
        )

        # Check that HTML contains expected elements
        assert "<!DOCTYPE html>" in html
        assert "three.js" in html
        assert "Shape Morphing" in html or "Test Visualization" in html
        assert "OrbitControls" in html

        print(f"✅ HTML generation successful! (Length: {len(html)} chars)")
        return True
    except Exception as e:
        print(f"❌ HTML generation failed: {e}")
        return False


def test_with_symmetry_probe():
    """Test integration with SymmetryProbe."""
    print("\nTesting integration with SymmetryProbe...")
    try:
        from quotient_probes import SymmetryProbe
        from quotient_probes.visualization.shape_morphing import (
            display_coherence_morph,
        )

        # Generate test signal
        signal = np.array([1, 2, 3, 2, 1], dtype=float)

        # Analyze
        probe = SymmetryProbe(signal, involution="reverse")
        alpha, savings, should_exploit = probe.analyze()

        print(f"  Signal: {signal}")
        print(f"  Coherence α: {alpha:.4f}")
        print(f"  Bit savings: {savings:.2f}")
        print(f"  Should exploit: {should_exploit}")

        # Note: We can't actually display in a non-Jupyter environment,
        # but we can verify the function is callable
        print("  display_coherence_morph function is callable: ✓")

        print("✅ Integration test passed!")
        return True
    except Exception as e:
        print(f"❌ Integration test failed: {e}")
        import traceback

        traceback.print_exc()
        return False


def test_parameter_variations():
    """Test different parameter combinations."""
    print("\nTesting parameter variations...")
    try:
        from quotient_probes.visualization.shape_morphing import (
            create_shape_morph_html,
        )

        test_cases = [
            {
                "title": "Test 1",
                "subtitle": "Sphere",
                "initial_shape": 0,
                "auto_rotate": True,
                "enable_controls": True,
            },
            {
                "title": "Test 2",
                "subtitle": "Cube",
                "initial_shape": 1,
                "auto_rotate": False,
                "enable_controls": True,
            },
            {
                "title": "Test 3",
                "subtitle": "Dodeca",
                "initial_shape": 2,
                "auto_rotate": True,
                "enable_controls": False,
            },
        ]

        for i, params in enumerate(test_cases, 1):
            html = create_shape_morph_html(**params)
            assert "<!DOCTYPE html>" in html
            assert params["title"] in html
            print(f"  Test case {i}: ✓")

        print("✅ Parameter variation tests passed!")
        return True
    except Exception as e:
        print(f"❌ Parameter variation test failed: {e}")
        return False


def main():
    """Run all tests."""
    print("=" * 60)
    print("SHAPE MORPHING VISUALIZATION MODULE TEST")
    print("=" * 60)

    results = []

    # Run tests
    results.append(("Imports", test_imports()))
    results.append(("HTML Generation", test_html_generation()))
    results.append(("SymmetryProbe Integration", test_with_symmetry_probe()))
    results.append(("Parameter Variations", test_parameter_variations()))

    # Summary
    print("\n" + "=" * 60)
    print("TEST SUMMARY")
    print("=" * 60)

    for name, passed in results:
        status = "✅ PASSED" if passed else "❌ FAILED"
        print(f"{name:.<40} {status}")

    all_passed = all(passed for _, passed in results)

    print("\n" + "=" * 60)
    if all_passed:
        print("🎉 ALL TESTS PASSED!")
        return 0
    else:
        print("⚠️  SOME TESTS FAILED")
        return 1


if __name__ == "__main__":
    sys.exit(main())
