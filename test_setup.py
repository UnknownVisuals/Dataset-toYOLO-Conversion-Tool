#!/usr/bin/env python3
"""
Simple test script to verify the modular YOLO converter setup.
"""

import sys
from pathlib import Path

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent / "src"))


def test_imports():
    """Test that all modules can be imported."""
    print("🧪 Testing module imports...")

    try:
        from yolo_converter.config.manager import ConfigManager

        print("✅ ConfigManager imported successfully")

        from yolo_converter.utils.bbox import BoundingBoxUtils

        print("✅ BoundingBoxUtils imported successfully")

        from yolo_converter.formats.json_format import JSONAnnotationLoader

        print("✅ JSONAnnotationLoader imported successfully")

        from yolo_converter.validators.validation import BBoxValidator

        print("✅ BBoxValidator imported successfully")

        from yolo_converter.core.converter import YOLOConverter

        print("✅ YOLOConverter imported successfully")

        from yolo_converter import YOLOConverter as MainConverter

        print("✅ Main package import successful")

        return True

    except ImportError as e:
        print(f"❌ Import error: {e}")
        return False


def test_config_loading():
    """Test configuration loading."""
    print("\n🧪 Testing configuration loading...")

    try:
        from yolo_converter.config.manager import ConfigManager

        # Test default config
        config_manager = ConfigManager()
        print("✅ Default configuration loaded")

        # Test SODA-A HBB config
        hbb_config_path = Path("configs/soda_a_hbb.yaml")
        if hbb_config_path.exists():
            hbb_config = ConfigManager(hbb_config_path)
            print(
                f"✅ SODA-A HBB config loaded (format: {hbb_config.config['output']['format']})"
            )
        else:
            print("⚠️  SODA-A HBB config file not found")

        # Test SODA-A OBB config
        obb_config_path = Path("configs/soda_a_obb.yaml")
        if obb_config_path.exists():
            obb_config = ConfigManager(obb_config_path)
            print(
                f"✅ SODA-A OBB config loaded (format: {obb_config.config['output']['format']})"
            )
        else:
            print("⚠️  SODA-A OBB config file not found")

        return True

    except Exception as e:
        print(f"❌ Configuration test error: {e}")
        return False


def test_bbox_utils():
    """Test bounding box utilities."""
    print("\n🧪 Testing bounding box utilities...")

    try:
        from yolo_converter.utils.bbox import BoundingBoxUtils

        # Test polygon to AABB conversion
        poly_coords = [10, 10, 50, 10, 50, 40, 10, 40]
        xmin, ymin, xmax, ymax = BoundingBoxUtils.poly_to_aabb(poly_coords)
        print(f"✅ Polygon to AABB: [{xmin}, {ymin}, {xmax}, {ymax}]")

        # Test AABB to YOLO HBB conversion
        center_x, center_y, width, height = BoundingBoxUtils.aabb_to_yolo_hbb(
            xmin, ymin, xmax, ymax, 100, 100
        )
        print(
            f"✅ AABB to YOLO HBB: [{center_x:.3f}, {center_y:.3f}, {width:.3f}, {height:.3f}]"
        )

        # Test YOLO line formatting
        line = BoundingBoxUtils.format_yolo_line(
            0, (center_x, center_y, width, height), 3
        )
        print(f"✅ YOLO line format: '{line}'")

        return True

    except Exception as e:
        print(f"❌ BBox utils test error: {e}")
        return False


def main():
    """Run all tests."""
    print("🚀 Running YOLO Converter Module Tests")
    print("=" * 50)

    tests_passed = 0
    total_tests = 3

    if test_imports():
        tests_passed += 1

    if test_config_loading():
        tests_passed += 1

    if test_bbox_utils():
        tests_passed += 1

    print(f"\n📊 Test Results: {tests_passed}/{total_tests} tests passed")

    if tests_passed == total_tests:
        print("🎉 All tests passed! The modular YOLO converter is ready to use.")
        print("\n🚀 Quick start:")
        print("   python main.py -c configs/soda_a_hbb.yaml")
        return 0
    else:
        print("❌ Some tests failed. Please check the setup.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
