"""
YOLO Converter Package - A modular dataset to YOLO conversion tool.

This package provides tools for converting various dataset formats to YOLO format,
with support for both Oriented Bounding Boxes (OBB) and Horizontal Bounding Boxes (HBB).

Modules:
    core: Core conversion functionality
    config: Configuration management
    formats: Format-specific converters
    utils: Utility functions
    validators: Data validation functions
"""

__version__ = "2.0.0"
__author__ = "Dataset Conversion Tool"
__description__ = "A modular tool for converting datasets to YOLO format"

# Import main classes for easy access
try:
    from .core.converter import YOLOConverter
    from .config.manager import ConfigManager
    from .formats.json_format import JSONAnnotationLoader
    from .utils.bbox import BoundingBoxUtils

    __all__ = [
        "YOLOConverter",
        "ConfigManager",
        "JSONAnnotationLoader",
        "BoundingBoxUtils",
    ]
except ImportError as e:
    # Handle import errors gracefully during development
    print(f"Warning: Could not import some modules: {e}")
    __all__ = []
