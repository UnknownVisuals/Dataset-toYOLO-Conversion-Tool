"""
JSON annotation format loader for YOLO converter.

This module handles loading and parsing JSON format annotation files.
"""

import json
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple


class JSONAnnotationLoader:
    """Loader for JSON format annotation files."""

    def __init__(self, annotation_keys: Dict[str, str]):
        """
        Initialize the JSON annotation loader.

        Args:
            annotation_keys: Dictionary mapping expected keys in JSON files
        """
        self.keys = annotation_keys

    def load_annotation(self, annotation_path: Path) -> Optional[Dict[str, Any]]:
        """
        Load JSON annotation file.

        Args:
            annotation_path: Path to JSON annotation file

        Returns:
            Parsed annotation data or None if loading fails
        """
        try:
            with open(annotation_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            print(f"Error loading JSON {annotation_path}: {e}")
            return None

    def get_image_dimensions(self, data: Dict[str, Any]) -> Tuple[int, int]:
        """
        Extract image dimensions from annotation data.

        Args:
            data: Parsed annotation data

        Returns:
            Tuple of (width, height)
        """
        images_data = data[self.keys["images"]]
        width = images_data[self.keys["width"]]
        height = images_data[self.keys["height"]]
        return width, height

    def get_annotations(self, data: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        Extract annotations list from annotation data.

        Args:
            data: Parsed annotation data

        Returns:
            List of annotation objects
        """
        return data[self.keys["annotations"]]

    def get_category_id(self, annotation: Dict[str, Any]) -> int:
        """
        Extract category ID from annotation.

        Args:
            annotation: Single annotation object

        Returns:
            Category/class ID
        """
        return annotation[self.keys["category_id"]]

    def get_bbox_coordinates(self, annotation: Dict[str, Any]) -> List[float]:
        """
        Extract bounding box coordinates from annotation.

        Args:
            annotation: Single annotation object

        Returns:
            List of coordinates (format depends on bbox_key configuration)
        """
        bbox_key = self.keys["bbox"]
        return annotation[bbox_key]

    def is_polygon_format(self) -> bool:
        """
        Check if the annotation format uses polygon coordinates.

        Returns:
            True if polygon format, False if direct bbox format
        """
        return self.keys["bbox"] == "poly"
