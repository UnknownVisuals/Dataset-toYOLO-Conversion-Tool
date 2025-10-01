"""
Data validation functions for YOLO converter.

This module provides validation functions for bounding boxes,
annotations, and dataset integrity.
"""

from typing import Tuple, Dict, Any


class BBoxValidator:
    """Validator for bounding box data."""

    def __init__(
        self,
        min_area: float = 0.0,
        max_area: float = 1.0,
        clamp_coordinates: bool = True,
        skip_invalid: bool = True,
    ):
        """
        Initialize the bounding box validator.

        Args:
            min_area: Minimum normalized box area (0-1)
            max_area: Maximum normalized box area (0-1)
            clamp_coordinates: Whether to clamp coordinates to image boundaries
            skip_invalid: Whether to skip invalid boxes or raise error
        """
        self.min_area = min_area
        self.max_area = max_area
        self.clamp_coordinates = clamp_coordinates
        self.skip_invalid = skip_invalid

    def validate_area(self, area: float) -> bool:
        """
        Validate bounding box area.

        Args:
            area: Normalized box area

        Returns:
            True if area is valid
        """
        return self.min_area <= area <= self.max_area

    def validate_coordinates(
        self, xmin: float, ymin: float, xmax: float, ymax: float
    ) -> bool:
        """
        Validate bounding box coordinates.

        Args:
            xmin, ymin, xmax, ymax: Bounding box coordinates

        Returns:
            True if coordinates are valid
        """
        return xmax > xmin and ymax > ymin


class DatasetValidator:
    """Validator for dataset structure and integrity."""

    @staticmethod
    def validate_class_mapping(class_mapping: Dict[int, str]) -> bool:
        """
        Validate class mapping dictionary.

        Args:
            class_mapping: Dictionary mapping class IDs to names

        Returns:
            True if valid
        """
        if not class_mapping:
            return False

        # Check for duplicate class names
        class_names = list(class_mapping.values())
        return len(class_names) == len(set(class_names))

    @staticmethod
    def validate_splits(splits: list) -> bool:
        """
        Validate dataset splits.

        Args:
            splits: List of split names

        Returns:
            True if valid
        """
        return len(splits) > 0 and len(splits) == len(set(splits))
