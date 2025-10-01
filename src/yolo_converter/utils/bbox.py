"""
Bounding box utilities for coordinate transformations and validations.

This module provides utility functions for working with bounding boxes,
including coordinate transformations, format conversions, and validations.
"""

from typing import List, Tuple
import math


class BoundingBoxUtils:
    """Utility functions for bounding box operations."""

    @staticmethod
    def poly_to_aabb(coords: List[float]) -> Tuple[float, float, float, float]:
        """
        Convert polygon coordinates to axis-aligned bounding box.

        Args:
            coords: List of polygon coordinates [x1, y1, x2, y2, ...]

        Returns:
            Tuple of (xmin, ymin, xmax, ymax)
        """
        xs = coords[0::2]
        ys = coords[1::2]
        xmin, xmax = min(xs), max(xs)
        ymin, ymax = min(ys), max(ys)
        return xmin, ymin, xmax, ymax

    @staticmethod
    def bbox_to_aabb(bbox: List[float]) -> Tuple[float, float, float, float]:
        """
        Convert bbox format [x, y, width, height] to [xmin, ymin, xmax, ymax].

        Args:
            bbox: Bounding box in [x, y, width, height] format

        Returns:
            Tuple of (xmin, ymin, xmax, ymax)
        """
        x, y, w, h = bbox
        return x, y, x + w, y + h

    @staticmethod
    def aabb_to_yolo_hbb(
        xmin: float,
        ymin: float,
        xmax: float,
        ymax: float,
        img_width: int,
        img_height: int,
    ) -> Tuple[float, float, float, float]:
        """
        Convert axis-aligned bounding box to YOLO horizontal bounding box format.

        Args:
            xmin, ymin, xmax, ymax: Bounding box coordinates
            img_width, img_height: Image dimensions

        Returns:
            Tuple of normalized (center_x, center_y, width, height)
        """
        # Calculate center and dimensions
        center_x = (xmin + xmax) / 2.0
        center_y = (ymin + ymax) / 2.0
        width = xmax - xmin
        height = ymax - ymin

        # Normalize to [0, 1]
        center_x /= img_width
        center_y /= img_height
        width /= img_width
        height /= img_height

        return center_x, center_y, width, height

    @staticmethod
    def poly_to_yolo_obb(
        coords: List[float], img_width: int, img_height: int
    ) -> Tuple[float, float, float, float, float]:
        """
        Convert polygon coordinates to YOLO oriented bounding box format.

        Args:
            coords: List of polygon coordinates [x1, y1, x2, y2, x3, y3, x4, y4]
            img_width, img_height: Image dimensions

        Returns:
            Tuple of normalized (center_x, center_y, width, height, angle)
        """
        if len(coords) < 8:
            raise ValueError("Polygon must have at least 4 points (8 coordinates)")

        # Extract points
        points = [(coords[i], coords[i + 1]) for i in range(0, len(coords), 2)]

        # Calculate center
        center_x = sum(p[0] for p in points) / len(points)
        center_y = sum(p[1] for p in points) / len(points)

        # For oriented bounding box, we need to find the minimum area rectangle
        # For simplicity, we'll use the first edge to determine orientation
        if len(points) >= 4:
            p1, p2 = points[0], points[1]

            # Calculate angle
            dx = p2[0] - p1[0]
            dy = p2[1] - p1[1]
            angle = math.atan2(dy, dx)

            # Calculate width and height based on the oriented rectangle
            # This is a simplified approach - for more accuracy, use minimum area rectangle algorithm
            width = math.sqrt(dx**2 + dy**2)

            # Find perpendicular edge for height
            if len(points) >= 4:
                p3 = points[2]
                dx_h = p3[0] - p2[0]
                dy_h = p3[1] - p2[1]
                height = math.sqrt(dx_h**2 + dy_h**2)
            else:
                height = width  # Fallback for incomplete polygons
        else:
            # Fallback to axis-aligned if insufficient points
            xmin, ymin, xmax, ymax = BoundingBoxUtils.poly_to_aabb(coords)
            width = xmax - xmin
            height = ymax - ymin
            angle = 0.0

        # Normalize coordinates
        center_x /= img_width
        center_y /= img_height
        width /= img_width
        height /= img_height

        return center_x, center_y, width, height, angle

    @staticmethod
    def validate_bbox(
        xmin: float,
        ymin: float,
        xmax: float,
        ymax: float,
        img_width: int,
        img_height: int,
        clamp: bool = True,
    ) -> Tuple[float, float, float, float, bool]:
        """
        Validate and optionally clamp bounding box coordinates.

        Args:
            xmin, ymin, xmax, ymax: Bounding box coordinates
            img_width, img_height: Image dimensions
            clamp: Whether to clamp coordinates to image boundaries

        Returns:
            Tuple of (validated_xmin, validated_ymin, validated_xmax, validated_ymax, is_valid)
        """
        if clamp:
            xmin = max(0, xmin)
            ymin = max(0, ymin)
            xmax = min(img_width, xmax)
            ymax = min(img_height, ymax)

        # Check if box is valid
        is_valid = (
            xmax > xmin
            and ymax > ymin
            and xmin >= 0
            and ymin >= 0
            and xmax <= img_width
            and ymax <= img_height
        )

        return xmin, ymin, xmax, ymax, is_valid

    @staticmethod
    def calculate_box_area(
        xmin: float,
        ymin: float,
        xmax: float,
        ymax: float,
        img_width: int,
        img_height: int,
    ) -> float:
        """
        Calculate normalized bounding box area.

        Args:
            xmin, ymin, xmax, ymax: Bounding box coordinates
            img_width, img_height: Image dimensions

        Returns:
            Normalized area (0-1)
        """
        box_area = (xmax - xmin) * (ymax - ymin)
        image_area = img_width * img_height
        return box_area / image_area if image_area > 0 else 0.0

    @staticmethod
    def format_yolo_line(
        class_id: int, coordinates: Tuple[float, ...], precision: int = 6
    ) -> str:
        """
        Format a YOLO annotation line.

        Args:
            class_id: Object class ID
            coordinates: Normalized coordinates (varies by format)
            precision: Decimal precision for coordinates

        Returns:
            Formatted YOLO annotation line
        """
        coord_str = " ".join(f"{coord:.{precision}f}" for coord in coordinates)
        return f"{class_id} {coord_str}"
