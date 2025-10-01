"""
File utility functions for the YOLO converter.

This module provides file and path manipulation utilities.
"""

from pathlib import Path
from typing import List, Optional, Union


class FileUtils:
    """Utility functions for file operations."""

    @staticmethod
    def find_matching_image(
        label_path: Path, image_dir: Path, image_extensions: List[str]
    ) -> Optional[Path]:
        """
        Find matching image file for a label file.

        Args:
            label_path: Path to label file
            image_dir: Directory containing images
            image_extensions: List of valid image extensions

        Returns:
            Path to matching image file or None if not found
        """
        base_name = label_path.stem

        for ext in image_extensions:
            img_path = image_dir / f"{base_name}{ext}"
            if img_path.exists():
                return img_path

        return None

    @staticmethod
    def find_files_by_extensions(directory: Path, extensions: List[str]) -> List[Path]:
        """
        Find all files with specified extensions in directory.

        Args:
            directory: Directory to search
            extensions: List of file extensions to search for

        Returns:
            List of matching file paths
        """
        files = []
        for ext in extensions:
            pattern = f"*{ext}"
            files.extend(directory.glob(pattern))

        return sorted(files)

    @staticmethod
    def ensure_directory(path: Union[str, Path]) -> Path:
        """
        Ensure directory exists, create if necessary.

        Args:
            path: Directory path

        Returns:
            Path object
        """
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        return path

    @staticmethod
    def get_relative_path(target: Path, base: Path) -> str:
        """
        Get relative path from base to target.

        Args:
            target: Target path
            base: Base path

        Returns:
            Relative path as string
        """
        try:
            return str(target.relative_to(base))
        except ValueError:
            # If not relative, return absolute path
            return str(target.resolve())
