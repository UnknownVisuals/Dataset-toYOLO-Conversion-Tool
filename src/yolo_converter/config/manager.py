"""
Configuration management for YOLO converter.

This module handles loading, merging, and validating configuration files
for the dataset to YOLO conversion process.
"""

import json
from pathlib import Path
from typing import Dict, Any, Optional, Union


class ConfigManager:
    """Manages configuration loading and validation for YOLO conversion."""

    DEFAULT_CONFIG = {
        # Class mapping
        "classes": {
            0: "plane",
            1: "ship",
            2: "storage-tank",
            3: "baseball-diamond",
            4: "tennis-court",
            5: "basketball-court",
            6: "ground-track-field",
            7: "harbor",
            8: "bridge",
            9: "roundabout",
        },
        # File extensions
        "extensions": {
            "image": [".jpg", ".jpeg", ".png", ".bmp", ".tiff"],
            "annotation": [".json", ".xml", ".txt"],
            "label": ".txt",
            "config": ".yaml",
        },
        # Directory structure
        "directories": {
            "images": "images",
            "annotations": "annotations",
            "labels": "labels",
            "temp_labels": "temp_yolo_labels",
        },
        # Dataset splits
        "splits": ["train", "val", "test"],
        # Annotation format settings
        "annotation_format": {
            "type": "json",
            "keys": {
                "images": "images",
                "annotations": "annotations",
                "width": "width",
                "height": "height",
                "category_id": "category_id",
                "bbox": "poly",  # or "bbox" for direct bbox format
            },
        },
        # Output settings
        "output": {
            "name": "yolo_ready",
            "coordinate_precision": 6,
            "create_empty_labels": True,
            "validate_boxes": True,
            "relative_paths": True,
            "format": "hbb",  # "hbb" for horizontal bounding box, "obb" for oriented bounding box
        },
        # Validation settings
        "validation": {
            "min_box_area": 0,
            "max_box_area": 1.0,
            "clamp_coordinates": True,
            "skip_invalid_boxes": True,
        },
    }

    def __init__(self, config_path: Optional[Union[str, Path]] = None):
        """
        Initialize the configuration manager.

        Args:
            config_path: Path to configuration file (JSON or YAML)
        """
        self.config = self.DEFAULT_CONFIG.copy()

        if config_path:
            user_config = self.load_config_file(config_path)
            self.merge_config(self.config, user_config)

        self.validate_config()

    @staticmethod
    def load_config_file(config_path: Union[str, Path]) -> Dict[str, Any]:
        """
        Load configuration from file.

        Args:
            config_path: Path to configuration file

        Returns:
            Configuration dictionary

        Raises:
            FileNotFoundError: If config file doesn't exist
            ValueError: If config format is invalid
        """
        config_file = Path(config_path)

        if not config_file.exists():
            raise FileNotFoundError(f"Configuration file not found: {config_file}")

        try:
            with open(config_file, "r", encoding="utf-8") as f:
                if config_file.suffix.lower() in [".yaml", ".yml"]:
                    return ConfigManager._parse_simple_yaml(f.read())
                elif config_file.suffix.lower() == ".json":
                    return json.load(f)
                else:
                    raise ValueError(f"Unsupported config format: {config_file.suffix}")
        except Exception as e:
            raise ValueError(f"Error loading config file {config_file}: {e}")

    @staticmethod
    def _parse_simple_yaml(content: str) -> Dict[str, Any]:
        """
        Simple YAML parser for basic configurations (avoids external dependencies).

        Args:
            content: YAML content as string

        Returns:
            Parsed configuration dictionary
        """
        config = {}
        current_section = None
        current_dict = None

        for line in content.split("\n"):
            original_line = line
            line = line.strip()

            if not line or line.startswith("#"):
                continue

            # Check indentation level
            indent_level = len(original_line) - len(original_line.lstrip())

            if ":" in line:
                key, value = line.split(":", 1)
                key = key.strip()
                value = value.strip()

                if indent_level == 0:
                    # Top level key
                    if not value:
                        # Section header
                        config[key] = {}
                        current_section = key
                        current_dict = config[key]
                    else:
                        # Simple key-value
                        config[key] = ConfigManager._parse_yaml_value(value)
                        current_section = None
                        current_dict = None
                elif indent_level > 0 and current_dict is not None:
                    # Nested key
                    if key.isdigit():
                        # Numeric key (like class mapping)
                        current_dict[int(key)] = ConfigManager._parse_yaml_value(value)
                    else:
                        # String key
                        if not value:
                            # Nested section
                            current_dict[key] = {}
                        else:
                            current_dict[key] = ConfigManager._parse_yaml_value(value)

        return config

    @staticmethod
    def _parse_yaml_value(value: str) -> Any:
        """Parse a YAML value string."""
        if not value:
            return ""

        # Remove inline comments
        if "#" in value:
            value = value.split("#")[0].strip()

        # Handle quoted strings
        if (value.startswith('"') and value.endswith('"')) or (
            value.startswith("'") and value.endswith("'")
        ):
            return value[1:-1]

        # Handle boolean values
        if value.lower() in ["true", "false"]:
            return value.lower() == "true"

        # Handle numeric values
        if value.isdigit():
            return int(value)

        if value.replace(".", "").replace("-", "").isdigit():
            return float(value)

        # Handle lists
        if value.startswith("[") and value.endswith("]"):
            items = []
            for item in value[1:-1].split(","):
                item = item.strip().strip('"').strip("'")
                items.append(item)
            return items

        # Return as string
        return value

    @staticmethod
    def merge_config(base: Dict[str, Any], override: Dict[str, Any]) -> None:
        """
        Recursively merge configuration dictionaries.

        Args:
            base: Base configuration to merge into
            override: Override configuration
        """
        for key, value in override.items():
            if key in base and isinstance(base[key], dict) and isinstance(value, dict):
                ConfigManager.merge_config(base[key], value)
            else:
                base[key] = value

    def validate_config(self) -> None:
        """
        Validate the configuration settings.

        Raises:
            ValueError: If configuration is invalid
        """
        # Validate class mapping - check if it's a dict and has content
        classes = self.config.get("classes", {})
        if not classes or not isinstance(classes, dict):
            raise ValueError("Class mapping cannot be empty and must be a dictionary")

        # Validate splits
        splits = self.config.get("splits", [])
        if not splits or not isinstance(splits, list):
            raise ValueError("At least one split must be defined")

        # Validate output format
        valid_formats = ["hbb", "obb"]
        output_format = self.config.get("output", {}).get("format", "hbb")
        if output_format not in valid_formats:
            raise ValueError(
                f"Invalid output format: {output_format}. Must be one of {valid_formats}"
            )

    def get_class_names(self) -> list:
        """Get list of class names."""
        return list(self.config["classes"].values())

    def get_class_mapping(self) -> Dict[int, str]:
        """Get class ID to name mapping."""
        return self.config["classes"]

    def is_obb_format(self) -> bool:
        """Check if output format is oriented bounding box."""
        return self.config["output"]["format"] == "obb"

    def is_hbb_format(self) -> bool:
        """Check if output format is horizontal bounding box."""
        return self.config["output"]["format"] == "hbb"

    def print_summary(self) -> None:
        """Print configuration summary."""
        print("📋 Configuration Summary:")
        print(f"   Classes: {len(self.config['classes'])} classes")
        print(f"   Splits: {', '.join(self.config['splits'])}")
        print(f"   Image extensions: {', '.join(self.config['extensions']['image'])}")
        print(f"   Annotation format: {self.config['annotation_format']['type']}")
        print(f"   Output format: {self.config['output']['format'].upper()}")
        print(
            f"   Coordinate precision: {self.config['output']['coordinate_precision']}"
        )
