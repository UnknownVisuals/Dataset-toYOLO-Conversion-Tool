"""
Core YOLO converter module.

This module contains the main YOLOConverter class that orchestrates
the conversion process from various dataset formats to YOLO format.
"""

import shutil
from pathlib import Path
from typing import Dict, List, Optional, Union
from collections import Counter

from ..config.manager import ConfigManager
from ..formats.json_format import JSONAnnotationLoader
from ..utils.bbox import BoundingBoxUtils
from ..utils.file_utils import FileUtils
from ..validators.validation import BBoxValidator


class YOLOConverter:
    """Main converter class for dataset to YOLO format conversion."""

    def __init__(
        self,
        dataset_root: Union[str, Path],
        config_manager: Optional[ConfigManager] = None,
        output_dir: Optional[Union[str, Path]] = None,
        output_name: Optional[str] = None,
    ):
        """
        Initialize the YOLO converter.

        Args:
            dataset_root: Path to the dataset root directory
            config_manager: Configuration manager instance
            output_dir: Custom output directory
            output_name: Custom output folder name
        """
        self.dataset_root = Path(dataset_root).resolve()
        self.config_manager = config_manager or ConfigManager()
        self.config = self.config_manager.config

        # Override output settings if provided
        if output_name:
            self.config["output"]["name"] = output_name

        # Set up paths
        self.images_dir = self.dataset_root / self.config["directories"]["images"]
        self.annotations_dir = (
            self.dataset_root / self.config["directories"]["annotations"]
        )
        self.custom_output_dir = Path(output_dir) if output_dir else None
        self.output_dir = None

        # Initialize components
        self.annotation_loader = JSONAnnotationLoader(
            self.config["annotation_format"]["keys"]
        )
        self.bbox_validator = BBoxValidator(
            min_area=self.config["validation"]["min_box_area"],
            max_area=self.config["validation"]["max_box_area"],
            clamp_coordinates=self.config["validation"]["clamp_coordinates"],
            skip_invalid=self.config["validation"]["skip_invalid_boxes"],
        )

        # Statistics tracking
        self.stats = {}

        # Validate setup
        self._validate_setup()

    def _validate_setup(self) -> None:
        """Validate the converter setup."""
        if not self.dataset_root.exists():
            raise FileNotFoundError(f"Dataset root not found: {self.dataset_root}")

        if not self.images_dir.exists():
            raise FileNotFoundError(f"Images directory not found: {self.images_dir}")

        if not self.annotations_dir.exists():
            raise FileNotFoundError(
                f"Annotations directory not found: {self.annotations_dir}"
            )

    def convert_single_annotation(self, annotation_path: Path) -> List[str]:
        """
        Convert a single annotation file to YOLO format lines.

        Args:
            annotation_path: Path to annotation file

        Returns:
            List of YOLO format lines
        """
        output_lines = []

        # Load annotation data
        data = self.annotation_loader.load_annotation(annotation_path)
        if not data:
            return []

        try:
            # Get image dimensions
            img_width, img_height = self.annotation_loader.get_image_dimensions(data)

            # Process each annotation
            annotations = self.annotation_loader.get_annotations(data)
            for ann in annotations:
                try:
                    # Get category ID
                    category_id = self.annotation_loader.get_category_id(ann)

                    # Skip if category not in class mapping
                    if category_id not in self.config["classes"]:
                        print(
                            f"Warning: category_id {category_id} not in class mapping, skipping"
                        )
                        continue

                    # Get bounding box coordinates
                    bbox_coords = self.annotation_loader.get_bbox_coordinates(ann)

                    # Convert based on format and output type
                    if self.config_manager.is_obb_format():
                        # Oriented Bounding Box output
                        if self.annotation_loader.is_polygon_format():
                            yolo_coords = BoundingBoxUtils.poly_to_yolo_obb(
                                bbox_coords, img_width, img_height
                            )
                        else:
                            # Convert bbox to polygon first, then to OBB
                            xmin, ymin, xmax, ymax = BoundingBoxUtils.bbox_to_aabb(
                                bbox_coords
                            )
                            # Create polygon from bbox
                            poly_coords = [
                                xmin,
                                ymin,
                                xmax,
                                ymin,
                                xmax,
                                ymax,
                                xmin,
                                ymax,
                            ]
                            yolo_coords = BoundingBoxUtils.poly_to_yolo_obb(
                                poly_coords, img_width, img_height
                            )
                    else:
                        # Horizontal Bounding Box output (default)
                        if self.annotation_loader.is_polygon_format():
                            xmin, ymin, xmax, ymax = BoundingBoxUtils.poly_to_aabb(
                                bbox_coords
                            )
                        else:
                            xmin, ymin, xmax, ymax = BoundingBoxUtils.bbox_to_aabb(
                                bbox_coords
                            )

                        # Validate and process box
                        xmin, ymin, xmax, ymax, is_valid = (
                            BoundingBoxUtils.validate_bbox(
                                xmin,
                                ymin,
                                xmax,
                                ymax,
                                img_width,
                                img_height,
                                clamp=self.bbox_validator.clamp_coordinates,
                            )
                        )

                        if not is_valid:
                            if self.bbox_validator.skip_invalid:
                                continue
                            else:
                                raise ValueError(
                                    f"Invalid bounding box: [{xmin}, {ymin}, {xmax}, {ymax}]"
                                )

                        # Check area constraints
                        box_area = BoundingBoxUtils.calculate_box_area(
                            xmin, ymin, xmax, ymax, img_width, img_height
                        )

                        if not self.bbox_validator.validate_area(box_area):
                            if self.bbox_validator.skip_invalid:
                                continue
                            else:
                                raise ValueError(
                                    f"Box area {box_area} out of valid range"
                                )

                        # Convert to YOLO HBB format
                        yolo_coords = BoundingBoxUtils.aabb_to_yolo_hbb(
                            xmin, ymin, xmax, ymax, img_width, img_height
                        )

                    # Format output line
                    precision = self.config["output"]["coordinate_precision"]
                    line = BoundingBoxUtils.format_yolo_line(
                        category_id, yolo_coords, precision
                    )
                    output_lines.append(line)

                except Exception as e:
                    print(
                        f"Warning: Error processing annotation in {annotation_path}: {e}"
                    )
                    if not self.bbox_validator.skip_invalid:
                        raise

        except Exception as e:
            print(f"Error processing {annotation_path}: {e}")
            return []

        return output_lines

    def convert_annotations_to_yolo(self) -> Path:
        """Convert all annotation files to YOLO format."""
        print("🔄 Converting annotations to YOLO format...")

        temp_labels_dir = self.dataset_root / self.config["directories"]["temp_labels"]

        for split in self.config["splits"]:
            split_annotations_dir = self.annotations_dir / split
            split_labels_dir = temp_labels_dir / split

            if not split_annotations_dir.exists():
                print(
                    f"⚠️  Warning: {split_annotations_dir} not found, skipping {split}"
                )
                continue

            FileUtils.ensure_directory(split_labels_dir)

            # Get all annotation files for this split
            annotation_files = FileUtils.find_files_by_extensions(
                split_annotations_dir, self.config["extensions"]["annotation"]
            )

            print(f"   {split}: Converting {len(annotation_files)} annotations...")

            processed_count = 0
            for annotation_path in annotation_files:
                base_name = annotation_path.stem

                # Check if corresponding image exists
                image_path = FileUtils.find_matching_image(
                    annotation_path, self.images_dir, self.config["extensions"]["image"]
                )

                if not image_path:
                    print(
                        f"⚠️  Warning: No image found for annotation {annotation_path}"
                    )
                    continue

                # Convert annotation
                yolo_lines = self.convert_single_annotation(annotation_path)

                # Write YOLO format labels
                label_ext = self.config["extensions"]["label"]
                output_label_path = split_labels_dir / f"{base_name}{label_ext}"

                with open(output_label_path, "w", encoding="utf-8") as f:
                    if yolo_lines:
                        f.write("\n".join(yolo_lines))
                    elif self.config["output"]["create_empty_labels"]:
                        # Create empty file for images without annotations
                        pass

                processed_count += 1

            print(f"   ✅ {split}: Processed {processed_count} files")

        return temp_labels_dir

    def create_yolo_structure(self, temp_labels_dir: Path) -> None:
        """Create the final YOLO-ready folder structure."""
        print("\n📁 Creating YOLO-ready folder structure...")

        # Create output structure
        output_name = self.config["output"]["name"]
        if self.custom_output_dir:
            self.output_dir = self.custom_output_dir / output_name
        else:
            self.output_dir = self.dataset_root.parent / output_name

        if self.output_dir.exists():
            print(f"   🗑️  Removing existing {self.output_dir}")
            shutil.rmtree(self.output_dir)

        FileUtils.ensure_directory(self.output_dir)

        # Directory names from config
        images_dir_name = self.config["directories"]["images"]
        labels_dir_name = self.config["directories"]["labels"]

        for split in self.config["splits"]:
            # Create directories
            img_split_dir = FileUtils.ensure_directory(
                self.output_dir / images_dir_name / split
            )
            lbl_split_dir = FileUtils.ensure_directory(
                self.output_dir / labels_dir_name / split
            )

            # Source directories
            source_split_labels = temp_labels_dir / split

            if not source_split_labels.exists():
                print(
                    f"   ⚠️  Warning: {source_split_labels} not found, skipping {split}"
                )
                continue

            # Get label files for this split
            label_ext = self.config["extensions"]["label"]
            label_files = list(source_split_labels.glob(f"*{label_ext}"))
            image_files = []

            # Find corresponding images
            for label_file in label_files:
                image_path = FileUtils.find_matching_image(
                    label_file, self.images_dir, self.config["extensions"]["image"]
                )
                if image_path:
                    image_files.append(image_path)

            print(
                f"   {split}: Copying {len(image_files)} images and {len(label_files)} labels..."
            )

            # Copy images
            for img_path in image_files:
                dest_img = img_split_dir / img_path.name
                shutil.copy2(img_path, dest_img)

            # Copy labels
            for lbl_path in label_files:
                dest_lbl = lbl_split_dir / lbl_path.name
                shutil.copy2(lbl_path, dest_lbl)

            # Store stats
            self.stats[split] = {"images": len(image_files), "labels": len(label_files)}

        # Clean up temporary directory
        print("   🗑️  Cleaning up temporary files...")
        shutil.rmtree(temp_labels_dir)

        print("   ✅ YOLO structure created successfully!")

    def create_data_yaml(self) -> None:
        """Create the data.yaml configuration file."""
        print("\n📄 Creating data.yaml configuration...")

        # Directory names from config
        images_dir_name = self.config["directories"]["images"]

        # Use relative or absolute path based on config
        if self.config["output"]["relative_paths"]:
            dataset_root = "."
        else:
            dataset_root = (
                str(self.output_dir.resolve()) if self.output_dir else str(Path.cwd())
            )

        # Build configuration content
        config_lines = []
        config_lines.append("# Dataset Configuration for YOLO")
        config_lines.append(f"path: {dataset_root}  # dataset root dir")
        config_lines.append("")

        # Add split paths
        for split in self.config["splits"]:
            split_path = f"{images_dir_name}/{split}"
            config_lines.append(f"{split}: {split_path}")

        config_lines.append("")
        config_lines.append("names:")

        class_names = self.config_manager.get_class_names()
        for name in class_names:
            config_lines.append(f"  - {name}")
        config_lines.append("")

        # Write configuration file
        config_ext = self.config["extensions"]["config"]
        yaml_path = (
            self.output_dir / f"data{config_ext}"
            if self.output_dir
            else Path(f"data{config_ext}")
        )

        with open(yaml_path, "w", encoding="utf-8") as f:
            f.write("\n".join(config_lines))

        print(f"   ✅ Configuration saved: {yaml_path}")

    def analyze_dataset(self) -> None:
        """Analyze the converted dataset and provide statistics."""
        print("\n📊 Analyzing converted dataset...")

        total_images = 0
        total_objects = 0
        class_totals = Counter()

        labels_dir_name = self.config["directories"]["labels"]
        label_ext = self.config["extensions"]["label"]

        for split in self.config["splits"]:
            labels_dir = self.output_dir / labels_dir_name / split

            if not labels_dir.exists():
                continue

            label_files = list(labels_dir.glob(f"*{label_ext}"))
            split_objects = 0
            split_class_counts = Counter()

            for label_file in label_files:
                try:
                    with open(label_file, "r", encoding="utf-8") as f:
                        lines = f.readlines()

                    for line in lines:
                        line = line.strip()
                        if line:
                            parts = line.split()
                            if len(parts) >= 5:  # class_id + at least 4 coordinates
                                class_id = int(parts[0])
                                split_class_counts[class_id] += 1
                                split_objects += 1
                except Exception as e:
                    print(f"Warning: Error reading {label_file}: {e}")
                    continue

            # Update totals
            total_objects += split_objects
            class_totals.update(split_class_counts)

            # Store detailed stats
            if split in self.stats:
                self.stats[split]["objects"] = split_objects
                self.stats[split]["class_counts"] = split_class_counts

        # Calculate total images
        for split_stats in self.stats.values():
            if isinstance(split_stats, dict) and "images" in split_stats:
                total_images += split_stats["images"]

        self.stats["totals"] = {
            "images": total_images,
            "objects": total_objects,
            "class_counts": class_totals,
        }

    def print_summary(self) -> None:
        """Print comprehensive conversion summary."""
        print("\n" + "=" * 60)
        print("🎯 Dataset to YOLO Conversion Complete!")
        print("=" * 60)

        # Configuration summary
        self.config_manager.print_summary()

        # Split statistics
        print("\n📈 Dataset Statistics:")
        print(f"{'Split':<8} {'Images':<8} {'Labels':<8} {'Objects':<10}")
        print("-" * 40)

        for split in self.config["splits"]:
            if split in self.stats:
                stats = self.stats[split]
                print(
                    f"{split.upper():<8} {stats['images']:<8} {stats['labels']:<8} {stats['objects']:<10}"
                )

        # Totals
        if "totals" in self.stats:
            totals = self.stats["totals"]
            print("-" * 40)
            print(
                f"{'TOTAL':<8} {totals['images']:<8} {totals['images']:<8} {totals['objects']:<10}"
            )

            # Class distribution
            print("\n🏷️  Class Distribution:")
            print(f"{'ID':<3} {'Class Name':<20} {'Count':<10} {'Percentage':<10}")
            print("-" * 50)

            class_mapping = self.config_manager.get_class_mapping()
            for class_id, class_name in class_mapping.items():
                count = totals["class_counts"].get(class_id, 0)
                percentage = (
                    (count / totals["objects"] * 100) if totals["objects"] > 0 else 0
                )
                print(
                    f"{class_id:<3} {class_name:<20} {count:<10} {percentage:<10.2f}%"
                )

        # Output information
        print("\n📁 Output Location:")
        print(f"   Dataset: {self.output_dir}")
        config_ext = self.config["extensions"]["config"]
        if self.output_dir:
            config_path = self.output_dir / f"data{config_ext}"
            print(f"   Config:  {config_path}")

        print("\n🚀 Ready for YOLO Training!")
        format_type = "OBB" if self.config_manager.is_obb_format() else "HBB"
        print(f"   Format: YOLO {format_type}")
        print("   Example usage with YOLOv8:")
        print("   ```python")
        print("   from ultralytics import YOLO")
        print("   model = YOLO('yolov8n.pt')")
        if self.output_dir:
            config_path = self.output_dir / f"data{config_ext}"
            print(f"   model.train(data='{config_path}', epochs=100)")
        print("   ```")

    def convert(self) -> None:
        """Main conversion method."""
        print("🚀 Starting Dataset to YOLO Conversion")
        print("=" * 60)

        # Step 1: Convert annotations
        temp_labels_dir = self.convert_annotations_to_yolo()

        # Step 2: Create YOLO structure
        self.create_yolo_structure(temp_labels_dir)

        # Step 3: Create configuration
        self.create_data_yaml()

        # Step 4: Analyze dataset
        self.analyze_dataset()

        # Step 5: Print summary
        self.print_summary()
