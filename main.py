#!/usr/bin/env python3
"""
Main entry point for the Dataset to YOLO Conversion Tool.

This tool converts various dataset formats to YOLO format with support for both
Oriented Bounding Boxes (OBB) and Horizontal Bounding Boxes (HBB).
"""

import sys
import argparse
from pathlib import Path

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent / "src"))

from yolo_converter import YOLOConverter, ConfigManager


def create_parser() -> argparse.ArgumentParser:
    """Create command line argument parser."""
    parser = argparse.ArgumentParser(
        description="Convert datasets to YOLO format (supports both OBB and HBB)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Examples:
  python main.py                                          # Use default 'dataset' folder
  python main.py -i /path/to/dataset                     # Custom input path
  python main.py -o /path/to/output                      # Custom output directory
  python main.py -n my_yolo_dataset                      # Custom output name
  python main.py -c configs/soda_a_obb.yaml             # Use OBB configuration
  python main.py -c configs/soda_a_hbb.yaml             # Use HBB configuration
  python main.py -i /data -o /results -n yolo_data -c configs/custom.yaml
        """,
    )

    parser.add_argument(
        "-i",
        "--input",
        default="dataset",
        help="Input dataset directory (default: 'dataset' in current directory)",
    )

    parser.add_argument(
        "-o", "--output", help="Output directory (default: same directory as input)"
    )

    parser.add_argument(
        "-n", "--name", help="Output folder name (default: from config or 'yolo_ready')"
    )

    parser.add_argument("-c", "--config", help="Configuration file path (JSON or YAML)")

    parser.add_argument(
        "--format",
        choices=["hbb", "obb"],
        help="Output format: 'hbb' for Horizontal Bounding Box, 'obb' for Oriented Bounding Box",
    )

    parser.add_argument(
        "--splits",
        nargs="+",
        help="Dataset splits to process (e.g., --splits train val test)",
    )

    return parser


def main():
    """Main function."""
    parser = create_parser()
    args = parser.parse_args()

    # Handle input path
    dataset_root = Path(args.input)
    if not dataset_root.is_absolute():
        dataset_root = Path.cwd() / dataset_root
    dataset_root = dataset_root.resolve()

    # Handle output directory
    output_dir = None
    if args.output:
        output_dir = Path(args.output)
        if not output_dir.is_absolute():
            output_dir = Path.cwd() / output_dir
        output_dir = output_dir.resolve()
        output_dir.mkdir(parents=True, exist_ok=True)

    print(f"📂 Input dataset: {dataset_root}")
    if output_dir:
        output_name = args.name or "yolo_ready"
        print(f"📁 Output directory: {output_dir / output_name}")
    else:
        output_name = args.name or "yolo_ready"
        print(f"📁 Output directory: {dataset_root.parent / output_name}")

    try:
        # Load configuration
        config_manager = None
        if args.config:
            config_manager = ConfigManager(args.config)
        else:
            config_manager = ConfigManager()

        # Override format if specified
        if args.format:
            config_manager.config["output"]["format"] = args.format

        # Override splits if specified
        if args.splits:
            config_manager.config["splits"] = args.splits

        # Create converter and run conversion
        converter = YOLOConverter(
            dataset_root=dataset_root,
            config_manager=config_manager,
            output_dir=output_dir,
            output_name=args.name,
        )

        converter.convert()
        return 0

    except Exception as e:
        print(f"❌ Error during conversion: {e}")
        import traceback

        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
