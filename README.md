# Dataset to YOLO Conversion Tool

A powerful, modular Python tool for converting various dataset formats to YOLO format with support for both **Oriented Bounding Boxes (OBB)** and **Horizontal Bounding Boxes (HBB)**.

## 🚀 Key Features

- **🎯 Dual Format Support**: Convert to both YOLO OBB and YOLO HBB formats
- **⚙️ Highly Configurable**: JSON/YAML configuration files for maximum flexibility
- **📦 Modular Design**: Clean, maintainable code structure with separate modules
- **🔍 Multiple Input Formats**: Support for JSON annotations with polygon/bbox coordinates
- **📊 Comprehensive Analysis**: Detailed dataset statistics and validation
- **🛡️ Robust Validation**: Box validation, area filtering, and error handling
- **📁 Flexible Structure**: Adapt to any dataset organization
- **🧹 Production Ready**: Clean, tested, and well-documented codebase

## 📋 Requirements

- Python 3.8+
- No external dependencies (uses only standard library)

## ⚡ Quick Start

### Installation & Setup

```bash
# Clone or download the project
# Verify setup
python test_setup.py

# View all features
python demo.py
```

### Basic Usage

```bash
# Convert SODA-A dataset to YOLO HBB format
python main.py -c configs/soda_a_hbb.yaml

# Convert SODA-A dataset to YOLO OBB format
python main.py -c configs/soda_a_obb.yaml

# Custom input/output paths
python main.py -i /path/to/dataset -o /path/to/output -c configs/soda_a_hbb.yaml
```

### Advanced Usage

```bash
# Override output format via command line
python main.py --format obb -n my_obb_dataset

# Process specific splits only
python main.py --splits train val -c configs/soda_a_hbb.yaml

# Complete custom setup
python main.py -i /data/my_dataset -o /results -n final_yolo -c configs/custom.yaml
```

## 📁 Project Architecture

### Modular Structure

```markdown
Dataset-toYOLO-Conversion-Tool/
├── src/yolo_converter/ # Main package
│ ├── **init**.py
│ ├── core/ # Core conversion logic
│ │ ├── **init**.py
│ │ └── converter.py
│ ├── config/ # Configuration management
│ │ ├── **init**.py
│ │ └── manager.py
│ ├── formats/ # Format-specific loaders
│ │ ├── **init**.py
│ │ └── json_format.py
│ ├── utils/ # Utility functions
│ │ ├── **init**.py
│ │ ├── bbox.py
│ │ └── file_utils.py
│ └── validators/ # Data validation
│ ├── **init**.py
│ └── validation.py
├── configs/ # Configuration files
│ ├── soda_a_hbb.yaml # SODA-A HBB config
│ ├── soda_a_obb.yaml # SODA-A OBB config
│ └── custom_template.yaml # Template for custom datasets
├── main.py # Entry point
├── pyproject.toml # Project configuration
└── README.md # This file
```

## 🎯 Format Support

### Input Formats

- **JSON**: Polygon coordinates or direct bounding boxes
- **Extensible**: Easy to add XML, COCO, and other formats

### Output Formats

#### YOLO HBB (Horizontal Bounding Box)

```markdown
class_id x_center y_center width height
```

- Standard YOLO format for axis-aligned bounding boxes
- Compatible with YOLOv5, YOLOv8, etc.

#### YOLO OBB (Oriented Bounding Box)

```markdown
class_id x_center y_center width height angle
```

- Preserves object orientation information
- Compatible with YOLOv8 OBB, specialized OBB models

## ⚙️ Configuration

### SODA-A Dataset (Pre-configured)

**For HBB format:**

```bash
python main.py -c configs/soda_a_hbb.yaml
```

**For OBB format:**

```bash
python main.py -c configs/soda_a_obb.yaml
```

### Custom Datasets

1. Copy `configs/custom_template.yaml`
2. Modify for your dataset structure:

```yaml
classes:
  0: "your_class_1"
  1: "your_class_2"

directories:
  images: "images"
  annotations: "labels" # Your annotation folder

annotation_format:
  keys:
    bbox: "bbox" # "poly" for polygon, "bbox" for [x,y,w,h]

output:
  format: "hbb" # or "obb"
```

3. Run conversion:

```bash
python main.py -c configs/your_config.yaml
```

## 📊 Expected Input Structure

```markdown
your_dataset/
├── images/ # All images
│ ├── image001.jpg
│ ├── image002.jpg
│ └── ...
└── annotations/ # Annotations by split
├── train/
│ ├── image001.json
│ └── ...
├── val/
└── test/
```

## 📦 Output Structure

```markdown
output_folder/
├── images/
│ ├── train/ # Training images
│ ├── val/ # Validation images
│ └── test/ # Test images
├── labels/
│ ├── train/ # Training labels (YOLO format)
│ ├── val/ # Validation labels
│ └── test/ # Test labels
└── data.yaml # YOLO configuration file
```

## 🔧 Configuration Options

### Core Settings

```yaml
classes: # Class ID to name mapping
  0: "class_name"

output:
  format: "hbb" # "hbb" or "obb"
  coordinate_precision: 6 # Decimal precision
  relative_paths: true # Use relative paths in data.yaml

validation:
  min_box_area: 0.001 # Minimum box area (normalized)
  max_box_area: 0.9 # Maximum box area (normalized)
  clamp_coordinates: true # Fix out-of-bounds boxes
  skip_invalid_boxes: true # Skip vs. error on invalid boxes
```

## 🚀 Usage with YOLO

### YOLOv8 HBB Training

```python
from ultralytics import YOLO

model = YOLO('yolov8n.pt')
model.train(data='output_folder/data.yaml', epochs=100)
```

### YOLOv8 OBB Training

```python
from ultralytics import YOLO

model = YOLO('yolov8n-obb.pt')  # Use OBB model
model.train(data='output_folder/data.yaml', epochs=100)
```

## 📈 Example: SODA-A Dataset Results

When converting the SODA-A dataset:

- **Input**: 2,513 images with polygon annotations
- **Output**: YOLO-ready format with 878K+ objects
- **Classes**: 10 aerial object categories
- **Formats**: Both HBB and OBB supported

| Split | Images | Objects |
| ----- | ------ | ------- |
| Train | 1,067  | 346K    |
| Val   | 576    | 233K    |
| Test  | 870    | 298K    |

## 🛠️ Advanced Features

### Custom Annotation Keys

```yaml
annotation_format:
  keys:
    images: "image_info" # Custom key for image data
    annotations: "objects" # Custom key for annotations
    category_id: "class_id" # Custom key for class ID
```

### Multiple Image Formats

```yaml
extensions:
  image: [".jpg", ".png", ".bmp", ".tiff"]
  annotation: [".json", ".xml"]
```

### Custom Validation Rules

```yaml
validation:
  min_box_area: 0.001 # Remove tiny boxes
  max_box_area: 0.8 # Remove huge boxes
  clamp_coordinates: true # Fix out-of-bounds
```

## 🔍 Troubleshooting

### Common Issues

1. **Import Error**: Make sure you're running from the project root
2. **Path Not Found**: Check input dataset structure matches config
3. **No Images Found**: Verify image extensions in config
4. **Invalid Boxes**: Enable `skip_invalid_boxes: true` in config

### Debug Mode

The tool provides detailed error messages and warnings during conversion.

## 🔗 Related Projects

- [YOLOv8](https://github.com/ultralytics/ultralytics) - State-of-the-art YOLO implementation
- [SODA-A Dataset](https://github.com/hukaixuan19970627/SODA_DATASET) - Original SODA-A dataset

---

## 🚀 Getting Started

1. **Verify Installation**: Run `python test_setup.py` to check setup
2. **Basic Conversion**: Use pre-configured files for common datasets
3. **Custom Datasets**: Create your own configuration file
4. **Train Models**: Use generated YOLO files with your preferred training framework

## � License

This project is provided as-is for educational and research purposes.

## 🤝 Contributing

Contributions are welcome! This tool is designed for extensibility:

1. **New Formats**: Add loaders in `src/yolo_converter/formats/`
2. **New Validators**: Add validators in `src/yolo_converter/validators/`
3. **New Features**: Extend core converter in `src/yolo_converter/core/`
