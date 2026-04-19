# AGGC2022 Visualization Tool - Summary

## What's New

A comprehensive visualization utility for quality-checking 2mm patch labels against GeoJSON annotations.

## Key Features

### Visual Elements

1. **WSI Thumbnail Background**: Auto-scaled to ~1000px minimum dimension
2. **2mm Patch Labels**: Color-coded semi-transparent filled rectangles
3. **GeoJSON Annotations**: Black outline polygons with text labels at centroids

### Color Scheme

| Class | Color | Hex |
|-------|-------|-----|
| Stroma (1) | Gray | #808080 |
| Normal (2) | Green | #00FF00 |
| G3 (3) | Yellow | #FFFF00 |
| G4 (4) | Orange | #FFA500 |
| G5 (5) | Red | #FF0000 |

## Quick Start

### Command Line

```bash
python visualize_labels.py \
    --slide_id "slide_001" \
    --wsi_dir /path/to/wsi \
    --labels_tsv /path/to/2mm_labels.tsv \
    --mapping_dir /path/to/patch_2mm_mapping \
    --annotations_dir /path/to/annotations \
    --feats_h5 /path/to/features \
    --output /path/to/output.png
```

### Python API

```python
from visualize_labels import AGGC2022Visualizer

visualizer = AGGC2022Visualizer()

visualizer.visualize_slide_patches(
    slide_id="slide_001",
    wsi_dir="/path/to/wsi",
    labels_tsv_path="/path/to/2mm_labels.tsv",
    mapping_dir="/path/to/patch_2mm_mapping",
    annotations_dir="/path/to/annotations",
    feats_h5_path="/path/to/features/slide_001.h5",
    output_path="slide_001_viz.png",
    min_dimension=1000,
    patch_alpha=0.4,
    show_patch_boundaries=True
)
```

## Files Created

1. **[visualize_labels.py](visualize_labels.py)**: Main visualization utility class
2. **[example_visualization.py](example_visualization.py)**: Example usage scripts
3. **VISUALIZATION_SUMMARY.md**: This file

## Interpretation Guide

### Good Labeling
- Colored patches align well with black annotation outlines
- Text labels match patch colors
- Coverage looks appropriate

### Issues to Check
- **Gaps**: Colored patches missing where annotations exist
- **Misalignment**: Patches extending beyond annotation boundaries
- **Label Mismatch**: Patch color doesn't match annotation text

### Typical Workflow

1. Generate labels with desired parameters:
   ```bash
   python main.py --generate_patch_2mm_labels \
       --annotations_dir /data/annotations \
       --feats_path /data/features \
       --output_dir /data/labels
   ```

2. Visualize one or more slides:
   ```bash
   python visualize_labels.py \
       --slide_id "slide_001" \
       --wsi_dir /data/wsi \
       --labels_tsv /data/labels/2mm_MIL/2mm_labels.tsv \
       --mapping_dir /data/labels/2mm_MIL/patch_2mm_mapping \
       --annotations_dir /data/annotations \
       --feats_h5 /data/features \
       --output viz_slide_001.png
   ```

3. Adjust parameters if needed:
   - Increase `min_patch_coverage` if too many small overlaps
   - Decrease `min_annotation_coverage` if missing important regions
   - Adjust `overlap_percentage` for more/fewer patches

## Requirements

```bash
pip install numpy pandas matplotlib shapely h5py openslide-python pillow
```

## What Makes This Different

- **Black Outline Annotations**: Easy to distinguish from colored patches
- **Text Labels on Annotations**: Shows class name at polygon centroids
- **Recursive WSI Search**: Finds slides in subdirectories automatically
- **Batch Processing**: Visualize many slides at once
- **Configurable Display**: Adjust transparency, boundaries, sizes

## Advanced Tips

### High-Resolution Output
```python
visualizer.visualize_slide_patches(
    ...,
    min_dimension=2000,  # Larger thumbnail
    figsize=(40, 40),    # Bigger figure
    patch_alpha=0.3,     # More transparent
)
# Then save manually with higher DPI if needed
```

### Focus on Annotations
```python
visualizer.visualize_slide_patches(
    ...,
    patch_alpha=0.2,            # Very transparent patches
    show_patch_boundaries=False # No borders
)
```

### Emphasize Patches
```python
visualizer.visualize_slide_patches(
    ...,
    patch_alpha=0.6,           # More opaque patches
    show_patch_boundaries=True # Show borders
)
```

## Troubleshooting

| Issue | Solution |
|-------|----------|
| WSI not found | Check `wsi_dir`, ensure slide_id matches filename |
| No patches shown | Verify slide_id in labels TSV, check H5 mapping exists |
| Memory error | Reduce `min_dimension` or `figsize` |
| Text labels overlap | Use smaller `min_dimension` or visualize fewer annotations |

## Example Output Description

The visualization shows:
- Background: WSI thumbnail
- Filled colored rectangles: 2mm patches with assigned labels
- Black outlines: Original GeoJSON annotation boundaries
- White boxes with text: Class names at annotation centroids
- Legend: Shows what each color means and patch counts
