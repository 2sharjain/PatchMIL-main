# PatchMIL Inference Guide

This guide covers both slide-level and 2mm patch-level inference pipelines with visualization.

---

## Table of Contents
1. [Overview](#overview)
2. [Slide-Level Inference](#slide-level-inference)
3. [2mm Patch-Level Inference](#2mm-patch-level-inference)
4. [Key Differences](#key-differences)
5. [Advanced Usage](#advanced-usage)

---

## Overview

PatchMIL provides two inference modes:

- **Slide-Level**: Treats all patches in a slide as one bag for whole-slide classification
- **2mm Patch-Level**: Divides slides into 4096x4096px regions (2mm at 20x), classifies each independently for spatial mapping

Both modes share:
- Common `run_inference()` function
- Support for attention visualization
- Inference-only mode (no ground truth labels required)

---

## Slide-Level Inference

### **Overview**
Slide-level inference treats all patches from a slide as a single bag for whole-slide classification. This provides one prediction per slide with attention showing which patches the model focused on.

### **Basic Usage**

```python
from src.builder import create_model
from src.inference import run_slide_inference_pipeline, run_slide_visualization_pipeline

# 1. Create model
model = create_model('mhabmil.base.uni.none', num_classes=5)

# 2. Run slide inference
results = run_slide_inference_pipeline(
    model=model,
    checkpoint_path='checkpoints/best_model.pt',
    processing_dir='/data/BRACS/processing',
    wsi_dir='/data/BRACS/wsis',
    save_dir='output/slide_inference',
    encoder_name='uni_v2',
    extract_mag=20,
    unit_patch_size=256,
    overlap=0,
    batch_size=1,
    device='cuda',
    class_names=['Normal', 'Benign', 'Atypia', 'InSitu', 'Invasive'],
    return_attention=True,
)

# 3. Visualize (attention heatmaps only)
run_slide_visualization_pipeline(
    attention_pkl=str(results['attention_path']),
    predictions_tsv=str(results['predictions_path']),
    processing_dir='/data/BRACS/processing',
    encoder_name='uni_v2',
    wsi_dir='/data/BRACS/wsis',
    save_dir='output/slide_inference/visualizations',
    extract_mag=20,
    unit_patch_size=256,
    overlap=0,
)
```

### **Key Parameters**

| Parameter | Description | Default | Required |
|-----------|-------------|---------|----------|
| `model` | Model instance | - | Yes |
| `checkpoint_path` | Path to trained weights | - | Yes |
| `processing_dir` | Preprocessing output directory | - | Yes |
| `wsi_dir` | Directory containing WSI files | - | Yes |
| `save_dir` | Output directory | - | Yes |
| `encoder_name` | Feature encoder (e.g., `'uni_v2'`) | - | Yes |
| `extract_mag` | Extraction magnification | 20 | No |
| `unit_patch_size` | Patch size in pixels | 256 | No |
| `overlap` | Patch overlap in pixels | 0 | No |
| `batch_size` | Batch size (usually 1 for slides) | 1 | No |
| `num_workers` | DataLoader workers | 4 | No |
| `device` | `'cuda'` or `'cpu'` | `'cuda'` | No |
| `class_names` | List of class names | None | No |
| `return_attention` | Collect attention scores | True | No |
| `slide_ids` | Specific slides to process | None | No |

### **Output Structure**

```
output/slide_inference/
├── slide_predictions.tsv              # Predictions per slide
│   # Columns: slide_id, pred_label, [pred_label_name],
│   #          prob_class_0, prob_class_1, ..., num_patches
│
├── slide_attention.pkl                # Attention data (pickled list)
│   # Structure: List of np.ndarray, one per slide
│   #            Shape: (1, branches, heads, patches) or simpler
│
└── visualizations/
    └── <slide_id>/
        └── <slide_id>_pred_class_<predicted_label>_attention.png
            # Heatmap showing patch-level attention for the prediction
```

### **Pipeline Steps**

```python
# Step 0: Extract slide IDs from WSI directory
slide_ids = get_slide_ids_from_wsi_dir(wsi_dir, recursive=True)

# Step 1: Load checkpoint
model.load_state_dict(checkpoint['model_state_dict'])

# Step 2: Construct features path
# {processing_dir}/{mag}x_{size}px_{overlap}px_overlap/features_{encoder_name}/

# Step 3: Create slide dataloader
# Loads ALL patches per slide as one bag

# Step 4: Run inference
labels, predictions, probabilities, metas, attention_data = run_inference(...)

# Step 5: Save predictions and attention
```

### **Visualization Details**

- **Input**: `attention_pkl` (list of attention arrays) + `predictions_tsv` (slide IDs and labels)
- **Process**: For each slide, maps attention scores to 256px patch coordinates from H5 files
- **Output**: One heatmap per slide showing attention distribution across tissue

---

## 2mm Patch-Level Inference

### **Overview**
2mm patch-level inference divides each WSI into a grid of 4096x4096 pixel regions (at 20x magnification, representing physical 2mm x 2mm tissue areas). Each region is treated as an independent bag for MIL classification, enabling spatial disease mapping across the slide.

### **Basic Usage**

```python
from src.builder import create_model
from src.inference import (
    run_patch_2mm_inference_pipeline,
    run_patch_2mm_visualization_pipeline
)

# 1. Create model
model = create_model('mhabmil.base.uni.none', num_classes=5)

# 2. Run 2mm patch inference
results = run_patch_2mm_inference_pipeline(
    model=model,
    checkpoint_path='checkpoints/best_model.pt',
    processing_dir='/data/BRACS/processing',
    wsi_dir='/data/BRACS/wsis',
    save_dir='output/patch_2mm',
    encoder_name='uni_v2',
    extract_mag=20,
    unit_patch_size=256,
    overlap=0,
    patch_2mm_size=4096,
    min_patches=1,
    batch_size=8,
    num_workers=4,
    device='cuda',
    class_names=['Normal', 'Benign', 'Atypia', 'InSitu', 'Invasive'],
    return_attention=True,
)

# 3. Visualize results
run_patch_2mm_visualization_pipeline(
    predictions_tsv=str(results['predictions_path']),
    attention_pkl=str(results['attention_path']),
    processing_dir='/data/BRACS/processing',
    encoder_name='uni_v2',
    wsi_dir='/data/BRACS/wsis',
    save_dir='output/patch_2mm/viz',
    extract_mag=20,
    unit_patch_size=256,
    overlap=0,
    patch_2mm_size=4096,
    class_names=['Normal', 'Benign', 'Atypia', 'InSitu', 'Invasive'],
)
```

### **Key Parameters**

| Parameter | Description | Default | Required |
|-----------|-------------|---------|----------|
| `model` | Model instance | - | Yes |
| `checkpoint_path` | Path to trained weights | - | Yes |
| `processing_dir` | Preprocessing output root | - | Yes |
| `wsi_dir` | WSI file directory | - | Yes |
| `save_dir` | Output directory | - | Yes |
| `encoder_name` | Feature extractor name | - | Yes |
| `extract_mag` | Extraction magnification | 20 | No |
| `unit_patch_size` | Patch size in pixels | 256 | No |
| `overlap` | Patch overlap in pixels | 0 | No |
| `patch_2mm_size` | 2mm patch size in pixels | 4096 | No |
| `min_patches` | Min patches per 2mm region | 1 | No |
| `batch_size` | Batch size for inference | 8 | No |
| `num_workers` | DataLoader workers | 4 | No |
| `device` | `'cuda'` or `'cpu'` | `'cuda'` | No |
| `class_names` | Class label names | None | No |
| `return_attention` | Collect attention scores | True | No |
| `slide_ids` | Specific slide IDs | None | No |
| `patches_2mm_tsv` | Pre-generated 2mm coords | None | No |

### **Visualization Parameters**

| Parameter | Description | Default | Notes |
|-----------|-------------|---------|-------|
| `predictions_tsv` | Predictions from inference | - | Auto-generated |
| `attention_pkl` | Attention data pickle | - | Auto-generated |
| `vis_mag` | Visualization magnification | 2.5 | Thumbnail downsample |
| `max_dimension` | Max heatmap dimension | 2500 | Memory limit |
| `cmap` | Matplotlib colormap | `'coolwarm'` | For attention |
| `skip_predictions` | Skip grid overlay | False | Heatmaps only |
| `skip_attention` | Skip attention heatmaps | False | Grid only |

### **Output Structure**

```
output/patch_2mm/
├── patches_2mm_inference.tsv          # Auto-generated 2mm patch coordinates
│   # Columns: slide_id, x_2mm, y_2mm, num_patches
│
├── patch_2mm_predictions.tsv          # Predictions per 2mm patch
│   # Columns: slide_id, x_2mm, y_2mm, pred_label, [pred_label_name],
│   #          prob_class_0, prob_class_1, ..., num_patches
│
├── patch_2mm_attention.pkl            # Attention arrays
│   # Structure: [{'slide_id': str, 'x_2mm': int, 'y_2mm': int,
│   #              'pred_label': int, 'attention': np.ndarray}, ...]
│
└── viz/
    ├── patch_2mm_predictions/         # Colored grid overlays
    │   └── <slide_id>_predictions.png
    │       # WSI thumbnail with colored rectangles per 2mm patch
    │
    └── attention_heatmaps/            # Per-class attention heatmaps
        └── <slide_id>/
            └── class_<c>/
                └── <slide_id>_class_<c>_attention.png
                    # Heatmap aggregating attention from all 2mm patches
                    # predicted as class c
```

### **Pipeline Steps**

```python
# Step 0: Extract slide IDs from WSI directory
slide_ids = get_slide_ids_from_wsi_dir(wsi_dir, recursive=True)

# Step 1: Load checkpoint
model.load_state_dict(checkpoint['model_state_dict'])

# Step 2: Generate 2mm patch coordinates
patches_2mm_df = generate_2mm_patch_coordinates(
    processing_dir=processing_dir,
    encoder_name=encoder_name,
    extract_mag=20,
    unit_patch_size=256,
    overlap=0,
    patch_2mm_size=4096,
    slide_ids=slide_ids,
    min_patches=1,
)
# Output: DataFrame with columns [slide_id, x_2mm, y_2mm, num_patches]

# Step 3: Create dataloader
# Each batch contains multiple 2mm patches (variable patch counts per bag)

# Step 4: Run inference
labels, predictions, probabilities, metas, attention_data = run_inference(...)

# Step 5: Save results
```

### **Data Flow Details**

#### **1. Coordinate Generation**
```python
# Input: H5 files with 256px patch coordinates
# {processing_dir}/20x_256px_0px_overlap/features_uni_v2/slide_001.h5
#   - coords: (N, 2) array of [x, y] at level 0
#   - features: (N, feature_dim)

# Process: Group 256px patches into 4096px regions
patches_2mm_df = generate_2mm_patch_coordinates(...)
# Output: DataFrame
#   slide_id  x_2mm  y_2mm  num_patches
#   slide_001     0      0          256
#   slide_001  4096      0          256
#   slide_001     0   4096          256
```

#### **2. Feature Loading**
```python
# Dataloader uses fancy indexing to load only relevant patches
# For 2mm patch at (x=4096, y=0):
mask = (coords[:, 0] >= 4096) & (coords[:, 0] < 8192) & \
       (coords[:, 1] >= 0) & (coords[:, 1] < 4096)
patch_indices = np.where(mask)[0]
features = h5_file['features'][patch_indices, :]
```

#### **3. Inference**
```python
# Model receives variable-length bags
for batch in dataloader:
    feats_list = [bag_1, bag_2, ...]  # Different N patches per bag
    for bag_feats in feats_list:
        results, log_dict = model(bag_feats.unsqueeze(0))
        pred = results['logits'].argmax()
        attention = log_dict['attention']  # (1, branches, heads, patches)
```

#### **4. Visualization - Prediction Grid**
```python
# Load WSI thumbnail
thumb = wsi.get_thumbnail((2000, 1500))

# Draw colored rectangles for each 2mm patch
for row in predictions_df:
    color = class_colors[row['pred_label']]
    rect_x = row['x_2mm'] * scale_factor
    rect_y = row['y_2mm'] * scale_factor
    rect_size = 4096 * scale_factor
    draw.rectangle([rect_x, rect_y, rect_x+rect_size, rect_y+rect_size],
                   outline=color, width=3)
```

#### **5. Visualization - Attention Heatmaps**
```python
# For each predicted class, aggregate attention from all 2mm patches
for pred_class in [0, 1, 2, 3, 4]:
    all_coords = []
    all_scores = []

    # Collect patches predicted as this class
    for attn_dict in attention_data:
        if attn_dict['pred_label'] == pred_class:
            # Get 256px patches in this 2mm region
            mask = (coords[:, 0] >= attn_dict['x_2mm']) & ...
            patch_coords = coords[mask]

            # Process attention (average across heads/branches)
            attn_scores = attention.mean(axis=(0, 1))

            all_coords.append(patch_coords)
            all_scores.append(attn_scores)

    # Create heatmap overlaid on WSI
    visualize_heatmap(wsi, all_scores, all_coords, ...)
```

---

## Key Differences

| Aspect | Slide-Level | 2mm Patch-Level |
|--------|-------------|-----------------|
| **Bag definition** | All patches in slide = 1 bag | Each 4096px region = 1 bag |
| **Predictions** | 1 per slide | Multiple per slide (grid) |
| **Batch size** | Usually 1 | Can be 8-16 |
| **Visualizations** | Attention heatmaps only | Prediction overlay + attention heatmaps |
| **Use case** | Slide-level diagnosis | Spatial disease mapping |
| **Attention structure** | List of arrays (one per slide) | List of dicts with 2mm coords |
| **Output files** | `slide_predictions.tsv` | `patch_2mm_predictions.tsv` |
| **Visualization pipeline** | `run_slide_visualization_pipeline` | `run_patch_2mm_visualization_pipeline` |

---

## Advanced Usage

### **Process Specific Slides**

```python
# Only process slides of interest
slide_ids = ['slide_001', 'slide_042', 'slide_103']

results = run_slide_inference_pipeline(  # or run_patch_2mm_inference_pipeline
    model=model,
    slide_ids=slide_ids,
    ...
)
```

### **Use Pre-generated 2mm Coordinates**

```python
# For 2mm patch inference only
results = run_patch_2mm_inference_pipeline(
    model=model,
    patches_2mm_tsv='output/previous_run/patches_2mm_inference.tsv',
    ...
)
# Skips coordinate generation step
```

### **Separate Inference and Visualization**

```python
# Run inference
results = run_patch_2mm_inference_pipeline(
    model=model,
    return_attention=True,
    ...
)

# Later, visualize specific slides
run_patch_2mm_visualization_pipeline(
    predictions_tsv='output/patch_2mm_predictions.tsv',
    attention_pkl='output/patch_2mm_attention.pkl',
    slide_ids=['slide_001'],  # Specific slides only
    skip_attention=True,  # Only prediction grid
    ...
)
```

### **Custom 2mm Patch Size**

```python
# Use different 2mm patch size (e.g., 2048px)
results = run_patch_2mm_inference_pipeline(
    model=model,
    patch_2mm_size=2048,  # Smaller regions
    min_patches=1,
    batch_size=16,  # Larger batch size possible
    ...
)
```

### **Visualization Options**

```python
# Only attention heatmaps (no prediction grid)
run_patch_2mm_visualization_pipeline(
    predictions_tsv=predictions_path,
    attention_pkl=attention_path,
    skip_predictions=True,  # Skip grid overlay
    ...
)

# Only prediction grid (no attention heatmaps)
run_patch_2mm_visualization_pipeline(
    predictions_tsv=predictions_path,
    attention_pkl=attention_path,
    skip_attention=True,  # Skip heatmaps
    ...
)
```

---

## Performance Considerations

| Aspect | Recommendation | Reason |
|--------|----------------|--------|
| **Batch size (slide)** | 1 | Entire slide as one bag |
| **Batch size (2mm)** | 8-16 | Each bag ~256 patches |
| **H5 caching** | Enabled by default | 10-100x speedup |
| **num_workers** | 4-8 | Balance CPU/memory |
| **min_patches** | 1-10 | Filter sparse regions |
| **vis_mag** | 2.5-5.0 | Higher = faster, lower quality |
| **max_dimension** | 2500 | Prevents OOM on large slides |

---

## Common Use Cases

### **Slide-Level**
- Whole-slide diagnosis
- Case-level classification
- Quality control on tissue slides
- Understanding global attention patterns

### **2mm Patch-Level**
- Spatial disease mapping
- Region-of-interest detection
- Identifying high-attention areas per class
- Multi-scale analysis
- Tumor localization
- Heterogeneity assessment

---

## Directory Structure

```
{processing_dir}/
├── contours_geojson/                 # Tissue segmentation
│   └── <slide_id>.geojson
└── 20x_256px_0px_overlap/           # Constructed from parameters
    ├── patches/                     # Not used in inference
    └── features_uni_v2/             # Features used for inference
        └── <slide_id>.h5
            ├── coords: (N, 2)       # Patch coordinates at level 0
            └── features: (N, D)     # Feature vectors

{wsi_dir}/
├── slide_001.svs                    # Searched recursively
├── subfolder/
│   └── slide_002.mrxs
└── slide_003.tiff
```

---

## Notes

- All magnification, patch size, and overlap parameters **must match preprocessing**
- WSI files are discovered recursively (supports `.svs`, `.mrxs`, `.tiff`, `.ndpi`, `.scn`, `.vms`, `.vmu`, `.bif`)
- No ground truth labels required - inference-only mode
- Attention visualization requires `return_attention=True` during inference
- Slide-level visualization requires `predictions_tsv` to map attention to slide IDs
- 2mm patch visualization uses attention data structure with `x_2mm`, `y_2mm` coordinates
