# Dataloaders

Unified dataloaders for training and inference with a builder pattern similar to model creation.

## Quick Start

### Using the Builder Pattern (Recommended)

The builder pattern provides a consistent, configuration-based interface for creating dataloaders:

```python
from src.dataloaders import create_dataloader

# Training dataloader (returns dict with 'train', 'val', 'test')
loaders = create_dataloader(
    'slide.training',
    feats_path='./features',
    labels_tsv='./labels.tsv'
)
train_loader = loaders['train']
val_loader = loaders['val']

# Inference dataloader
loader = create_dataloader(
    'patch_2mm.inference',
    patches_2mm_tsv='./patches.tsv',
    processing_dir='./processing',
    encoder_name='uni_v2'
)
```

### Override Configuration

```python
# Override config values
loaders = create_dataloader(
    'slide.training',
    feats_path='./features',
    labels_tsv='./labels.tsv',
    batch_size=2,  # Override default
    num_workers=8,  # Override default
    num_features=512  # Override default
)

# Or use config_override dict
loaders = create_dataloader(
    'slide.training',
    feats_path='./features',
    labels_tsv='./labels.tsv',
    config_override={'batch_size': 2, 'num_workers': 8}
)
```

### List Available Dataloaders

```python
from src.dataloaders import list_available_dataloaders

configs = list_available_dataloaders()
print(configs)
# Output: {'slide': ['training'], 'patch_2mm': ['inference']}
```

## Dataloader Types

### Slide Training (`slide.training`)

For training MIL models on slide-level features.

**Configuration**: [dataloader_configs/slide/training.yaml](../dataloader_configs/slide/training.yaml)

**Required Arguments**:
- `feats_path`: Path to directory containing `.h5` feature files
- `labels_tsv`: Path to TSV file with columns `['slide_id', 'label', 'label_name', 'fold_0']`

**Configuration Parameters**:
- `batch_size`: Batch size (default: 1, recommended for MIL)
- `num_workers`: Number of worker processes (default: 4)
- `num_features`: Maximum patches per slide (default: null = use all)
- `random_sampling`: Random sampling during training (default: true)
- `seed`: Random seed (default: 42)

**Returns**: `Dict[str, DataLoader]` with keys `'train'`, `'val'`, `'test'`

**Example**:
```python
loaders = create_dataloader(
    'slide.training',
    feats_path='/data/features',
    labels_tsv='/data/labels.tsv',
    num_features=512,
    batch_size=1
)

for features, labels, metadata in loaders['train']:
    # features: List[Tensor] - list of [N, D] feature tensors
    # labels: Tensor [batch_size]
    # metadata: List[Dict] - list of metadata dicts
    pass
```

### 2mm Patch Inference (`patch_2mm.inference`)

For inference on 2mm tissue patches using MIL models.

**Configuration**: [dataloader_configs/patch_2mm/inference.yaml](../dataloader_configs/patch_2mm/inference.yaml)

**Required Arguments**:
- `patches_2mm_tsv`: Path to TSV with 2mm patch coordinates
- `processing_dir`: Path to processing directory
- `encoder_name`: Feature encoder name (e.g., 'uni_v2')

**Configuration Parameters**:
- `batch_size`: Batch size (default: 8)
- `num_workers`: Number of worker processes (default: 4)
- `extract_mag`: Magnification level (default: 20)
- `unit_patch_size`: Size of unit patches (default: 256)
- `overlap`: Overlap between patches (default: 0)
- `patch_2mm_size`: Size of 2mm patch in pixels (default: 4096)
- `cache_h5`: Cache H5 files (default: true)
- `pin_memory`: Pin memory for GPU (default: true)

**Returns**: `DataLoader`

**Example**:
```python
loader = create_dataloader(
    'patch_2mm.inference',
    patches_2mm_tsv='/data/patches_2mm.tsv',
    processing_dir='/data/processing',
    encoder_name='uni_v2',
    batch_size=16
)

for features, labels, metadata in loader:
    # features: List[Tensor] - list of variable-length [N, D] tensors
    # labels: Tensor [batch_size] - all -1 for inference
    # metadata: List[Dict] - slide_id, x_2mm, y_2mm, num_patches
    pass
```

## Direct API (Legacy)

You can still use the original dataloader creation functions:

```python
from src.dataloaders import create_dataloaders, create_patch_2mm_dataloader

# Slide training
loaders = create_dataloaders(
    feats_path='./features',
    labels_tsv='./labels.tsv',
    batch_size=1,
    num_features=512
)

# 2mm patch inference
loader = create_patch_2mm_dataloader(
    patches_2mm_tsv='./patches.tsv',
    processing_dir='./processing',
    encoder_name='uni_v2',
    batch_size=8
)
```

## Configuration Files

Configuration files are stored in [dataloader_configs/](../dataloader_configs/) and follow the pattern:

```
dataloader_configs/
├── slide/
│   └── training.yaml
└── patch_2mm/
    └── inference.yaml
```

You can modify these YAML files to change default parameters.

## Adding New Dataloaders

To add a new dataloader type:

1. **Create a configuration file**:
   ```yaml
   # dataloader_configs/my_type/my_mode.yaml
   batch_size: 4
   num_workers: 8
   # ... other config
   ```

2. **Implement the dataloader** in a new file (e.g., `my_dataloader.py`)

3. **Add builder function** in [builder.py](builder.py):
   ```python
   def _build_my_type_my_mode_dataloader(config: Dict[str, Any]) -> DataLoader:
       # Implementation
       pass
   ```

4. **Update create_dataloader()** to handle the new type

5. **Export** from `__init__.py` if needed

## Architecture

The dataloader system follows the builder pattern used for models:

- **DataloaderConfig**: Parses and validates dataloader names (similar to `ModelDict`)
- **Builder**: Loads YAML configs and creates dataloaders
- **YAML Configs**: Store default parameters for each dataloader type
- **Individual Dataloaders**: Implement specific dataset and dataloader logic
- **Utils**: Helper utilities for dataloader-specific operations (e.g., 2mm patch coordinate mapping)

### Directory Structure
```
dataloaders/
├── __init__.py              # Unified exports
├── base.py                  # Base inference dataset
├── builder.py               # Builder pattern implementation
├── patch_dataloader.py      # Patch-level MIL dataloader
├── slide_dataloader.py      # Slide-level MIL dataloader
├── README.md                # This file
└── utils/                   # Dataloader utilities
    ├── __init__.py
    └── patch_utils.py       # Patch coordinate utilities
```

This architecture provides:
- **Consistency**: Same pattern as model creation
- **Flexibility**: Easy to override config values
- **Maintainability**: Centralized configuration
- **Extensibility**: Easy to add new dataloader types
- **Self-contained**: All dataloader-specific code in one location
