"""
Inference module for PatchMIL models.

Provides:
- Common inference functions for slide-level and 2mm patch-level inference
- 2mm patch coordinate generation and dataloaders
- Unified visualization (predictions + attention heatmaps)
- WSI utilities for file discovery and loading
"""

# Core inference
from .inference import run_inference, save_predictions, load_checkpoint_and_infer

# Slide-level inference pipeline
from .slide_inference import (
    run_slide_inference_pipeline,
    save_slide_predictions,
)

# 2mm patch inference pipeline
from .patch_2mm_inference import (
    run_patch_2mm_inference_pipeline,
    save_patch_2mm_predictions,
)

# Visualization
from .visualization import (
    visualize_patch_2mm_predictions,
    visualize_attention_heatmaps,
    run_slide_visualization_pipeline,
    run_patch_2mm_visualization_pipeline,
)

# Utilities
from .utils import (
    generate_patch_inference_h5,
    build_patch_mapping,
    load_patch_mapping_h5,
    get_features_path,
    find_wsi_files,
    get_slide_ids_from_wsi_dir,
    find_wsi_path,
)

# Dataloaders (imported from consolidated location)
from src.dataloaders import (
    PatchMILInferenceDataset,
    create_patchmil_inference_dataloader,
    mil_collate,
)

# WSI loading
from .wsi_objects import load_wsi

__all__ = [
    # Core inference
    'run_inference',
    'save_predictions',
    'load_checkpoint_and_infer',
    # Slide-level pipeline
    'run_slide_inference_pipeline',
    'save_slide_predictions',
    # 2mm patch pipeline
    'run_patch_2mm_inference_pipeline',
    'save_patch_2mm_predictions',
    # Visualization
    'visualize_patch_2mm_predictions',
    'visualize_attention_heatmaps',
    'run_slide_visualization_pipeline',
    'run_patch_2mm_visualization_pipeline',
    # Utilities
    'generate_patch_inference_h5',
    'build_patch_mapping',
    'load_patch_mapping_h5',
    'get_features_path',
    'find_wsi_files',
    'get_slide_ids_from_wsi_dir',
    'find_wsi_path',
    # Dataloaders
    'PatchMILInferenceDataset',
    'create_patchmil_inference_dataloader',
    'mil_collate',
    # WSI
    'load_wsi',
]
