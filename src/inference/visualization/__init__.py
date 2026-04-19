"""
Visualization module for inference outputs.

Provides:
- Slide-level visualization pipeline (attention heatmaps only)
- 2mm patch-level visualization pipeline (prediction overlay + attention heatmaps)
"""

from .patch_2mm_viz import visualize_patch_2mm_predictions
from .attention_viz import visualize_attention_heatmaps
from .slide_attention_viz import visualize_slide_attention_heatmaps
from .slide_pipeline import run_slide_visualization_pipeline
from .patch_2mm_pipeline import run_patch_2mm_visualization_pipeline

__all__ = [
    'visualize_patch_2mm_predictions',
    'visualize_attention_heatmaps',
    'visualize_slide_attention_heatmaps',
    'run_slide_visualization_pipeline',
    'run_patch_2mm_visualization_pipeline',
]
