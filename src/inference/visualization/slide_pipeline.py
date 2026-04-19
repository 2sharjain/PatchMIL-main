"""
Slide-level visualization pipeline.

Generates only attention heatmaps for slide-level inference.
"""

import pickle
import numpy as np
from pathlib import Path
from typing import Optional, List

from .slide_attention_viz import visualize_slide_attention_heatmaps


def run_slide_visualization_pipeline(
    attention_pkl: str,
    predictions_tsv: str,
    processing_dir: str,
    encoder_name: str,
    wsi_dir: str,
    save_dir: str,
    extract_mag: int = 20,
    unit_patch_size: int = 256,
    overlap: int = 0,
    vis_mag: float = 2.5,
    max_dimension: int = 2500,
    cmap: str = 'coolwarm',
    slide_ids: Optional[List[str]] = None,
):
    """
    Run slide-level visualization pipeline.

    Generates attention heatmaps for slide-level inference where the entire
    slide is treated as one bag. Each heatmap shows which patches the model
    focused on for making its prediction.

    Args:
        attention_pkl: Path to pickled attention data from slide inference
        predictions_tsv: Path to predictions TSV (to get predicted labels and slide IDs)
        processing_dir: Path to processing directory
        encoder_name: Feature encoder name (e.g., 'uni_v2')
        wsi_dir: Directory containing WSI files
        save_dir: Output directory for all visualizations
        extract_mag: Extraction magnification (e.g., 20)
        unit_patch_size: Unit patch size (e.g., 256)
        overlap: Overlap (e.g., 0)
        vis_mag: Visualization magnification
        max_dimension: Max heatmap dimension
        cmap: Colormap name
        slide_ids: Specific slides to visualize (None = all)

    Example:
        >>> run_slide_visualization_pipeline(
        ...     attention_pkl='output/slide_attention.pkl',
        ...     predictions_tsv='output/slide_predictions.tsv',
        ...     processing_dir='/data/BRACS/processing',
        ...     encoder_name='uni_v2',
        ...     wsi_dir='/data/BRACS/wsis',
        ...     save_dir='output/visualizations',
        ... )
    """
    import pandas as pd

    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    print("="*80)
    print("SLIDE-LEVEL VISUALIZATION PIPELINE")
    print("="*80)

    # Load predictions to get slide IDs and predicted labels
    print("\nLoading predictions...")
    pred_df = pd.read_csv(predictions_tsv, sep='\t')
    slide_ids_from_pred = pred_df['slide_id'].tolist()
    predictions = pred_df['pred_label'].values
    print(f"✓ Loaded {len(pred_df)} slide predictions")

    # Generate attention heatmaps
    print("\n[1/1] Generating attention heatmaps...")
    visualize_slide_attention_heatmaps(
        attention_pkl=attention_pkl,
        predictions=predictions,
        slide_ids=slide_ids_from_pred,
        processing_dir=processing_dir,
        encoder_name=encoder_name,
        wsi_dir=wsi_dir,
        save_dir=str(save_dir),
        extract_mag=extract_mag,
        unit_patch_size=unit_patch_size,
        overlap=overlap,
        vis_mag=vis_mag,
        max_dimension=max_dimension,
        cmap=cmap,
        slide_ids_filter=slide_ids,
    )
    print(f"✓ Saved to: {save_dir}")

    print("\n" + "="*80)
    print("SLIDE VISUALIZATION COMPLETE")
    print("="*80)
    print(f"All outputs saved to: {save_dir}")
