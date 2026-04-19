"""
2mm patch-level visualization pipeline.

Generates both 2mm patch prediction overlays and attention heatmaps.
"""

from pathlib import Path
from typing import Optional, List

from .patch_2mm_viz import visualize_patch_2mm_predictions
from .attention_viz import visualize_attention_heatmaps


def run_patch_2mm_visualization_pipeline(
    predictions_tsv: str,
    attention_pkl: str,
    processing_dir: str,
    encoder_name: str,
    wsi_dir: str,
    save_dir: str,
    extract_mag: int = 20,
    unit_patch_size: int = 256,
    overlap: int = 0,
    patch_2mm_size: int = 4096,
    class_names: Optional[List[str]] = None,
    num_classes: Optional[int] = None,
    vis_mag: float = 2.5,
    max_dimension: int = 2500,
    cmap: str = 'coolwarm',
    slide_ids: Optional[List[str]] = None,
    skip_predictions: bool = False,
    skip_attention: bool = False,
):
    """
    Run 2mm patch-level visualization pipeline.

    Generates:
    1. 2mm patch prediction visualization (colored grid on WSI)
    2. Attention heatmaps per predicted class

    Args:
        predictions_tsv: Path to predictions TSV from 2mm patch inference
        attention_pkl: Path to pickled attention data from 2mm patch inference
        processing_dir: Path to processing directory
        encoder_name: Feature encoder name (e.g., 'uni_v2')
        wsi_dir: Directory containing WSI files
        save_dir: Output directory for all visualizations
        extract_mag: Extraction magnification (e.g., 20)
        unit_patch_size: Unit patch size (e.g., 256)
        overlap: Overlap (e.g., 0)
        patch_2mm_size: 2mm patch size in pixels (default: 4096)
        class_names: List of class names for legend
        num_classes: Number of classes (auto-detected if None)
        vis_mag: Visualization magnification
        max_dimension: Max heatmap dimension
        cmap: Colormap name
        slide_ids: Specific slides to visualize (None = all)
        skip_predictions: Skip 2mm patch prediction visualization
        skip_attention: Skip attention heatmap generation

    Example:
        >>> run_patch_2mm_visualization_pipeline(
        ...     predictions_tsv='output/patch_2mm_predictions.tsv',
        ...     attention_pkl='output/patch_2mm_attention.pkl',
        ...     processing_dir='/data/BRACS/processing',
        ...     encoder_name='uni_v2',
        ...     wsi_dir='/data/BRACS/wsis',
        ...     save_dir='output/visualizations',
        ...     class_names=['Normal', 'Benign', 'Atypia', 'InSitu', 'Invasive'],
        ... )
    """
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    print("="*80)
    print("2MM PATCH-LEVEL VISUALIZATION PIPELINE")
    print("="*80)

    # Auto-detect num_classes if not provided
    if num_classes is None and not skip_predictions:
        import pandas as pd
        pred_df = pd.read_csv(predictions_tsv, sep='\t')
        num_classes = pred_df['pred_label'].max() + 1
        print(f"Auto-detected {num_classes} classes")

    # 1. 2mm patch prediction visualization
    if not skip_predictions:
        print("\n[1/2] Generating 2mm patch prediction visualizations...")
        pred_viz_dir = save_dir / "patch_2mm_predictions"
        visualize_patch_2mm_predictions(
            predictions_tsv=predictions_tsv,
            wsi_dir=wsi_dir,
            save_dir=str(pred_viz_dir),
            patch_2mm_size=patch_2mm_size,
            extract_mag=extract_mag,
            class_names=class_names,
            slide_ids=slide_ids,
        )
        print(f"✓ Saved to: {pred_viz_dir}")
    else:
        print("\n[1/2] Skipping 2mm patch prediction visualization")

    # 2. Attention heatmaps
    if not skip_attention:
        print("\n[2/2] Generating attention heatmaps...")
        attn_viz_dir = save_dir / "attention_heatmaps"
        visualize_attention_heatmaps(
            attention_pkl=attention_pkl,
            processing_dir=processing_dir,
            encoder_name=encoder_name,
            wsi_dir=wsi_dir,
            save_dir=str(attn_viz_dir),
            extract_mag=extract_mag,
            unit_patch_size=unit_patch_size,
            overlap=overlap,
            patch_2mm_size=patch_2mm_size,
            num_classes=num_classes or 5,
            vis_mag=vis_mag,
            max_dimension=max_dimension,
            cmap=cmap,
            slide_ids=slide_ids,
        )
        print(f"✓ Saved to: {attn_viz_dir}")
    else:
        print("\n[2/2] Skipping attention heatmap visualization")

    print("\n" + "="*80)
    print("2MM PATCH VISUALIZATION COMPLETE")
    print("="*80)
    print(f"All outputs saved to: {save_dir}")
