"""
Slide-level attention heatmap visualization.

For slide-level inference where the entire slide is one bag.
"""

import numpy as np
import h5py
import pickle
from pathlib import Path
from typing import List, Optional
from tqdm import tqdm

from .Visualization import visualize_heatmap
from ..wsi_objects import load_wsi
from ..utils.wsi_utils import find_wsi_path
from ..utils.patch_utils import get_features_path


def visualize_slide_attention_heatmaps(
    attention_pkl: str,
    predictions: np.ndarray,
    slide_ids: List[str],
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
    slide_ids_filter: Optional[List[str]] = None,
):
    """
    Generate attention heatmaps for slide-level inference.

    For slide-level inference, each slide has one attention array corresponding
    to all patches in the slide. This function creates a heatmap showing which
    patches the model focused on for making its prediction.

    Args:
        attention_pkl: Path to pickled attention data from slide inference
        predictions: Array of predicted labels (N,) - one per slide
        slide_ids: List of slide IDs corresponding to attention_data
        processing_dir: Path to processing directory
        encoder_name: Feature encoder name
        wsi_dir: Directory containing WSI files
        save_dir: Output directory
        extract_mag: Extraction magnification
        unit_patch_size: Unit patch size
        overlap: Overlap
        vis_mag: Visualization magnification
        max_dimension: Max heatmap dimension
        cmap: Colormap name
        slide_ids_filter: Specific slides to visualize (None = all)

    Example:
        >>> visualize_slide_attention_heatmaps(
        ...     attention_pkl='output/slide_attention.pkl',
        ...     predictions=predictions,
        ...     slide_ids=slide_ids,
        ...     processing_dir='/data/BRACS/processing',
        ...     encoder_name='uni_v2',
        ...     wsi_dir='/data/BRACS/wsis',
        ...     save_dir='output/visualizations',
        ... )
    """
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    # Load attention data
    with open(attention_pkl, 'rb') as f:
        attention_data = pickle.load(f)

    print(f"Loaded attention for {len(attention_data)} slides")

    # Get features path
    features_dir = get_features_path(
        processing_dir, encoder_name, extract_mag, unit_patch_size, overlap
    )

    # Process each slide
    for idx, slide_id in enumerate(tqdm(slide_ids, desc="Generating slide attention heatmaps")):
        if slide_ids_filter and slide_id not in slide_ids_filter:
            continue

        try:
            _generate_slide_heatmap(
                slide_id=slide_id,
                attention=attention_data[idx],
                pred_label=int(predictions[idx]),
                features_dir=features_dir,
                wsi_dir=wsi_dir,
                save_dir=save_dir,
                vis_mag=vis_mag,
                max_dimension=max_dimension,
                cmap=cmap,
                extract_mag=extract_mag,
            )
        except Exception as e:
            print(f"Error generating heatmap for {slide_id}: {e}")


def _generate_slide_heatmap(
    slide_id: str,
    attention: np.ndarray,
    pred_label: int,
    features_dir: Path,
    wsi_dir: str,
    save_dir: Path,
    vis_mag: float,
    max_dimension: int,
    cmap: str,
    extract_mag: int = 20,
):
    """Generate attention heatmap for a single slide."""

    # Load patch coordinates
    h5_path = features_dir / f"{slide_id}.h5"
    if not h5_path.exists():
        print(f"Warning: Features not found for {slide_id}")
        return

    with h5py.File(h5_path, 'r') as f:
        coords = f['coords'][:]  # (N, 2)
        patch_size_level0 = f['coords'].attrs.get('patch_size_level0', 512)

    # Find WSI
    wsi_path = find_wsi_path(wsi_dir, slide_id)
    if wsi_path is None:
        print(f"Warning: WSI not found for {slide_id}")
        return

    # Load WSI with lazy_init=False to ensure all attributes are set
    wsi = load_wsi(str(wsi_path), lazy_init=False)

    # Process attention tensor
    attn_scores = _process_attention_tensor(attention)

    # Verify dimensions match
    if len(attn_scores) != len(coords):
        print(f"Warning: Attention length ({len(attn_scores)}) != coords length ({len(coords)}) for {slide_id}")
        # Truncate to minimum length
        min_len = min(len(attn_scores), len(coords))
        attn_scores = attn_scores[:min_len]
        coords = coords[:min_len]

    # Generate heatmap
    output_dir = save_dir / slide_id
    output_dir.mkdir(parents=True, exist_ok=True)
    filename = f"{slide_id}_pred_class_{pred_label}_attention.png"

    # Use source_mag from extract_mag if wsi.mag is not available
    # This assumes the features were extracted at extract_mag (e.g., 20x)
    source_mag = wsi.mag if hasattr(wsi, 'mag') and wsi.mag is not None else extract_mag

    visualize_heatmap(
        wsi=wsi,
        scores=attn_scores,
        coords=coords,
        patch_size_level0=patch_size_level0,
        vis_mag=vis_mag,
        cmap=cmap,
        normalize=True,
        max_dimension=max_dimension,
        output_dir=str(output_dir),
        filename=filename,
        source_mag=source_mag,
    )


def _process_attention_tensor(attention: np.ndarray) -> np.ndarray:
    """
    Process attention tensor to get patch-level scores.
    Handles different attention shapes from various models.

    Expected shapes:
    - (1, branches, heads, patches)
    - (branches, heads, patches)
    - (heads, patches)
    - (patches,)
    """
    # Remove batch dimension if present
    while attention.ndim > 1 and attention.shape[0] == 1:
        attention = attention[0]

    # Average across branches and heads
    if attention.ndim == 3:  # (branches, heads, patches)
        scores = attention.mean(axis=(0, 1))
    elif attention.ndim == 2:  # (heads, patches) or (branches, patches)
        scores = attention.mean(axis=0)
    else:  # (patches,)
        scores = attention.flatten()

    return scores
