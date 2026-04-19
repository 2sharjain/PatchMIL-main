"""
Attention heatmap visualization (patch-level attention per predicted class).
"""

import numpy as np
import h5py
import pickle
from pathlib import Path
from typing import List, Dict, Optional
from tqdm import tqdm

from .Visualization import visualize_heatmap
from ..wsi_objects import load_wsi
from ..utils.wsi_utils import find_wsi_path
from ..utils.patch_utils import get_features_path


def visualize_attention_heatmaps(
    attention_pkl: str,
    processing_dir: str,
    encoder_name: str,
    wsi_dir: str,
    save_dir: str,
    extract_mag: int = 20,
    unit_patch_size: int = 256,
    overlap: int = 0,
    patch_2mm_size: int = 4096,
    num_classes: int = 5,
    vis_mag: float = 2.5,
    max_dimension: int = 2500,
    cmap: str = 'coolwarm',
    slide_ids: Optional[List[str]] = None,
):
    """
    Generate per-class attention heatmaps for each slide.

    For each slide and predicted class, aggregates attention scores from all 2mm patches
    predicted as that class and creates a heatmap overlaid on the WSI.

    Args:
        attention_pkl: Path to pickled attention data from inference
        processing_dir: Path to processing directory
        encoder_name: Feature encoder name
        wsi_dir: Directory containing WSI files
        save_dir: Output directory
        extract_mag: Extraction magnification
        unit_patch_size: Unit patch size
        overlap: Overlap
        patch_2mm_size: 2mm patch size
        num_classes: Number of classes
        vis_mag: Visualization magnification
        max_dimension: Max heatmap dimension
        cmap: Colormap name
        slide_ids: Specific slides to visualize (None = all)
    """
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    # Load attention data
    with open(attention_pkl, 'rb') as f:
        attention_data = pickle.load(f)

    print(f"Loaded {len(attention_data)} 2mm patches with attention data")

    # Group by slide
    slide_attention = {}
    for attn_dict in attention_data:
        slide_id = attn_dict['slide_id']
        if slide_ids and slide_id not in slide_ids:
            continue
        if slide_id not in slide_attention:
            slide_attention[slide_id] = []
        slide_attention[slide_id].append(attn_dict)

    # Get features path
    features_dir = get_features_path(
        processing_dir, encoder_name, extract_mag, unit_patch_size, overlap
    )

    # Process each slide
    for slide_id in tqdm(list(slide_attention.keys()), desc="Generating attention heatmaps"):
        try:
            _generate_heatmaps_for_slide(
                slide_id=slide_id,
                attention_data=slide_attention[slide_id],
                features_dir=features_dir,
                wsi_dir=wsi_dir,
                save_dir=save_dir,
                patch_2mm_size=patch_2mm_size,
                num_classes=num_classes,
                vis_mag=vis_mag,
                max_dimension=max_dimension,
                cmap=cmap,
            )
        except Exception as e:
            print(f"Error generating heatmaps for {slide_id}: {e}")


def _generate_heatmaps_for_slide(
    slide_id: str,
    attention_data: List[Dict],
    features_dir: Path,
    wsi_dir: str,
    save_dir: Path,
    patch_2mm_size: int,
    num_classes: int,
    vis_mag: float,
    max_dimension: int,
    cmap: str,
):
    """Generate attention heatmaps for a single slide."""

    # Load 256px patch coordinates
    h5_path = features_dir / f"{slide_id}.h5"
    if not h5_path.exists():
        print(f"Warning: Features not found for {slide_id}")
        return

    with h5py.File(h5_path, 'r') as f:
        all_coords = f['coords'][:]  # (N, 2)
        patch_size_level0 = f['coords'].attrs.get('patch_size_level0', 512)  # Default 256@20x = 512@40x

    # Find WSI
    wsi_path = find_wsi_path(wsi_dir, slide_id)
    if wsi_path is None:
        print(f"Warning: WSI not found for {slide_id}")
        return

    wsi = load_wsi(str(wsi_path))

    # Get unique predicted classes
    unique_labels = set(d['pred_label'] for d in attention_data)

    # Generate heatmap for each predicted class
    for pred_class in unique_labels:
        # Collect patches and attention for this class
        patch_coords_list = []
        patch_scores_list = []

        for attn_dict in attention_data:
            if attn_dict['pred_label'] != pred_class:
                continue

            # Get 2mm patch coordinates
            x_2mm = attn_dict['x_2mm']
            y_2mm = attn_dict['y_2mm']

            # Get attention (handle different shapes)
            attention = attn_dict['attention']
            attn_scores = _process_attention_tensor(attention)

            # Find 256px patches within this 2mm patch
            mask = (
                (all_coords[:, 0] >= x_2mm) &
                (all_coords[:, 0] < x_2mm + patch_2mm_size) &
                (all_coords[:, 1] >= y_2mm) &
                (all_coords[:, 1] < y_2mm + patch_2mm_size)
            )

            patch_coords = all_coords[mask]

            if len(patch_coords) != len(attn_scores):
                # Handle mismatch (shouldn't happen but be safe)
                min_len = min(len(patch_coords), len(attn_scores))
                patch_coords = patch_coords[:min_len]
                attn_scores = attn_scores[:min_len]

            if len(patch_coords) > 0:
                patch_coords_list.append(patch_coords)
                patch_scores_list.append(attn_scores)

        if not patch_coords_list:
            continue

        # Concatenate all patches for this class
        all_patch_coords = np.vstack(patch_coords_list)
        all_patch_scores = np.concatenate(patch_scores_list)

        # Generate heatmap
        output_dir = save_dir / slide_id / f"class_{pred_class}"
        output_dir.mkdir(parents=True, exist_ok=True)
        filename = f"{slide_id}_class_{pred_class}_attention.png"

        visualize_heatmap(
            wsi=wsi,
            scores=all_patch_scores,
            coords=all_patch_coords,
            patch_size_level0=patch_size_level0,
            vis_mag=vis_mag,
            cmap=cmap,
            normalize=True,
            max_dimension=max_dimension,
            output_dir=str(output_dir),
            filename=filename,
            source_mag=None,  # Will use wsi.mag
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
