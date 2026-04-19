"""
2mm patch-level inference pipeline.

This module provides a high-level pipeline for 2mm patch inference,
using the common run_inference function from inference.py.
"""

import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import h5py
from pathlib import Path
from typing import Dict, List, Optional

from .inference import run_inference
from src.dataloaders import create_patchmil_inference_dataloader
from src.dataloaders.utils.patch_utils import generate_patch_inference_h5
from .utils.wsi_utils import get_slide_ids_from_wsi_dir


def save_patch_2mm_predictions(
    predictions: np.ndarray,
    probabilities: np.ndarray,
    metas: List[Dict],
    save_path: str,
    class_names: Optional[List[str]] = None,
):
    """
    Save 2mm patch predictions to TSV.

    Args:
        predictions: (N,) predicted labels
        probabilities: (N, num_classes) prediction probabilities
        metas: List of metadata dicts
        save_path: Output TSV path
        class_names: List of class names (optional)
    """
    num_classes = probabilities.shape[1]

    # Build dataframe
    data = []
    for i, meta in enumerate(metas):
        row = {
            'slide_id': meta['slide_id'],
            'x_2mm': meta['x_2mm'],
            'y_2mm': meta['y_2mm'],
            'pred_label': int(predictions[i]),
            'num_patches': meta['num_patches'],
        }

        # Add probabilities
        for c in range(num_classes):
            if class_names and c < len(class_names):
                row[f'prob_{class_names[c]}'] = probabilities[i, c]
            else:
                row[f'prob_class_{c}'] = probabilities[i, c]

        # Add predicted label name
        if class_names and predictions[i] < len(class_names):
            row['pred_label_name'] = class_names[int(predictions[i])]

        data.append(row)

    df = pd.DataFrame(data)

    # Reorder columns
    first_cols = ['slide_id', 'x_2mm', 'y_2mm', 'pred_label']
    if 'pred_label_name' in df.columns:
        first_cols.append('pred_label_name')

    other_cols = [c for c in df.columns if c not in first_cols]
    df = df[first_cols + other_cols]

    # Save
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(save_path, sep='\t', index=False)
    print(f"\nSaved 2mm patch predictions to: {save_path}")

    return df


def run_patch_2mm_inference_pipeline(
    model: nn.Module,
    checkpoint_path: str,
    processing_dir: str,
    wsi_dir: str,
    save_dir: str,
    encoder_name: str,
    extract_mag: int = 20,
    unit_patch_size: int = 256,
    overlap: int = 0,
    slide_ids: Optional[List[str]] = None,
    batch_size: int = 8,
    num_workers: int = 4,
    device: str = 'cuda',
    class_names: Optional[List[str]] = None,
    patch_2mm_size: int = 4096,
    min_patches: int = 1,
    return_attention: bool = True,
) -> Dict:
    """
    Complete 2mm patch inference pipeline.

    Steps:
    1. Extract slide IDs from WSI directory (if not provided)
    2. Load model checkpoint
    3. Generate 2mm patch mapping H5 file from features
    4. Create dataloader from H5 mapping
    5. Run inference (uses common run_inference)
    6. Save predictions and attention data

    Args:
        model: Model instance
        checkpoint_path: Path to checkpoint
        processing_dir: Path to processing directory (e.g., /data/BRACS/processing)
        wsi_dir: Path to WSI directory (searches for .svs, .mrxs, .tiff, etc.)
        save_dir: Output directory
        encoder_name: Feature encoder name (e.g., 'uni_v2')
        extract_mag: Extraction magnification (e.g., 20)
        unit_patch_size: Unit patch size (e.g., 256)
        overlap: Overlap (e.g., 0)
        slide_ids: List of slide IDs to process (None = extract from wsi_dir)
        batch_size: Batch size
        num_workers: Number of workers
        device: Device
        class_names: List of class names
        patch_2mm_size: 2mm patch size in pixels
        min_patches: Minimum 256px patches per 2mm patch
        return_attention: Whether to collect attention

    Returns:
        Dict with predictions, attention_data, paths, etc.

    Example:
        >>> from src.builder import create_model
        >>> model = create_model('mhabmil.base.uni.none', num_classes=5)
        >>> results = run_patch_2mm_inference_pipeline(
        ...     model=model,
        ...     checkpoint_path='checkpoints/best_model.pt',
        ...     processing_dir='/data/BRACS/processing',
        ...     wsi_dir='/data/BRACS/wsis',
        ...     save_dir='inference_output',
        ...     encoder_name='uni_v2',
        ...     class_names=['Normal', 'Benign', 'Atypia', 'InSitu', 'Invasive'],
        ... )
    """
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    print("="*80)
    print("2MM PATCH INFERENCE PIPELINE")
    print("="*80)

    # 0. Extract slide IDs from WSI directory if not provided
    if slide_ids is None:
        print(f"\n[0/5] Extracting slide IDs from WSI directory: {wsi_dir}")
        slide_ids = get_slide_ids_from_wsi_dir(wsi_dir, recursive=True)
        print(f"✓ Found {len(slide_ids)} WSI files")
    else:
        print(f"\n[0/5] Using provided {len(slide_ids)} slide IDs")

    # 1. Load checkpoint
    print(f"\n[1/5] Loading checkpoint from: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    elif 'model_state' in checkpoint:
        model.load_state_dict(checkpoint['model_state'])
    else:
        model.load_state_dict(checkpoint)
    print("✓ Checkpoint loaded")

    # 2. Generate 2mm patch mapping H5
    print(f"\n[2/5] Generating 2mm patch mapping H5...")

    # Construct paths
    patch_config = f"{extract_mag}x_{unit_patch_size}px_{overlap}px_overlap"
    feats_path = Path(processing_dir) / patch_config / f"features_{encoder_name}"
    patch_2mm_mapping_h5 = save_dir / "patch_2mm_mapping.h5"

    # Generate the H5 mapping file
    generate_patch_inference_h5(
        feats_path=str(feats_path),
        save_path=str(patch_2mm_mapping_h5),
        extract_mag=extract_mag,
        unit_patch_size=unit_patch_size,
        overlap=overlap,
        patch_2mm_size=patch_2mm_size,
        slide_ids=slide_ids,
        min_patches=min_patches,
        verbose=True,
    )

    # Create DataFrame from H5 file for dataloader
    # Read the H5 file to get slide IDs and patch counts
    patches_2mm_data = []
    with h5py.File(patch_2mm_mapping_h5, 'r') as h5_file:
        for slide_id in h5_file.keys():
            num_patches = h5_file[slide_id].shape[0]  # Number of 2mm patches for this slide
            for patch_idx in range(num_patches):
                patches_2mm_data.append({
                    'slide_id': slide_id,
                    'patch_2mm_idx': patch_idx,
                })

    patches_2mm_df = pd.DataFrame(patches_2mm_data)
    print(f"✓ Created mapping with {len(patches_2mm_df)} 2mm patches")

    # 3. Create dataloader
    print(f"\n[3/5] Creating 2mm patch dataloader...")
    loader = create_patchmil_inference_dataloader(
        feats_path=str(feats_path),
        df=patches_2mm_df,
        batch_size=batch_size,
        num_workers=num_workers,
        patch_2mm_mapping_h5=str(patch_2mm_mapping_h5),
    )
    print(f"✓ Dataloader created (batch_size={batch_size}, num_workers={num_workers})")

    # 4. Run inference (common function)
    print(f"\n[4/5] Running 2mm patch inference...")
    labels, predictions, probabilities, metas, attention_data = run_inference(
        model=model,
        loader=loader,
        device=device,
        return_attention=return_attention,
    )
    print(f"✓ Inference complete: {len(predictions)} 2mm patches processed")

    # 5. Save results
    print(f"\n[5/5] Saving results...")

    # Save predictions
    predictions_path = save_dir / "patch_2mm_predictions.tsv"
    predictions_df = save_patch_2mm_predictions(
        predictions=predictions,
        probabilities=probabilities,
        metas=metas,
        save_path=str(predictions_path),
        class_names=class_names,
    )

    # Save attention data
    attention_path = None
    if attention_data:
        attention_path = save_dir / "patch_2mm_attention.pkl"
        import pickle
        with open(attention_path, 'wb') as f:
            pickle.dump(attention_data, f)
        print(f"✓ Saved attention data to: {attention_path}")

    print("\n" + "="*80)
    print("2MM PATCH INFERENCE COMPLETE")
    print("="*80)
    print(f"Results saved to: {save_dir}")
    print(f"- Predictions: {predictions_path}")
    if attention_path:
        print(f"- Attention: {attention_path}")

    return {
        'labels': labels,
        'predictions': predictions,
        'probabilities': probabilities,
        'metas': metas,
        'attention_data': attention_data,
        'predictions_df': predictions_df,
        'predictions_path': predictions_path,
        'attention_path': attention_path,
        'patch_2mm_mapping_h5': patch_2mm_mapping_h5,
        'wsi_dir': wsi_dir,
        'processing_dir': processing_dir,
        'encoder_name': encoder_name,
        'extract_mag': extract_mag,
        'unit_patch_size': unit_patch_size,
        'overlap': overlap,
    }
