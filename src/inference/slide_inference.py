"""
Slide-level inference pipeline.

This module provides a high-level pipeline for slide-level inference,
where all patches from a slide are treated as a single bag.
"""

import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import h5py
from pathlib import Path
from typing import Dict, List, Optional
from torch.utils.data import Dataset, DataLoader

from .inference import run_inference
from .utils.wsi_utils import get_slide_ids_from_wsi_dir
from .utils.patch_utils import get_features_path


class SlideDataset(Dataset):
    """
    Dataset for slide-level inference.

    Each slide is treated as a single bag containing all its patches.
    """

    def __init__(
        self,
        slide_ids: List[str],
        features_dir: str,
        feature_key: str = "features",
    ):
        """
        Initialize slide dataset.

        Args:
            slide_ids: List of slide IDs to process
            features_dir: Directory containing feature H5 files
            feature_key: Key for features in H5 file
        """
        self.slide_ids = slide_ids
        self.features_dir = Path(features_dir)
        self.feature_key = feature_key

        print(f"[SlideDataset] Loaded {len(self.slide_ids)} slides for inference")

    def __len__(self) -> int:
        return len(self.slide_ids)

    def __getitem__(self, idx: int):
        """
        Get slide at index.

        Returns:
            features: Tensor (num_patches, feature_dim)
            label: Tensor (-1 for inference)
            meta: Dict with slide_id, num_patches
        """
        slide_id = self.slide_ids[idx]
        h5_path = self.features_dir / f"{slide_id}.h5"

        if not h5_path.exists():
            raise FileNotFoundError(f"Features not found: {h5_path}")

        # Load all features for this slide
        with h5py.File(h5_path, 'r') as f:
            features_np = f[self.feature_key][:]  # (N, feature_dim)

        features = torch.from_numpy(features_np).float()
        label = torch.tensor(-1, dtype=torch.long)  # No label for inference

        meta = {
            'slide_id': slide_id,
            'num_patches': len(features),
        }

        return features, label, meta


def slide_collate(batch):
    """
    Collate function for slide-level inference.

    Returns:
        feats_list: List of Tensors (variable num_patches per slide)
        labels: Tensor (batch_size,)
        metas: List of metadata dicts
    """
    feats_list = [item[0] for item in batch]
    labels = torch.stack([item[1] for item in batch], dim=0)
    metas = [item[2] for item in batch]
    return feats_list, labels, metas


def create_slide_dataloader(
    slide_ids: List[str],
    features_dir: str,
    batch_size: int = 1,  # Usually 1 for MIL
    num_workers: int = 4,
) -> DataLoader:
    """
    Create slide-level dataloader.

    Args:
        slide_ids: List of slide IDs
        features_dir: Directory with feature H5 files
        batch_size: Batch size (usually 1 for slide-level MIL)
        num_workers: Number of workers

    Returns:
        DataLoader
    """
    dataset = SlideDataset(
        slide_ids=slide_ids,
        features_dir=features_dir,
    )

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=slide_collate,
        pin_memory=True,
    )

    return loader


def save_slide_predictions(
    predictions: np.ndarray,
    probabilities: np.ndarray,
    metas: List[Dict],
    save_path: str,
    class_names: Optional[List[str]] = None,
):
    """
    Save slide predictions to TSV.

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
    first_cols = ['slide_id', 'pred_label']
    if 'pred_label_name' in df.columns:
        first_cols.append('pred_label_name')

    other_cols = [c for c in df.columns if c not in first_cols]
    df = df[first_cols + other_cols]

    # Save
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(save_path, sep='\t', index=False)
    print(f"\nSaved slide predictions to: {save_path}")

    return df


def run_slide_inference_pipeline(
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
    batch_size: int = 1,
    num_workers: int = 4,
    device: str = 'cuda',
    class_names: Optional[List[str]] = None,
    return_attention: bool = True,
) -> Dict:
    """
    Complete slide-level inference pipeline.

    Steps:
    1. Extract slide IDs from WSI directory (if not provided)
    2. Load model checkpoint
    3. Create slide dataloader
    4. Run inference (uses common run_inference)
    5. Save predictions and attention data

    Args:
        model: Model instance
        checkpoint_path: Path to checkpoint
        processing_dir: Path to processing directory
        wsi_dir: Path to WSI directory
        save_dir: Output directory
        encoder_name: Feature encoder name (e.g., 'uni_v2')
        extract_mag: Extraction magnification (e.g., 20)
        unit_patch_size: Unit patch size (e.g., 256)
        overlap: Overlap (e.g., 0)
        slide_ids: List of slide IDs to process (None = extract from wsi_dir)
        batch_size: Batch size (usually 1 for slide-level)
        num_workers: Number of workers
        device: Device
        class_names: List of class names
        return_attention: Whether to collect attention

    Returns:
        Dict with predictions, attention_data, paths, etc.

    Example:
        >>> from src.builder import create_model
        >>> model = create_model('mhabmil.base.uni.none', num_classes=5)
        >>> results = run_slide_inference_pipeline(
        ...     model=model,
        ...     checkpoint_path='checkpoints/best_model.pt',
        ...     processing_dir='/data/BRACS/processing',
        ...     wsi_dir='/data/BRACS/wsis',
        ...     save_dir='output',
        ...     encoder_name='uni_v2',
        ...     class_names=['Normal', 'Benign', 'Atypia', 'InSitu', 'Invasive'],
        ... )
    """
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    print("="*80)
    print("SLIDE-LEVEL INFERENCE PIPELINE")
    print("="*80)

    # 0. Extract slide IDs from WSI directory if not provided
    if slide_ids is None:
        print(f"\n[0/4] Extracting slide IDs from WSI directory: {wsi_dir}")
        slide_ids = get_slide_ids_from_wsi_dir(wsi_dir, recursive=True)
        print(f"✓ Found {len(slide_ids)} WSI files")
    else:
        print(f"\n[0/4] Using provided {len(slide_ids)} slide IDs")

    # 1. Load checkpoint
    print(f"\n[1/4] Loading checkpoint from: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    elif 'model_state' in checkpoint:
        model.load_state_dict(checkpoint['model_state'])
    else:
        model.load_state_dict(checkpoint)
    print("✓ Checkpoint loaded")

    # 2. Get features directory
    features_dir = get_features_path(
        processing_dir, encoder_name, extract_mag, unit_patch_size, overlap
    )
    print(f"\n[2/4] Using features from: {features_dir}")

    # 3. Create slide dataloader
    print(f"\n[3/4] Creating slide dataloader...")
    loader = create_slide_dataloader(
        slide_ids=slide_ids,
        features_dir=str(features_dir),
        batch_size=batch_size,
        num_workers=num_workers,
    )
    print(f"✓ Dataloader created (batch_size={batch_size}, num_workers={num_workers})")

    # 4. Run inference (common function)
    print(f"\n[4/4] Running slide-level inference...")
    labels, predictions, probabilities, metas, attention_data = run_inference(
        model=model,
        loader=loader,
        device=device,
        return_attention=return_attention,
    )
    print(f"✓ Inference complete: {len(predictions)} slides processed")

    # 5. Save results
    print(f"\n[5/5] Saving results...")

    # Save predictions
    predictions_path = save_dir / "slide_predictions.tsv"
    predictions_df = save_slide_predictions(
        predictions=predictions,
        probabilities=probabilities,
        metas=metas,
        save_path=str(predictions_path),
        class_names=class_names,
    )

    # Save attention data
    attention_path = None
    if attention_data:
        attention_path = save_dir / "slide_attention.pkl"
        import pickle
        with open(attention_path, 'wb') as f:
            pickle.dump(attention_data, f)
        print(f"✓ Saved attention data to: {attention_path}")

    print("\n" + "="*80)
    print("SLIDE INFERENCE COMPLETE")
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
        'wsi_dir': wsi_dir,
        'processing_dir': processing_dir,
        'encoder_name': encoder_name,
        'extract_mag': extract_mag,
        'unit_patch_size': unit_patch_size,
        'overlap': overlap,
    }
