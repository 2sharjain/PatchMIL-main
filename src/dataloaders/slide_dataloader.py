"""
Dataloader for slide-level Multiple Instance Learning (MIL) training and inference.

This module provides SlideTrainingDataset and SlideInferenceDataset for loading
patch features from H5 files with utilities for creating train/val/test and
inference dataloaders.
"""

import os
import h5py
import torch
import pandas as pd
import numpy as np
from pathlib import Path
from torch.utils.data import Dataset, DataLoader
from typing import Dict, Tuple, Optional

from .base import BaseTrainingDataset, BaseInferenceDataset


class SlideTrainingDataset(BaseTrainingDataset):
    """
    Dataset for loading patch features from H5 files for MIL training.

    Args:
        feats_path: Path to directory containing .h5 feature files
        df: DataFrame with columns: ['slide_id', 'label', 'label_name', 'fold_0']
        split: Split name ('Training', 'Validation', or 'Testing')
        num_features: Maximum number of patches to sample (for training) or load (for inference)
                      If None, loads all available patches. Default: None
        random_sampling: If True, randomly samples patches during training. Default: True
        seed: Random seed for reproducibility. Default: 42

    Returns:
        Tuple of (features, label, metadata_dict) where:
            - features: torch.Tensor of shape [N, D] where N is num patches, D is feature dim
            - label: torch.Tensor with integer class label
            - metadata_dict: Dict with 'slide_id' and 'num_patches'
    """

    def __init__(
        self,
        feats_path: str,
        df: pd.DataFrame,
        split: str,
        num_features: Optional[int] = None,
        random_sampling: bool = True,
        seed: int = 42
    ):
        super().__init__(feats_path, split, cache_h5=False)

        self.df = df[df["fold_0"] == split].reset_index(drop=True)
        self.num_features = num_features
        self.random_sampling = random_sampling
        self.seed = seed

        if len(self.df) == 0:
            raise ValueError(f"No samples found for split '{split}' in the provided DataFrame")

        print(f"[{split}] Loaded {len(self.df)} slides")
        self.data = self.df

    def _get_h5_path(self, slide_id: str) -> Path:
        """Get path to H5 file for slide."""
        return self.features_dir / f"{slide_id}.h5"

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, Dict]:
        row = self.df.iloc[idx]
        slide_id = row['slide_id']

        # Load features from H5 file
        h5_path = self._get_h5_path(slide_id)

        if not h5_path.exists():
            raise FileNotFoundError(f"Feature file not found: {h5_path}")

        with h5py.File(h5_path, "r") as f:
            features = torch.from_numpy(f["features"][:]).float()

        num_available = features.shape[0]

        # Sample or select patches
        if self.num_features is not None and num_available > self.num_features:
            if self.split == 'Training' and self.random_sampling:
                # Random sampling for training
                indices = torch.randperm(num_available, generator=torch.Generator().manual_seed(self.seed + idx))[:self.num_features]
            else:
                # Take first N patches for validation/test (deterministic)
                indices = torch.arange(self.num_features)
            features = features[indices]
        elif self.num_features is not None and num_available < self.num_features:
            if self.split == 'Training' and self.random_sampling:
                # Oversample with replacement for training
                indices = torch.randint(num_available, (self.num_features,), generator=torch.Generator().manual_seed(self.seed + idx))
                features = features[indices]

        # Get label
        label = torch.tensor(row["label"], dtype=torch.long)

        # Metadata
        metadata = {
            'slide_id': slide_id,
            'num_patches': features.shape[0]
        }

        return features, label, metadata


def create_slide_training_dataloaders(
    feats_path: str,
    labels_tsv: str,
    batch_size: int = 1,
    num_workers: int = 4,
    num_features: Optional[int] = None,
    random_sampling: bool = True,
    seed: int = 42
) -> Dict[str, DataLoader]:
    """
    Create train, validation, and test dataloaders from a labels TSV file.

    Args:
        feats_path: Path to directory containing .h5 feature files
        labels_tsv: Path to TSV file with columns: ['slide_id', 'label', 'label_name', 'fold_0']
        batch_size: Batch size for dataloaders. Default: 1 (recommended for MIL)
        num_workers: Number of worker processes for data loading. Default: 4
        num_features: Maximum number of patches per slide. If None, uses all patches. Default: None
        random_sampling: Whether to randomly sample patches during training. Default: True
        seed: Random seed for reproducibility. Default: 42

    Returns:
        Dictionary with keys 'train', 'val', 'test' containing respective DataLoaders

    Example:
        >>> loaders = create_slide_training_dataloaders(
        ...     feats_path='./features',
        ...     labels_tsv='./bracs_labels.tsv',
        ...     batch_size=1,
        ...     num_features=512
        ... )
        >>> for features, labels, metadata in loaders['train']:
        ...     # features: [batch_size, num_patches, feature_dim]
        ...     # labels: [batch_size]
        ...     pass
    """
    # Load labels DataFrame
    df = pd.read_csv(labels_tsv, sep="\t")

    # Validate required columns
    required_cols = ['slide_id', 'label', 'label_name', 'fold_0']
    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"Column '{col}' not found in {labels_tsv}")

    # Custom collate function to handle variable-length sequences
    def collate_fn(batch):
        """
        Collate function that handles variable-length feature tensors.
        Returns lists instead of batched tensors for features.
        """
        features_list = [item[0] for item in batch]
        labels = torch.stack([item[1] for item in batch])
        metadata_list = [item[2] for item in batch]
        return features_list, labels, metadata_list

    # Create datasets
    train_dataset = SlideTrainingDataset(
        feats_path=feats_path,
        df=df,
        split='Training',
        num_features=num_features,
        random_sampling=random_sampling,
        seed=seed
    )

    val_dataset = SlideTrainingDataset(
        feats_path=feats_path,
        df=df,
        split='Validation',
        num_features=num_features,
        random_sampling=False,  # Deterministic for validation
        seed=seed
    )

    test_dataset = SlideTrainingDataset(
        feats_path=feats_path,
        df=df,
        split='Testing',
        num_features=num_features,
        random_sampling=False,  # Deterministic for testing
        seed=seed
    )

    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=collate_fn,
        worker_init_fn=lambda worker_id: np.random.seed(seed + worker_id)
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_fn,
        worker_init_fn=lambda worker_id: np.random.seed(seed + worker_id)
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_fn,
        worker_init_fn=lambda worker_id: np.random.seed(seed + worker_id)
    )

    return {
        'train': train_loader,
        'val': val_loader,
        'test': test_loader
    }


class SlideInferenceDataset(BaseInferenceDataset):
    """
    Dataset for slide-level inference.

    Args:
        feats_path: Path to directory containing .h5 feature files
        slide_list: List of slide IDs to process (or None for all slides)
        num_features: Maximum number of patches to load per slide. If None, loads all. Default: None
        cache_h5: Whether to cache H5 file handles for faster iteration. Default: True

    Returns:
        Tuple of (features, label, metadata_dict) where:
            - features: torch.Tensor of shape [N, D] where N is num patches, D is feature dim
            - label: torch.Tensor with value -1 (no label for inference)
            - metadata_dict: Dict with 'slide_id' and 'num_patches'
    """

    def __init__(
        self,
        feats_path: str,
        slide_list: Optional[list] = None,
        num_features: Optional[int] = None,
        cache_h5: bool = True,
    ):
        super().__init__(feats_path, cache_h5)

        self.num_features = num_features

        # Get all H5 files
        if not self.features_dir.exists():
            raise ValueError(f"Features path does not exist: {feats_path}")

        h5_files = list(self.features_dir.glob("*.h5"))

        # Filter by slide_list if provided
        if slide_list is not None:
            slide_set = set(slide_list)
            h5_files = [f for f in h5_files if f.stem in slide_set]

        if len(h5_files) == 0:
            raise ValueError(f"No H5 files found in {feats_path}")

        # Store slide IDs
        self.slide_ids = [f.stem for f in h5_files]
        print(f"[SlideInferenceDataset] Loaded {len(self.slide_ids)} slides for inference")
        self.data = self.slide_ids

    def _get_h5_path(self, slide_id: str) -> Path:
        """Get path to H5 file for slide."""
        return self.features_dir / f"{slide_id}.h5"

    def __len__(self) -> int:
        return len(self.slide_ids)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, Dict]:
        slide_id = self.slide_ids[idx]

        # Load features from H5 file using cached method
        h5_file = self._get_h5(slide_id)
        features = torch.from_numpy(h5_file["features"][:]).float()

        num_available = features.shape[0]

        # Limit patches if num_features specified
        if self.num_features is not None and num_available > self.num_features:
            # Take first N patches (deterministic for inference)
            features = features[:self.num_features]

        # Label is -1 for inference (no labels)
        label = torch.tensor(-1, dtype=torch.long)

        # Metadata
        metadata = {
            'slide_id': slide_id,
            'num_patches': features.shape[0]
        }

        return features, label, metadata


def create_slide_inference_dataloader(
    feats_path: str,
    slide_list: Optional[list] = None,
    batch_size: int = 1,
    num_workers: int = 4,
    num_features: Optional[int] = None,
    cache_h5: bool = True,
) -> DataLoader:
    """
    Create slide-level inference dataloader.

    Args:
        feats_path: Path to directory containing .h5 feature files
        slide_list: List of slide IDs to process (None = all slides in directory)
        batch_size: Batch size for dataloaders. Default: 1 (recommended for MIL)
        num_workers: Number of worker processes for data loading. Default: 4
        num_features: Maximum number of patches per slide. If None, uses all patches. Default: None
        cache_h5: Whether to cache H5 files for faster iteration. Default: True

    Returns:
        DataLoader for slide-level inference

    Example:
        >>> loader = create_slide_inference_dataloader(
        ...     feats_path='./features',
        ...     slide_list=['slide_001', 'slide_002'],
        ...     batch_size=1,
        ... )
        >>> for features, labels, metadata in loader:
        ...     # features: List of tensors [num_patches, feature_dim]
        ...     # labels: [batch_size] all -1 for inference
        ...     # metadata: List of dicts with slide_id, num_patches
        ...     pass
    """
    # Custom collate function to handle variable-length sequences
    def collate_fn(batch):
        """
        Collate function that handles variable-length feature tensors.
        Returns lists instead of batched tensors for features.
        """
        features_list = [item[0] for item in batch]
        labels = torch.stack([item[1] for item in batch])
        metadata_list = [item[2] for item in batch]
        return features_list, labels, metadata_list

    # Create dataset
    dataset = SlideInferenceDataset(
        feats_path=feats_path,
        slide_list=slide_list,
        num_features=num_features,
        cache_h5=cache_h5,
    )

    # Create dataloader
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=True,
    )

    return loader
