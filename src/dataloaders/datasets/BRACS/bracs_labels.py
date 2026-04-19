"""
BRACS dataset label generation.

This module implements label generation for the BRACS (Breast Carcinoma Subtyping) dataset
at different granularities: slide-level, 2mm patch-level, and MLP patch-level.
"""

import h5py
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from ..labels import Labels


class BRACS_Labels(Labels):
    """
    Label generation for BRACS dataset.

    BRACS has 5 classes:
    - 0: Normal
    - 1: Benign
    - 2: Atypia (Atypical)
    - 3: InSitu (In Situ Carcinoma)
    - 4: Invasive (Invasive Carcinoma)
    """

    CLASS_NAMES = {
        0: 'Normal',
        1: 'Benign',
        2: 'Atypia',
        3: 'InSitu',
        4: 'Invasive'
    }

    def __init__(self):
        """Initialize BRACS_Labels."""
        super().__init__(dataset_name='BRACS')

    def create_slide_labels(
        self,
        data_dir: str,
        save_path: Optional[str] = None,
        train_ratio: float = 0.7,
        val_ratio: float = 0.15,
        test_ratio: float = 0.15,
        seed: int = 42,
        **kwargs
    ) -> pd.DataFrame:
        """
        Create slide-level labels for BRACS dataset.

        Args:
            data_dir: Path to BRACS dataset directory
            save_path: Optional path to save the labels TSV file
            train_ratio: Proportion of data for training (default: 0.7)
            val_ratio: Proportion of data for validation (default: 0.15)
            test_ratio: Proportion of data for testing (default: 0.15)
            seed: Random seed for reproducibility
            **kwargs: Additional parameters

        Returns:
            DataFrame with slide-level labels
        """
        data_dir = Path(data_dir)

        # BRACS dataset structure: data_dir/class_name/slide_id.extension
        # Example: BRACS/0_Normal/BRACS_001.svs
        all_slides = []

        for label, class_name in self.CLASS_NAMES.items():
            # Look for class directories (e.g., "0_Normal")
            class_dirs = list(data_dir.glob(f"{label}_*"))
            if not class_dirs:
                # Try without number prefix
                class_dirs = list(data_dir.glob(class_name))

            for class_dir in class_dirs:
                if not class_dir.is_dir():
                    continue

                # Find all slide files (common formats)
                slide_files = []
                for ext in ['*.svs', '*.mrxs', '*.tiff', '*.tif', '*.ndpi']:
                    slide_files.extend(class_dir.glob(ext))

                for slide_file in slide_files:
                    slide_id = slide_file.stem
                    all_slides.append({
                        'slide_id': slide_id,
                        'label': label,
                        'class_name': class_name,
                    })

        if not all_slides:
            raise ValueError(f"No slides found in {data_dir}")

        # Create DataFrame
        df = pd.DataFrame(all_slides)

        # Create stratified train/val/test splits
        np.random.seed(seed)
        df['fold_0'] = 'Training'  # Default

        for label in df['label'].unique():
            label_mask = df['label'] == label
            label_indices = df[label_mask].index.tolist()
            n_samples = len(label_indices)

            # Shuffle indices
            np.random.shuffle(label_indices)

            # Calculate split sizes
            n_train = int(n_samples * train_ratio)
            n_val = int(n_samples * val_ratio)

            # Assign splits
            df.loc[label_indices[:n_train], 'fold_0'] = 'Training'
            df.loc[label_indices[n_train:n_train + n_val], 'fold_0'] = 'Validation'
            df.loc[label_indices[n_train + n_val:], 'fold_0'] = 'Testing'

        # Reorder columns
        df = df[['slide_id', 'label', 'fold_0', 'class_name']]

        # Validate
        required_cols = ['slide_id', 'label', 'fold_0']
        self._validate_output(df, required_cols, 'slide')

        # Save if path provided
        if save_path:
            self._save_labels(df, save_path, 'slide')

        return df

    def create_patch_2mm_labels(
        self,
        data_dir: str,
        feats_path: str,
        save_path: Optional[str] = None,
        patch_2mm_size: int = 4096,
        min_patches: int = 1,
        **kwargs
    ) -> pd.DataFrame:
        """
        Create 2mm patch-level labels for BRACS dataset.

        Args:
            data_dir: Path to BRACS dataset directory
            feats_path: Path to features directory containing .h5 files
            save_path: Optional path to save the labels TSV file
            patch_2mm_size: Size of 2mm patch in pixels (default: 4096 @ 20x)
            min_patches: Minimum 256px patches per 2mm patch
            **kwargs: Additional parameters

        Returns:
            DataFrame with 2mm patch-level labels
        """
        # First get slide-level labels
        slide_labels_df = self.create_slide_labels(data_dir)

        feats_path = Path(feats_path)
        if not feats_path.exists():
            raise ValueError(f"Features directory not found: {feats_path}")

        # Generate 2mm patches from feature files
        all_patches_2mm = []
        h5_files = list(feats_path.glob("*.h5"))

        for h5_path in h5_files:
            slide_id = h5_path.stem

            # Get slide label
            slide_row = slide_labels_df[slide_labels_df['slide_id'] == slide_id]
            if slide_row.empty:
                print(f"Warning: Skipping {slide_id} - not found in slide labels")
                continue

            slide_label = int(slide_row['label'].iloc[0])
            slide_split = slide_row['fold_0'].iloc[0]
            slide_class_name = slide_row['class_name'].iloc[0]

            try:
                with h5py.File(h5_path, 'r') as f:
                    if 'coords' not in f:
                        print(f"Warning: No coords in {h5_path.name}")
                        continue
                    coords = f['coords'][:]  # (N, 2) [x, y]

                if len(coords) == 0:
                    continue

                # Calculate which 2mm patch each 256px patch belongs to
                patch_2mm_x = (coords[:, 0] // patch_2mm_size).astype(np.int32) * patch_2mm_size
                patch_2mm_y = (coords[:, 1] // patch_2mm_size).astype(np.int32) * patch_2mm_size

                # Get unique 2mm patches with counts
                patch_2mm_coords = np.column_stack([patch_2mm_x, patch_2mm_y])
                unique_2mm, counts = np.unique(patch_2mm_coords, axis=0, return_counts=True)

                # Filter by min_patches
                mask = counts >= min_patches
                unique_2mm = unique_2mm[mask]
                counts = counts[mask]

                # Add to results
                for idx, (coords_pair, count) in enumerate(zip(unique_2mm, counts)):
                    all_patches_2mm.append({
                        'slide_id': slide_id,
                        'h5_idx': idx,
                        'num_patches': int(count),
                        'label': slide_label,
                        'fold_0': slide_split,
                        'class_name': slide_class_name,
                    })

            except Exception as e:
                print(f"Error processing {slide_id}: {e}")
                continue

        if not all_patches_2mm:
            raise ValueError("No 2mm patches generated")

        # Create DataFrame
        df = pd.DataFrame(all_patches_2mm)

        # Reorder columns
        df = df[['slide_id', 'h5_idx', 'num_patches', 'label', 'fold_0', 'class_name']]

        # Validate
        required_cols = ['slide_id', 'h5_idx', 'label', 'fold_0']
        self._validate_output(df, required_cols, 'patch_2mm')

        # Save if path provided
        if save_path:
            self._save_labels(df, save_path, 'patch_2mm')

        return df

    def create_mlp_labels(
        self,
        data_dir: str,
        feats_path: str,
        save_path: Optional[str] = None,
        **kwargs
    ) -> pd.DataFrame:
        """
        Create MLP patch-level labels for BRACS dataset.

        Args:
            data_dir: Path to BRACS dataset directory
            feats_path: Path to features directory containing .h5 files
            save_path: Optional path to save the labels TSV file
            **kwargs: Additional parameters

        Returns:
            DataFrame with patch-level labels
        """
        # First get slide-level labels
        slide_labels_df = self.create_slide_labels(data_dir)

        feats_path = Path(feats_path)
        if not feats_path.exists():
            raise ValueError(f"Features directory not found: {feats_path}")

        # Generate patch-level labels from feature files
        all_patches = []
        h5_files = list(feats_path.glob("*.h5"))

        for h5_path in h5_files:
            slide_id = h5_path.stem

            # Get slide label
            slide_row = slide_labels_df[slide_labels_df['slide_id'] == slide_id]
            if slide_row.empty:
                print(f"Warning: Skipping {slide_id} - not found in slide labels")
                continue

            slide_label = int(slide_row['label'].iloc[0])
            slide_split = slide_row['fold_0'].iloc[0]
            slide_class_name = slide_row['class_name'].iloc[0]

            try:
                with h5py.File(h5_path, 'r') as f:
                    if 'coords' not in f:
                        print(f"Warning: No coords in {h5_path.name}")
                        continue
                    coords = f['coords'][:]  # (N, 2) [x, y]

                if len(coords) == 0:
                    continue

                # Create one entry per patch
                for idx, (x, y) in enumerate(coords):
                    all_patches.append({
                        'slide_id': slide_id,
                        'patch_idx': idx,
                        'x': int(x),
                        'y': int(y),
                        'label': slide_label,
                        'fold_0': slide_split,
                        'class_name': slide_class_name,
                    })

            except Exception as e:
                print(f"Error processing {slide_id}: {e}")
                continue

        if not all_patches:
            raise ValueError("No patches generated")

        # Create DataFrame
        df = pd.DataFrame(all_patches)

        # Reorder columns
        df = df[['slide_id', 'patch_idx', 'x', 'y', 'label', 'fold_0', 'class_name']]

        # Validate
        required_cols = ['slide_id', 'patch_idx', 'label', 'fold_0']
        self._validate_output(df, required_cols, 'mlp')

        # Save if path provided
        if save_path:
            self._save_labels(df, save_path, 'mlp')

        return df
