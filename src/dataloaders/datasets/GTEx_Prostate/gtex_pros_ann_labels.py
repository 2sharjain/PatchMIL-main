"""
GTEx Prostate dataset label generation.

This module implements label generation for the GTEx Prostate dataset.
GTEx slides are all normal/non-cancerous tissue with NO annotations.
All samples are assigned label 0 (Non-Cancer) for compatibility with the 4-category Prostate_Combined dataset.

Only create_patch_2mm_labels is needed - no slide labels or annotation-based labeling required.
"""

import h5py
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Optional

from ..labels import Labels


class GTEx_Prostate_Labels(Labels):
    """
    Label generation for GTEx Prostate dataset.

    GTEx Prostate contains only normal/non-cancerous tissue with no annotations.
    All samples are labeled as 0 (Non-Cancer) for compatibility with 4-category Prostate_Combined.

    Maintains compatibility with 4-category system:
    - 0: Non-Cancer (all GTEx samples)
    - 1: G3
    - 2: G4
    - 3: G5
    """

    # All GTEx samples are Non-Cancer (label 0)
    # Maintains compatibility with 4-category Prostate_Combined system
    CLASS_NAMES = {
        0: 'Non-Cancer',
        1: 'G3',
        2: 'G4',
        3: 'G5'
    }

    def __init__(self):
        """Initialize GTEx_Prostate_Labels."""
        super().__init__(dataset_name='GTEx_Prostate')

    def create_slide_labels(
        self,
        feats_dir: str,
        save_path: Optional[str] = None,
        seed: int = 42,
        **kwargs
    ) -> pd.DataFrame:
        """
        Create slide-level labels for GTEx Prostate dataset.

        All GTEx slides are labeled as Non-Cancer (label 0).
        This is a simplified version - just finds all H5 feature files and assigns label 0.

        Args:
            feats_dir: Path to features directory containing .h5 files
            save_path: Optional path to save the labels TSV file
            **kwargs: Additional parameters (ignored)

        Returns:
            DataFrame with slide-level labels (all label 0)
        """
        feats_path = Path(feats_dir)
        if not feats_path.exists():
            raise ValueError(f"Features directory not found: {feats_path}")

        # Find all H5 feature files
        h5_files = list(feats_path.glob("*.h5"))
        if not h5_files:
            raise ValueError(f"No H5 feature files found in {feats_path}")

        print(f"Found {len(h5_files)} GTEx Prostate slides in {feats_path}")

        # Create labels - all slides are Non-Cancer (label 0)
        all_slides = []
        for h5_file in h5_files:
            slide_id = h5_file.stem
            all_slides.append({
                'slide_id': slide_id,
                'label': 0,  # All GTEx = Non-Cancer
                'class_name': 'Non-Cancer',
                'dataset': 'GTEx_Prostate'
            })

        df = pd.DataFrame(all_slides)

        # Create train/val/test splits
        # 10% test, 10% validation (from remaining 90%), rest training
        num_slides = len(df)
        indices = list(range(num_slides))

        # Shuffle with fixed seed for reproducibility
        np.random.seed(seed)
        np.random.shuffle(indices)

        # Split: 10% test
        test_size = max(1, int(num_slides * 0.1))
        test_indices = indices[:test_size]

        # From remaining 90%: 10% validation
        remaining_indices = indices[test_size:]
        val_size = max(1, int(len(remaining_indices) * 0.1))
        val_indices = remaining_indices[:val_size]
        train_indices = remaining_indices[val_size:]

        # Assign splits
        df['fold_0'] = 'Training'
        df.loc[test_indices, 'fold_0'] = 'Testing'
        df.loc[val_indices, 'fold_0'] = 'Validation'

        print(f"Created train/val/test splits:")
        print(f"  Training: {len(train_indices)} slides")
        print(f"  Validation: {len(val_indices)} slides")
        print(f"  Testing: {len(test_indices)} slides")

        # Reorder columns
        cols = ['slide_id', 'label', 'fold_0', 'class_name', 'dataset']
        df = df[cols]

        # Validate
        required_cols = ['slide_id', 'label', 'fold_0']
        self._validate_output(df, required_cols, 'slide')

        # Save if path provided
        if save_path:
            self._save_labels(df, save_path, 'slide')

        print(f"\n✓ Created slide labels: {len(df)} slides, all labeled as Non-Cancer (0)")
        return df

    def create_patch_2mm_labels(
        self,
        feats_dir: str,
        save_path: Optional[str] = None,
        slide_labels_df: Optional[pd.DataFrame] = None,
        patch_2mm_size: int = 4096,
        min_patches: int = 1,
        overlap_percentage: float = 0.0,
        seed: int = 42,
        **kwargs
    ) -> pd.DataFrame:
        """
        Create 2mm patch-level labels and H5 mapping files for GTEx Prostate dataset.

        Since GTEx has no annotations, this simply creates grid-based 2mm patches
        from the feature coordinates. All patches are labeled as Non-Cancer (label 0).

        Args:
            feats_dir: Path to features directory containing .h5 files
            save_path: Optional path to save the labels TSV file
            slide_labels_df: Optional pre-computed slide labels with splits
            patch_2mm_size: Size of 2mm patch in pixels (default: 4096 @ 20x)
            min_patches: Minimum 256px patches per 2mm patch (default: 1)
            overlap_percentage: Overlap percentage for sliding window (0.0-1.0)
            seed: Random seed for reproducibility
            **kwargs: Additional parameters (ignored)

        Returns:
            DataFrame with patch-level labels (all label 0)
        """
        # Get or create slide-level labels
        if slide_labels_df is None:
            slide_labels_df = self.create_slide_labels(
                feats_dir=feats_dir,
                seed=seed,
                **kwargs
            )

        feats_path = Path(feats_dir)
        if not feats_path.exists():
            raise ValueError(f"Features directory not found: {feats_path}")

        # Create directory for H5 mapping files
        if save_path:
            mapping_dir = Path(save_path).parent / "patch_2mm_mapping"
            mapping_dir.mkdir(parents=True, exist_ok=True)
        else:
            mapping_dir = None
            print("Warning: No save_path provided, H5 mapping files will not be created")

        # Find all H5 feature files
        h5_files = list(feats_path.glob("*.h5"))
        if not h5_files:
            raise ValueError(f"No H5 feature files found in {feats_path}")

        print(f"\nProcessing {len(h5_files)} GTEx Prostate slides...")
        print(f"Creating 2mm patch mappings (patch_size={patch_2mm_size}px, overlap={overlap_percentage*100:.0f}%)")

        all_patches_2mm = []

        # Calculate stride based on overlap
        stride = int(patch_2mm_size * (1.0 - overlap_percentage))

        for h5_path in h5_files:
            slide_id = h5_path.stem

            # Get slide-level split
            slide_row = slide_labels_df[slide_labels_df['slide_id'] == slide_id]
            if slide_row.empty:
                print(f"Warning: {slide_id} not in slide labels, skipping")
                continue
            slide_split = slide_row['fold_0'].iloc[0]

            try:
                # Load patch coordinates from features H5
                with h5py.File(h5_path, 'r') as f:
                    if 'coords' not in f:
                        print(f"Warning: No coords in {h5_path.name}, skipping")
                        continue
                    coords = f['coords'][:]  # (N, 2) [x, y]

                if len(coords) == 0:
                    continue

                # Determine the bounds of the slide
                min_x, min_y = coords.min(axis=0)
                max_x, max_y = coords.max(axis=0)

                # Generate 2mm patches using sliding window
                x_starts = np.arange(min_x, max_x, stride)
                y_starts = np.arange(min_y, max_y, stride)

                slide_2mm_patches = []

                # For each 2mm patch position
                for x_2mm in x_starts:
                    for y_2mm in y_starts:
                        x_2mm = int(x_2mm)
                        y_2mm = int(y_2mm)

                        # Define bounding box
                        x_min = x_2mm
                        x_max = x_2mm + patch_2mm_size
                        y_min = y_2mm
                        y_max = y_2mm + patch_2mm_size

                        # Find all 256px patches within this 2mm patch
                        mask = (coords[:, 0] >= x_min) & (coords[:, 0] < x_max) & \
                               (coords[:, 1] >= y_min) & (coords[:, 1] < y_max)
                        indices = np.where(mask)[0]

                        if len(indices) < min_patches:
                            continue

                        slide_2mm_patches.append(indices)

                # Create H5 mapping file for this slide
                if mapping_dir and len(slide_2mm_patches) > 0:
                    slide_h5_path = mapping_dir / f"{slide_id}.h5"

                    # Create array to store patch indices
                    max_patches_per_2mm = 256
                    num_2mm_patches = len(slide_2mm_patches)
                    indices_array = np.full((num_2mm_patches, max_patches_per_2mm), -1, dtype=np.int32)

                    # Fill the array and create DataFrame entries
                    for patch_2mm_idx, patch_indices in enumerate(slide_2mm_patches):
                        num_indices = min(len(patch_indices), max_patches_per_2mm)
                        indices_array[patch_2mm_idx, :num_indices] = patch_indices[:num_indices]

                        # Create DataFrame entry - all GTEx patches are Non-Cancer (label 0)
                        patch_data = {
                            'slide_id': slide_id,
                            'h5_idx': patch_2mm_idx,
                            'label': 0,  # All GTEx = Non-Cancer
                            'class_name': 'Non-Cancer',
                            'fold_0': slide_split,
                            'dataset': 'GTEx_Prostate'
                        }
                        all_patches_2mm.append(patch_data)

                    # Save H5 file
                    with h5py.File(slide_h5_path, 'w') as h5f:
                        h5f.create_dataset('indices', data=indices_array, compression='gzip')
                        h5f.attrs['overlap_percentage'] = overlap_percentage
                        h5f.attrs['stride'] = stride
                        h5f.attrs['patch_2mm_size'] = patch_2mm_size
                        h5f.attrs['dataset'] = 'GTEx_Prostate'

                    print(f"  {slide_id}: {num_2mm_patches} patches (all Non-Cancer)")

            except Exception as e:
                print(f"Error processing {slide_id}: {e}")
                import traceback
                traceback.print_exc()
                continue

        if not all_patches_2mm:
            raise ValueError("No 2mm patches generated")

        df = pd.DataFrame(all_patches_2mm)

        # Reorder columns
        base_cols = ['slide_id', 'h5_idx', 'label', 'fold_0', 'class_name', 'dataset']
        df = df[base_cols]

        # Validate
        required_cols = ['slide_id', 'h5_idx', 'label', 'fold_0']
        self._validate_output(df, required_cols, 'patch_2mm')

        # Save if path provided
        if save_path:
            save_path = Path(save_path)
            save_path.parent.mkdir(parents=True, exist_ok=True)
            self._save_labels(df, save_path, 'patch_2mm')

        print(f"\n✓ GTEx Prostate patch labels created: {len(df)} patches from {len(h5_files)} slides")
        print(f"  All patches labeled as Non-Cancer (label 0)")
        print(f"  Split distribution:")
        for split in ['Training', 'Validation', 'Testing']:
            count = (df['fold_0'] == split).sum()
            if count > 0:
                print(f"    {split}: {count} patches")
        return df

    def create_mlp_labels(
        self,
        feats_dir: str,
        save_path: Optional[str] = None,
        **kwargs
    ) -> pd.DataFrame:
        """
        Create MLP patch-level labels for GTEx Prostate dataset.

        All patches are labeled as Non-Cancer (label 0).

        Args:
            feats_dir: Path to features directory
            save_path: Optional path to save the labels TSV file
            **kwargs: Additional parameters (ignored)

        Returns:
            DataFrame with MLP patch-level labels (all label 0)
        """
        feats_path = Path(feats_dir)
        if not feats_path.exists():
            raise ValueError(f"Features directory not found: {feats_path}")

        all_patches = []
        h5_files = list(feats_path.glob("*.h5"))

        for h5_path in h5_files:
            slide_id = h5_path.stem

            try:
                with h5py.File(h5_path, 'r') as f:
                    if 'coords' not in f:
                        continue
                    coords = f['coords'][:]

                if len(coords) == 0:
                    continue

                # Create one entry per patch - all GTEx patches are Non-Cancer
                for idx, (x, y) in enumerate(coords):
                    patch_data = {
                        'slide_id': slide_id,
                        'h5_idx': idx,
                        'x': int(x),
                        'y': int(y),
                        'label': 0,  # All GTEx = Non-Cancer
                        'class_name': 'Non-Cancer',
                        'fold_0': 'Training',
                        'dataset': 'GTEx_Prostate'
                    }
                    all_patches.append(patch_data)

            except Exception as e:
                print(f"Error processing {slide_id}: {e}")
                continue

        if not all_patches:
            raise ValueError("No patches generated")

        df = pd.DataFrame(all_patches)

        # Reorder columns
        base_cols = ['slide_id', 'h5_idx', 'x', 'y', 'label', 'class_name', 'fold_0', 'dataset']
        df = df[base_cols]

        # Validate
        required_cols = ['slide_id', 'h5_idx', 'x', 'y', 'label', 'class_name', 'fold_0']
        self._validate_output(df, required_cols, 'mlp')

        # Save
        if save_path:
            self._save_labels(df, save_path, 'mlp')

        return df
