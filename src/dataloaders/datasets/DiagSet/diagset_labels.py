"""
DiagSet dataset label generation.

This module implements label generation for the DiagSet dataset.
DiagSet uses folder-based categorization where features are already extracted from .npy files.
Labels are assigned based on the folder name containing the H5 feature files.

Folder mapping:
- A, BG, N, T, R1, R2 → 0 (Non-Cancer)
- R3 → 1 (G3-equivalent)
- R4 → 2 (G4-equivalent)
- R5 → 3 (G5-equivalent)
"""

import h5py
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Optional

from ..labels import Labels


class DiagSet_Labels(Labels):
    """
    Label generation for DiagSet dataset with folder-based categorization.

    DiagSet features are extracted from .npy files and organized in folders.
    Labels are assigned based on folder names:
    - 0: Non-Cancer (folders: A, BG, N, T, R1, R2)
    - 1: G3-equivalent (folder: R3)
    - 2: G4-equivalent (folder: R4)
    - 3: G5-equivalent (folder: R5)

    Maintains compatibility with 4-category Prostate_Combined system.

    Note: DiagSet does not have slides - features are extracted from .npy category files.
    """

    # 4-category mapping for Prostate_Combined (0-indexed for PyTorch compatibility)
    CLASS_NAMES = {
        0: 'Non-Cancer',
        1: 'G3-equivalent',
        2: 'G4-equivalent',
        3: 'G5-equivalent'
    }

    # Mapping from folder names to category labels
    FOLDER_TO_LABEL = {
        # Non-Cancer folders (label 0)
        'A': 0,
        'BG': 0,
        'N': 0,
        'T': 0,
        'R1': 0,
        'R2': 0,

        # Cancer grades (labels 1-3)
        'R3': 1,  # G3-equivalent
        'R4': 2,  # G4-equivalent
        'R5': 3,  # G5-equivalent
    }

    def __init__(self):
        """Initialize DiagSet_Labels."""
        super().__init__(dataset_name='DiagSet')

    def _get_folder_label(self, file_path: Path) -> Optional[int]:
        """
        Extract label from folder structure in file path.

        Args:
            file_path: Path to H5 feature file

        Returns:
            Category label (0-3) or None if folder not recognized
        """
        # Check each part of the path for a matching folder
        for part in file_path.parts:
            if part in self.FOLDER_TO_LABEL:
                return self.FOLDER_TO_LABEL[part]

        return None

    def create_category_labels(
        self,
        feats_dir: str,
        save_path: Optional[str] = None,
        split_csvs_dir: Optional[str] = None,
        **kwargs
    ) -> pd.DataFrame:
        """
        Create category-level labels for DiagSet based on folder structure.

        DiagSet features are extracted from .npy category files (not WSI slides).
        Scans H5 feature files and assigns labels based on folder names in the path.
        If split_csvs_dir is provided, uses train.csv, val.csv, test.csv for splits.

        Args:
            feats_dir: Path to features directory containing .h5 files (may be nested in subfolders)
            save_path: Optional path to save the labels TSV file
            split_csvs_dir: Optional directory containing train.csv, val.csv, test.csv
            **kwargs: Additional parameters (ignored)

        Returns:
            DataFrame with category-level labels (4 categories)
        """
        feats_path = Path(feats_dir)
        if not feats_path.exists():
            raise ValueError(f"Features directory not found: {feats_path}")

        # Load split information if provided
        split_mapping = {}
        if split_csvs_dir:
            split_csvs_path = Path(split_csvs_dir)

            for split_name, csv_name in [('Training', 'train.csv'), ('Validation', 'validation.csv'), ('Testing', 'test.csv')]:
                csv_path = split_csvs_path / csv_name
                if csv_path.exists():
                    split_df = pd.read_csv(csv_path)
                    # Assume CSV has a column with filenames or IDs
                    # Extract the ID (filename without extension)
                    for _, row in split_df.iterrows():
                        # Try common column names
                        file_id = None
                        for col in ['scan_id']:
                            if col in split_df.columns:
                                file_id = str(row[col])
                                # Remove .h5 extension if present
                                if file_id.endswith('.h5'):
                                    file_id = file_id.rsplit('.h5', 1)[0]
                                break

                        if file_id:
                            split_mapping[file_id] = split_name

                    print(f"Loaded {len(split_df)} samples from {csv_name} ({split_name})")

        # Recursively find all H5 feature files
        h5_files = list(feats_path.rglob("*.h5"))
        if not h5_files:
            raise ValueError(f"No H5 feature files found in {feats_path}")

        print(f"Processing {len(h5_files)} DiagSet category files with folder-based categorization...")

        all_categories = []
        label_counts = {0: 0, 1: 0, 2: 0, 3: 0}

        for h5_file in h5_files:
            category_id = str(h5_file.relative_to(feats_path)).rsplit('.h5', 1)[0]
            file_id = str(h5_file.stem).split('.')[0]

            # Get label from folder structure
            label = self._get_folder_label(h5_file)

            if label is None:
                print(f"Warning: Could not determine label for {h5_file.relative_to(feats_path)}, skipping")
                continue

            class_name = self.CLASS_NAMES[label]
            label_counts[label] += 1

            # Get split from mapping or default to Training
            fold = split_mapping.get(file_id, 'Training')

            category_data = {
                'slide_id': category_id,
                'h5_idx': 0,  # Dummy value for compatibility with patch dataloader
                'label': label,
                'class_name': class_name,
                'fold_0': fold,
                'dataset': 'DiagSet',
            }
            all_categories.append(category_data)

        if not all_categories:
            raise ValueError(f"No valid category files found in {feats_path}")

        df = pd.DataFrame(all_categories)

        # Reorder columns
        cols = ['slide_id', 'h5_idx', 'label', 'fold_0', 'class_name', 'dataset']
        df = df[cols]

        # Validate
        required_cols = ['slide_id', 'h5_idx', 'label', 'fold_0']
        self._validate_output(df, required_cols, 'category')

        # Save if path provided
        if save_path:
            self._save_labels(df, save_path, 'category')

        print(f"\n✓ Created category labels: {len(df)} category files")
        print(f"  Category distribution:")
        for label in sorted(df['label'].unique()):
            count = label_counts[label]
            print(f"    {label} ({self.CLASS_NAMES[label]}): {count}")

        print(f"  Split distribution:")
        for split in ['Training', 'Validation', 'Testing']:
            count = (df['fold_0'] == split).sum()
            if count > 0:
                print(f"    {split}: {count} files")

        return df

    def create_mlp_labels(
        self,
        feats_dir: str,
        save_path: Optional[str] = None,
        **kwargs
    ) -> pd.DataFrame:
        """
        Create MLP patch-level labels for DiagSet with folder-based categorization.

        Args:
            feats_dir: Path to features directory
            save_path: Optional path to save the labels TSV file
            **kwargs: Additional parameters (ignored)

        Returns:
            DataFrame with MLP patch-level labels
        """
        feats_path = Path(feats_dir)
        if not feats_path.exists():
            raise ValueError(f"Features directory not found: {feats_path}")

        all_patches = []
        h5_files = list(feats_path.rglob("*.h5"))

        print(f"Creating MLP labels for {len(h5_files)} DiagSet category files...")

        for h5_path in h5_files:
            category_id = h5_path.stem

            # Get label from folder structure
            label = self._get_folder_label(h5_path)

            if label is None:
                print(f"Warning: Could not determine label for {h5_path.relative_to(feats_path)}, skipping")
                continue

            class_name = self.CLASS_NAMES[label]

            try:
                with h5py.File(h5_path, 'r') as f:
                    if 'coords' not in f:
                        print(f"Warning: No coords in {h5_path.name}, skipping")
                        continue
                    coords = f['coords'][:]

                if len(coords) == 0:
                    continue

                # Create one entry per patch with folder-based label
                for idx, (x, y) in enumerate(coords):
                    patch_data = {
                        'category_id': category_id,
                        'h5_idx': idx,
                        'x': int(x),
                        'y': int(y),
                        'label': label,
                        'class_name': class_name,
                        'fold_0': 'Training',
                        'dataset': 'DiagSet'
                    }
                    all_patches.append(patch_data)

            except Exception as e:
                print(f"Error processing {category_id}: {e}")
                continue

        if not all_patches:
            raise ValueError("No patches generated")

        df = pd.DataFrame(all_patches)

        # Reorder columns
        base_cols = ['category_id', 'h5_idx', 'x', 'y', 'label', 'class_name', 'fold_0', 'dataset']
        df = df[base_cols]

        # Validate
        required_cols = ['category_id', 'h5_idx', 'x', 'y', 'label', 'class_name', 'fold_0']
        self._validate_output(df, required_cols, 'mlp')

        # Save
        if save_path:
            self._save_labels(df, save_path, 'mlp')

        print(f"\n✓ DiagSet MLP labels created: {len(df)} patches from {len(h5_files)} category files")
        return df

    def create_slide_labels(self, *args, **kwargs):
        """
        Not applicable for DiagSet - use create_category_labels() instead.

        DiagSet features are extracted from .npy category files (not WSI slides).
        """
        raise NotImplementedError(
            "create_slide_labels() is not applicable for DiagSet. "
            "DiagSet features are from .npy category files, not slides. "
            "Use create_category_labels() instead."
        )

    def create_patch_2mm_labels(self, *args, **kwargs):
        """
        Not applicable for DiagSet.

        DiagSet features are extracted from .npy files (not WSI),
        so 2mm patch-level labeling is not needed.
        """
        raise NotImplementedError(
            "create_patch_2mm_labels() is not applicable for DiagSet. "
            "DiagSet features are extracted from .npy files (not WSI). "
            "Use create_category_labels() or create_mlp_labels() instead."
        )
