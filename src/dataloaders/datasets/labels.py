"""
Base abstract class for dataset label generation.

This module provides an abstract base class that defines the interface
for generating labels at different granularities (slide-level, 2mm patch-level, MLP-level).
"""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import pandas as pd


class Labels(ABC):
    """
    Abstract base class for dataset label generation.

    Each dataset (BRACS, AGGC2022, etc.) should inherit from this class
    and implement the three label generation methods for different granularities.
    """

    def __init__(self, dataset_name: str):
        """
        Initialize the Labels class.

        Args:
            dataset_name: Name of the dataset (e.g., 'BRACS', 'AGGC2022')
        """
        self.dataset_name = dataset_name

    @abstractmethod
    def create_slide_labels(
        self,
        data_dir: str,
        save_path: Optional[str] = None,
        **kwargs
    ) -> pd.DataFrame:
        """
        Create slide-level labels.

        This method generates a DataFrame with one row per slide,
        containing slide-level annotations and split information.

        Args:
            data_dir: Path to the dataset directory
            save_path: Optional path to save the labels TSV file
            **kwargs: Additional dataset-specific parameters

        Returns:
            DataFrame with columns:
                - slide_id: Unique slide identifier
                - label: Integer class label
                - fold_0: Split assignment ('Training', 'Validation', 'Testing')
                - Additional dataset-specific columns

        Example output:
            slide_id       label  fold_0      class_name
            BRACS_001      0      Training    Normal
            BRACS_002      1      Validation  Benign
            BRACS_003      4      Testing     Invasive
        """
        pass

    @abstractmethod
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
        Create 2mm patch-level labels.

        This method generates a DataFrame with one row per 2mm patch,
        inheriting labels from slide-level annotations.

        Args:
            data_dir: Path to the dataset directory
            feats_path: Path to features directory containing .h5 files
            save_path: Optional path to save the labels TSV file
            patch_2mm_size: Size of 2mm patch in pixels (default: 4096 @ 20x)
            min_patches: Minimum 256px patches per 2mm patch
            **kwargs: Additional dataset-specific parameters

        Returns:
            DataFrame with columns:
                - slide_id: Unique slide identifier
                - h5_idx: Index of row in H5 mapping file
                - label: Integer class label (inherited from slide)
                - fold_0: Split assignment
                - Additional dataset-specific columns

        Example output:
            slide_id    h5_idx  label  fold_0
            BRACS_001   0       0      Training
            BRACS_001   1       0      Training
            BRACS_002   0       1      Validation
        """
        pass

    @abstractmethod
    def create_mlp_labels(
        self,
        data_dir: str,
        feats_path: str,
        save_path: Optional[str] = None,
        **kwargs
    ) -> pd.DataFrame:
        """
        Create MLP (Multi-Layer Perceptron) patch-level labels.

        This method generates a DataFrame with one row per patch (256px @ 20x),
        suitable for patch-level classification tasks.

        Args:
            data_dir: Path to the dataset directory
            feats_path: Path to features directory containing .h5 files
            save_path: Optional path to save the labels TSV file
            **kwargs: Additional dataset-specific parameters

        Returns:
            DataFrame with columns:
                - slide_id: Unique slide identifier
                - h5_idx: Index of patch within slide
                - x: X coordinate of patch
                - y: Y coordinate of patch
                - label: Integer class label
                - fold_0: Split assignment
                - Additional dataset-specific columns

        Example output:
            slide_id    h5_idx  x    y    label  fold_0
            BRACS_001   0       0    0    0      Training
            BRACS_001   1       256  0    0      Training
            BRACS_002   0       0    0    1      Validation
        """
        pass

    def _validate_output(
        self,
        df: pd.DataFrame,
        required_columns: List[str],
        label_type: str
    ) -> None:
        """
        Validate the output DataFrame.

        Args:
            df: DataFrame to validate
            required_columns: List of required column names
            label_type: Type of labels ('slide', 'patch_2mm', 'mlp')

        Raises:
            ValueError: If validation fails
        """
        missing_cols = [col for col in required_columns if col not in df.columns]
        if missing_cols:
            raise ValueError(
                f"{label_type} labels missing required columns: {missing_cols}"
            )

        if df.empty:
            raise ValueError(f"{label_type} labels DataFrame is empty")

        # Check for valid split values
        if 'fold_0' in df.columns:
            valid_splits = {'Training', 'Validation', 'Testing'}
            invalid_splits = set(df['fold_0'].unique()) - valid_splits
            if invalid_splits:
                raise ValueError(
                    f"Invalid split values in fold_0: {invalid_splits}. "
                    f"Expected: {valid_splits}"
                )

    def _save_labels(
        self,
        df: pd.DataFrame,
        save_path: str,
        label_type: str
    ) -> None:
        """
        Save labels DataFrame to TSV file.

        Args:
            df: DataFrame to save
            save_path: Path to save the TSV file
            label_type: Type of labels (for logging)
        """
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(save_path, sep='\t', index=False)
        print(f"✓ Saved {label_type} labels to: {save_path}")
        print(f"  Total samples: {len(df)}")
        if 'fold_0' in df.columns:
            for split in ['Training', 'Validation', 'Testing']:
                count = (df['fold_0'] == split).sum()
                print(f"  {split}: {count}")
