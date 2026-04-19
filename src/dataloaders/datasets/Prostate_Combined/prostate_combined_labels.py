"""
Prostate Combined dataset label generation.

This module combines multiple prostate cancer datasets into a unified 4-category system:
- AGGC2022: Gleason grading from H&E WSI
- GTEx_Prostate: Normal prostate tissue
- PRAD: TCGA prostate adenocarcinoma with Gleason patterns
- DiagSet: Prostate features from .npy files

All datasets are mapped to a consistent 4-category system:
- 0: Non-Cancer
- 1: G3 / G3-dominant
- 2: G4 / G4-dominant
- 3: G5 / G5-dominant
"""

import pandas as pd
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from ..labels import Labels
from ..AGGC2022.aggc22_ann_labels import AGGC2022_Labels
from ..GTEx_Prostate.gtex_pros_ann_labels import GTEx_Prostate_Labels
from ..PRAD.prad_ann_labels import PRAD_Labels
from ..DiagSet.diagset_labels import DiagSet_Labels


class Prostate_Combined_Labels(Labels):
    """
    Combined label generation for unified Prostate dataset.

    Merges labels from AGGC2022, GTEx_Prostate, PRAD, and DiagSet into
    a single unified dataset with consistent 4-category labels.
    """

    # Unified 4-category mapping (0-indexed for PyTorch compatibility)
    CLASS_NAMES = {
        0: 'Non-Cancer',
        1: 'G3',
        2: 'G4',
        3: 'G5'
    }

    def __init__(self):
        """Initialize Prostate_Combined_Labels."""
        super().__init__(dataset_name='Prostate_Combined')

        # Initialize individual dataset label generators
        self.aggc2022_labels = AGGC2022_Labels()
        self.gtex_labels = GTEx_Prostate_Labels()
        self.prad_labels = PRAD_Labels()
        self.diagset_labels = DiagSet_Labels()

    def create_slide_labels(
        self,
        data_dir: str,
        save_path: Optional[str] = None,
        **kwargs
    ) -> pd.DataFrame:
        """
        Not applicable for combined dataset.

        Use create_combined_slide_labels() instead to combine labels from multiple datasets.

        Raises:
            NotImplementedError: This method is not applicable for the combined dataset
        """
        raise NotImplementedError(
            "create_slide_labels() is not applicable for Prostate_Combined dataset. "
            "Use create_combined_slide_labels() instead to combine labels from "
            "AGGC2022, GTEx_Prostate, PRAD, and DiagSet datasets."
        )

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
        Not applicable for combined dataset.

        Use create_combined_patch_labels() instead to combine labels from multiple datasets.

        Raises:
            NotImplementedError: This method is not applicable for the combined dataset
        """
        raise NotImplementedError(
            "create_patch_2mm_labels() is not applicable for Prostate_Combined dataset. "
            "Use create_combined_patch_labels() instead to combine labels from "
            "AGGC2022, GTEx_Prostate, PRAD, and DiagSet datasets."
        )

    def create_mlp_labels(
        self,
        data_dir: str,
        feats_path: str,
        save_path: Optional[str] = None,
        **kwargs
    ) -> pd.DataFrame:
        """
        Not applicable for combined dataset.

        MLP-level labels are not supported for the combined dataset at this time.

        Raises:
            NotImplementedError: This method is not applicable for the combined dataset
        """
        raise NotImplementedError(
            "create_mlp_labels() is not supported for Prostate_Combined dataset. "
            "The combined dataset only supports slide-level and patch-level labels. "
            "If you need MLP labels, generate them separately for each individual dataset "
            "(AGGC2022, GTEx_Prostate, PRAD, DiagSet) and combine manually."
        )

    def create_combined_slide_labels(
        self,
        aggc2022_labels_path: Optional[str] = None,
        gtex_labels_path: Optional[str] = None,
        prad_labels_path: Optional[str] = None,
        diagset_labels_path: Optional[str] = None,
        save_path: Optional[str] = None,
        **kwargs
    ) -> pd.DataFrame:
        """
        Combine slide-level labels from all datasets.

        Args:
            aggc2022_labels_path: Path to AGGC2022 slide labels TSV
            gtex_labels_path: Path to GTEx slide labels TSV
            prad_labels_path: Path to PRAD slide labels TSV
            diagset_labels_path: Path to DiagSet category labels TSV
            save_path: Optional path to save combined labels
            **kwargs: Additional parameters

        Returns:
            DataFrame with combined slide labels
        """
        all_dfs = []
        dataset_stats = {}

        # Load AGGC2022
        if aggc2022_labels_path and Path(aggc2022_labels_path).exists():
            df = pd.read_csv(aggc2022_labels_path, sep='\t')
            df['dataset'] = 'AGGC2022'
            all_dfs.append(df)
            dataset_stats['AGGC2022'] = len(df)
            print(f"Loaded AGGC2022: {len(df)} slides")

        # Load GTEx
        if gtex_labels_path and Path(gtex_labels_path).exists():
            df = pd.read_csv(gtex_labels_path, sep='\t')
            df['dataset'] = 'GTEx_Prostate'
            all_dfs.append(df)
            dataset_stats['GTEx_Prostate'] = len(df)
            print(f"Loaded GTEx_Prostate: {len(df)} slides")

        # Load PRAD
        if prad_labels_path and Path(prad_labels_path).exists():
            df = pd.read_csv(prad_labels_path, sep='\t')
            df['dataset'] = 'PRAD'
            all_dfs.append(df)
            dataset_stats['PRAD'] = len(df)
            print(f"Loaded PRAD: {len(df)} slides")

        # Load DiagSet
        if diagset_labels_path and Path(diagset_labels_path).exists():
            df = pd.read_csv(diagset_labels_path, sep='\t')
            df['dataset'] = 'DiagSet'
            all_dfs.append(df)
            dataset_stats['DiagSet'] = len(df)
            print(f"Loaded DiagSet: {len(df)} category files")

        if not all_dfs:
            raise ValueError("No dataset labels provided")

        # Combine all datasets
        combined_df = pd.concat(all_dfs, ignore_index=True)

        # Ensure required columns
        required_cols = ['slide_id', 'label', 'fold_0', 'class_name', 'dataset']
        for col in required_cols:
            if col not in combined_df.columns:
                raise ValueError(f"Missing required column: {col}")

        # Reorder columns
        other_cols = [c for c in combined_df.columns if c not in required_cols]
        combined_df = combined_df[required_cols + other_cols]

        # Print statistics
        print(f"\n{'='*70}")
        print(f"PROSTATE COMBINED DATASET STATISTICS")
        print(f"{'='*70}")
        print(f"\nTotal slides: {len(combined_df)}")

        print(f"\n{'Dataset Contribution:':<30}")
        print(f"{'Dataset':<20} {'Count':<10} {'Percentage':<10}")
        print(f"{'-'*40}")
        for dataset, count in dataset_stats.items():
            pct = (count / len(combined_df)) * 100
            print(f"{dataset:<20} {count:<10} {pct:>6.2f}%")

        print(f"\n{'Overall Class Distribution:':<30}")
        print(f"{'Class':<20} {'Count':<10} {'Percentage':<10}")
        print(f"{'-'*40}")
        for label in sorted(combined_df['label'].unique()):
            count = (combined_df['label'] == label).sum()
            pct = (count / len(combined_df)) * 100
            class_name = self.CLASS_NAMES.get(label, f'Unknown-{label}')
            print(f"{label} ({class_name}){' '*(19-len(class_name)-4)} {count:<10} {pct:>6.2f}%")

        print(f"\n{'Per-Dataset Class Distribution:':<30}")
        for dataset in dataset_stats.keys():
            dataset_df = combined_df[combined_df['dataset'] == dataset]
            print(f"\n{dataset}:")
            print(f"{'Class':<20} {'Count':<10} {'Percentage':<10}")
            print(f"{'-'*40}")
            for label in sorted(dataset_df['label'].unique()):
                count = (dataset_df['label'] == label).sum()
                pct = (count / len(dataset_df)) * 100
                class_name = self.CLASS_NAMES.get(label, f'Unknown-{label}')
                print(f"{label} ({class_name}){' '*(19-len(class_name)-4)} {count:<10} {pct:>6.2f}%")

        print(f"\n{'Split Distribution:':<30}")
        print(f"{'Split':<20} {'Count':<10} {'Percentage':<10}")
        print(f"{'-'*40}")
        for split in ['Training', 'Validation', 'Testing']:
            count = (combined_df['fold_0'] == split).sum()
            if count > 0:
                pct = (count / len(combined_df)) * 100
                print(f"{split:<20} {count:<10} {pct:>6.2f}%")

        print(f"{'='*70}\n")

        # Validate
        self._validate_output(combined_df, required_cols[:3], 'slide')

        # Save if requested
        if save_path:
            self._save_labels(combined_df, save_path, 'combined_slide')

        return combined_df

    def create_combined_patch_labels(
        self,
        aggc2022_labels_path: Optional[str] = None,
        gtex_labels_path: Optional[str] = None,
        prad_labels_path: Optional[str] = None,
        diagset_labels_path: Optional[str] = None,
        save_path: Optional[str] = None,
        balance_benign: bool = True,
        max_benign_ratio: float = 0.5,
        seed: int = 42,
        **kwargs
    ) -> pd.DataFrame:
        """
        Combine patch-level labels from all datasets with optional class balancing.

        Args:
            aggc2022_labels_path: Path to AGGC2022 patch labels TSV
            gtex_labels_path: Path to GTEx patch labels TSV
            prad_labels_path: Path to PRAD patch labels TSV
            diagset_labels_path: Path to DiagSet category labels TSV
            save_path: Optional path to save combined labels
            balance_benign: Whether to cap benign class at max_benign_ratio
            max_benign_ratio: Maximum ratio of benign samples (default: 0.5 = 50%)
            seed: Random seed for sampling
            **kwargs: Additional parameters

        Returns:
            DataFrame with combined patch labels
        """
        all_dfs = []
        dataset_stats = {}

        # Load datasets
        for name, path in [
            ('AGGC2022', aggc2022_labels_path),
            ('GTEx_Prostate', gtex_labels_path),
            ('PRAD', prad_labels_path),
            ('DiagSet', diagset_labels_path)
        ]:
            if path and Path(path).exists():
                df = pd.read_csv(path, sep='\t')
                if 'dataset' not in df.columns:
                    df['dataset'] = name
                all_dfs.append(df)
                dataset_stats[name] = len(df)
                print(f"Loaded {name}: {len(df)} patches")

        if not all_dfs:
            raise ValueError("No dataset labels provided")

        # Combine all datasets
        combined_df = pd.concat(all_dfs, ignore_index=True)

        print(f"\nBefore balancing: {len(combined_df)} patches")

        # Apply class balancing if requested
        if balance_benign:
            combined_df = self._balance_benign_class(
                combined_df,
                max_ratio=max_benign_ratio,
                seed=seed
            )
            print(f"After balancing: {len(combined_df)} patches")

        # Print statistics
        self._print_patch_statistics(combined_df, dataset_stats)

        # Validate
        required_cols = ['slide_id', 'h5_idx', 'label', 'fold_0']
        self._validate_output(combined_df, required_cols, 'patch')

        # Save if requested
        if save_path:
            self._save_labels(combined_df, save_path, 'combined_patch')

        return combined_df

    def _balance_benign_class(
        self,
        df: pd.DataFrame,
        max_ratio: float = 0.5,
        seed: int = 42
    ) -> pd.DataFrame:
        """
        Balance dataset by capping benign (label 0) class at max_ratio.

        Args:
            df: Input DataFrame
            max_ratio: Maximum ratio for benign class (0.5 = 50%)
            seed: Random seed

        Returns:
            Balanced DataFrame
        """
        benign_df = df[df['label'] == 0]
        cancer_df = df[df['label'] != 0]

        num_cancer = len(cancer_df)
        num_benign = len(benign_df)
        total = num_benign + num_cancer

        benign_ratio = num_benign / total if total > 0 else 0

        print(f"\nClass balance before:")
        print(f"  Benign (0): {num_benign} ({benign_ratio*100:.1f}%)")
        print(f"  Cancer (1-3): {num_cancer} ({(1-benign_ratio)*100:.1f}%)")

        if benign_ratio > max_ratio:
            # Calculate target benign count
            # If max_ratio = 0.5: benign / (benign + cancer) = 0.5
            # => benign = 0.5 * (benign + cancer)
            # => benign = cancer (when ratio is 0.5)
            target_benign = int(num_cancer * max_ratio / (1 - max_ratio))

            print(f"\nDownsampling benign class:")
            print(f"  Target benign count: {target_benign}")

            # Stratified sampling by dataset to maintain dataset proportions
            benign_sampled_dfs = []
            for dataset in benign_df['dataset'].unique():
                dataset_benign = benign_df[benign_df['dataset'] == dataset]
                dataset_ratio = len(dataset_benign) / num_benign
                dataset_target = int(target_benign * dataset_ratio)

                if dataset_target > 0 and dataset_target < len(dataset_benign):
                    sampled = dataset_benign.sample(n=dataset_target, random_state=seed)
                    benign_sampled_dfs.append(sampled)
                else:
                    benign_sampled_dfs.append(dataset_benign)

            benign_df = pd.concat(benign_sampled_dfs, ignore_index=True)

            new_total = len(benign_df) + num_cancer
            new_ratio = len(benign_df) / new_total

            print(f"  After balancing:")
            print(f"    Benign (0): {len(benign_df)} ({new_ratio*100:.1f}%)")
            print(f"    Cancer (1-3): {num_cancer} ({(1-new_ratio)*100:.1f}%)")
        else:
            print(f"\nBenign ratio ({benign_ratio*100:.1f}%) already below threshold ({max_ratio*100:.1f}%), no balancing needed")

        # Combine and shuffle
        result_df = pd.concat([benign_df, cancer_df], ignore_index=True)
        result_df = result_df.sample(frac=1, random_state=seed).reset_index(drop=True)

        return result_df

    def _print_patch_statistics(self, df: pd.DataFrame, dataset_stats: Dict[str, int]):
        """Print detailed statistics for patch-level data."""
        print(f"\n{'='*70}")
        print(f"PROSTATE COMBINED PATCH STATISTICS")
        print(f"{'='*70}")
        print(f"\nTotal patches: {len(df)}")

        print(f"\n{'Dataset Contribution:':<30}")
        print(f"{'Dataset':<20} {'Count':<10} {'Percentage':<10}")
        print(f"{'-'*40}")
        for dataset in dataset_stats.keys():
            count = (df['dataset'] == dataset).sum()
            pct = (count / len(df)) * 100
            print(f"{dataset:<20} {count:<10} {pct:>6.2f}%")

        print(f"\n{'Overall Class Distribution:':<30}")
        print(f"{'Class':<20} {'Count':<10} {'Percentage':<10}")
        print(f"{'-'*40}")
        for label in sorted(df['label'].unique()):
            count = (df['label'] == label).sum()
            pct = (count / len(df)) * 100
            class_name = self.CLASS_NAMES.get(label, f'Unknown-{label}')
            print(f"{label} ({class_name}){' '*(19-len(class_name)-4)} {count:<10} {pct:>6.2f}%")

        print(f"\n{'Per-Dataset Class Distribution:':<30}")
        for dataset in df['dataset'].unique():
            dataset_df = df[df['dataset'] == dataset]
            print(f"\n{dataset}:")
            print(f"{'Class':<20} {'Count':<10} {'Percentage':<10}")
            print(f"{'-'*40}")
            for label in sorted(dataset_df['label'].unique()):
                count = (dataset_df['label'] == label).sum()
                pct = (count / len(dataset_df)) * 100
                class_name = self.CLASS_NAMES.get(label, f'Unknown-{label}')
                print(f"{label} ({class_name}){' '*(19-len(class_name)-4)} {count:<10} {pct:>6.2f}%")

        print(f"\n{'Split Distribution:':<30}")
        print(f"{'Split':<20} {'Count':<10} {'Percentage':<10}")
        print(f"{'-'*40}")
        for split in ['Training', 'Validation', 'Testing']:
            count = (df['fold_0'] == split).sum()
            if count > 0:
                pct = (count / len(df)) * 100
                print(f"{split:<20} {count:<10} {pct:>6.2f}%")

        print(f"{'='*70}\n")
