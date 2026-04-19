"""
Main script for generating DiagSet dataset labels.

DiagSet uses folder-based categorization where features are extracted from .npy files.
This script generates:
1. Category-level labels (based on folder structure)
2. MLP patch-level labels (optional)

Folder mapping:
- A, BG, N, T, R1, R2 → 0 (Non-Cancer)
- R3 → 1 (G3-equivalent)
- R4 → 2 (G4-equivalent)
- R5 → 3 (G5-equivalent)

Usage:
    # Generate category labels only
    python diagset_main.py --feats_path /path/to/features --output_dir ./labels --generate_category_labels

    # Generate both category and MLP labels
    python diagset_main.py --feats_path /path/to/features --output_dir ./labels --generate_category_labels --generate_mlp_labels
"""

import argparse
import sys
import pandas as pd
from pathlib import Path

# Add the PatchMIL directory to the Python path
current_dir = Path(__file__).parent
patchmil_dir = current_dir.parent.parent.parent.parent
if str(patchmil_dir) not in sys.path:
    sys.path.insert(0, str(patchmil_dir))

from src.dataloaders.datasets.DiagSet.diagset_labels import DiagSet_Labels


def main():
    parser = argparse.ArgumentParser(
        description='Generate DiagSet dataset labels from folder structure',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    # Input paths
    parser.add_argument(
        '--feats_path',
        type=str,
        required=True,
        help='Path to features directory containing .h5 files (may be nested in subfolders)'
    )

    # Output paths
    parser.add_argument(
        '--output_dir',
        type=str,
        required=True,
        help='Directory to save generated label files'
    )

    # Partition CSV dir
    parser.add_argument(
        '--csv_dir',
        type=str,
        required=True,
        help='artition CSV dir'
    )
    
    # Label generation options
    parser.add_argument(
        '--generate_category_labels',
        action='store_true',
        default=False,
        help='Generate category-level labels based on folder structure'
    )
    parser.add_argument(
        '--generate_mlp_labels',
        action='store_true',
        default=False,
        help='Generate MLP patch-level labels'
    )

    args = parser.parse_args()

    # Validate inputs
    feats_path = Path(args.feats_path)
    if not feats_path.exists():
        print(f"Error: Features path does not exist: {feats_path}")
        sys.exit(1)

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Initialize DiagSet labels generator
    diagset_labels = DiagSet_Labels()

    print("="*80)
    print("DiagSet Label Generation")
    print("="*80)
    print(f"Features path: {feats_path}")
    print(f"Output directory: {output_dir}")
    print("="*80 + "\n")

    # Generate category-level labels
    if args.generate_category_labels:
        print("\n" + "="*80)
        print("Generating Category-Level Labels")
        print("="*80)

        category_labels_path = output_dir / "category_labels.tsv"

        try:
            category_df = diagset_labels.create_category_labels(
                feats_dir=str(feats_path),
                save_path=str(category_labels_path),
                split_csvs_dir = args.csv_dir
            )

            print(f"\n✓ Category labels saved to: {category_labels_path}")
            print(f"  Total categories: {len(category_df)}")
            print(f"\n  Label distribution:")
            for label in sorted(category_df['label'].unique()):
                count = (category_df['label'] == label).sum()
                class_name = category_df[category_df['label'] == label]['class_name'].iloc[0]
                print(f"    {label} ({class_name}): {count}")

        except Exception as e:
            print(f"\n✗ Error generating category labels: {e}")
            import traceback
            traceback.print_exc()
            sys.exit(1)

    # Generate MLP patch-level labels
    if args.generate_mlp_labels:
        print("\n" + "="*80)
        print("Generating MLP Patch-Level Labels")
        print("="*80)

        mlp_labels_path = output_dir / "mlp_labels.tsv"

        try:
            mlp_df = diagset_labels.create_mlp_labels(
                feats_dir=str(feats_path),
                save_path=str(mlp_labels_path)
            )

            print(f"\n✓ MLP labels saved to: {mlp_labels_path}")
            print(f"  Total patches: {len(mlp_df)}")
            print(f"\n  Label distribution:")
            for label in sorted(mlp_df['label'].unique()):
                count = (mlp_df['label'] == label).sum()
                class_name = mlp_df[mlp_df['label'] == label]['class_name'].iloc[0]
                print(f"    {label} ({class_name}): {count}")

        except Exception as e:
            print(f"\n✗ Error generating MLP labels: {e}")
            import traceback
            traceback.print_exc()
            sys.exit(1)

    # Summary
    if not (args.generate_category_labels or args.generate_mlp_labels):
        print("\n" + "="*80)
        print("Warning: No label generation flags specified!")
        print("="*80)
        print("Use --generate_category_labels and/or --generate_mlp_labels")
        print("\nExample usage:")
        print(f"  python {Path(__file__).name} --feats_path /path/to/features \\")
        print(f"         --output_dir ./labels \\")
        print(f"         --generate_category_labels --generate_mlp_labels")
        sys.exit(1)

    print("\n" + "="*80)
    print("DiagSet Label Generation Complete!")
    print("="*80)
    print(f"\nOutput files saved to: {output_dir}")
    if args.generate_category_labels:
        print(f"  - category_labels.tsv")
    if args.generate_mlp_labels:
        print(f"  - mlp_labels.tsv")
    print("="*80 + "\n")


if __name__ == "__main__":
    main()
