"""
Main script for generating AGGC2022 dataset labels.

This script generates labels at three granularities:
1. Slide-level labels from GeoJSON annotations
2. 2mm patch-level labels
3. MLP patch-level labels

Usage:
    python main.py --annotations_dir /path/to/geojson --feats_path /path/to/features --output_dir /path/to/output
"""

import argparse
import sys
import pandas as pd
from pathlib import Path

# Add the PatchMIL directory (4 levels up) to the Python path to enable imports
# This allows 'from src.' imports to work when running this script directly
current_dir = Path(__file__).parent
patchmil_dir = current_dir.parent.parent.parent.parent  # Go up to PatchMIL directory
if str(patchmil_dir) not in sys.path:
    sys.path.insert(0, str(patchmil_dir))

from src.dataloaders.datasets.AGGC2022.aggc22_ann_labels import AGGC2022_Labels


def main():
    parser = argparse.ArgumentParser(description='Generate AGGC2022 dataset labels')

    # Input paths
    parser.add_argument(
        '--annotations_dir',
        type=str,
        required=True,
        help='Path to directory containing GeoJSON annotation files'
    )
    parser.add_argument(
        '--feats_path',
        type=str,
        default=None,
        help='Path to features directory containing .h5 files (required for patch-level labels)'
    )
    parser.add_argument(
        '--data_dir',
        type=str,
        default=None,
        help='Path to AGGC2022 dataset directory (optional if annotations_dir provided)'
    )

    # Output paths
    parser.add_argument(
        '--output_dir',
        type=str,
        required=True,
        help='Directory to save generated label files'
    )

    # Label generation options
    parser.add_argument(
        '--generate_slide_labels',
        action='store_true',
        default=False,
        help='Generate slide-level labels (default: True)'
    )
    parser.add_argument(
        '--generate_patch_2mm_labels',
        action='store_true',
        default=False,
        help='Generate 2mm patch-level labels'
    )
    parser.add_argument(
        '--generate_annotation_labels',
        action='store_true',
        default=False,
        help='Generate annotation-based labels (combines patches by category from multiple GeoJSON annotations)'
    )
    parser.add_argument(
        '--generate_mlp_labels',
        action='store_true',
        default=False,
        help='Generate MLP patch-level labels'
    )

    # Parameters
    parser.add_argument(
        '--seed',
        type=int,
        default=42,
        help='Random seed for reproducibility (default: 42)'
    )
    parser.add_argument(
        '--patch_2mm_size',
        type=int,
        default=4096,
        help='Size of 2mm patch in pixels at 20x magnification (default: 4096)'
    )
    parser.add_argument(
        '--min_patches',
        type=int,
        default=1,
        help='Minimum number of 256px patches per 2mm patch (default: 1)'
    )
    parser.add_argument(
        '--target_magnification',
        type=int,
        default=20,
        help='Target magnification for 2mm patch calculation (default: 20)'
    )
    parser.add_argument(
        '--source_magnification',
        type=int,
        default=20,
        help='Source magnification for 2mm patch calculation (default: 20)'
    )
    args = parser.parse_args()

    # Create output directory if it doesn't exist
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Initialize label generator
    print("Initializing AGGC2022 label generator...")
    labels_gen = AGGC2022_Labels()

    # Generate slide-level labels
    if args.generate_slide_labels:
        print("\n" + "="*80)
        print("Generating slide-level labels...")
        print("="*80)

        slide_labels_path = output_dir / "slide_labels.tsv"

        try:
            slide_df = labels_gen.create_slide_labels(
                data_dir=args.data_dir,
                annotations_dir=args.annotations_dir,
                save_path=str(slide_labels_path),
                seed=args.seed
            )

            print(f"\nSlide-level labels generated successfully!")
            print(f"Output saved to: {slide_labels_path}")
            print(f"\nDataFrame shape: {slide_df.shape}")
            print(f"\nLabel distribution:")
            print(slide_df['label'].value_counts().sort_index())
            print(f"\nClass distribution:")
            print(slide_df['class_name'].value_counts())
            print(f"\nFold distribution:")
            print(slide_df['fold_0'].value_counts())
            print(f"\nFirst few rows:")
            print(slide_df.head())

        except Exception as e:
            print(f"Error generating slide-level labels: {e}")
            import traceback
            traceback.print_exc()
            return

    # Generate 2mm patch-level labels
    if args.generate_patch_2mm_labels:
        print("\n" + "="*80)
        print("Generating 2mm patch-level labels...")
        print("="*80)

        if args.feats_path is None:
            print("Error: --feats_path is required for generating patch-level labels")
            return

        patch_2mm_labels_path = output_dir / "2mm_MIL" / "2mm_labels.tsv"

        try:
            # Load slide labels if they were generated
            slide_labels_df = None
            slide_labels_path = output_dir / "slide_labels.tsv"
            if slide_labels_path.exists():
                slide_labels_df = pd.read_csv(slide_labels_path, sep='\t')
                
            

            patch_2mm_df = labels_gen.create_patch_2mm_labels(
                feats_dir=args.feats_path,
                data_dir=args.data_dir,
                annotations_dir=args.annotations_dir,
                save_path=str(patch_2mm_labels_path),
                patch_2mm_size=args.patch_2mm_size,
                min_patches=args.min_patches,
                source_magnification=args.source_magnification,
                target_magnification=args.target_magnification,
                slide_labels_df=slide_labels_df,
                seed=args.seed,
                min_patch_coverage = 0.20,
                min_annotation_coverage = 0.25,
                overlap_percentage = 0  # no overlap for 2mm patches
                )

            print(f"\n2mm patch-level labels generated successfully!")
            print(f"Output saved to: {patch_2mm_labels_path}")
            print(f"\nDataFrame shape: {patch_2mm_df.shape}")
            print(f"\nLabel distribution:")
            print(patch_2mm_df['label'].value_counts().sort_index())
            print(f"\nFold distribution:")
            print(patch_2mm_df['fold_0'].value_counts())
            print(f"\nFirst few rows:")
            print(patch_2mm_df.head())

        except Exception as e:
            print(f"Error generating 2mm patch-level labels: {e}")
            import traceback
            traceback.print_exc()
            return

    # Generate annotation-based labels (combines patches by category)
    if args.generate_annotation_labels:
        print("\n" + "="*80)
        print("Generating annotation-based labels (combining patches by category)...")
        print("="*80)

        if args.feats_path is None:
            print("Error: --feats_path is required for generating annotation-based labels")
            return

        ann_labels_path = output_dir / "annotation_MIL" / "ann_labels.tsv"

        try:
            # Load slide labels if they were generated
            slide_labels_df = None
            slide_labels_path = output_dir / "slide_labels.tsv"
            if slide_labels_path.exists():
                slide_labels_df = pd.read_csv(slide_labels_path, sep='\t')

            ann_df = labels_gen.create_patch_2mm_labels(
                feats_dir=args.feats_path,
                data_dir=args.data_dir,
                annotations_dir=args.annotations_dir,
                save_path=str(ann_labels_path),
                target_magnification=args.target_magnification,
                slide_labels_df=slide_labels_df,
                seed=args.seed,
                combine_by_category=True  # Enable category combination mode (Annotation combined labels)
            )

            print(f"\nAnnotation-based labels generated successfully!")
            print(f"Output saved to: {ann_labels_path}")
            print(f"H5 mapping files saved to: {ann_labels_path.parent / 'patch_annotation_mapping'}")
            print(f"\nDataFrame shape: {ann_df.shape}")
            print(f"\nLabel distribution:")
            print(ann_df['label'].value_counts().sort_index())
            print(f"\nClass distribution:")
            print(ann_df['class_name'].value_counts())
            print(f"\nFold distribution:")
            print(ann_df['fold_0'].value_counts())
            print(f"\nFirst few rows:")
            print(ann_df.head())

        except Exception as e:
            print(f"Error generating annotation-based labels: {e}")
            import traceback
            traceback.print_exc()
            return

    # Generate MLP patch-level labels
    if args.generate_mlp_labels:
        print("\n" + "="*80)
        print("Generating MLP patch-level labels...")
        print("="*80)

        if args.feats_path is None:
            print("Error: --feats_path is required for generating patch-level labels")
            return

        mlp_labels_path = output_dir / "MLP" / "mlp_labels.tsv"

        try:
            mlp_df = labels_gen.create_mlp_labels(
                data_dir=args.data_dir,
                feats_path=args.feats_path,
                save_path=str(mlp_labels_path),
                annotations_dir=args.annotations_dir,
                seed=args.seed
            )

            print(f"\nMLP patch-level labels generated successfully!")
            print(f"Output saved to: {mlp_labels_path}")
            print(f"\nDataFrame shape: {mlp_df.shape}")
            print(f"\nLabel distribution:")
            print(mlp_df['label'].value_counts().sort_index())
            print(f"\nFold distribution:")
            print(mlp_df['fold_0'].value_counts())
            print(f"\nFirst few rows:")
            print(mlp_df.head())

        except Exception as e:
            print(f"Error generating MLP patch-level labels: {e}")
            import traceback
            traceback.print_exc()
            return

    print("\n" + "="*80)
    print("Label generation complete!")
    print("="*80)


if __name__ == "__main__":
    main()
