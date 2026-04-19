"""
Main script for generating GTEx Prostate dataset labels.

GTEx Prostate contains only normal/non-cancerous tissue with NO annotations.
All samples are assigned label 0 (Non-Cancer).

This script generates:
1. Slide-level labels (all label 0)
2. 2mm patch-level labels (grid-based, no annotations needed)
3. MLP patch-level labels (optional)

Usage:
    # Generate slide labels only
    python gtex_pros_main.py --feats_path /path/to/features --output_dir ./labels --generate_slide_labels

    # Generate slide + 2mm patch labels
    python gtex_pros_main.py --feats_path /path/to/features --output_dir ./labels \\
        --generate_slide_labels --generate_patch_2mm_labels

    # Generate all labels
    python gtex_pros_main.py --feats_path /path/to/features --output_dir ./labels \\
        --generate_slide_labels --generate_patch_2mm_labels --generate_mlp_labels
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

from src.dataloaders.datasets.GTEx_Prostate.gtex_pros_ann_labels import GTEx_Prostate_Labels


def main():
    parser = argparse.ArgumentParser(
        description='Generate GTEx Prostate dataset labels (all Non-Cancer, no annotations)',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    # Input paths
    parser.add_argument(
        '--feats_path',
        type=str,
        required=True,
        help='Path to features directory containing .h5 files'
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
        help='Generate slide-level labels (all label 0 - Non-Cancer)'
    )
    parser.add_argument(
        '--generate_patch_2mm_labels',
        action='store_true',
        default=False,
        help='Generate 2mm patch-level labels (grid-based, all label 0)'
    )
    parser.add_argument(
        '--generate_mlp_labels',
        action='store_true',
        default=False,
        help='Generate MLP patch-level labels (all label 0)'
    )

    # Parameters for 2mm patch generation
    parser.add_argument(
        '--patch_2mm_size',
        type=int,
        default=4096,
        help='Size of 2mm patch in pixels at 20x magnification'
    )
    parser.add_argument(
        '--min_patches',
        type=int,
        default=1,
        help='Minimum number of 256px patches per 2mm patch'
    )
    parser.add_argument(
        '--overlap_percentage',
        type=float,
        default=0.0,
        help='Overlap percentage for sliding window (0.0-1.0)'
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=42,
        help='Random seed for reproducibility'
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

    # Initialize GTEx Prostate labels generator
    print("="*80)
    print("GTEx Prostate Label Generation")
    print("="*80)
    print("Note: GTEx Prostate contains only normal/non-cancerous tissue")
    print("      All samples will be labeled as 0 (Non-Cancer)")
    print("="*80)
    print(f"Features path: {feats_path}")
    print(f"Output directory: {output_dir}")
    print("="*80 + "\n")

    labels_gen = GTEx_Prostate_Labels()

    # Generate slide-level labels
    if args.generate_slide_labels:
        print("\n" + "="*80)
        print("Generating Slide-Level Labels")
        print("="*80)

        slide_labels_path = output_dir / "slide_labels.tsv"

        try:
            slide_df = labels_gen.create_slide_labels(
                feats_dir=str(feats_path),
                save_path=str(slide_labels_path)
            )

            print(f"\n✓ Slide labels saved to: {slide_labels_path}")
            print(f"  Total slides: {len(slide_df)}")
            print(f"  All slides labeled as: 0 (Non-Cancer)")

        except Exception as e:
            print(f"\n✗ Error generating slide labels: {e}")
            import traceback
            traceback.print_exc()
            sys.exit(1)

    # Generate 2mm patch-level labels
    if args.generate_patch_2mm_labels:
        print("\n" + "="*80)
        print("Generating 2mm Patch-Level Labels (Grid-Based)")
        print("="*80)

        patch_2mm_labels_path = output_dir / "2mm_MIL" / "2mm_labels.tsv"

        try:
            patch_2mm_df = labels_gen.create_patch_2mm_labels(
                feats_dir=str(feats_path),
                save_path=str(patch_2mm_labels_path),
                patch_2mm_size=args.patch_2mm_size,
                min_patches=args.min_patches,
                overlap_percentage=args.overlap_percentage,
                seed=args.seed
            )

            print(f"\n✓ 2mm patch labels saved to: {patch_2mm_labels_path}")
            print(f"  H5 mapping files saved to: {patch_2mm_labels_path.parent / 'patch_2mm_mapping'}")
            print(f"  Total 2mm patches: {len(patch_2mm_df)}")
            print(f"  All patches labeled as: 0 (Non-Cancer)")
            print(f"\n  Patch distribution per slide:")
            patches_per_slide = patch_2mm_df.groupby('slide_id').size()
            print(f"    Mean: {patches_per_slide.mean():.1f}")
            print(f"    Min:  {patches_per_slide.min()}")
            print(f"    Max:  {patches_per_slide.max()}")

        except Exception as e:
            print(f"\n✗ Error generating 2mm patch labels: {e}")
            import traceback
            traceback.print_exc()
            sys.exit(1)

    # Generate MLP patch-level labels
    if args.generate_mlp_labels:
        print("\n" + "="*80)
        print("Generating MLP Patch-Level Labels")
        print("="*80)

        mlp_labels_path = output_dir / "MLP" / "mlp_labels.tsv"

        try:
            mlp_df = labels_gen.create_mlp_labels(
                feats_dir=str(feats_path),
                save_path=str(mlp_labels_path)
            )

            print(f"\n✓ MLP labels saved to: {mlp_labels_path}")
            print(f"  Total patches: {len(mlp_df)}")
            print(f"  All patches labeled as: 0 (Non-Cancer)")
            print(f"\n  Patches per slide:")
            patches_per_slide = mlp_df.groupby('slide_id').size()
            print(f"    Mean: {patches_per_slide.mean():.1f}")
            print(f"    Min:  {patches_per_slide.min()}")
            print(f"    Max:  {patches_per_slide.max()}")

        except Exception as e:
            print(f"\n✗ Error generating MLP labels: {e}")
            import traceback
            traceback.print_exc()
            sys.exit(1)

    # Summary
    if not (args.generate_slide_labels or args.generate_patch_2mm_labels or args.generate_mlp_labels):
        print("\n" + "="*80)
        print("Warning: No label generation flags specified!")
        print("="*80)
        print("Use one or more of:")
        print("  --generate_slide_labels")
        print("  --generate_patch_2mm_labels")
        print("  --generate_mlp_labels")
        print("\nExample usage:")
        print(f"  python {Path(__file__).name} --feats_path /path/to/features \\")
        print(f"         --output_dir ./labels \\")
        print(f"         --generate_slide_labels --generate_patch_2mm_labels")
        sys.exit(1)

    print("\n" + "="*80)
    print("GTEx Prostate Label Generation Complete!")
    print("="*80)
    print(f"\nOutput files saved to: {output_dir}")
    if args.generate_slide_labels:
        print(f"  - slide_labels.tsv")
    if args.generate_patch_2mm_labels:
        print(f"  - 2mm_MIL/2mm_labels.tsv")
        print(f"  - 2mm_MIL/patch_2mm_mapping/*.h5")
    if args.generate_mlp_labels:
        print(f"  - MLP/mlp_labels.tsv")
    print("="*80 + "\n")


if __name__ == "__main__":
    main()
