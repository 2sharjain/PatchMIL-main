"""
Main script for generating Prostate Combined dataset labels.

This script combines labels from AGGC2022, GTEx_Prostate, PRAD, and DiagSet
into a unified Prostate Combined dataset with consistent 4-category labels.

Usage:
    # Combine slide labels
    python prostate_combined_main.py \\
        --aggc2022_labels /path/to/aggc2022/slide_labels.tsv \\
        --gtex_labels /path/to/gtex/slide_labels.tsv \\
        --prad_labels /path/to/prad/slide_labels.tsv \\
        --diagset_labels /path/to/diagset/category_labels.tsv \\
        --output_dir ./labels/Prostate_Combined \\
        --generate_slide_labels

    # Combine patch labels with class balancing
    python prostate_combined_main.py \\
        --aggc2022_labels /path/to/aggc2022/patch_2mm_labels.tsv \\
        --gtex_labels /path/to/gtex/patch_2mm_labels.tsv \\
        --prad_labels /path/to/prad/patch_2mm_labels.tsv \\
        --diagset_labels /path/to/diagset/category_labels.tsv \\
        --output_dir ./labels/Prostate_Combined \\
        --generate_patch_labels \\
        --balance_benign \\
        --max_benign_ratio 0.5

    # Generate both
    python prostate_combined_main.py \\
        --aggc2022_slide_labels /path/to/aggc2022/slide_labels.tsv \\
        --aggc2022_patch_labels /path/to/aggc2022/patch_2mm_labels.tsv \\
        --gtex_slide_labels /path/to/gtex/slide_labels.tsv \\
        --gtex_patch_labels /path/to/gtex/patch_2mm_labels.tsv \\
        --prad_slide_labels /path/to/prad/slide_labels.tsv \\
        --prad_patch_labels /path/to/prad/patch_2mm_labels.tsv \\
        --diagset_labels /path/to/diagset/category_labels.tsv \\
        --output_dir ./labels/Prostate_Combined \\
        --generate_slide_labels \\
        --generate_patch_labels \\
        --balance_benign
"""

import argparse
import sys
from pathlib import Path

# Add PatchMIL root to path for absolute imports
# __file__ -> Prostate_Combined/prostate_combined_main.py
# .parent x4 -> PatchMIL/src/ , need one more for PatchMIL/
patchmil_root = Path(__file__).resolve().parent.parent.parent.parent.parent
sys.path.insert(0, str(patchmil_root))

from src.dataloaders.datasets.Prostate_Combined.prostate_combined_labels import Prostate_Combined_Labels


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description='Generate Prostate Combined dataset labels',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )

    # Slide-level label paths
    parser.add_argument('--aggc2022_slide_labels', type=str,
                        help='Path to AGGC2022 slide labels TSV')
    parser.add_argument('--gtex_slide_labels', type=str,
                        help='Path to GTEx slide labels TSV')
    parser.add_argument('--prad_slide_labels', type=str,
                        help='Path to PRAD slide labels TSV')
    parser.add_argument('--diagset_labels', type=str,
                        help='Path to DiagSet category labels TSV (used for both slide and patch)')

    # Patch-level label paths
    parser.add_argument('--aggc2022_patch_labels', type=str,
                        help='Path to AGGC2022 patch labels TSV')
    parser.add_argument('--gtex_patch_labels', type=str,
                        help='Path to GTEx patch labels TSV')
    parser.add_argument('--prad_patch_labels', type=str,
                        help='Path to PRAD patch labels TSV')

    # Alternative: use same path for both slide and patch (simpler interface)
    parser.add_argument('--aggc2022_labels', type=str,
                        help='Path to AGGC2022 labels (for slide or patch depending on mode)')
    parser.add_argument('--gtex_labels', type=str,
                        help='Path to GTEx labels (for slide or patch depending on mode)')
    parser.add_argument('--prad_labels', type=str,
                        help='Path to PRAD labels (for slide or patch depending on mode)')

    # Output
    parser.add_argument('--output_dir', type=str, required=True,
                        help='Output directory for combined labels')

    # Generation modes
    parser.add_argument('--generate_slide_labels', action='store_true',
                        help='Generate combined slide-level labels')
    parser.add_argument('--generate_patch_labels', action='store_true',
                        help='Generate combined patch-level labels')

    # Class balancing options
    parser.add_argument('--balance_benign', action='store_true',
                        help='Balance benign class in patch labels')
    parser.add_argument('--max_benign_ratio', type=float, default=0.5,
                        help='Maximum ratio of benign samples (default: 0.5)')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed for sampling (default: 42)')

    args = parser.parse_args()

    # Handle alternative argument style
    if args.aggc2022_labels:
        if not args.aggc2022_slide_labels:
            args.aggc2022_slide_labels = args.aggc2022_labels
        if not args.aggc2022_patch_labels:
            args.aggc2022_patch_labels = args.aggc2022_labels

    if args.gtex_labels:
        if not args.gtex_slide_labels:
            args.gtex_slide_labels = args.gtex_labels
        if not args.gtex_patch_labels:
            args.gtex_patch_labels = args.gtex_labels

    if args.prad_labels:
        if not args.prad_slide_labels:
            args.prad_slide_labels = args.prad_labels
        if not args.prad_patch_labels:
            args.prad_patch_labels = args.prad_labels

    # Validate
    if not args.generate_slide_labels and not args.generate_patch_labels:
        parser.error("Must specify at least one of: --generate_slide_labels, --generate_patch_labels")

    return args


def main():
    """Main function."""
    args = parse_args()

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Initialize label generator
    labels_gen = Prostate_Combined_Labels()

    # Generate slide-level labels
    if args.generate_slide_labels:
        print("="*70)
        print("GENERATING COMBINED SLIDE LABELS")
        print("="*70)

        try:
            slide_output = output_dir / "combined_slide_labels.tsv"
            slide_df = labels_gen.create_combined_slide_labels(
                aggc2022_labels_path=args.aggc2022_slide_labels,
                gtex_labels_path=args.gtex_slide_labels,
                prad_labels_path=args.prad_slide_labels,
                diagset_labels_path=args.diagset_labels,
                save_path=str(slide_output)
            )
            print(f"\n✓ Slide labels saved to: {slide_output}")

        except Exception as e:
            print(f"✗ Error generating slide labels: {e}")
            import traceback
            traceback.print_exc()

    # Generate patch-level labels
    if args.generate_patch_labels:
        print("\n" + "="*70)
        print("GENERATING COMBINED PATCH LABELS")
        print("="*70)

        try:
            patch_output = output_dir / "combined_patch_labels.tsv"
            patch_df = labels_gen.create_combined_patch_labels(
                aggc2022_labels_path=args.aggc2022_patch_labels,
                gtex_labels_path=args.gtex_patch_labels,
                prad_labels_path=args.prad_patch_labels,
                diagset_labels_path=args.diagset_labels,
                save_path=str(patch_output),
                balance_benign=args.balance_benign,
                max_benign_ratio=args.max_benign_ratio,
                seed=args.seed
            )
            print(f"\n✓ Patch labels saved to: {patch_output}")

        except Exception as e:
            print(f"✗ Error generating patch labels: {e}")
            import traceback
            traceback.print_exc()

    print("\n" + "="*70)
    print("LABEL GENERATION COMPLETE")
    print("="*70)


if __name__ == '__main__':
    main()
