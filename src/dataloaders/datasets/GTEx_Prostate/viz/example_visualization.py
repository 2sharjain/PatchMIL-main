"""
Example script demonstrating how to use the AGGC2022 visualizer.

This script shows how to visualize 2mm patch labels overlaid on WSI thumbnails
with GeoJSON annotations for quality assessment.
"""

from pathlib import Path
from visualize_labels import AGGC2022Visualizer
import pandas as pd


def example_single_slide():
    """Example: Visualize a single slide."""

    # Initialize visualizer
    visualizer = AGGC2022Visualizer()

    # Define paths (adjust these to your setup)
    slide_id = "Subset3_Train_1_Akoya"  # e.g., "slide_001"
    wsi_dir = Path("/sci-it/projects/cedmav/data/ARPA-H/Prostate_HnE/preprocessing/AGGC22_new/WSI")  # Will search recursively
    labels_tsv = Path("/sci-it/projects/cedmav/data/ARPA-H/Prostate_HnE/preprocessing/AGGC22_new/labels_no_overlap/2mm_MIL/2mm_labels.tsv")
    mapping_dir = Path("/sci-it/projects/cedmav/data/ARPA-H/Prostate_HnE/preprocessing/AGGC22_new/labels_no_overlap/2mm_MIL/patch_2mm_mapping")
    annotations_dir = Path("/sci-it/projects/cedmav/data/ARPA-H/Prostate_HnE/preprocessing/AGGC22_new/Annotations_geojson")
    feats_h5_dir = Path("/sci-it/projects/cedmav/data/ARPA-H/Prostate_HnE/preprocessing/AGGC22_new/20x_256px_0px_overlap/features_uni_v2")
    output_path = Path("/sci-it/projects/cedmav/data/ARPA-H/Prostate_HnE/preprocessing/AGGC22_new/labels_no_overlap/visualizations/Subset3_Train_1_Akoya.png")

    # Visualize
    visualizer.visualize_slide_patches(
        slide_id=slide_id,
        wsi_dir=wsi_dir,
        labels_tsv_path=labels_tsv,
        mapping_dir=mapping_dir,
        annotations_dir=annotations_dir,
        feats_h5_path=feats_h5_dir / f"{slide_id}.h5",
        output_path=output_path,
        min_dimension=1000,  # Thumbnail size
        patch_alpha=0.4,  # Transparency for 2mm patches (colored fill)
        show_patch_boundaries=True,  # Show black borders around patches
        figsize=(20, 20)
    )


def example_batch_visualization():
    """Example: Visualize multiple slides in batch."""

    # Initialize visualizer
    visualizer = AGGC2022Visualizer()

    # Load labels to get all slide IDs
    labels_tsv = Path("/sci-it/projects/cedmav/data/ARPA-H/Prostate_HnE/preprocessing/AGGC22_new/labels_no_overlap/2mm_MIL/2mm_labels.tsv")
    labels_df = pd.read_csv(labels_tsv, sep='\t')

    # Get unique slide IDs (e.g., from training set)
    slide_ids = labels_df[labels_df['fold_0'] == 'Training']['slide_id'].unique()

    # Or manually specify slides
    # slide_ids = ['slide_001', 'slide_002', 'slide_003']

    # Define paths
    wsi_dir = Path("/sci-it/projects/cedmav/data/ARPA-H/Prostate_HnE/preprocessing/AGGC22_new/WSI")  # Will search recursively
    labels_tsv = Path("/sci-it/projects/cedmav/data/ARPA-H/Prostate_HnE/preprocessing/AGGC22_new/labels_no_overlap/2mm_MIL/2mm_labels.tsv")
    mapping_dir = Path("/sci-it/projects/cedmav/data/ARPA-H/Prostate_HnE/preprocessing/AGGC22_new/labels_no_overlap/2mm_MIL/patch_2mm_mapping")
    annotations_dir = Path("/sci-it/projects/cedmav/data/ARPA-H/Prostate_HnE/preprocessing/AGGC22_new/Annotations_geojson")
    feats_h5_dir = Path("/sci-it/projects/cedmav/data/ARPA-H/Prostate_HnE/preprocessing/AGGC22_new/20x_256px_0px_overlap/features_uni_v2")
    output_dir = Path("/sci-it/projects/cedmav/data/ARPA-H/Prostate_HnE/preprocessing/AGGC22_new/labels_no_overlap/visualizations")

    # Batch visualize
    visualizer.visualize_multiple_slides(
        slide_ids=slide_ids,  # All
        wsi_dir=wsi_dir,
        labels_tsv_path=labels_tsv,
        mapping_dir=mapping_dir,
        annotations_dir=annotations_dir,
        feats_h5_dir=feats_h5_dir, 
        output_dir=output_dir,
        min_dimension=1000,
        patch_alpha=0.4,
        show_patch_boundaries=True
    )


def example_custom_visualization():
    """Example: Custom visualization with different settings."""

    visualizer = AGGC2022Visualizer()

    # Paths
    slide_id = "slide_001"
    wsi_dir = Path("/path/to/wsi/directory")
    labels_tsv = Path("/path/to/output/2mm_MIL/2mm_labels.tsv")
    mapping_dir = Path("/path/to/output/2mm_MIL/patch_2mm_mapping")
    annotations_dir = Path("/path/to/geojson/annotations")
    feats_h5_dir = Path("/path/to/features")

    # Custom settings for higher quality thumbnail
    visualizer.visualize_slide_patches(
        slide_id=slide_id,
        wsi_dir=wsi_dir,
        labels_tsv_path=labels_tsv,
        mapping_dir=mapping_dir,
        annotations_dir=annotations_dir,
        feats_h5_path=feats_h5_dir / f"{slide_id}.h5",
        output_path=f"high_res_{slide_id}.png",
        min_dimension=2000,  # Larger thumbnail for better detail
        patch_alpha=0.3,  # More transparent patches to see annotations better
        show_patch_boundaries=False,  # No borders for cleaner look
        figsize=(30, 30)  # Larger figure
    )


if __name__ == "__main__":
    # Run the example you want
    # print("Running single slide visualization example...")
    #example_single_slide()

    # Or run batch visualization
    print("Running batch visualization example...")
    example_batch_visualization()

    # Or run custom visualization
    # print("Running custom visualization example...")
    # example_custom_visualization()

    print("\nTo use this script:")
    print("1. Update the paths in the example functions")
    print("2. Uncomment the example you want to run")
    print("3. Run: python example_visualization.py")
