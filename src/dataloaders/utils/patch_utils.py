"""
Utilities for patch coordinate generation and mapping.

A "patch" is a larger region (e.g., 4096x4096 pixels @ 20x = 2mm x 2mm physical size),
composed of multiple 256x256 pixel patches (standard patches for feature extraction).

This module provides generic utilities that work with any patch size, not hardcoded to "2mm".
"""

import numpy as np
import pandas as pd
import h5py
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from tqdm import tqdm


def generate_patch_inference_h5(
    feats_path: str,
    save_dir: str,
    patch_size: int = 4096,
    extract_mag: int = 20,
    unit_patch_size: int = 256,
    overlap: int = 0,
    slide_ids: Optional[List[str]] = None,
    min_patches: int = 1,
    max_patches_per_region: int = 257,
    verbose: bool = True,
) -> str:
    """
    Generate patch mapping H5 files (one per slide) for inference.

    This function:
    1. Reads feature H5 files
    2. Generates patch regions from existing 256px patches
    3. Builds mapping from patch regions to 256px patch indices
    4. Saves the mapping to individual H5 files per slide

    Args:
        feats_path: Path to features directory (e.g., '/data/BRACS/processing/20x_256px_0px_overlap/features_uni_v2')
        save_dir: Directory to save the per-slide mapping H5 files
        patch_size: Size of patch region in pixels (e.g., 4096 @ 20x = 2mm physical size)
        extract_mag: Extraction magnification (e.g., 20)
        unit_patch_size: Unit patch size in pixels (e.g., 256)
        overlap: Overlap in pixels (e.g., 0)
        slide_ids: List of slide IDs to process (None = all)
        min_patches: Minimum 256px patches per patch region
        max_patches_per_region: Maximum number of 256px patches per patch region (default: 257)
                               Note: Set to 257 to ensure at least one -1 sentinel is always present
        verbose: Show progress

    Returns:
        Path to the mapping directory

    H5 file structure (per slide):
        /{slide_id}.h5 with dataset 'indices':
        - Shape: (N, max_patches_per_region) array where:
        - N is the number of patch regions for this slide
        - Each row i contains patch indices (0 to num_patches-1) belonging to the i-th patch region
        - These indices can be used directly to index into coords/features arrays from the features H5 file
        - Padded with -1 sentinel values (at least one -1 is always present at the end)

    Example:
        >>> mapping_dir = generate_patch_inference_h5(
        ...     feats_path='/data/BRACS/processing/20x_256px_0px_overlap/features_uni_v2',
        ...     save_dir='./patch_mapping',
        ...     patch_size=4096,  # 2mm @ 20x
        ... )
    """
    feats_path = Path(feats_path)
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    if not feats_path.exists():
        raise ValueError(f"Features directory not found: {feats_path}")

    # Get list of feature H5 files
    h5_files = list(feats_path.glob("*.h5"))

    if slide_ids:
        h5_files = [f for f in h5_files if f.stem in slide_ids]

    if not h5_files:
        raise ValueError(f"No H5 files found in {feats_path}")

    if verbose:
        print("="*80)
        print("GENERATING PATCH INFERENCE H5 MAPPING")
        print("="*80)
        print(f"Features path: {feats_path}")
        print(f"Output directory: {save_dir}")
        print(f"Patch size: {patch_size}px")
        print(f"Processing {len(h5_files)} slides")
        print("")

    # Process each slide and build mapping
    total_patches = 0
    iterator = tqdm(h5_files, desc="Processing slides") if verbose else h5_files

    for h5_path in iterator:
        slide_id = h5_path.stem

        try:
            # Load features and coordinates
            with h5py.File(h5_path, 'r') as f:
                if 'coords' not in f:
                    if verbose:
                        print(f"Warning: No coords in {h5_path.name}")
                    continue
                coords = f['coords'][:]  # (N, 2) [x, y]

            if len(coords) == 0:
                continue

            # Calculate which patch region each 256px patch belongs to
            patch_x_idx = (coords[:, 0] // patch_size).astype(np.int32)
            patch_y_idx = (coords[:, 1] // patch_size).astype(np.int32)

            # Build mapping: {(x_idx, y_idx): [256px patch indices]}
            patch_map = {}
            unique_patches = np.unique(np.column_stack([patch_x_idx, patch_y_idx]), axis=0)

            for x_idx, y_idx in unique_patches:
                mask = (patch_x_idx == x_idx) & (patch_y_idx == y_idx)
                indices = np.where(mask)[0]

                # Filter by min_patches
                if len(indices) >= min_patches:
                    patch_map[(x_idx, y_idx)] = indices

            if not patch_map:
                continue

            # Convert mapping to H5 format
            # Sort patches by (y, x) for consistent ordering
            sorted_patches = sorted(patch_map.items(), key=lambda x: (x[0][1], x[0][0]))
            num_patch_regions = len(sorted_patches)

            # Create array to store patch indices (indices into the coords/features arrays)
            indices_array = np.full((num_patch_regions, max_patches_per_region), -1, dtype=np.int32)

            for i, ((x_idx, y_idx), indices) in enumerate(sorted_patches):
                # Limit to max_patches_per_region - 1 to ensure at least one -1 sentinel remains
                # This allows reliable detection of Format 1 (padded) vs Format 2 (unpadded) arrays
                num_indices = min(len(indices), max_patches_per_region - 1)

                # Store the patch indices directly (e.g., indices 0-13930 for a slide with 13931 patches)
                indices_array[i, :num_indices] = indices[:num_indices]

            # Save to individual H5 file for this slide
            slide_h5_path = save_dir / f"{slide_id}.h5"
            with h5py.File(slide_h5_path, 'w') as output_h5:
                output_h5.create_dataset('indices', data=indices_array, compression='gzip')

            total_patches += num_patch_regions

        except Exception as e:
            if verbose:
                print(f"Error processing {slide_id}: {e}")
            continue

    if verbose:
        print(f"\n✓ Successfully created mapping H5 files")
        print(f"  Total patch regions: {total_patches}")
        print(f"  Total slides: {len(h5_files)}")
        print(f"  Saved to: {save_dir}")
        print("="*80)

    return str(save_dir)


def build_patch_mapping(
    processing_dir: str,
    encoder_name: str,
    patches_df: pd.DataFrame,
    patch_size: int = 4096,
    extract_mag: int = 20,
    unit_patch_size: int = 256,
    overlap: int = 0,
    verbose: bool = True,
) -> Dict[str, Dict[Tuple[int, int], np.ndarray]]:
    """
    Build mapping from patch regions to 256px patch indices.

    Args:
        processing_dir: Path to processing directory
        encoder_name: Feature encoder name
        patches_df: DataFrame with patch coordinates
        patch_size: Size of patch region in pixels (e.g., 4096 @ 20x = 2mm)
        extract_mag: Extraction magnification
        unit_patch_size: Unit patch size
        overlap: Overlap
        verbose: Show progress

    Returns:
        {slide_id: {(x_coord, y_coord): array of 256px patch indices}}
    """
    processing_dir = Path(processing_dir)

    # Construct features directory path
    patch_config = f"{extract_mag}x_{unit_patch_size}px_{overlap}px_overlap"
    features_dir = processing_dir / patch_config / f"features_{encoder_name}"

    slide_ids = patches_df['slide_id'].unique()

    mapping = {}
    iterator = tqdm(slide_ids, desc="Building patch mapping") if verbose else slide_ids

    for slide_id in iterator:
        h5_path = features_dir / f"{slide_id}.h5"
        if not h5_path.exists():
            continue

        try:
            with h5py.File(h5_path, 'r') as f:
                coords = f['coords'][:]

            # Calculate patch region for each 256px patch
            patch_x = (coords[:, 0] // patch_size).astype(np.int32)
            patch_y = (coords[:, 1] // patch_size).astype(np.int32)

            # Build mapping
            patch_map = {}
            unique_patches = np.unique(np.column_stack([patch_x, patch_y]), axis=0)

            for x_idx, y_idx in unique_patches:
                mask = (patch_x == x_idx) & (patch_y == y_idx)
                indices = np.where(mask)[0]
                key = (int(x_idx * patch_size), int(y_idx * patch_size))
                patch_map[key] = indices

            mapping[slide_id] = patch_map

        except Exception as e:
            if verbose:
                print(f"Error processing {slide_id}: {e}")
            continue

    if verbose:
        total = sum(len(m) for m in mapping.values())
        print(f"\nMapped {total} patch regions across {len(mapping)} slides")

    return mapping


def load_patch_mapping_h5(
    mapping_dir: str,
    slide_ids: Optional[List[str]] = None,
) -> Dict[str, np.ndarray]:
    """
    Load patch mapping from directory of per-slide H5 files.

    Both formats now use the same 'indices' dataset structure:
    - 2D array with shape (N, max_patches) where N is number of rows (patches or categories)
    - Each row contains patch indices, padded with -1 for variable lengths
    - Row meaning depends on file format attribute:
      * format='2mm' or no format attr: Each row is a 2mm patch region
      * format='categories': Each row is an annotation category

    Args:
        mapping_dir: Path to directory containing per-slide mapping H5 files
        slide_ids: List of slide IDs to load (None = all)

    Returns:
        {slide_id: (N, max_patches) numpy array}
        - Each row contains patch indices with -1 padding
        - Access: mapping[slide_id][row_idx] gives array of patch indices

    Examples:
        >>> mapping = load_patch_mapping_h5('./patch_mapping')

        >>> # Both formats use same access pattern:
        >>> patch_indices = mapping['BRACS_001'][0]  # Row 0
        >>> valid_indices = patch_indices[patch_indices != -1]  # Remove padding
        >>> features = feature_h5['features'][valid_indices, :]
    """
    mapping = {}
    mapping_dir = Path(mapping_dir)

    if not mapping_dir.exists():
        raise ValueError(f"Mapping directory not found: {mapping_dir}")

    # Get all H5 files in the directory
    h5_files = list(mapping_dir.glob("*.h5"))

    if not h5_files:
        raise ValueError(f"No H5 files found in {mapping_dir}")

    # Filter by slide_ids if provided
    if slide_ids is not None:
        h5_files = [f for f in h5_files if f.stem in slide_ids]

    # Load each slide's mapping
    for h5_path in h5_files:
        slide_id = h5_path.stem
        try:
            with h5py.File(h5_path, 'r') as h5_file:
                if 'indices' in h5_file:
                    # Load the indices dataset (works for both 2mm and category formats)
                    mapping[slide_id] = h5_file['indices'][:]
                else:
                    print(f"Warning: 'indices' dataset not found in {h5_path.name}, skipping")
                    continue
        except Exception as e:
            print(f"Warning: Could not load mapping for {slide_id}: {e}")
            continue

    return mapping


def get_features_path(
    processing_dir: str,
    encoder_name: str,
    extract_mag: int = 20,
    unit_patch_size: int = 256,
    overlap: int = 0,
) -> Path:
    """
    Construct path to features directory.

    Args:
        processing_dir: Path to processing directory
        encoder_name: Feature encoder name
        extract_mag: Extraction magnification
        unit_patch_size: Unit patch size
        overlap: Overlap

    Returns:
        Path to features directory
    """
    processing_dir = Path(processing_dir)
    patch_config = f"{extract_mag}x_{unit_patch_size}px_{overlap}px_overlap"
    return processing_dir / patch_config / f"features_{encoder_name}"
