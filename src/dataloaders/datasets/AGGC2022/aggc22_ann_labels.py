"""
AGGC2022 dataset label generation.

This module implements label generation for the AGGC2022 (Automated Gleason Grading Challenge 2022) dataset
at different granularities: slide-level, 2mm patch-level, and MLP patch-level.
"""

import json
import h5py
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from shapely.geometry import Polygon, Point
from shapely import prepared

from ..labels import Labels


class AGGC2022_Labels(Labels):
    """
    Label generation for AGGC2022 dataset.

    AGGC2022 has Gleason grading patterns (0-indexed for PyTorch):
    - 0: Stroma
    - 1: Normal
    - 2: Gleason pattern 3 (G3)
    - 3: Gleason pattern 4 (G4)
    - 4: Gleason pattern 5 (G5)

    Or for binary classification:
    - 0: Non-cancerous
    - 1: Cancerous
    """

    # Combined 4-category mapping for Prostate_Combined (0-indexed for PyTorch compatibility)
    # Original mapping: 0: Stroma, 1: Normal, 2: G3, 3: G4, 4: G5
    # New mapping: Stroma+Normal -> 0 (Non-Cancer), G3 -> 1, G4 -> 2, G5 -> 3
    CLASS_NAMES = {
        0: 'Non-Cancer',  # Combines Stroma + Normal
        1: 'G3',
        2: 'G4',
        3: 'G5'
    }

    # Mapping from original annotations to combined categories
    ANNOTATION_TO_LABEL = {
        'Stroma': 0,   # -> Non-Cancer
        'Normal': 0,   # -> Non-Cancer
        'G3': 1,       # -> G3
        'G4': 2,       # -> G4
        'G5': 3        # -> G5
    }

    def __init__(self):
        """Initialize AGGC2022_Labels."""
        super().__init__(dataset_name='AGGC2022')

    def create_slide_labels(
        self,
        data_dir: Optional[str] = None,
        save_path: Optional[str] = None,
        annotations_dir: Optional[str] = None,
        seed: int = 42,
        **kwargs
    ) -> pd.DataFrame:
        """
        Create slide-level labels for AGGC2022 dataset from GeoJSON annotations.

        The slide-level label is determined by the highest priority Gleason grade annotation
        present in the GeoJSON file. Priority order: Stroma < Normal < G3 < G4 < G5
        (i.e., if G5 annotation is present, the slide is labeled as G5, regardless of other grades)

        Args:
            data_dir: Path to AGGC2022 dataset directory (optional if annotations_dir provided)
            save_path: Optional path to save the labels TSV file
            annotations_dir: Path to directory containing GeoJSON annotation files
            seed: Random seed for reproducibility (used for fold assignment if not in filenames)
            **kwargs: Additional parameters

        Returns:
            DataFrame with slide-level labels

        Note:
            This function does NOT automatically create validation splits.
            If fold_0 column is not present in the data, all samples will be marked as 'Training'.
            Use k-fold cross-validation or manually assign fold_0 values for train/val/test splits.
        """
        # Priority hierarchy using combined 4-category mapping
        # Non-Cancer (Stroma/Normal) < G3 < G4 < G5
        # Use ANNOTATION_TO_LABEL for mapping
        class_priority = self.ANNOTATION_TO_LABEL.copy()

        # If annotations directory with GeoJSON files is provided
        if annotations_dir:
            annotations_dir = Path(annotations_dir)
            if not annotations_dir.exists():
                raise ValueError(f"Annotations directory not found: {annotations_dir}")

            all_slides = []
            # Recursively search for GeoJSON files in subfolders
            geojson_files = list(annotations_dir.rglob("*.geojson")) + list(annotations_dir.rglob("*.json"))

            if not geojson_files:
                raise ValueError(f"No GeoJSON files found in {annotations_dir} or its subdirectories")

            for geojson_file in geojson_files:
                slide_id = geojson_file.stem

                # Extract fold information from filename
                # Look for 'Train', 'Val', or 'Test' in the filename
                filename_lower = geojson_file.name.lower()
                if 'train' in filename_lower:
                    fold = 'Training'
                elif 'val' in filename_lower or 'validation' in filename_lower:
                    fold = 'Validation'
                elif 'test' in filename_lower:
                    fold = 'Testing'
                else:
                    fold = None  # Will be assigned later if not found

                # Parse GeoJSON to find highest priority annotation
                with open(geojson_file, 'r') as f:
                    geojson_data = json.load(f)

                # Track the highest priority class found in this slide
                max_priority = -1
                found_classes = set()

                # Iterate through features/annotations in the GeoJSON
                # GeoJSON can have different structures, handle common ones
                features = []
                if 'features' in geojson_data:
                    features = geojson_data['features']
                elif isinstance(geojson_data, list):
                    features = geojson_data

                for feature in features:
                    # Try to extract class name from common property locations
                    class_name = None

                    if 'properties' in feature:
                        # Try common property names
                        props = feature['properties']
                        class_name = props.get('classification', {}).get('name') or \
                                   props.get('class') or \
                                   props.get('name') or \
                                   props.get('label')

                    # Check if this class name is in our priority list
                    if class_name in class_priority:
                        found_classes.add(class_name)
                        if class_priority[class_name] > max_priority:
                            max_priority = class_priority[class_name]

                # Assign slide-level label based on highest priority using combined mapping
                if max_priority >= 0:
                    # max_priority is already the combined label (0-3)
                    label = max_priority
                    class_name = self.CLASS_NAMES[label]

                    slide_data = {
                        'slide_id': slide_id,
                        'label': label,
                        'class_name': class_name,
                        'found_classes': ','.join(sorted(found_classes))
                    }
                    if fold is not None:
                        slide_data['fold_0'] = fold

                    all_slides.append(slide_data)
                else:
                    print(f"Warning: No valid Gleason annotations found in {geojson_file.name}")

            if not all_slides:
                raise ValueError(f"No valid slides with annotations found in {annotations_dir}")

            df = pd.DataFrame(all_slides)

        else:
            # AGGC2022 dataset structure: data_dir/label_dir/slide_id.extension
            if data_dir is None:
                raise ValueError("Either data_dir or annotations_dir must be provided")

            data_dir = Path(data_dir)

            # Track slide occurrences across different class directories
            # Key: slide_id, Value: dict with max_priority, label, class_name, found_classes
            slide_dict = {}

            for label, class_name in self.CLASS_NAMES.items():
                # Look for class directories
                class_dirs = list(data_dir.glob(f"*{label}*"))
                if not class_dirs:
                    class_dirs = list(data_dir.glob(f"*{class_name}*"))

                for class_dir in class_dirs:
                    if not class_dir.is_dir():
                        continue

                    # Find all slide files
                    slide_files = []
                    for ext in ['*.svs', '*.mrxs', '*.tiff', '*.tif', '*.ndpi', '*.jpg', '*.png']:
                        slide_files.extend(class_dir.glob(ext))

                    for slide_file in slide_files:
                        slide_id = slide_file.stem

                        # Initialize or update slide entry based on priority
                        if slide_id not in slide_dict:
                            slide_dict[slide_id] = {
                                'max_priority': label,
                                'label': label,
                                'class_name': class_name,
                                'found_classes': {class_name}
                            }
                        else:
                            # Update if current label has higher priority
                            slide_dict[slide_id]['found_classes'].add(class_name)
                            if label > slide_dict[slide_id]['max_priority']:
                                slide_dict[slide_id]['max_priority'] = label
                                slide_dict[slide_id]['label'] = label
                                slide_dict[slide_id]['class_name'] = class_name

            if not slide_dict:
                raise ValueError(f"No slides found in {data_dir}")

            # Convert to list format
            all_slides = []
            for slide_id, slide_info in slide_dict.items():
                all_slides.append({
                    'slide_id': slide_id,
                    'label': slide_info['label'],
                    'class_name': slide_info['class_name'],
                    'found_classes': ','.join(sorted(slide_info['found_classes']))
                })

            df = pd.DataFrame(all_slides)

        # Add class names if not present
        if 'class_name' not in df.columns:
            df['class_name'] = df['label'].map(self.CLASS_NAMES)

        # Handle fold assignments and create validation split
        if 'fold_0' not in df.columns:
            df['fold_0'] = 'Training'

        # Create validation split: 10% of training data
        # AGGC2022 already has test set, so we only need to split training into train/val
        train_mask = df['fold_0'] == 'Training'
        train_indices = df[train_mask].index.tolist()

        if len(train_indices) > 0:
            # Shuffle with fixed seed for reproducibility
            np.random.seed(seed)
            np.random.shuffle(train_indices)

            # Take 10% for validation
            val_size = max(1, int(len(train_indices) * 0.1))
            val_indices = train_indices[:val_size]

            # Assign validation split
            df.loc[val_indices, 'fold_0'] = 'Validation'

            print(f"Created validation split from training data:")
            print(f"  Training: {len(train_indices) - val_size} slides")
            print(f"  Validation: {val_size} slides")
            print(f"  Testing: {(df['fold_0'] == 'Testing').sum()} slides")

        # Add dataset column
        df['dataset'] = 'AGGC2022'

        # Reorder columns
        cols = ['slide_id', 'label', 'fold_0', 'class_name', 'dataset']
        # Add any additional columns
        other_cols = [c for c in df.columns if c not in cols]
        df = df[cols + other_cols]

        # Validate
        required_cols = ['slide_id', 'label', 'fold_0']
        self._validate_output(df, required_cols, 'slide')

        # Save if path provided
        if save_path:
            self._save_labels(df, save_path, 'slide')

        return df

    def create_patch_2mm_labels(
        self,
        feats_dir: str,
        data_dir: Optional[str] = None,
        annotations_dir: Optional[str] = None,
        slide_labels_df: Optional[pd.DataFrame] = None,
        save_path: Optional[str] = None,
        patch_2mm_size: int = 4096,
        min_patches: int = 1,
        source_magnification: int = 20,
        target_magnification: int = 20,
        seed: int = 42,
        min_patch_coverage: float = 0.10,
        min_annotation_coverage: float = 0.30,
        overlap_percentage: float = 0.5,
        combine_by_category: bool = False,
        **kwargs
    ) -> pd.DataFrame:
        """
        Create 2mm patch-level labels for AGGC2022 dataset from GeoJSON annotations.

        This function can operate in two modes:
        1. combine_by_category=True (NEW): Combines all 256x256 patches from multiple GeoJSON
           annotations of the same category within each slide. Creates one H5 file per
           category per slide (e.g., slide1_stroma.h5) containing indices of all patches
           belonging to that category from all relevant GeoJSON annotations.

        2. combine_by_category=False (LEGACY): Assigns labels to 2mm patches based on GeoJSON
           polygon annotations with priority order: G5 > G4 > G3 > Normal > Stroma

        A patch is assigned a class label if EITHER of these conditions is met:
        1. The intersection covers at least min_patch_coverage (e.g., 10%) of the 2mm patch area
        2. The intersection covers at least min_annotation_coverage (e.g., 30%) of the annotation polygon area

        IMPORTANT - False Positive Prevention (combine_by_category=False mode):
        If a patch intersects with a higher-priority class but doesn't meet the coverage thresholds,
        the patch is DISCARDED even if it meets thresholds for a lower-priority class.
        Example: A patch barely touching G5 (not meeting threshold) will NOT be labeled as G3,
        even if it meets the G3 threshold - it will be discarded to prevent false positives.

        Args:
            feats_dir: Path to features directory containing .h5 files
            data_dir: Optional path to AGGC2022 dataset directory (for visualization later)
            annotations_dir: Path to directory containing GeoJSON annotation files
            slide_labels_df: Optional pre-computed slide-level labels DataFrame
            save_path: Optional path to save the labels TSV file
            patch_2mm_size: Size of 2mm patch in pixels (default: 4096 @ 20x)
            min_patches: Minimum 256px patches per 2mm patch
            target_magnification: Target magnification for 2mm patch calculation (default: 20)
            seed: Random seed for reproducibility
            min_patch_coverage: Minimum fraction of 2mm patch area that must be covered by
                               annotation intersection (default: 0.10 = 10%)
            min_annotation_coverage: Minimum fraction of annotation polygon area that must
                                    intersect with patch (default: 0.30 = 30%)
            overlap_percentage: Overlap percentage for sliding window (0.0-1.0).
                               0.0 = no overlap (default), 0.5 = 50% overlap.
                               Enables geometric data augmentation by creating overlapping patches.
            combine_by_category: If True, combine all patches from multiple annotations of the
                                same category. If False, use legacy 2mm patch labeling.
            **kwargs: Additional parameters passed to create_slide_labels

        Returns:
            DataFrame with patch-level labels (per category per slide if combine_by_category=True)
        """
        # Get or create slide-level labels
        if slide_labels_df is None:
            slide_labels_df = self.create_slide_labels(
                data_dir=data_dir,
                annotations_dir=annotations_dir,
                seed=seed,
                **kwargs
            )

        feats_path = Path(feats_dir)
        if not feats_path.exists():
            raise ValueError(f"Features directory not found: {feats_path}")

        # Priority hierarchy using combined 4-category mapping
        # Non-Cancer (Stroma/Normal) < G3 < G4 < G5
        class_priority = self.ANNOTATION_TO_LABEL.copy()

        # If annotations_dir provided, use GeoJSON-based labeling
        if annotations_dir:
            annotations_dir = Path(annotations_dir)
            if not annotations_dir.exists():
                raise ValueError(f"Annotations directory not found: {annotations_dir}")

            if combine_by_category:
                print("Processing GeoJSON annotations: Combining patches by category...")
                return self._create_category_combined_labels(
                    feats_dir=feats_dir,
                    annotations_dir=annotations_dir,
                    slide_labels_df=slide_labels_df,
                    save_path=save_path,
                    source_magnification=source_magnification,
                    target_magnification=target_magnification,
                    class_priority=class_priority,
                    **kwargs
                )

            if overlap_percentage > 0:
                print(f"Processing GeoJSON annotations for 2mm patch labeling with {overlap_percentage*100:.0f}% overlap...")
            else:
                print("Processing GeoJSON annotations for 2mm patch labeling...")
            all_patches_2mm = []

            # Create directory for H5 mapping files
            if save_path:
                mapping_dir = Path(save_path).parent / f"patch_2mm_mapping"
                mapping_dir.mkdir(parents=True, exist_ok=True)
            else:
                mapping_dir = None

            # Recursively find all GeoJSON files
            geojson_files = list(annotations_dir.rglob("*.geojson")) + list(annotations_dir.rglob("*.json"))

            for geojson_file in geojson_files:
                slide_id = geojson_file.stem

                # Check if we have features for this slide
                h5_path = feats_path / f"{slide_id}.h5"
                if not h5_path.exists():
                    print(f"Warning: No features found for {slide_id}, skipping")
                    continue

                # Get slide-level info
                slide_row = slide_labels_df[slide_labels_df['slide_id'] == slide_id]
                if slide_row.empty:
                    print(f"Warning: {slide_id} not in slide labels, skipping")
                    continue

                slide_split = slide_row['fold_0'].iloc[0]

                try:
                    # Load patch coordinates from features H5
                    with h5py.File(h5_path, 'r') as f:
                        if 'coords' not in f:
                            print(f"Warning: No coords in {h5_path.name}")
                            continue
                        coords = f['coords'][:]  # (N, 2) [x, y]

                        # Check magnification level in H5 attributes
                        if 'level0_magnification' in f.attrs:
                            source_magnification = int(f.attrs['level0_magnification'])
                        elif 'magnification' in f.attrs:
                            source_magnification = int(f.attrs['magnification'])

                    if len(coords) == 0:
                        continue

                    # Scale coordinates if source magnification differs from target
                    # E.g., if features extracted at 40x but target is 20x, scale coords by 0.5
                    mag_scale = target_magnification / source_magnification
                    if mag_scale != 1.0:
                        coords_scaled = (coords * mag_scale).astype(np.int32)
                        print(f"  Scaling {slide_id} coords from {source_magnification}x to {target_magnification}x (scale={mag_scale:.2f})")
                    else:
                        coords_scaled = coords

                    # Load GeoJSON annotations
                    with open(geojson_file, 'r') as f:
                        geojson_data = json.load(f)

                    # Parse features from GeoJSON
                    features = []
                    if 'features' in geojson_data:
                        features = geojson_data['features']
                    elif isinstance(geojson_data, list):
                        features = geojson_data

                    # Build polygon map: {class_name: [list of Polygon objects]}
                    polygon_map = {}
                    for feature in features:
                        class_name = None
                        if 'properties' in feature:
                            props = feature['properties']
                            class_name = props.get('classification', {}).get('name') or \
                                       props.get('class') or \
                                       props.get('name') or \
                                       props.get('label')

                        if class_name not in class_priority:
                            continue

                        # Extract polygon coordinates
                        if 'geometry' in feature:
                            geom = feature['geometry']
                            if geom['type'] == 'Polygon':
                                polygon_coords = geom['coordinates'][0]  # Exterior ring
                                poly = Polygon(polygon_coords)
                                if class_name not in polygon_map:
                                    polygon_map[class_name] = []
                                polygon_map[class_name].append(poly)

                    # Calculate stride based on overlap percentage
                    # stride = patch_size * (1 - overlap)
                    # e.g., 50% overlap: stride = 4096 * 0.5 = 2048
                    stride = int(patch_2mm_size * (1.0 - overlap_percentage))

                    # Build list of (2mm_patch_info, patch_indices, label) for this slide
                    slide_2mm_patches = []

                    # Determine the bounds of the slide from 256px patch coordinates
                    min_x, min_y = coords_scaled.min(axis=0)
                    max_x, max_y = coords_scaled.max(axis=0)

                    # Generate overlapping 2mm patches using sliding window
                    # Start from min coordinates and slide with the specified stride
                    x_starts = np.arange(min_x, max_x, stride)
                    y_starts = np.arange(min_y, max_y, stride)

                    # For each 2mm patch position in the sliding window
                    for x_2mm in x_starts:
                        for y_2mm in y_starts:
                            x_2mm = int(x_2mm)
                            y_2mm = int(y_2mm)

                            # Define the bounding box of this 2mm patch
                            x_min = x_2mm
                            x_max = x_2mm + patch_2mm_size
                            y_min = y_2mm
                            y_max = y_2mm + patch_2mm_size

                            # Find all 256px patches whose centers fall within this 2mm patch
                            mask = (coords_scaled[:, 0] >= x_min) & (coords_scaled[:, 0] < x_max) & \
                                   (coords_scaled[:, 1] >= y_min) & (coords_scaled[:, 1] < y_max)
                            indices = np.where(mask)[0]

                            if len(indices) < min_patches:
                                continue

                            # Create 2mm patch polygon
                            patch_2mm_poly = Polygon([
                                (x_2mm, y_2mm),
                                (x_2mm + patch_2mm_size, y_2mm),
                                (x_2mm + patch_2mm_size, y_2mm + patch_2mm_size),
                                (x_2mm, y_2mm + patch_2mm_size)
                            ])

                            # Determine label based on priority and area coverage
                            max_priority = -1
                            assigned_class = None
                            highest_intersecting_priority = -1

                            # Calculate 2mm patch area for coverage calculation
                            patch_2mm_area = patch_2mm_poly.area

                            for class_name, polygons in polygon_map.items():
                                priority = class_priority[class_name]

                                # Check if any polygon of this class meets coverage criteria with the 2mm patch
                                for poly in polygons:
                                    if patch_2mm_poly.intersects(poly):
                                        # Track the highest priority class that intersects (regardless of threshold)
                                        if priority > highest_intersecting_priority:
                                            highest_intersecting_priority = priority

                                        # Calculate intersection area
                                        intersection = patch_2mm_poly.intersection(poly)
                                        intersection_area = intersection.area

                                        # Calculate coverage ratios
                                        patch_coverage = intersection_area / patch_2mm_area
                                        annotation_coverage = intersection_area / poly.area

                                        # Check if either coverage threshold is met
                                        meets_patch_threshold = patch_coverage >= min_patch_coverage
                                        meets_annotation_threshold = annotation_coverage >= min_annotation_coverage

                                        if meets_patch_threshold or meets_annotation_threshold:
                                            if priority > max_priority:
                                                max_priority = priority
                                                assigned_class = class_name
                                            break

                            # Discard patch if:
                            # 1. No annotation intersects at all, OR
                            # 2. A higher priority class intersects but doesn't meet thresholds,
                            #    and we would assign a lower priority class
                            # This prevents false positives (e.g., labeling as G3 when barely touching G5)
                            if assigned_class is None:
                                continue

                            if highest_intersecting_priority > max_priority:
                                # Higher priority class intersects but doesn't meet threshold
                                # Don't assign lower priority class - discard this patch
                                continue

                            # Store 2mm patch info with its label and indices
                            slide_2mm_patches.append({
                                'indices': indices,
                                'label': max_priority,
                                'class_name': assigned_class,
                            })

                    # Create H5 mapping file for this slide
                    if mapping_dir and len(slide_2mm_patches) > 0:
                        slide_h5_path = mapping_dir / f"{slide_id}.h5"

                        # Create array to store patch indices (max 256 patches per 2mm patch)
                        max_patches_per_2mm = 256
                        num_2mm_patches = len(slide_2mm_patches)
                        indices_array = np.full((num_2mm_patches, max_patches_per_2mm), -1, dtype=np.int32)

                        # Fill the array and create DataFrame entries
                        for patch_2mm_idx, patch_info in enumerate(slide_2mm_patches):
                            patch_indices = patch_info['indices']
                            num_indices = min(len(patch_indices), max_patches_per_2mm)

                            # Store patch indices
                            indices_array[patch_2mm_idx, :num_indices] = patch_indices[:num_indices]

                            # Create DataFrame entry
                            patch_data = {
                                'slide_id': slide_id,
                                'h5_idx': patch_2mm_idx,
                                'label': patch_info['label'],
                                'class_name': patch_info['class_name'],
                                'fold_0': slide_split,
                            }
                            all_patches_2mm.append(patch_data)

                        # Save H5 file
                        with h5py.File(slide_h5_path, 'w') as h5f:
                            h5f.create_dataset('indices', data=indices_array, compression='gzip')
                            # Store metadata about overlap configuration
                            h5f.attrs['overlap_percentage'] = overlap_percentage
                            h5f.attrs['stride'] = stride
                            h5f.attrs['patch_2mm_size'] = patch_2mm_size

                        if overlap_percentage > 0:
                            print(f"  Created mapping for {slide_id}: {num_2mm_patches} overlapping 2mm patches (stride={stride}px)")
                        else:
                            print(f"  Created mapping for {slide_id}: {num_2mm_patches} 2mm patches")

                except Exception as e:
                    print(f"Error processing {slide_id}: {e}")
                    import traceback
                    traceback.print_exc()
                    continue

            if not all_patches_2mm:
                raise ValueError("No 2mm patches generated from GeoJSON annotations")

            df = pd.DataFrame(all_patches_2mm)

        else:
            raise ValueError("annotations_dir is required for create_patch_2mm_labels()")

        # Reorder columns
        base_cols = ['slide_id', 'h5_idx', 'label', 'fold_0']
        if 'class_name' in df.columns:
            base_cols.append('class_name')
        other_cols = [c for c in df.columns if c not in base_cols]
        df = df[base_cols + other_cols]

        # Validate
        required_cols = ['slide_id', 'h5_idx', 'label', 'fold_0']
        self._validate_output(df, required_cols, 'patch_2mm')

        # Save if path provided
        if save_path:
            save_path = Path(save_path)
            save_path.parent.mkdir(parents=True, exist_ok=True)
            self._save_labels(df, save_path, 'patch_2mm')

        # Print split statistics
        print(f"\n✓ Created patch labels: {len(df)} patches")
        print(f"  Split distribution:")
        for split in ['Training', 'Validation', 'Testing']:
            count = (df['fold_0'] == split).sum()
            if count > 0:
                print(f"    {split}: {count} patches")

        return df

    def _create_category_combined_labels(
        self,
        feats_dir: str,
        annotations_dir: Path,
        slide_labels_df: Optional[pd.DataFrame],
        save_path: Optional[str],
        source_magnification: int,
        target_magnification: int,
        class_priority: Dict[str, int],
        **kwargs
    ) -> pd.DataFrame:
        """
        Create labels by combining all 256x256 patches from multiple GeoJSON annotations
        of the same category within each slide.

        This creates:
        1. One H5 file per category per slide (e.g., slide1_stroma.h5, slide1_G3.h5)
        2. A TSV file with one row per category per slide

        Args:
            feats_dir: Path to features directory
            annotations_dir: Path to directory containing GeoJSON files
            slide_labels_df: Optional pre-computed slide-level labels
            save_path: Path to save the labels TSV file
            target_magnification: Target magnification for coordinate scaling
            class_priority: Dictionary mapping class names to priority values
            **kwargs: Additional parameters

        Returns:
            DataFrame with one row per category per slide
        """
        feats_path = Path(feats_dir)
        if not feats_path.exists():
            raise ValueError(f"Features directory not found: {feats_path}")

        # Create directory for H5 mapping files
        if save_path:
            mapping_dir = Path(save_path).parent / "patch_annotation_mapping"
            mapping_dir.mkdir(parents=True, exist_ok=True)
        else:
            mapping_dir = None

        # Recursively find all GeoJSON files
        geojson_files = list(annotations_dir.rglob("*.geojson")) + list(annotations_dir.rglob("*.json"))

        if not geojson_files:
            raise ValueError(f"No GeoJSON files found in {annotations_dir}")

        all_category_labels = []

        # Process each slide
        for geojson_file in geojson_files:
            slide_id = geojson_file.stem

            # Check if we have features for this slide
            h5_path = feats_path / f"{slide_id}.h5"
            if not h5_path.exists():
                print(f"Warning: No features found for {slide_id}, skipping")
                continue

            # Get slide-level info
            if slide_labels_df is not None:
                slide_row = slide_labels_df[slide_labels_df['slide_id'] == slide_id]
                if slide_row.empty:
                    print(f"Warning: {slide_id} not in slide labels, skipping")
                    continue
                slide_split = slide_row['fold_0'].iloc[0]
            else:
                slide_split = 'Training'

            try:
                # Load patch coordinates from features H5
                with h5py.File(h5_path, 'r') as f:
                    if 'coords' not in f:
                        print(f"Warning: No coords in {h5_path.name}")
                        continue
                    coords = f['coords'][:]  # (N, 2) [x, y]

                    # Check magnification level in H5 attributes
                    if 'level0_magnification' in f.attrs:
                        source_magnification = int(f.attrs['level0_magnification'])
                    elif 'magnification' in f.attrs:
                        source_magnification = int(f.attrs['magnification'])

                if len(coords) == 0:
                    continue

                # Scale coordinates if source magnification differs from target
                mag_scale = target_magnification / source_magnification
                if mag_scale != 1.0:
                    coords_scaled = (coords * mag_scale).astype(np.int32)
                    print(f"  Scaling {slide_id} coords from {source_magnification}x to {target_magnification}x (scale={mag_scale:.2f})")
                else:
                    coords_scaled = coords

                # Load GeoJSON annotations
                with open(geojson_file, 'r') as f:
                    geojson_data = json.load(f)

                # Parse features from GeoJSON
                features = []
                if 'features' in geojson_data:
                    features = geojson_data['features']
                elif isinstance(geojson_data, list):
                    features = geojson_data

                # Build polygon map: {class_name: [list of Polygon objects]}
                # This combines all annotations of the same class
                polygon_map = {}
                for feature in features:
                    class_name = None
                    if 'properties' in feature:
                        props = feature['properties']
                        class_name = props.get('classification', {}).get('name') or \
                                   props.get('class') or \
                                   props.get('name') or \
                                   props.get('label')

                    if class_name not in class_priority:
                        continue

                    # Extract polygon coordinates
                    if 'geometry' in feature:
                        geom = feature['geometry']
                        if geom['type'] == 'Polygon':
                            polygon_coords = geom['coordinates'][0]  # Exterior ring
                            poly = Polygon(polygon_coords)
                            if class_name not in polygon_map:
                                polygon_map[class_name] = []
                            polygon_map[class_name].append(poly)

                # For each category, find all 256x256 patches that fall within any of its polygons
                # Dictionary to store patch indices per category
                category_patch_indices = {}

                for class_name, polygons in polygon_map.items():
                    patch_indices_set = set()

                    # Check each 256x256 patch to see if its center falls within any polygon
                    for idx, (x, y) in enumerate(coords_scaled):
                        # Assume 256x256 patches, so center is at (x+128, y+128)
                        # Note: adjust this if your patch size differs
                        patch_center = Point(x + 128, y + 128)

                        # Check if this patch center falls within any polygon of this category
                        for poly in polygons:
                            if poly.contains(patch_center) or poly.intersects(patch_center):
                                patch_indices_set.add(idx)
                                break  # Found a match, no need to check other polygons

                    if len(patch_indices_set) > 0:
                        category_patch_indices[class_name] = sorted(list(patch_indices_set))

                # Create single H5 file for this slide with all categories as rows
                # Use same 2D array structure as 2mm patches for consistency
                if mapping_dir and len(category_patch_indices) > 0:
                    slide_h5_path = mapping_dir / f"{slide_id}.h5"

                    # Sort categories by priority for consistent ordering
                    sorted_categories = sorted(category_patch_indices.items(),
                                             key=lambda x: class_priority[x[0]])

                    # Find max patches across all categories to determine column size
                    max_patches = max(len(indices) for _, indices in sorted_categories)
                    num_categories = len(sorted_categories)

                    # Create 2D array: shape (num_categories, max_patches)
                    # Each row is a category, padded with -1 like 2mm format
                    # NOTE: We do NOT add extra column for -1 sentinel here because
                    # categories can have varying lengths and we want exact storage
                    indices_array = np.full((num_categories, max_patches), -1, dtype=np.int32)

                    # Store metadata for lookup
                    category_names = []
                    category_labels = []

                    for cat_idx, (class_name, patch_indices) in enumerate(sorted_categories):
                        num_indices = len(patch_indices)
                        # Store all patch indices for this category in this row
                        indices_array[cat_idx, :num_indices] = patch_indices

                        category_names.append(class_name)
                        category_labels.append(class_priority[class_name])

                    # Save H5 file with 'indices' dataset (same structure as 2mm patches)
                    with h5py.File(slide_h5_path, 'w') as h5f:
                        h5f.create_dataset('indices', data=indices_array, compression='gzip')

                        # Store metadata as attributes
                        h5f.attrs['slide_id'] = slide_id
                        h5f.attrs['format'] = 'categories'  # Mark this as category format
                        h5f.attrs['num_categories'] = num_categories
                        h5f.attrs['category_names'] = category_names
                        h5f.attrs['category_labels'] = category_labels

                    # Create TSV entries for each category
                    for cat_idx, (class_name, patch_indices) in enumerate(sorted_categories):
                        label = class_priority[class_name]
                        num_patches = len(patch_indices)

                        category_data = {
                            'slide_id': slide_id,  # Same slide_id for all categories
                            'h5_idx': cat_idx,  # Row index in H5 file
                            'label': label,
                            'class_name': class_name,
                            'num_patches': num_patches,
                            'num_annotations': len(polygon_map[class_name]),
                            'fold_0': slide_split,
                        }
                        all_category_labels.append(category_data)

                    print(f"  Created {slide_id}.h5: {num_categories} categories with {[len(idx) for _, idx in sorted_categories]} patches respectively")

            except Exception as e:
                print(f"Error processing {slide_id}: {e}")
                import traceback
                traceback.print_exc()
                continue

        if not all_category_labels:
            raise ValueError("No category labels generated from GeoJSON annotations")

        # Create DataFrame
        df = pd.DataFrame(all_category_labels)

        # Reorder columns
        base_cols = ['slide_id', 'h5_idx', 'label', 'class_name', 'num_patches', 'num_annotations', 'fold_0']
        other_cols = [c for c in df.columns if c not in base_cols]
        df = df[base_cols + other_cols]

        # Validate
        required_cols = ['slide_id', 'h5_idx', 'label', 'class_name', 'fold_0']
        self._validate_output(df, required_cols, 'annotation')

        # Save if path provided
        if save_path:
            save_path = Path(save_path)
            save_path.parent.mkdir(parents=True, exist_ok=True)
            self._save_labels(df, save_path, 'annotation')

        # Print split statistics
        print(f"\n✓ Created annotation labels: {len(df)} categories from {df['slide_id'].nunique()} slides")
        print(f"  Split distribution:")
        for split in ['Training', 'Validation', 'Testing']:
            count = (df['fold_0'] == split).sum()
            if count > 0:
                print(f"    {split}: {count} categories")

        return df

    def create_mlp_labels(
        self,
        data_dir: str,
        feats_path: str,
        save_path: Optional[str] = None,
        **kwargs
    ) -> pd.DataFrame:
        """
        Create MLP patch-level labels for AGGC2022 dataset.

        Args:
            data_dir: Path to AGGC2022 dataset directory
            feats_path: Path to features directory containing .h5 files
            save_path: Optional path to save the labels TSV file
            **kwargs: Additional parameters

        Returns:
            DataFrame with patch-level labels
        """
        # First get slide-level labels
        slide_labels_df = self.create_slide_labels(data_dir, **kwargs)

        feats_path = Path(feats_path)
        if not feats_path.exists():
            raise ValueError(f"Features directory not found: {feats_path}")

        # Generate patch-level labels from feature files
        all_patches = []
        h5_files = list(feats_path.glob("*.h5"))

        for h5_path in h5_files:
            slide_id = h5_path.stem

            # Get slide label
            slide_row = slide_labels_df[slide_labels_df['slide_id'] == slide_id]
            if slide_row.empty:
                print(f"Warning: Skipping {slide_id} - not found in slide labels")
                continue

            slide_label = int(slide_row['label'].iloc[0])
            slide_split = slide_row['fold_0'].iloc[0]
            slide_class_name = slide_row.get('class_name', {}).iloc[0] if 'class_name' in slide_row.columns else None

            try:
                with h5py.File(h5_path, 'r') as f:
                    if 'coords' not in f:
                        print(f"Warning: No coords in {h5_path.name}")
                        continue
                    coords = f['coords'][:]  # (N, 2) [x, y]

                if len(coords) == 0:
                    continue

                # Create one entry per patch
                for idx, (x, y) in enumerate(coords):
                    patch_data = {
                        'slide_id': slide_id,
                        'h5_idx': idx,
                        'x': int(x),
                        'y': int(y),
                        'label': slide_label,
                        'class_name': slide_class_name,
                        'fold_0': slide_split,
                    }
                    all_patches.append(patch_data)

            except Exception as e:
                print(f"Error processing {slide_id}: {e}")
                continue

        if not all_patches:
            raise ValueError("No patches generated")

        # Create DataFrame
        df = pd.DataFrame(all_patches)

        # Reorder columns
        base_cols = ['slide_id', 'h5_idx', 'x', 'y', 'label', 'class_name', 'fold_0']
        other_cols = [c for c in df.columns if c not in base_cols]
        df = df[base_cols + other_cols]

        # Validate
        required_cols = ['slide_id', 'h5_idx', 'x', 'y', 'label', 'class_name', 'fold_0']
        self._validate_output(df, required_cols, 'mlp')

        # Save if path provided
        if save_path:
            self._save_labels(df, save_path, 'mlp')

        return df
